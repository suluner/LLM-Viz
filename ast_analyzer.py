"""AST-based model structure and computation graph analysis.

Parses Python source files of a model directory to extract:
- Module topology tree (from __init__ methods: self.xxx = SubClass(...))
- Computation graph (from forward methods: call sequences, loops, conditionals)

Zero external dependencies — uses only stdlib ``ast``, ``json``, ``pathlib``.
"""

from __future__ import annotations

import ast
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SubModuleInfo:
    name: str
    type_name: str  # "Linear", "ModuleList[Block]", "RMSNorm", …
    args: dict = field(default_factory=dict)  # constructor kwargs / positional-hints
    is_optional: bool = False
    is_parameter: bool = False
    count: Optional[int] = None  # populated for ModuleList[SubType]
    element_type: Optional[str] = None  # the SubType inside ModuleList
    children: list[SubModuleInfo] = field(default_factory=list)  # for Sequential


@dataclass
class ForwardStep:
    id: str  # unique step id within this forward
    label: str  # human-readable display label
    detail: str  # secondary info line
    op_type: str  # module_call | function_call | tensor_op | external_call | arithmetic | loop | conditional | super_call | assign
    target: Optional[str] = None  # "self.attn", "F.silu", "apply_rotary_emb", …
    target_class: Optional[str] = None  # class name of called sub-module
    sub_graph_id: Optional[str] = None  # key into sub_graphs for expansion
    category: str = "default"  # embedding|attention|mlp|norm|activation|linalg|…
    shape_in: str = "?"  # "[B,L,D]" or "?"
    shape_out: str = "?"  # "[B,L,D]" or "?"
    loop_count: Optional[int] = None  # for loop steps
    condition: Optional[str] = None  # for conditional steps
    true_branch: list[ForwardStep] = field(default_factory=list)
    false_branch: list[ForwardStep] = field(default_factory=list)
    ops: list[dict] = field(default_factory=list)  # sub-ops for unchained tensor ops
    order: int = 0


@dataclass
class ClassInfo:
    name: str
    sub_modules: list[SubModuleInfo] = field(default_factory=list)
    forward_steps: list[ForwardStep] = field(default_factory=list)
    base_class: Optional[str] = None
    is_entry: bool = False
    source_file: str = ""


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------

MODULE_BASES = {"nn.Module", "torch.nn.Module", "Module"}


def _name(node: ast.AST) -> Optional[str]:
    """Extract a dotted-name string from an AST node."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        left = _name(node.value)
        return f"{left}.{node.attr}" if left else node.attr
    if isinstance(node, ast.Subscript):
        base = _name(node.value)
        return base
    return None


def _eval_literal(node: ast.AST) -> object:
    """Best-effort evaluation of literal / simple expression AST nodes."""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_eval_literal(node.operand)
    if isinstance(node, ast.List):
        return [_eval_literal(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_literal(e) for e in node.elts)
    if isinstance(node, ast.Name):
        return node.id  # keep as string – might be a config reference
    if isinstance(node, ast.Attribute):
        return _name(node)
    if isinstance(node, ast.Call):
        return f"{_name(node.func)}(...)"
    return _name(node) or "?"


def _iter_list_body(node: ast.AST) -> Optional[list[ast.AST]]:
    """If node is a list literal / list-comp, return its body expressions."""
    if isinstance(node, ast.List):
        return node.elts
    if isinstance(node, ast.ListComp):
        return [node.elt]
    if isinstance(node, ast.Tuple):
        return list(node.elts)
    return None


# ---------------------------------------------------------------------------
# parse_model_sources
# ---------------------------------------------------------------------------


def parse_model_sources(model_dir: str) -> dict[str, ast.Module]:
    """Find all .py files under *model_dir* and parse them into AST modules."""
    sources: dict[str, ast.Module] = {}
    root = Path(model_dir)
    for py_file in root.rglob("*.py"):
        # skip test files, __pycache__, __init__.py
        parts = py_file.parts
        if "__pycache__" in parts:
            continue
        if py_file.name.startswith("test_"):
            continue
        if py_file.name == "__init__.py":
            continue
        try:
            src = py_file.read_text(encoding="utf-8")
            sources[str(py_file)] = ast.parse(src)
        except (SyntaxError, UnicodeDecodeError) as exc:
            logger.warning("Skip %s: %s", py_file, exc)
    return sources


# ---------------------------------------------------------------------------
# collect_nn_module_classes
# ---------------------------------------------------------------------------


def _is_module_base(base_name: str) -> bool:
    return base_name in MODULE_BASES


def _resolve_base(base_node: ast.AST) -> str:
    """Resolve base class name from AST node."""
    name = _name(base_node)
    return name or "unknown"


def collect_nn_module_classes(
    sources: dict[str, ast.Module],
) -> dict[str, ClassInfo]:
    """Walk all AST trees and collect nn.Module subclasses (resolving inheritance)."""
    classes: dict[str, ClassInfo] = {}

    # Pass 1: register all class definitions
    for filepath, mod in sources.items():
        for node in ast.iter_child_nodes(mod):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [_resolve_base(b) for b in node.bases]
            classes[node.name] = ClassInfo(
                name=node.name,
                base_class=bases[0] if bases else None,
                source_file=filepath,
            )

    # Pass 2: resolve inheritance chains (breadth-first to handle depth-3)
    for _ in range(3):
        for info in classes.values():
            if not info.base_class:
                continue
            base = classes.get(info.base_class)
            if base and base.base_class and _is_module_base(base.base_class):
                info.base_class = base.base_class  # collapse intermediate
                break

    # Pass 3: mark nn.Module subclasses
    module_classes = set()
    for name, info in classes.items():
        if info.base_class and _is_module_base(info.base_class):
            module_classes.add(name)
        if not info.base_class and not info.source_file.endswith(
            "__init__.py"
        ):
            pass  # might still be a module – we'll check in pass 4

    # Pass 4: second-order inheritance (e.g. MTPBlock -> Block -> nn.Module)
    changed = True
    while changed:
        changed = False
        for name, info in classes.items():
            if name in module_classes:
                continue
            if info.base_class and info.base_class in module_classes:
                module_classes.add(name)
                changed = True

    # Filter to nn.Module subclasses + namedtuple bases
    return {
        k: v
        for k, v in classes.items()
        if k in module_classes or k == "ModelArgs"
    }


# ---------------------------------------------------------------------------
# extract_init_assignments
# ---------------------------------------------------------------------------

_PARAM_CLASSES = {"nn.Parameter", "torch.nn.Parameter", "Parameter"}
_MODULE_LIST_CLASSES = {
    "nn.ModuleList",
    "torch.nn.ModuleList",
    "ModuleList",
}
_SEQUENTIAL_CLASSES = {"nn.Sequential", "torch.nn.Sequential", "Sequential"}


def _get_config_ref(node: ast.AST) -> Optional[str]:
    """If node references a config field like `args.n_layers`, return the field name."""
    name = _name(node)
    if name and "." in name:
        parts = name.split(".")
        return parts[-1]  # last segment
    return None


def extract_init_assignments(
    class_node: ast.ClassDef, config: dict
) -> list[SubModuleInfo]:
    """Extract sub-module assignments from a class's ``__init__`` method."""
    sub_modules: list[SubModuleInfo] = []

    init_fn = None
    for item in class_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "__init__":
            init_fn = item
            break

    if init_fn is None:
        return sub_modules

    # Walk __init__ body for self.xxx = …
    for stmt in init_fn.body:
        info = _try_extract_assignment(stmt, config, init_fn.body)
        if info:
            sub_modules.append(info)

    return sub_modules


def _try_extract_assignment(
    stmt: ast.AST, config: dict, all_body: list[ast.AST]
) -> Optional[SubModuleInfo]:
    """Try to extract a SubModuleInfo from an assignment statement."""

    if not isinstance(stmt, ast.Assign):
        return None

    for target in stmt.targets:
        name = _self_attr(target)
        if not name:
            continue

        # Extract the callable name from RHS (handles Call nodes)
        rhs_name = _name(stmt.value)
        if isinstance(stmt.value, ast.Call):
            rhs_name = _name(stmt.value.func)

        # self.xxx = nn.ModuleList() — check for subsequent append loop FIRST
        if rhs_name in _MODULE_LIST_CLASSES:
            loop_result = _extract_modulelist_loop(name, stmt, all_body, config)
            if loop_result and loop_result.count is not None and loop_result.count > 0:
                return loop_result
            # Fall through to regular eval if no loop found

        return _eval_rhs(name, stmt.value, config)

    return None


def _self_attr(node: ast.AST) -> Optional[str]:
    """Return 'xxx' if node is self.xxx, else None."""
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        if node.value.id == "self":
            return node.attr
    return None


def _eval_rhs(
    name: str, value: ast.AST, config: dict
) -> Optional[SubModuleInfo]:
    """Evaluate the RHS of self.xxx = rhs."""
    rhs_name = _name(value)

    # nn.Parameter / torch.empty — not a sub-module
    if rhs_name in _PARAM_CLASSES:
        return SubModuleInfo(
            name=name, type_name="Parameter", is_parameter=True
        )

    if isinstance(value, ast.Call):
        return _eval_constructor_call(name, value, config)

    if isinstance(value, ast.List) or isinstance(value, ast.ListComp):
        # ModuleList literal: self.experts = nn.ModuleList([Expert(...), ...])
        return _eval_modulelist_literal(name, value, config)

    return None


def _eval_constructor_call(
    name: str, call_node: ast.Call, config: dict
) -> Optional[SubModuleInfo]:
    """Evaluate a constructor call like ``Linear(4096, 1024)``."""
    type_name = _name(call_node.func) or "unknown"

    # Skip Parameter / empty ModuleList construction (handled elsewhere)
    if type_name in _PARAM_CLASSES:
        return SubModuleInfo(
            name=name, type_name="Parameter", is_parameter=True
        )
    if type_name in _MODULE_LIST_CLASSES:
        return _eval_modulelist_constructor(name, call_node, config)

    # Sequential: unwrap inner modules
    if type_name in _SEQUENTIAL_CLASSES:
        return _eval_sequential(name, call_node, config)

    # Regular sub-module constructor
    args_dict: dict = {}
    # positional args
    for i, arg in enumerate(call_node.args):
        if isinstance(arg, ast.Starred):
            continue
        val = _eval_literal(arg)
        args_dict[f"arg{i}"] = val
    # keyword args
    for kw in call_node.keywords:
        if kw.arg is None:
            continue
        args_dict[kw.arg] = _eval_literal(kw.value)

    return SubModuleInfo(name=name, type_name=type_name, args=args_dict)


def _eval_sequential(
    name: str, call_node: ast.Call, config: dict
) -> Optional[SubModuleInfo]:
    """Unwrap nn.Sequential(OrderedDict([...])) into sub-modules."""
    children: list[SubModuleInfo] = []
    elem_type = None

    for arg in call_node.args:
        if isinstance(arg, ast.Call):
            inner_name = _name(arg.func)
            if inner_name in ("OrderedDict", "dict"):
                # Unwrap the list of tuples
                items = _iter_list_body(arg.args[0]) if arg.args else None
                if items:
                    for item in items:
                        if isinstance(item, (ast.Tuple, ast.List)) and len(
                            item.elts
                        ):
                            child_name = str(_eval_literal(item.elts[0]))
                            child_node = item.elts[1]
                            if isinstance(child_node, ast.Call):
                                child_type = _name(child_node.func) or "?"
                                child_args = {}
                                for i, a in enumerate(child_node.args):
                                    child_args[f"arg{i}"] = _eval_literal(a)
                                children.append(
                                    SubModuleInfo(
                                        name=child_name,
                                        type_name=child_type,
                                        args=child_args,
                                    )
                                )
                break

    if children and not elem_type:
        elem_type = children[0].type_name
    return SubModuleInfo(
        name=name,
        type_name="Sequential",
        children=children,
        element_type=elem_type,
        count=len(children),
    )


def _eval_modulelist_constructor(
    name: str, call_node: ast.Call, config: dict
) -> SubModuleInfo:
    """Evaluate ``nn.ModuleList(generator_or_list)`` to extract element type and count."""
    elem_type = None
    count = 0

    for arg in call_node.args:
        if isinstance(arg, ast.GeneratorExp):
            elem = arg.elt
            if isinstance(elem, ast.Call):
                elem_type = _name(elem.func) or "?"
            for gen in arg.generators:
                if isinstance(gen.iter, ast.Call) and _name(gen.iter.func) == "range":
                    if gen.iter.args:
                        count = _resolve_count(gen.iter.args[0], config) or 0
        elif isinstance(arg, ast.ListComp):
            elem = arg.elt
            if isinstance(elem, ast.Call):
                elem_type = _name(elem.func) or "?"
            for gen in arg.generators:
                if isinstance(gen.iter, ast.Call) and _name(gen.iter.func) == "range":
                    if gen.iter.args:
                        count = _resolve_count(gen.iter.args[0], config) or 0
        elif isinstance(arg, ast.List):
            # nn.ModuleList([Block(0, args), Block(1, args), ...])
            items = arg.elts
            if items:
                first = items[0]
                if isinstance(first, ast.Call):
                    elem_type = _name(first.func) or "?"
                count = len(items)

    return SubModuleInfo(
        name=name,
        type_name=f"ModuleList[{elem_type}]" if elem_type else "ModuleList",
        element_type=elem_type,
        count=count,
    )


def _eval_modulelist_literal(
    name: str, value: ast.AST, config: dict
) -> Optional[SubModuleInfo]:
    """Evaluate a ModuleList literal like ``[Expert(dim, inter) for i in range(N)]``."""
    items = _iter_list_body(value)
    if not items:
        return None

    # Extract element type from first element
    first = items[0]
    if isinstance(first, ast.IfExp):
        first = first.body  # handle [Expert(...) if cond else None]
    if isinstance(first, ast.Call):
        elem_type = _name(first.func) or "?"
    else:
        elem_type = "?"

    # Try to determine count
    count = None
    if isinstance(value, ast.ListComp):
        for gen in value.generators:
            if isinstance(gen.iter, ast.Call) and _name(gen.iter.func) == "range":
                if gen.iter.args:
                    count = _resolve_count(gen.iter.args[0], config)

    if count is None:
        count = len(items)

    return SubModuleInfo(
        name=name,
        type_name=f"ModuleList[{elem_type}]",
        element_type=elem_type,
        count=count,
    )


def _extract_modulelist_loop(
    name: str, assign_stmt: ast.AST, all_body: list[ast.AST], config: dict
) -> Optional[SubModuleInfo]:
    """Scan subsequent statements for a for-loop that calls self.xxx.append()."""
    found_assign = False
    for stmt in all_body:
        if stmt is assign_stmt:
            found_assign = True
            continue
        if not found_assign:
            continue
        if isinstance(stmt, ast.For):
            for body_stmt in stmt.body:
                if isinstance(body_stmt, ast.Expr) and isinstance(
                    body_stmt.value, ast.Call
                ):
                    call = body_stmt.value
                    if isinstance(call.func, ast.Attribute) and _self_attr(
                        call.func.value
                    ) == name:
                        if call.func.attr == "append":
                            # Found self.xxx.append(Block(layer_id, args))
                            if call.args:
                                elem_call = call.args[0]
                                if isinstance(elem_call, ast.Call):
                                    elem_type = _name(elem_call.func) or "?"
                                else:
                                    elem_type = "?"
                            else:
                                elem_type = "?"
                            # Determine count from range
                            count = _resolve_range(stmt.iter, config)
                            return SubModuleInfo(
                                name=name,
                                type_name=f"ModuleList[{elem_type}]",
                                element_type=elem_type,
                                count=count,
                            )
    return None


def _resolve_count(node: ast.AST, config: dict) -> Optional[int]:
    """Try to resolve a count from AST node or config."""
    val = _eval_literal(node)
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        # Try to match against config keys
        cfg_key = val.split(".")[-1]  # args.n_layers → n_layers
        mapped = {
            "n_layers": "num_hidden_layers",
            "n_routed_experts": "n_routed_experts",
            "n_activated_experts": "num_experts_per_tok",
            "n_mtp_layers": "num_nextn_predict_layers",
            "n_heads": "num_attention_heads",
            "n_local_heads": "num_attention_heads",
            "n_hash_layers": "num_hash_layers",
        }
        cfg_key = mapped.get(cfg_key, cfg_key)
        if cfg_key in config:
            return config[cfg_key]
    return None


def _resolve_range(node: ast.AST, config: dict) -> Optional[int]:
    """Resolve range() call to count."""
    if isinstance(node, ast.Call) and _name(node.func) == "range":
        if node.args:
            return _resolve_count(node.args[0], config)
    return None


# ---------------------------------------------------------------------------
# analyze_forward
# ---------------------------------------------------------------------------


def analyze_forward(
    class_node: ast.ClassDef,
    sub_modules: list[SubModuleInfo],
    class_graph: dict[str, ClassInfo],
    config: dict,
) -> list[ForwardStep]:
    """Extract the forward call sequence from a class's ``forward`` method."""
    forward_fn = None
    for item in class_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "forward":
            forward_fn = item
            break

    if forward_fn is None:
        return []

    # Map instance name → class type name (e.g. "embed" → "ParallelEmbedding")
    sub_module_type_map: dict[str, str] = {}
    # Map ModuleList instance name → element type (e.g. "layers" → "Block")
    modulelist_elem_types: dict[str, str] = {}
    for sm in sub_modules:
        type_name = sm.type_name
        if type_name.startswith("ModuleList[") and sm.element_type:
            modulelist_elem_types[sm.name] = sm.element_type
            type_name = sm.element_type
        sub_module_type_map[sm.name] = type_name

    steps: list[ForwardStep] = []
    _walk_forward_body(
        forward_fn.body,
        class_node.name,
        sub_module_type_map,
        modulelist_elem_types,
        class_graph,
        config,
        steps,
    )

    # Assign order
    for i, s in enumerate(steps):
        s.order = i
    return steps


def _walk_forward_body(
    body: list[ast.AST],
    class_name: str,
    sub_module_type_map: dict[str, str],
    modulelist_elem_types: dict[str, str],
    class_graph: dict[str, ClassInfo],
    config: dict,
    steps_out: list[ForwardStep],
):
    """Walk forward body statements and classify each into a ForwardStep."""

    def _step_count():
        return len(steps_out)

    for stmt in body:
        if isinstance(stmt, ast.Return):
            val_name = (
                _name(stmt.value) if stmt.value else "?"
            )
            steps_out.append(
                ForwardStep(
                    id=f"return_{_step_count()}",
                    label="Return",
                    detail=val_name,
                    op_type="assign",
                    category="default",
                )
            )
            continue

        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                tgt_name = _name(target) or "?"
                tgt_name = tgt_name.split(".")[-1]  # handle h.xxx = …

                # Case: method chaining — check FIRST before single-call classification
                if isinstance(stmt.value, ast.Call):
                    chain = _unchain_calls(stmt.value)
                    if len(chain) > 1:
                        # Only expand chain if the outermost call is a tensor method
                        # (not a self.xxx() or F.xxx() call)
                        outermost = chain[-1][0]
                        if outermost not in sub_module_type_map:
                            for i, (op, args_list) in enumerate(chain):
                                steps_out.append(
                                    ForwardStep(
                                        id=f"{tgt_name}_chain{i}_{_step_count()}",
                                        label=op,
                                        detail=", ".join(
                                            str(_eval_literal(a)) for a in args_list
                                        ),
                                        op_type="tensor_op",
                                        target=op,
                                        category=_infer_category_from_target(op),
                                        shape_in="?",
                                        shape_out="?",
                                    )
                                )
                            continue

                # Case: single call — self.xxx(), F.xxx(), standalone, or tensor method
                if isinstance(stmt.value, ast.Call):
                    step = _classify_call(
                        tgt_name, stmt.value, sub_module_type_map, class_graph, config
                    )
                    if step:
                        steps_out.append(step)
                        continue

                # Case: h = x * y  (arithmetic)
                if isinstance(stmt.value, ast.BinOp):
                    op_name = type(stmt.value.op).__name__
                    steps_out.append(
                        ForwardStep(
                            id=f"arith_{_step_count()}",
                            label=_op_label(op_name),
                            detail=f"{tgt_name} = ...",
                            op_type="arithmetic",
                            category="default",
                        )
                    )
                    continue

            continue

        # Standalone expression (no assignment)
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            fname = _name(call.func) or "?"
            steps_out.append(
                ForwardStep(
                    id=f"standalone_{_step_count()}",
                    label=fname,
                    detail="standalone call",
                    op_type="external_call",
                    target=fname,
                    category=_infer_category_from_target(fname),
                )
            )
            continue

        # For loop
        if isinstance(stmt, ast.For):
            iter_name = _name(stmt.iter)
            # self.layers loop
            if iter_name and "layers" in iter_name.lower():
                # Resolve element type from ModuleList (e.g. "self.layers" → "Block")
                elem_type = None
                parts = iter_name.split(".")
                short_name = parts[-1] if parts else iter_name
                if short_name in modulelist_elem_types:
                    elem_type = modulelist_elem_types[short_name]

                loop_body_steps: list[ForwardStep] = []
                _walk_forward_body(
                    stmt.body,
                    class_name,
                    sub_module_type_map,
                    modulelist_elem_types,
                    class_graph,
                    config,
                    loop_body_steps,
                )
                loop_count = config.get("num_hidden_layers", 0)
                target_class = elem_type
                if not target_class and loop_body_steps:
                    target_class = loop_body_steps[0].target_class

                steps_out.append(
                    ForwardStep(
                        id=f"layers_loop_{_step_count()}",
                        label="Decoder Layers",
                        detail=f"x {loop_count}",
                        op_type="loop",
                        target=iter_name,
                        target_class=target_class,
                        sub_graph_id=target_class,
                        category="decoderlayer",
                        loop_count=loop_count,
                    )
                )
                continue

            # General for loop
            loop_body_steps = []
            _walk_forward_body(
                stmt.body,
                class_name,
                sub_module_type_map,
                modulelist_elem_types,
                class_graph,
                config,
                loop_body_steps,
            )
            steps_out.append(
                ForwardStep(
                    id=f"loop_{_step_count()}",
                    label=f"for … in {iter_name or '?'}",
                    detail="loop",
                    op_type="loop",
                    target=iter_name,
                    category="default",
                )
            )
            continue

        # If / conditional
        if isinstance(stmt, ast.If):
            true_steps: list[ForwardStep] = []
            false_steps: list[ForwardStep] = []
            _walk_forward_body(
                stmt.body,
                class_name,
                sub_module_type_map,
                modulelist_elem_types,
                class_graph,
                config,
                true_steps,
            )
            _walk_forward_body(
                stmt.orelse,
                class_name,
                sub_module_type_map,
                modulelist_elem_types,
                class_graph,
                config,
                false_steps,
            )
            cond_str = _name(stmt.test) or "condition"
            steps_out.append(
                ForwardStep(
                    id=f"cond_{_step_count()}",
                    label=f"if {cond_str}",
                    detail="branch",
                    op_type="conditional",
                    category="default",
                    condition=cond_str,
                    true_branch=true_steps,
                    false_branch=false_steps,
                )
            )
            continue

        # Try / with — opaque
        if isinstance(stmt, (ast.Try, ast.With)):
            steps_out.append(
                ForwardStep(
                    id=f"opaque_{_step_count()}",
                    label="…",
                    detail="opaque block",
                    op_type="external_call",
                    category="default",
                )
            )
            continue


def _classify_call(
    tgt_name: str,
    call_node: ast.Call,
    sub_module_type_map: dict[str, str],
    class_graph: dict[str, ClassInfo],
    config: dict,
) -> Optional[ForwardStep]:
    """Classify a function/method call as a ForwardStep."""
    func = call_node.func

    # 1) self.xxx(args) — module call
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        if func.value.id == "self":
            sub_name = func.attr
            if sub_name in sub_module_type_map:
                target_class = sub_module_type_map[sub_name]
                # Resolve through class_graph if available (for sub_graph_id)
                sub_graph_id = target_class if target_class in class_graph else None
                category = _infer_category_from_type(target_class)
                return ForwardStep(
                    id=f"{sub_name}_{tgt_name}",
                    label=sub_name.replace("_", " ").title(),
                    detail=target_class or "",
                    op_type="module_call",
                    target=f"self.{sub_name}",
                    target_class=target_class,
                    sub_graph_id=sub_graph_id,
                    category=category,
                )

            # self.xxx() where xxx is a method (not a sub-module)
            # like self.hc_pre(...)
            category = _infer_category_from_target(sub_name)
            return ForwardStep(
                id=f"method_{sub_name}_{tgt_name}",
                label=sub_name.replace("_", " ").title(),
                detail="method",
                op_type="module_call",
                target=f"self.{sub_name}",
                target_class=None,
                sub_graph_id=None,
                category=category,
            )

    # 2) F.xxx(args) or torch.xxx(args) — functional call
    if isinstance(func, ast.Attribute):
        root = _name(func.value)
        if root in ("F", "torch"):
            fn_name = func.attr
            category = _infer_category_from_target(fn_name)
            return ForwardStep(
                id=f"func_{fn_name}_{tgt_name}",
                label=f"F.{fn_name}",
                detail="",
                op_type="function_call",
                target=f"F.{fn_name}",
                target_class=None,
                sub_graph_id=None,
                category=category,
            )

    # 3) standalone_function(args) — local / imported
    if isinstance(func, ast.Name):
        fn_name = func.id
        return ForwardStep(
            id=f"call_{fn_name}_{tgt_name}",
            label=fn_name,
            detail="",
            op_type="external_call" if fn_name.startswith("_") else "function_call",
            target=fn_name,
            target_class=None,
            sub_graph_id=None,
            category=_infer_category_from_target(fn_name),
        )

    # 4) x.method(args) — tensor method chain (single call case)
    if isinstance(func, ast.Attribute):
        fn_name = func.attr
        return ForwardStep(
            id=f"method_{fn_name}_{tgt_name}",
            label=fn_name,
            detail="",
            op_type="tensor_op",
            target=fn_name,
            category="tensor_manip",
        )

    return None


def _unchain_calls(node: ast.Call) -> list[tuple[str, list[ast.AST]]]:
    """Unchain method calls: `h.unsqueeze(2).repeat(...)` → [(unsqueeze, [2]), (repeat, [...])]"""
    chain: list[tuple[str, list[ast.AST]]] = []
    current = node

    call_stack: list[tuple[str, list[ast.AST]]] = []
    while isinstance(current, ast.Call):
        fn_name = ""
        if isinstance(current.func, ast.Attribute):
            fn_name = current.func.attr
        elif isinstance(current.func, ast.Name):
            fn_name = current.func.id
        call_stack.append((fn_name, list(current.args)))

        # Walk inward: `h.unsqueeze(2)` → current.func.value = Attribute(Name("h"), "unsqueeze")
        inner = current.func
        if isinstance(inner, ast.Attribute):
            inner = inner.value
            if isinstance(inner, ast.Call):
                current = inner
                continue
            elif isinstance(inner, ast.Name):
                # reached the base variable
                break
            else:
                break
        else:
            break

    # Reverse to get innermost-first order
    call_stack.reverse()
    return call_stack


# ---------------------------------------------------------------------------
# Category inference
# ---------------------------------------------------------------------------


EMBED_KW = ("embed",)
ATTN_KW = ("attention", "attn", "mla")
MLP_KW = ("moe", "mlp", "swiglu", "ffn", "expert")
NORM_KW = ("norm", "rms")
ACT_KW = ("silu", "gelu", "relu", "sigmoid", "softmax", "act", "swish")
LINALG_KW = ("linear", "gemm", "einsum", "proj")
GATE_KW = ("gate", "router", "score")
HC_KW = ("hc_", "hyperconnection", "sinkhorn")
ROPE_KW = ("rope", "rotary", "freqs_cis")
COMPRESS_KW = ("compress", "indexer")
HEAD_KW = ("head", "logits", "lm_head")
TENSOR_KW = (
    "unsqueeze",
    "reshape",
    "view",
    "repeat",
    "transpose",
    "permute",
    "flatten",
    "unflatten",
    "split",
    "cat",
    "stack",
    "chunk",
    "gather",
    "scatter",
)


def _infer_category_from_type(type_name: str) -> str:
    t = type_name.lower()
    for kw in EMBED_KW:
        if kw in t:
            return "embedding"
    for kw in HC_KW:
        if kw in t:
            return "hyperconnection"
    for kw in ATTN_KW:
        if kw in t:
            return "attention"
    for kw in MLP_KW:
        if kw in t:
            return "mlp" if "expert" not in t else "expert"
    for kw in NORM_KW:
        if kw in t:
            return "norm"
    for kw in ACT_KW:
        if kw in t:
            return "activation"
    for kw in LINALG_KW:
        if kw in t:
            return "linalg"
    for kw in GATE_KW:
        if kw in t:
            return "gating"
    for kw in ROPE_KW:
        if kw in t:
            return "rope"
    for kw in COMPRESS_KW:
        if kw in t:
            return "kv_compression"
    for kw in HEAD_KW:
        if kw in t:
            return "head"
    return "default"


def _infer_category_from_target(target: str) -> str:
    t = target.lower()
    for kw in TENSOR_KW:
        if kw in t:
            return "tensor_manip"
    return _infer_category_from_type(t)


def _op_label(op_name: str) -> str:
    """Convert AST operator name to readable label."""
    labels = {
        "Add": "+",
        "Sub": "-",
        "Mult": "×",
        "MatMult": "@",
        "Div": "÷",
        "Pow": "pow",
        "FloorDiv": "//",
        "Mod": "%",
    }
    return labels.get(op_name, op_name)


# ---------------------------------------------------------------------------
# build_tree_from_ast
# ---------------------------------------------------------------------------


def build_tree_from_ast(model_dir: str, config: dict) -> dict:
    """Build a module topology tree from AST analysis.

    Returns a dict with ``name``, ``type``, ``params``, ``children`` matching
    the format expected by the frontend's ``transformData()``.
    """
    sources = parse_model_sources(model_dir)
    module_classes = collect_nn_module_classes(sources)

    # Find entry class
    entry_name = config.get("architectures", [config.get("model_type", "")])[0]
    entry_class = _find_entry_class(entry_name, module_classes, sources)

    if entry_class is None:
        return _fallback_tree(config)

    # Get top-level class node
    class_node = _get_class_node(entry_class, sources)
    if class_node is None:
        return _fallback_tree(config)

    sub_mods = extract_init_assignments(class_node, config)

    # Build children from sub_modules
    children = []
    embed_count = 0
    norm_count = 0

    for sm in sub_mods:
        if sm.is_parameter:
            continue

        node = _submodule_to_tree_node(sm, config)
        if node is None:
            continue

        # Detect if this is the layers ModuleList
        if sm.type_name.startswith("ModuleList") and "layer" in sm.name.lower():
            _build_layers_tree(node, sm, config, sources)
        elif sm.type_name.startswith("ModuleList") and ("mtp" in sm.name.lower()
                                                         or "expert" in sm.name.lower()):
            _build_mtp_like_tree(node, sm, config, sources)

        children.append(node)

        if any(kw in sm.name.lower() for kw in EMBED_KW):
            embed_count += 1
        if any(kw in sm.name.lower() for kw in NORM_KW):
            norm_count += 1

    arch_name = entry_name or config.get("model_type", "CustomModel")
    return {"name": arch_name, "children": children}


def _find_entry_class(
    entry_name: str,
    module_classes: dict[str, ClassInfo],
    sources: dict[str, ast.Module],
) -> Optional[str]:
    """Find the entry point class name."""
    # Try exact match
    for name in module_classes:
        if name == entry_name:
            return name
        if entry_name and entry_name.lower() in name.lower():
            return name

    # Heuristic: find the class that contains both "embed" and "layers" sub-modules
    for name in module_classes:
        class_node = _get_class_node(name, sources)
        if class_node:
            sub_mods = extract_init_assignments(class_node, {})
            names = {sm.name for sm in sub_mods}
            if "embed" in names and "layers" in names:
                return name
            # Also check partial matches
            has_embed = any("embed" in n for n in names)
            has_layers = any("layer" in n for n in names)
            if has_embed and has_layers:
                return name

    return None


def _get_class_node(
    class_name: str, sources: dict[str, ast.Module]
) -> Optional[ast.ClassDef]:
    """Find the ClassDef AST node for a given class name."""
    for mod in sources.values():
        for node in ast.iter_child_nodes(mod):
            if isinstance(node, ast.ClassDef) and node.name == class_name:
                return node
    return None


def _submodule_to_tree_node(
    sm: SubModuleInfo, config: dict
) -> Optional[dict]:
    """Convert a SubModuleInfo to a tree node dict."""
    params = {}
    if sm.args:
        params = dict(sm.args)

    children = []
    for child_sm in sm.children:
        child_node = _submodule_to_tree_node(child_sm, config)
        if child_node:
            children.append(child_node)

    return {
        "name": sm.name,
        "type": sm.type_name,
        "params": params,
        "children": children,
    }


def _build_layers_tree(node: dict, sm: SubModuleInfo, config: dict, sources: dict[str, ast.Module]):
    """Build the collapsed layers[0] / layers[1..N-1] pattern for decoder layers."""
    count = sm.count or config.get("num_hidden_layers", 0)
    elem_type = sm.element_type or "Block"

    # Try to populate the representative layer's children from AST
    layer_children_list: list[dict] = []
    class_node = _get_class_node(elem_type, sources) if elem_type else None
    if class_node:
        sub_mods = extract_init_assignments(class_node, config)
        for sub_sm in sub_mods:
            if sub_sm.is_parameter:
                continue
            child_node = _submodule_to_tree_node(sub_sm, config)
            if child_node:
                layer_children_list.append(child_node)

    layer_items = [
        {
            "name": f"{sm.name}[0]",
            "type": elem_type,
            "params": {},
            "children": layer_children_list,
        }
    ]
    if count > 1:
        layer_items.append(
            {
                "name": f"{sm.name}[1..{count - 1}]",
                "type": "ModuleList",
                "params": {},
                "children": layer_children_list,
                "collapsedRef": True,
                "count": count - 1,
            }
        )

    node["children"] = layer_items


def _build_mtp_like_tree(node: dict, sm: SubModuleInfo, config: dict, sources: dict[str, ast.Module]):
    """Build collapsed tree for MTP / expert module lists."""
    count = sm.count
    if count is not None and count <= 1:
        return
    elem_type = sm.element_type or "?"

    items = [
        {"name": f"{sm.name}[0]", "type": elem_type, "params": {},
         "children": []}
    ]
    if count and count > 1:
        items.append(
            {
                "name": f"{sm.name}[1..{count - 1}]",
                "type": "ModuleList",
                "params": {},
                "children": [],
                "collapsedRef": True,
                "count": count - 1,
            }
        )
    node["children"] = items


def _fallback_tree(config: dict) -> dict:
    """Minimal fallback tree when AST analysis fails."""
    hidden_size = config.get("hidden_size", 4096)
    vocab_size = config.get("vocab_size", 0)
    num_layers = config.get("num_hidden_layers", 0)
    arch = config.get("architectures", [config.get("model_type", "Unknown")])[
        0
    ]
    children = [
        {
            "name": "embed_tokens",
            "type": "Embedding",
            "params": {"num_embeddings": vocab_size,
                       "embedding_dim": hidden_size},
            "children": [],
        }
    ]
    if num_layers > 0:
        children.append(
            {
                "name": "layers",
                "type": "ModuleList",
                "params": {},
                "children": [
                    {
                        "name": "layers[0]",
                        "type": "Block",
                        "params": {},
                        "children": [],
                    },
                    {
                        "name": f"layers[1..{num_layers - 1}]",
                        "type": "ModuleList",
                        "params": {},
                        "children": [],
                        "collapsedRef": True,
                        "count": num_layers - 1,
                    },
                ],
            }
        )
    children.append(
        {
            "name": "norm",
            "type": "RMSNorm",
            "params": {"normalized_shape": [hidden_size]},
            "children": [],
        }
    )
    return {"name": arch, "children": children}


# ---------------------------------------------------------------------------
# build_computation_graph
# ---------------------------------------------------------------------------


def build_computation_graph(model_dir: str, config: dict) -> dict:
    """Build the full computation graph (pipeline + sub_graphs)."""
    sources = parse_model_sources(model_dir)
    module_classes = collect_nn_module_classes(sources)

    # Find entry class
    entry_name = config.get("architectures", [config.get("model_type", "")])[0]
    entry_class_name = _find_entry_class(entry_name, module_classes, sources)

    # Build ClassInfo for each module class
    class_infos: dict[str, ClassInfo] = {}
    for name in module_classes:
        class_node = _get_class_node(name, sources)
        if class_node is None:
            continue
        sub_mods = extract_init_assignments(class_node, config)
        info = ClassInfo(name=name, sub_modules=sub_mods)
        class_infos[name] = info

    # Analyze forward for each class
    sub_graphs: dict[str, dict] = {}
    for name, info in class_infos.items():
        class_node = _get_class_node(name, sources)
        if class_node is None:
            continue
        steps = analyze_forward(
            class_node, info.sub_modules, class_infos, config
        )
        info.forward_steps = steps
        sub_graphs[name] = {
            "label": name,
            "steps": [_step_to_dict(s) for s in steps],
        }

    # Build top-level pipeline
    pipeline: list[dict] = []
    if entry_class_name and entry_class_name in sub_graphs:
        pipeline = sub_graphs[entry_class_name]["steps"]

    return {
        "entry_class": entry_class_name or "Unknown",
        "pipeline": pipeline,
        "sub_graphs": sub_graphs,
        "source": "ast",
    }


def _step_to_dict(step: ForwardStep) -> dict:
    """Serialize a ForwardStep to a JSON-compatible dict."""
    d = {
        "id": step.id,
        "label": step.label,
        "detail": step.detail,
        "op_type": step.op_type,
        "target": step.target,
        "target_class": step.target_class,
        "sub_graph_id": step.sub_graph_id,
        "category": step.category,
        "shape_in": step.shape_in,
        "shape_out": step.shape_out,
        "order": step.order,
    }
    if step.loop_count:
        d["loop_count"] = step.loop_count
    if step.condition:
        d["condition"] = step.condition
    if step.true_branch:
        d["true_branch"] = [_step_to_dict(s) for s in step.true_branch]
    if step.false_branch:
        d["false_branch"] = [_step_to_dict(s) for s in step.false_branch]
    if step.ops:
        d["ops"] = step.ops
    return d


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def analyze_model(model_dir: str) -> dict:
    """Main entry point. Parse model sources and return the computation graph."""
    config_path = Path(model_dir) / "config.json"
    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    try:
        graph = build_computation_graph(model_dir, config)
        return graph
    except Exception as exc:
        logger.exception("AST analysis failed for %s", model_dir)
        return {"error": str(exc), "source": "ast_analysis_failed"}


def analyze_tree(model_dir: str) -> dict:
    """Build module tree from AST analysis."""
    config_path = Path(model_dir) / "config.json"
    config = {}
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            config = json.load(f)

    try:
        return build_tree_from_ast(model_dir, config)
    except Exception as exc:
        logger.exception("AST tree analysis failed for %s", model_dir)
        return _fallback_tree(config)
