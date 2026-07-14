"""Bridge TorchVista's real-forward-pass tracing into our computation_graph format.

TorchVista monkey-patches PyTorch ops and runs a real forward pass to capture the
exact computation graph with tensor shapes. This module calls TorchVista's internal
``process_graph()`` and converts the flat adjacency list into our hierarchical
``{pipeline, sub_graphs}`` format.

Requirements: the model must be loadable and runnable (real weights on a real device).
For models that can't load (e.g. DeepSeek-V4 with custom CUDA kernels), the caller
should fall back to AST analysis.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel

# ---------------------------------------------------------------------------
# Category inference (same heuristics as ast_analyzer)
# ---------------------------------------------------------------------------

_CATEGORY_KEYWORDS: list[tuple[str, str]] = [
    ("embed", "embedding"),
    ("rotary", "rope"),
    ("rope", "rope"),
    ("attention", "attention"),
    ("attn", "attention"),
    ("mla", "attention"),
    ("gqa", "attention"),
    ("mha", "attention"),
    ("moe", "moe"),
    ("expert", "expert"),
    ("gate", "gating"),
    ("router", "gating"),
    ("mlp", "mlp"),
    ("swiglu", "mlp"),
    ("ffn", "mlp"),
    ("linear", "linear"),
    ("proj", "linear"),
    ("norm", "norm"),
    ("rms", "norm"),
    ("layernorm", "norm"),
    ("silu", "activation"),
    ("gelu", "activation"),
    ("relu", "activation"),
    ("softmax", "activation"),
    ("sigmoid", "activation"),
    ("tanh", "activation"),
    ("dropout", "regularization"),
    ("hc_", "hyperconnection"),
    ("hyper_connection", "hyperconnection"),
    ("head", "head"),
    ("lm_head", "head"),
    ("compress", "kv_compression"),
    ("indexer", "indexer"),
    ("matmul", "linalg"),
    ("einsum", "linalg"),
    ("addmm", "linalg"),
    ("bmm", "linalg"),
    ("unsqueeze", "tensor_manip"),
    ("squeeze", "tensor_manip"),
    ("reshape", "tensor_manip"),
    ("view", "tensor_manip"),
    ("permute", "tensor_manip"),
    ("transpose", "tensor_manip"),
    ("repeat", "tensor_manip"),
    ("expand", "tensor_manip"),
    ("split", "tensor_manip"),
    ("chunk", "tensor_manip"),
    ("cat", "tensor_manip"),
    ("concat", "tensor_manip"),
    ("stack", "tensor_manip"),
    ("mul", "arithmetic"),
    ("add", "arithmetic"),
    ("sub", "arithmetic"),
    ("div", "arithmetic"),
    ("sum", "arithmetic"),
    ("mean", "arithmetic"),
    ("slice", "tensor_manip"),
    ("index", "tensor_manip"),
    ("gather", "tensor_manip"),
    ("scatter", "tensor_manip"),
    ("copy", "tensor_manip"),
    ("clone", "tensor_manip"),
    ("contiguous", "tensor_manip"),
    ("all_reduce", "external_call"),
    ("all_gather", "external_call"),
    ("broadcast", "external_call"),
    ("dist", "external_call"),
]


def _infer_category(name: str) -> str:
    low = name.lower().replace(" ", "_")
    for keyword, cat in _CATEGORY_KEYWORDS:
        if keyword in low:
            return cat
    return "default"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def trace_with_torchvista(model_dir: str) -> dict:
    """Load a model from *model_dir*, trace its forward pass with TorchVista,
    and return a ``computation_graph`` dict.

    Returns ``{"error": ...}`` on any failure so callers can fall back.
    """
    from torchvista.tracer import process_graph

    config_path = Path(model_dir) / "config.json"
    if not config_path.exists():
        return {"error": "config.json not found"}

    try:
        config = AutoConfig.from_pretrained(model_dir, trust_remote_code=True)
    except Exception as exc:
        return {"error": f"Failed to load config: {exc}"}

    # Determine dtype: bf16 > f16 > f32
    dtype = torch.float32
    try:
        # Try to load in lower precision to save memory
        config.torch_dtype = torch.bfloat16
        dtype = torch.bfloat16
    except Exception:
        try:
            config.torch_dtype = torch.float16
            dtype = torch.float16
        except Exception:
            pass

    try:
        model = AutoModel.from_config(config, trust_remote_code=True)
        model = model.to(dtype=dtype)
        model.eval()
    except Exception as exc:
        return {"error": f"Failed to instantiate model: {exc}"}

    # Build dummy inputs
    hidden_size = getattr(config, "hidden_size", 4096)
    vocab_size = getattr(config, "vocab_size", 151936)
    seq_len = 4
    batch_size = 1

    try:
        # Most LLMs: (input_ids, attention_mask)
        input_ids = torch.randint(0, min(vocab_size, 1000), (batch_size, seq_len))
        inputs = (input_ids,)
    except Exception:
        inputs = (torch.randn(batch_size, seq_len, hidden_size),)

    # Trace
    adj_list: dict = {}
    module_info: dict = {}
    func_info: dict = {}
    node_to_module_path: dict = {}
    parent_module_to_nodes: dict = defaultdict(list)
    parent_module_to_depth: dict = {}
    graph_node_name_to_without_suffix: dict = {}
    graph_node_display_names: dict = {}
    node_to_ancestors: dict = defaultdict(list)
    repeat_containers: set = set()
    node_to_attr_name: dict = {}

    try:
        process_graph(
            model, inputs,
            adj_list, module_info, func_info,
            node_to_module_path,
            parent_module_to_nodes, parent_module_to_depth,
            graph_node_name_to_without_suffix,
            graph_node_display_names,
            node_to_ancestors,
            repeat_containers,
            node_to_attr_name,
            show_non_gradient_nodes=True,
            forced_module_tracing_depth=None,
            show_module_attr_names=False,
            show_compressed_view=False,
        )
    except Exception as exc:
        return {"error": f"TorchVista trace failed: {exc}"}

    model_class = model.__class__.__name__

    return _build_computation_graph(
        adj_list, module_info,
        dict(node_to_ancestors),
        graph_node_display_names,
        node_to_module_path,
        model_class,
    )


# ---------------------------------------------------------------------------
# Conversion: TorchVista adj_list → our computation_graph format
# ---------------------------------------------------------------------------


def _build_computation_graph(
    adj_list: dict,
    module_info: dict,
    node_to_ancestors: dict,
    graph_node_display_names: dict,
    node_to_module_path: dict,
    entry_class: str,
) -> dict:
    """Convert TorchVista's flat adjacency list into our hierarchical format.

    1. Classify each node (leaf op or container).
    2. Group children by their immediate parent container.
    3. Build sub_graphs per unique container type (two-pass linking for nesting).
    4. Build pipeline from depth-0 nodes only, link containers to sub_graphs.
    5. Compress consecutive identical module_calls into loop steps.
    """
    import re

    def clean_type(node_name: str) -> str:
        mi = module_info.get(node_name, {})
        if mi.get("type"):
            return mi["type"]
        return re.sub(r"_\d+$", "", node_name)

    def strip_suffix(name: str) -> str:
        return re.sub(r"_\d+$", "", name)

    # ---- Step 1: classify every adj_list node ----
    node_map: dict[str, dict] = {}
    all_nodes_order: list[str] = []

    for node_name, node_data in adj_list.items():
        node_type = node_data.get("node_type", "Operation")
        display_name = graph_node_display_names.get(node_name, node_name)
        module_path = node_to_module_path.get(node_name, "")
        in_dims = _get_incoming_dims(node_name, adj_list)
        out_dims = _get_outgoing_dims(node_data)

        if node_type in ("Input", "Output", "Constant", "Parameter"):
            continue

        mod_info = module_info.get(node_name, {})
        module_class = mod_info.get("type", "")

        if node_type == "Module" and module_class:
            op_type = "module_call"
            target_class = module_class
            target = strip_suffix(display_name)
            category = _infer_category(display_name) or _infer_category(module_class)
        elif node_type == "Operation":
            op_type = "function_call"
            target_class = None
            target = display_name
            category = _infer_category(display_name)
        else:
            continue

        step = {
            "id": node_name,
            "label": _clean_label(display_name),
            "detail": f"in: {', '.join(in_dims)} → out: {', '.join(out_dims)}" if (in_dims or out_dims) else module_path,
            "op_type": op_type,
            "target": target,
            "target_class": target_class,
            "sub_graph_id": None,
            "category": category,
            "shape_in": ", ".join(in_dims) or "?",
            "shape_out": ", ".join(out_dims) or "?",
            "order": len(all_nodes_order),
        }
        node_map[node_name] = step
        all_nodes_order.append(node_name)

    # Step 2: group children by immediate parent
    parent_to_children: dict[str, list[str]] = defaultdict(list)
    for node_name in all_nodes_order:
        ancestors = node_to_ancestors.get(node_name, [])
        if ancestors:
            parent_to_children[ancestors[0]].append(node_name)
        else:
            parent_to_children["__root__"].append(node_name)

    # Step 2b: reconstruct container hierarchy from ancestor chains.
    # TorchVista doesn't trace module boundaries as separate adj_list nodes,
    # so we synthesize module_call steps from the ancestor chains.
    #
    # ancestor chain: [immediate_parent, grandparent, ...]
    # e.g. for an op inside layers[0].input_layernorm:
    #   ancestors = [Qwen2RMSNorm_0, Qwen2DecoderLayer_0]

    # Map each container to its parent container (None = root)
    container_parent: dict[str, str | None] = {}
    for node_name, ancestors in node_to_ancestors.items():
        for i, anc in enumerate(ancestors):
            if anc not in container_parent:
                container_parent[anc] = ancestors[i + 1] if i + 1 < len(ancestors) else None

    # Compute container depth and collect children per parent
    container_depth: dict[str, int] = {}
    container_children: dict[str, set[str]] = defaultdict(set)

    for cname, parent in container_parent.items():
        depth = 0
        cur = parent
        while cur is not None:
            depth += 1
            cur = container_parent.get(cur)
        container_depth[cname] = depth
        if parent is not None:
            container_children[parent].add(cname)
        else:
            container_children["__root__"].add(cname)

    # Compute min order for each container (earliest descendant op order)
    container_min_order: dict[str, int] = {}
    for cname in container_parent:
        min_ord = 10**9
        for child_op in parent_to_children.get(cname, []):
            if child_op in node_map:
                min_ord = min(min_ord, node_map[child_op]["order"])
        # Also consider nested containers
        for child_c in container_children.get(cname, []):
            child_min = container_min_order.get(child_c, 10**9)
            # Make sure child containers are positioned correctly via the inner loop
            min_ord = min(min_ord, child_min)
        # Second pass: properly propagate nested container orders
        container_min_order[cname] = min_ord

    # Refine min_order with a second pass (bottom-up by depth, deepest first)
    for cname in sorted(container_parent, key=lambda c: -container_depth.get(c, 0)):
        min_ord = 10**9
        for child_op in parent_to_children.get(cname, []):
            if child_op in node_map:
                min_ord = min(min_ord, node_map[child_op]["order"])
        for child_c in container_children.get(cname, []):
            if child_c in container_min_order and container_min_order[child_c] < 10**9:
                min_ord = min(min_ord, container_min_order[child_c])
        if min_ord < 10**9:
            container_min_order[cname] = min_ord

    # ---- Step 3: build sub_graphs per container type (bottom-up, deepest first) ----
    sub_graphs: dict[str, dict] = {}
    class_graph_id: dict[str, str] = {}  # class type → graph id

    def _build_steps_for_container(cname: str) -> list[dict]:
        """Build ordered steps for a container: child containers + direct ops."""
        items: list[tuple[int, str, dict | None]] = []

        for op_name in parent_to_children.get(cname, []):
            if op_name in node_map:
                items.append((node_map[op_name]["order"], op_name, None))

        for child_c in sorted(container_children.get(cname, []),
                              key=lambda c: (container_min_order.get(c, 10**9), c)):
            child_type = clean_type(child_c)
            if not child_type:
                continue
            min_ord = container_min_order.get(child_c, 10**9)
            synth_step = {
                "id": f"call_{child_c}",
                "label": child_type,
                "detail": "",
                "op_type": "module_call",
                "target": strip_suffix(child_c),
                "target_class": child_type,
                "sub_graph_id": None,
                "category": _infer_category(child_type),
                "shape_in": "?", "shape_out": "?",
                "order": min_ord,
            }
            items.append((min_ord, f"call_{child_c}", synth_step))

        items.sort(key=lambda x: x[0])
        result_steps: list[dict] = []
        for _, key, step_dict in items:
            if step_dict is not None:
                result_steps.append(step_dict)
            elif key in node_map:
                result_steps.append(dict(node_map[key]))
        return result_steps

    # First pass: build sub_graphs deepest-first so class_graph_id is populated
    # before parent containers need to reference children
    sorted_containers = sorted(container_parent.keys(), key=lambda c: -container_depth.get(c, 0))

    for cname in sorted_containers:
        ctype = clean_type(cname)
        if not ctype:
            continue
        if ctype in class_graph_id:
            continue  # deduplicate: only first instance of each type
        graph_id = ctype
        class_graph_id[ctype] = graph_id
        steps = _build_steps_for_container(cname)
        if steps:
            sub_graphs[graph_id] = {
                "label": ctype,
                "steps": steps,
            }

    # Second pass: link child sub_graphs in each sub_graph's steps
    for sg_id, sg in sub_graphs.items():
        for step in sg["steps"]:
            tc = step.get("target_class")
            if tc and tc in class_graph_id and tc != sg_id:
                step["sub_graph_id"] = class_graph_id[tc]
                if step.get("op_type") == "module_call":
                    step["label"] = tc
                    step["category"] = _infer_category(tc) or step.get("category", "default")

    # ---- Step 4: build pipeline from depth-0 items ----
    pipeline_flat: list[dict] = []

    # Depth-0 containers → synthetic module_call steps, sorted by min_order
    root_containers = sorted(
        [c for c in container_children.get("__root__", []) if clean_type(c)],
        key=lambda c: container_min_order.get(c, 10**9),
    )

    # Depth-0 ops (no ancestors), sorted by order
    root_ops = sorted(
        [n for n in all_nodes_order if n in node_map and not node_to_ancestors.get(n)],
        key=lambda n: node_map[n]["order"],
    )

    # Merge depth-0 containers and ops by order
    ci = 0
    oi = 0
    while ci < len(root_containers) and oi < len(root_ops):
        ct_order = container_min_order.get(root_containers[ci], 10**9)
        op_order = node_map[root_ops[oi]]["order"]
        if ct_order <= op_order:
            cname = root_containers[ci]
            ctype = clean_type(cname)
            pipeline_flat.append({
                "id": f"pipeline_{ctype}_{cname}",
                "label": ctype,
                "detail": "",
                "op_type": "module_call",
                "target": strip_suffix(cname),
                "target_class": ctype,
                "sub_graph_id": class_graph_id.get(ctype),
                "category": _infer_category(ctype),
                "shape_in": "?", "shape_out": "?",
                "order": ct_order,
            })
            ci += 1
        else:
            pipeline_flat.append(dict(node_map[root_ops[oi]]))
            oi += 1

    # Append remaining
    while ci < len(root_containers):
        cname = root_containers[ci]
        ctype = clean_type(cname)
        pipeline_flat.append({
            "id": f"pipeline_{ctype}_{cname}",
            "label": ctype,
            "detail": "",
            "op_type": "module_call",
            "target": strip_suffix(cname),
            "target_class": ctype,
            "sub_graph_id": class_graph_id.get(ctype),
            "category": _infer_category(ctype),
            "shape_in": "?", "shape_out": "?",
            "order": container_min_order.get(cname, 10**9),
        })
        ci += 1
    while oi < len(root_ops):
        pipeline_flat.append(dict(node_map[root_ops[oi]]))
        oi += 1

    if not pipeline_flat:
        pipeline_flat = sorted(node_map.values(), key=lambda s: s["order"])

    # ---- Step 5: compress consecutive identical module_calls in pipeline into loops ----
    pipeline_steps = _compress_repeated_containers(pipeline_flat)

    return {
        "entry_class": entry_class,
        "pipeline": pipeline_steps,
        "sub_graphs": sub_graphs,
        "source": "torchvista",
    }


def _compress_repeated_containers(
    steps: list[dict],
) -> list[dict]:
    """Collapse consecutive module_calls of the same ``target_class`` into loop steps.

    Only compresses consecutive ``module_call`` nodes that share a ``sub_graph_id``.
    """
    result: list[dict] = []
    i = 0
    counter = 0

    while i < len(steps):
        step = steps[i]
        sgid = step.get("sub_graph_id")
        tc = step.get("target_class")

        if not sgid or step.get("op_type") != "module_call":
            result.append(step)
            i += 1
            continue

        run_nodes = [step]
        j = i + 1
        while j < len(steps):
            ns = steps[j]
            if ns.get("op_type") == "module_call" and ns.get("target_class") == tc:
                run_nodes.append(ns)
                j += 1
            else:
                break

        if len(run_nodes) <= 1:
            result.extend(run_nodes)
        else:
            counter += 1
            loop_step = {
                "id": f"loop_{counter}_{sgid}",
                "label": tc,
                "detail": f"x {len(run_nodes)}",
                "op_type": "loop",
                "target": tc,
                "target_class": tc,
                "sub_graph_id": sgid,
                "category": step.get("category", "decoderlayer"),
                "shape_in": run_nodes[0].get("shape_in", "?"),
                "shape_out": run_nodes[-1].get("shape_out", "?"),
                "loop_count": len(run_nodes),
                "order": run_nodes[0]["order"],
            }
            result.append(loop_step)
        i = j

    return result


def _get_incoming_dims(node_name: str, adj_list: dict) -> list[str]:
    dims = []
    for src, src_data in adj_list.items():
        for edge in src_data.get("edges", []):
            if edge.get("target") == node_name:
                d = edge.get("dims", "")
                if d and d not in dims:
                    dims.append(d)
    return dims


def _get_outgoing_dims(node_data: dict) -> list[str]:
    dims = []
    for edge in node_data.get("edges", []):
        d = edge.get("dims", "")
        if d and d not in dims:
            dims.append(d)
    return dims


def _clean_label(name: str) -> str:
    """Make TorchVista node names human-readable."""
    # Strip trailing _N suffix
    import re
    name = re.sub(r"_\d+$", "", name)
    # Common replacements
    name = name.replace("_", " ")
    return name.strip()


