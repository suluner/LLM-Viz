import json
import os
from pathlib import Path

import torch
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse
from transformers import AutoConfig, AutoModel

from ast_analyzer import analyze_model as ast_analyze_model, analyze_tree as ast_analyze_tree
from torchvista_tracer import trace_with_torchvista

app = FastAPI(title="LLM Structure Viz")

TEMPLATE_DIR = Path(__file__).parent / "templates"


def build_tree(module, collapse_layers=True):
    """递归遍历 PyTorch 模块树，构建 D3 可用的 JSON 结构"""
    children = []
    layer_count = 0
    first_layer_children = None

    for name, child in module.named_children():
        class_name = child.__class__.__name__
        is_layer = "layer" in name.lower() or "block" in name.lower()
        is_module_list = class_name == "ModuleList"

        if is_module_list:
            # 对 ModuleList，展开每个元素
            sub_items = list(child.named_children())
            items_output = []
            for idx, (sub_name, sub_child) in enumerate(sub_items):
                sub_class = sub_child.__class__.__name__
                sub_node = {
                    "name": f"{name}[{idx}]",
                    "type": sub_class,
                    "params": get_params(sub_child),
                    "children": build_tree(sub_child, collapse_layers=False).get("children", []),
                }
                if collapse_layers and idx > 0:
                    sub_node["collapsed"] = True
                items_output.append(sub_node)

            if collapse_layers and len(items_output) > 1:
                children.append(items_output[0])
                children.append({
                    "name": f"{name}[1..{len(items_output)-1}]",
                    "type": class_name,
                    "params": {},
                    "children": items_output[0].get("children", []),
                    "collapsedRef": True,
                    "count": len(items_output) - 1,
                })
            else:
                children.extend(items_output)
            continue

        node = {
            "name": name,
            "type": class_name,
            "params": get_params(child),
            "children": build_tree(child, collapse_layers=False).get("children", []),
        }
        children.append(node)

    return {"name": module.__class__.__name__, "children": children}


def get_params(mod):
    """提取模块的关键参数"""
    params = {}
    if hasattr(mod, "in_features") and hasattr(mod, "out_features"):
        params["in_features"] = mod.in_features
        params["out_features"] = mod.out_features
    if hasattr(mod, "num_embeddings"):
        params["num_embeddings"] = mod.num_embeddings
        params["embedding_dim"] = getattr(mod, "embedding_dim", None)
    if hasattr(mod, "normalized_shape"):
        if isinstance(mod.normalized_shape, tuple):
            params["normalized_shape"] = list(mod.normalized_shape)
        else:
            params["normalized_shape"] = mod.normalized_shape
    if hasattr(mod, "num_heads"):
        params["num_heads"] = mod.num_heads
    if hasattr(mod, "num_key_value_heads"):
        params["num_key_value_heads"] = mod.num_key_value_heads
    if hasattr(mod, "head_dim"):
        params["head_dim"] = mod.head_dim
    return params


def build_synthetic_tree(config):
    """从 config.json 合成模型结构树，用于无法通过 AutoModel 实例化的自定义模型"""
    hidden_size = config.get("hidden_size", 4096)
    num_layers = config.get("num_hidden_layers", 0)
    vocab_size = config.get("vocab_size", 0)
    num_heads = config.get("num_attention_heads", 0)
    num_kv_heads = config.get("num_key_value_heads", num_heads)
    head_dim = config.get("head_dim", hidden_size // num_heads if num_heads else 0)
    intermediate_size = config.get("intermediate_size", 0)
    q_lora_rank = config.get("q_lora_rank", 0)
    o_lora_rank = config.get("o_lora_rank", 0)
    qk_rope_head_dim = config.get("qk_rope_head_dim", head_dim)
    hc_mult = config.get("hc_mult", 0)
    moe_intermediate = config.get("moe_intermediate_size", 0)
    n_routed_experts = config.get("n_routed_experts", 0)
    n_shared_experts = config.get("n_shared_experts", 0)
    num_experts_per_tok = config.get("num_experts_per_tok", 0)
    mtp_layers = config.get("num_nextn_predict_layers", 0)

    children = []

    # 1. Embedding
    children.append({
        "name": "embed_tokens",
        "type": "Embedding",
        "params": {"num_embeddings": vocab_size, "embedding_dim": hidden_size},
        "children": [],
    })

    # 2. Decoder layers
    if num_layers > 0:
        # Build one representative layer
        sub_children = []

        # HC pre-attention (reduces hc_mult copies → 1)
        if hc_mult > 0:
            sub_children.append({
                "name": "hc_attn_pre", "type": "HyperConnection",
                "params": {"hc_mult": hc_mult, "note": "HC pre: hc_mult→1"},
                "children": [],
            })

        # Pre-attention norm
        sub_children.append({
            "name": "attn_norm",
            "type": "RMSNorm",
            "params": {"normalized_shape": [hidden_size]},
            "children": [],
        })

        # Attention (MLA: Q/K compression)
        attn_children = []
        if q_lora_rank > 0:
            attn_children.append({
                "name": "q_compressor", "type": "Linear",
                "params": {"in_features": hidden_size, "out_features": q_lora_rank},
                "children": [],
            })
        attn_children.append({
            "name": "q_proj", "type": "Linear",
            "params": {"in_features": q_lora_rank or hidden_size, "out_features": num_heads * head_dim},
            "children": [],
        })
        if o_lora_rank > 0:
            attn_children.append({
                "name": "kv_compressor", "type": "Linear",
                "params": {"in_features": hidden_size, "out_features": o_lora_rank},
                "children": [],
            })
        attn_children.append({
            "name": "k_proj", "type": "Linear",
            "params": {"in_features": o_lora_rank or hidden_size, "out_features": num_kv_heads * head_dim},
            "children": [],
        })
        attn_children.append({
            "name": "v_proj", "type": "Linear",
            "params": {"in_features": o_lora_rank or hidden_size, "out_features": num_kv_heads * head_dim},
            "children": [],
        })
        attn_children.append({
            "name": "o_proj", "type": "Linear",
            "params": {"in_features": num_heads * head_dim, "out_features": hidden_size},
            "children": [],
        })
        attn_children.append({
            "name": "rotary_emb", "type": "RoPE",
            "params": {"head_dim": qk_rope_head_dim},
            "children": [],
        })

        attn_type = "MLA" if q_lora_rank > 0 else "Attention"
        sub_children.append({
            "name": "attn", "type": attn_type,
            "params": {"num_heads": num_heads, "num_key_value_heads": num_kv_heads, "head_dim": head_dim},
            "children": attn_children,
        })

        # HC post-attention (expands 1 → hc_mult copies, merges with residual)
        if hc_mult > 0:
            sub_children.append({
                "name": "hc_attn_post", "type": "HyperConnection",
                "params": {"hc_mult": hc_mult, "note": "HC post: 1→hc_mult + residual"},
                "children": [],
            })

        # HC pre-FFN (reduces hc_mult copies → 1)
        if hc_mult > 0:
            sub_children.append({
                "name": "hc_ffn_pre", "type": "HyperConnection",
                "params": {"hc_mult": hc_mult, "note": "HC pre: hc_mult→1"},
                "children": [],
            })

        # Post-attention norm (pre-FFN)
        sub_children.append({
            "name": "ffn_norm",
            "type": "RMSNorm",
            "params": {"normalized_shape": [hidden_size]},
            "children": [],
        })

        # MoE or SwiGLU MLP
        expert_children = [
            {"name": "gate_proj", "type": "Linear",
             "params": {"in_features": hidden_size, "out_features": moe_intermediate or intermediate_size},
             "children": []},
            {"name": "up_proj", "type": "Linear",
             "params": {"in_features": hidden_size, "out_features": moe_intermediate or intermediate_size},
             "children": []},
            {"name": "down_proj", "type": "Linear",
             "params": {"in_features": moe_intermediate or intermediate_size, "out_features": hidden_size},
             "children": []},
            {"name": "act_fn", "type": "SiLU", "params": {}, "children": []},
        ]

        if n_routed_experts > 0:
            moe_children = [
                {"name": "gate", "type": "Router",
                 "params": {"n_routed_experts": n_routed_experts, "num_experts_per_tok": num_experts_per_tok},
                 "children": []},
            ]
            if n_shared_experts > 0:
                moe_children.append({
                    "name": "shared_expert", "type": "SwiGLU",
                    "params": {"intermediate_size": moe_intermediate},
                    "children": expert_children,
                })
            moe_children.append({
                "name": "Expert", "type": "SwiGLU",
                "params": {"intermediate_size": moe_intermediate},
                "children": expert_children,
            })
            sub_children.append({
                "name": "ffn", "type": "MoE",
                "params": {"n_routed_experts": n_routed_experts, "num_experts_per_tok": num_experts_per_tok},
                "children": moe_children,
            })
        else:
            sub_children.append({
                "name": "ffn", "type": "SwiGLU",
                "params": {"intermediate_size": intermediate_size},
                "children": expert_children,
            })

        # Hyper-Connection post-FFN (expands 1 → hc_mult copies, merges with residual)
        if hc_mult > 0:
            sub_children.append({
                "name": "hc_ffn_post", "type": "HyperConnection",
                "params": {"hc_mult": hc_mult, "note": "HC post: 1→hc_mult + residual"},
                "children": [],
            })

        layer_name = "Block"
        layer_children = [
            {"name": "layers[0]", "type": layer_name, "params": {}, "children": sub_children},
        ]
        if num_layers > 1:
            layer_children.append({
                "name": f"layers[1..{num_layers - 1}]",
                "type": "ModuleList",
                "params": {},
                "children": sub_children,
                "collapsedRef": True,
                "count": num_layers - 1,
            })

        children.append({
            "name": "layers", "type": "ModuleList", "params": {}, "children": layer_children,
        })

    # 3. Final norm
    children.append({
        "name": "norm", "type": "RMSNorm",
        "params": {"normalized_shape": [hidden_size]},
        "children": [],
    })

    # 4. LM Head
    if not config.get("tie_word_embeddings", False):
        children.append({
            "name": "lm_head", "type": "Linear",
            "params": {"in_features": hidden_size, "out_features": vocab_size},
            "children": [],
        })

    # 5. MTP layers (Multi-Token Prediction)
    if mtp_layers > 0:
        mtp_children = list(sub_children)
        mtp_children.append({
            "name": "embed (shared)", "type": "Embedding",
            "params": {"num_embeddings": vocab_size},
            "children": [],
        })
        mtp_children.append({
            "name": "head (shared)", "type": "Linear",
            "params": {"in_features": hidden_size, "out_features": vocab_size},
            "children": [],
        })
        mtp_items = [
            {"name": "mtp[0]", "type": "MTPBlock", "params": {}, "children": mtp_children},
        ]
        if mtp_layers > 1:
            mtp_items.append({
                "name": f"mtp[1..{mtp_layers - 1}]",
                "type": "ModuleList",
                "params": {},
                "children": mtp_children,
                "collapsedRef": True,
                "count": mtp_layers - 1,
            })
        children.append({
            "name": "mtp", "type": "ModuleList",
            "params": {"note": "Multi-Token Prediction"},
            "children": mtp_items,
        })

    arch_name = config.get("architectures", [config.get("model_type", "unknown")])[0]
    return {"name": arch_name, "children": children}


@app.get("/api/model")
async def get_model_structure(
    path: str = Query(..., description="模型目录路径"),
    include_graph: bool = Query(False, description="是否包含计算图"),
):
    """解析模型结构并返回 JSON 树，可选包含计算图"""
    config_path = os.path.join(path, "config.json")
    if not os.path.exists(config_path):
        return {"error": "config.json 不存在"}

    with open(config_path, "r", encoding="utf-8") as f:
        config_json = json.load(f)

    tree = None
    tree_source = "synthetic"
    model_class = config_json.get("architectures", [config_json.get("model_type", "CustomModel")])[0]

    # 1) Try live AutoModel
    try:
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        with torch.device("meta"):
            model = AutoModel.from_config(config, trust_remote_code=True)
        tree = build_tree(model)
        tree_source = "live"
        model_class = model.__class__.__name__
    except Exception:
        pass

    # 2) Try AST analysis (if .py source files exist)
    if tree is None:
        try:
            tree = ast_analyze_tree(path)
            if tree.get("children"):
                tree_source = "ast"
        except Exception:
            pass

    # 3) Synthetic fallback
    if tree is None:
        tree = build_synthetic_tree(config_json)

    # Build computation graph if requested
    computation_graph = None
    if include_graph:
        # 1) Try TorchVista real-forward-pass trace (gives exact tensor shapes)
        try:
            cg = trace_with_torchvista(path)
            if "error" not in cg and cg.get("pipeline"):
                computation_graph = cg
        except Exception:
            pass

        # 2) Try AST source analysis
        if computation_graph is None:
            try:
                cg = ast_analyze_model(path)
                if "error" not in cg and cg.get("pipeline"):
                    computation_graph = cg
            except Exception:
                computation_graph = None

    # 提取关键超参数
    key_params = {}
    for k in [
        "model_type", "architectures", "hidden_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "intermediate_size",
        "vocab_size", "head_dim", "max_position_embeddings",
        "rms_norm_eps", "rope_theta",
        "hc_mult", "n_routed_experts", "num_experts_per_tok",
        "q_lora_rank", "o_lora_rank", "num_nextn_predict_layers",
    ]:
        if k in config_json:
            key_params[k] = config_json[k]

    return {
        "model_class": model_class,
        "config": key_params,
        "full_config": config_json,
        "tree": tree,
        "tree_source": tree_source,
        "computation_graph": computation_graph,
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = TEMPLATE_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h2>index.html not found</h2>", status_code=404)
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
