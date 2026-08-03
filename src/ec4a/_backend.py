"""Foundation for all EC4A steps: attention backend, model loading, module discovery, configs.

Importing this module sets the SDPA env vars BEFORE any model is built, so AIFS runs on Kaggle
T4/P100 (no flash-attn there). On Modal A100/A10G (Ampere+), flash-attn works and you may unset
them for speed.
"""

from __future__ import annotations

import os
import json
from pathlib import Path

# Must be set before the model is instantiated (applied on the first forward pass).
os.environ.setdefault(
    "ANEMOI_INFERENCE_TRANSFORMER_ATTENTION_BACKEND", "scaled_dot_product_attention"
)
os.environ.setdefault("ANEMOI_INFERENCE_GRAPHTRANSFORMER_ATTENTION_BACKEND", "pyg")


def load_config(path: str | Path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def load_aifs(repo_id: str = "ecmwf/aifs-single-1.1", device: str | None = None):
    """Return (runner, torch_model, device). Probes the runner for the nn.Module inside."""
    import torch
    import torch.nn as nn

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    from anemoi.inference.runners.default import DefaultRunner
    from anemoi.inference.config import Configuration

    cfg = Configuration(checkpoint={"huggingface": repo_id})
    runner = DefaultRunner(cfg)

    torch_model = None
    for attr in ("model", "_model", "torch_model", "module"):
        obj = getattr(runner, attr, None)
        if isinstance(obj, nn.Module):
            torch_model = obj
            break
        inner = getattr(obj, "model", None) if obj is not None else None
        if isinstance(inner, nn.Module):
            torch_model = inner
            break

    if torch_model is None:
        raise RuntimeError(
            "Could not locate nn.Module in runner. Attributes: "
            f"{[a for a in dir(runner) if not a.startswith('__')]}"
        )

    return runner, torch_model.to(device).eval(), device


def discover_modules(model) -> dict:
    """Categorise leaf modules: nn.Linear (LoRA/prune candidates) and attention-like modules."""
    import torch.nn as nn

    linears, attentions = {}, []
    for name, m in model.named_modules():
        cls = m.__class__.__name__.lower()
        if isinstance(m, nn.Linear):
            linears[name] = [m.out_features, m.in_features]
        if any(k in cls for k in ("attention", "attn", "mha")):
            attentions.append(name)
    return {
        "linears": linears,
        "attentions": attentions,
        "num_params": sum(p.numel() for p in model.parameters()),
    }


def suggest_lora_targets(module_map: dict,
                         keep=("q_proj", "k_proj", "v_proj", "query", "key", "value",
                               "proj", "linear", "fc", "mlp")) -> list[str]:
    """PEFT matches on module-name suffix; return unique last-segments of projection linears."""
    out = set()
    for full in module_map["linears"]:
        if any(k in full.lower() for k in keep):
            out.add(full.split(".")[-1])
    return sorted(out)


def write_module_map(model, out: str = "artifacts/module_map.json") -> dict:
    mm = discover_modules(model)
    mm["lora_target_suggestion"] = suggest_lora_targets(mm)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(mm, f, indent=2)
    return mm
