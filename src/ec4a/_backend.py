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

# Skip strict train/inference version validation (anemoi 0.6.3 has no kwarg for it).


def load_config(path: str | Path) -> dict:
    import yaml
    with open(path) as f:
        return yaml.safe_load(f)


def load_aifs(repo_id: str = "ecmwf/aifs-single-1.1", device: str | None = None):
    """Return (runner, torch_model, device) using anemoi-inference's SimpleRunner.

    Matches ECMWF's official run_AIFS_v1.1 notebook API (anemoi-inference==0.6.3):
        runner = SimpleRunner({"huggingface": repo_id}, device="cuda")
        for state in runner.run(input_state=..., lead_time=6): ...

    The nn.Module may be created lazily; if runner.model isn't available yet, callers can
    fetch it after the first run(). We return whatever is available at load time.
    """
    import torch
    import torch.nn as nn
    from anemoi.inference.runners.simple import SimpleRunner

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    runner = SimpleRunner({"huggingface": repo_id}, device=device)

    # anemoi 0.6.3 revalidates the env inside the lazy `runner.model` property with
    # on_difference="return" (hard-coded), which blocks on benign version diffs.
    # Neutralise the checkpoint's validator so loading proceeds.
    ckpt = getattr(runner, "checkpoint", None)
    if ckpt is not None and hasattr(ckpt, "validate_environment"):
        ckpt.validate_environment = lambda *a, **k: None

    torch_model = None
    for attr in ("model", "_model", "torch_model", "module"):
        try:
            obj = getattr(runner, attr, None)
        except Exception as e:
            print(f"[EC4A] note while accessing runner.{attr}: {e}")
            obj = None
        if isinstance(obj, nn.Module):
            torch_model = obj
            break

    return runner, torch_model, device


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
