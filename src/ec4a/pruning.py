"""Step 3 — Structured attention-head pruning from a sensitivity map.

Consumes artifacts/sensitivity.json (from ec4a.profiling), removes the globally least-important
heads for a given criterion, and saves the pruned checkpoint. Sweep ratios to get the Pareto curve.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ._backend import load_aifs, load_config


def build_plan(sensitivity: dict, method: str, ratio: float) -> dict:
    """method in {magnitude, taylor, relevance}. Returns {module_name: [head_idx, ...]}."""
    scores = sensitivity["scores"]
    flat = []
    for mod, d in scores.items():
        vec = d.get(method)
        if vec is None:
            raise ValueError(f"criterion '{method}' missing for {mod}; re-run profiling")
        for h, s in enumerate(vec):
            flat.append((float(s), mod, h))
    flat.sort(key=lambda x: x[0])                 # least important first
    plan = defaultdict(list)
    for _, mod, h in flat[: int(len(flat) * ratio)]:
        plan[mod].append(h)
    return dict(plan)


def apply_plan(model, plan: dict, num_heads: int):
    """Zero the pruned heads' input columns on each attention output projection.
    (Zero first to measure the accuracy hit; slice tensors later for a truly smaller model.)"""
    import torch

    name2mod = dict(model.named_modules())
    for mod_name, heads in plan.items():
        m = name2mod[mod_name]
        head_dim = m.in_features // num_heads
        with torch.no_grad():
            for h in heads:
                m.weight[:, h * head_dim:(h + 1) * head_dim] = 0.0
    return model


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--scores", default="artifacts/sensitivity.json")
    ap.add_argument("--config", default="configs/pruning_config.yaml")
    ap.add_argument("--method", default=None, help="override config.method")
    ap.add_argument("--ratio", type=float, default=None, help="override config.target_ratio")
    ap.add_argument("--out", default="artifacts/pruned.pt")
    args = ap.parse_args()

    cfg = load_config(args.config)
    method = args.method or {"global_magnitude": "magnitude"}.get(cfg["method"], cfg["method"])
    ratio = args.ratio if args.ratio is not None else cfg["target_ratio"]
    num_heads = cfg["num_heads"]
    if not num_heads:
        raise SystemExit("Set num_heads in configs/pruning_config.yaml (from the AIFS model card).")

    sensitivity = json.load(open(args.scores))
    plan = build_plan(sensitivity, method, ratio)

    _, model, _ = load_aifs(args.repo)
    model = apply_plan(model, plan, num_heads)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"[EC4A] pruned {sum(len(v) for v in plan.values())} heads "
          f"({method} @ {ratio}) -> {args.out}")


if __name__ == "__main__":
    main()
