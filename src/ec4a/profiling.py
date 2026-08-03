"""Step 2 — Sensitivity map: score every attention head by importance.

Three criteria, written to one JSON so pruning can compare them (this is the paper's ablation):
  - magnitude : L1 of the weight columns feeding each head (cheap, no backward).
  - taylor    : |activation * gradient| per head (Molchanov et al. 2019).
  - relevance : LRP-epsilon first-order relevance per head (AttnLRP-inspired, arXiv:2402.05602).

Memory-safe: forward-hook activations are popped (freed) inside the backward hook, so we don't
hold activations for every attention module at once (a common OOM cause on AIFS).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ._backend import load_aifs


class HeadScorer:
    """Accumulates magnitude + taylor + relevance per head on attention output projections."""

    def __init__(self, model, attn_out_names, num_heads, eps=1e-6):
        import torch
        import torch.nn as nn

        self.num_heads = num_heads
        self.eps = eps
        self.magnitude, self.taylor, self.relevance = {}, defaultdict(lambda: None), defaultdict(lambda: None)
        self._acts, self._handles = {}, []
        names = set(attn_out_names)

        for name, m in model.named_modules():
            if name not in names or not isinstance(m, nn.Linear):
                continue
            head_dim = m.in_features // num_heads

            # magnitude (no hook needed)
            w = m.weight.detach()
            self.magnitude[name] = (
                w.abs().sum(dim=0).view(num_heads, head_dim).sum(dim=1).cpu()
            )

            def fwd(mod, inp, out, _n=name):
                self._acts[_n] = inp[0].detach()

            def bwd(mod, gin, gout, _n=name, _hd=head_dim):
                a = self._acts.pop(_n, None)          # pop => free immediately
                if a is None or gin[0] is None or gin[0].shape != a.shape:
                    return
                g = gin[0]
                ga = (g * a)
                # taylor
                t = ga.abs().view(-1, num_heads, _hd).sum(dim=-1).sum(dim=0).cpu()
                self.taylor[_n] = t if self.taylor[_n] is None else self.taylor[_n] + t
                # relevance (epsilon-stabilised)
                r = ga / (ga.abs().mean() + eps)
                r = r.abs().view(-1, num_heads, _hd).sum(dim=-1).sum(dim=0).cpu()
                self.relevance[_n] = r if self.relevance[_n] is None else self.relevance[_n] + r
                del a, g, ga

            self._handles += [m.register_forward_hook(fwd), m.register_full_backward_hook(bwd)]

    def remove(self):
        for h in self._handles:
            h.remove()

    def to_dict(self):
        out = {}
        for n in self.magnitude:
            out[n] = {
                "magnitude": self.magnitude[n].tolist(),
                "taylor": (self.taylor[n].tolist() if self.taylor[n] is not None else None),
                "relevance": (self.relevance[n].tolist() if self.relevance[n] is not None else None),
            }
        return out


def profile(repo, module_map_path, num_heads, calib_batches, runner=None, model=None):
    import torch

    if model is None:
        runner, model, _ = load_aifs(repo)
    mm = json.load(open(module_map_path))
    attn_out_names = list(mm["attentions"])  # refine to output projections as needed

    scorer = HeadScorer(model, attn_out_names, num_heads)
    model.train()
    for init_state, target in calib_batches:
        model.zero_grad(set_to_none=True)
        # ---- TODO: forward one step + RMSE loss + backward -------------------------------
        #   pred = runner.predict_one_step(init_state)
        #   torch.sqrt(((pred - target) ** 2).mean()).backward()
        raise NotImplementedError("Wire forward+backward over calibration batches.")
    model.eval()
    scores = scorer.to_dict()
    scorer.remove()
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--module-map", default="artifacts/module_map.json")
    ap.add_argument("--num-heads", type=int, required=True)
    ap.add_argument("--out", default="artifacts/sensitivity.json")
    args = ap.parse_args()

    calib_batches = []  # TODO: (init_state, target) from the ERA5 subset
    scores = profile(args.repo, args.module_map, args.num_heads, calib_batches)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"num_heads": args.num_heads, "scores": scores}, open(args.out, "w"), indent=2)
    print("[EC4A] wrote", args.out)


if __name__ == "__main__":
    main()
