"""Step 1 — Baseline: run AIFS once, measure latency + RAM, and write the module map.

This is the FIRST thing to run. It lifts the two top project risks (pipeline works / attention
works on this GPU) and produces the baseline numbers cited in the paper.
"""

import argparse
import json
import time
from pathlib import Path

from ._backend import load_aifs, write_module_map


def run_baseline(repo: str, out_dir: str = "artifacts") -> dict:
    import torch

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    runner, model, device = load_aifs(repo)

    # Module map (needed by every downstream step).
    mm = write_module_map(model, out=f"{out_dir}/module_map.json")

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    # ---- TODO: wire a real ERA5 initial state and a 6h forecast --------------------------
    #   for state in runner.run(input_state=initial_state, lead_time=6):
    #       break
    # -------------------------------------------------------------------------------------
    raise NotImplementedError(
        "Wire runner.run(...) to an ERA5 initial state (data/scripts/fetch_era5_subset.py), "
        "then delete this raise so the baseline numbers are real."
    )

    latency = time.time() - t0
    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None
    report = {
        "repo": repo,
        "device": device,
        "num_params_M": round(mm["num_params"] / 1e6, 1),
        "latency_s": round(latency, 3),
        "peak_mem_gb": peak_gb,
    }
    with open(f"{out_dir}/baseline_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()
    print(json.dumps(run_baseline(args.repo, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
