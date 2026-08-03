"""Step 1 — Baseline: run AIFS once (real ECMWF Open Data forecast), measure latency + RAM,
and write the module map. This is the FIRST thing to run; it lifts the two top project risks
and produces the baseline numbers cited in the paper.
"""

import argparse
import json
import time
from pathlib import Path

from ._backend import load_aifs, write_module_map
from .opendata import build_input_state


def run_baseline(repo: str, out_dir: str = "artifacts", lead_time: int = 6) -> dict:
    import torch

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    runner, model, device = load_aifs(repo)

    # Build a real initial state from ECMWF Open Data (t-6h, t0).
    print("[EC4A] fetching ECMWF Open Data initial state ...")
    input_state = build_input_state()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    last_state = None
    for state in runner.run(input_state=input_state, lead_time=lead_time):  # lead_time h
        last_state = state
    latency = time.time() - t0

    # Model is available after the first run; write the module map now.
    model = model or getattr(runner, "model", None)
    mm = write_module_map(model, out=f"{out_dir}/module_map.json") if model is not None else None

    peak_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else None
    report = {
        "repo": repo,
        "device": device,
        "lead_time_h": lead_time,
        "latency_s": round(latency, 3),
        "peak_mem_gb": round(peak_gb, 3) if peak_gb else None,
        "num_params_M": round(mm["num_params"] / 1e6, 1) if mm else None,
        "n_linear": len(mm["linears"]) if mm else None,
        "forecast_date": str(input_state.get("date")),
        "output_fields": sorted(list(last_state.get("fields", {}).keys()))[:10] if last_state else [],
    }
    with open(f"{out_dir}/baseline_report.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="ecmwf/aifs-single-1.1")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--lead-time", type=int, default=6, help="forecast horizon in hours")
    args = ap.parse_args()
    print(json.dumps(run_baseline(args.repo, args.out_dir, args.lead_time), indent=2))


if __name__ == "__main__":
    main()
