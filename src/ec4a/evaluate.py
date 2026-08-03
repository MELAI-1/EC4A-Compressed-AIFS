"""Shared metrics: RMSE, ACC, and a Pareto-report helper (Polars) for the figures."""

import argparse


def rmse(pred, target):
    import torch
    return torch.sqrt(torch.mean((pred - target) ** 2)).item()


def acc(pred, target, clim):
    """Anomaly Correlation Coefficient against a climatology field."""
    import torch
    a, b = pred - clim, target - clim
    return (torch.sum(a * b) / (torch.sqrt(torch.sum(a**2) * torch.sum(b**2)) + 1e-9)).item()


def write_pareto_report(rows, out="artifacts/pareto.csv"):
    """rows: list of dicts (stage, ratio, size_mb, latency_s, rmse, acc). Uses Polars."""
    import polars as pl
    pl.DataFrame(rows).write_csv(out)
    print(f"[EC4A] wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()
    if args.demo:
        write_pareto_report([
            {"stage": "baseline", "ratio": 0.0, "size_mb": 1200, "latency_s": 0, "rmse": 1.0, "acc": 1.0},
        ])


if __name__ == "__main__":
    main()
