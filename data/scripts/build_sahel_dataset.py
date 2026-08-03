"""Cross ERA5 + CHIRPS + TAMSAT over the Sahel and publish as a Hugging Face 'dataset' repo.

Uses Polars for the fast tabular aggregation (station/rain records) per the low-resource narrative.
"""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--era5", default="artifacts/era5_subset.zarr")
    ap.add_argument("--rain", default="artifacts/regional_rain")
    ap.add_argument("--hf-repo", default="Astride1/EC4A")
    args = ap.parse_args()

    # import polars as pl  # fast tabular joins/aggregations for station+rain records
    # 1. align grids/times of ERA5 vs CHIRPS/TAMSAT over the Sahel bbox
    # 2. build (initial_state, target) pairs for LoRA fine-tuning
    # 3. push_to_hub(args.hf_repo)  via huggingface_hub / datasets
    raise NotImplementedError("Implement the cross + HF publish step.")


if __name__ == "__main__":
    main()
