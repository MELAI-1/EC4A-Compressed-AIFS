"""Fetch a small ERA5 subset for baseline inference + distillation.

Prefer an already-packaged Zarr subset (e.g. from Kaggle Datasets or Anemoi-Datasets) to avoid
the Copernicus CDS queue. The CDS path below is the fallback and needs a ~/.cdsapirc token.
"""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2020-06-01")
    ap.add_argument("--end", default="2020-08-31")
    ap.add_argument("--out", default="artifacts/era5_subset.zarr")
    args = ap.parse_args()

    # TODO: Option A (recommended) — load a pre-packaged Zarr via anemoi-datasets:
    #   from anemoi.datasets import open_dataset
    #   ds = open_dataset("<zarr-path-or-name>", start=args.start, end=args.end)
    #
    # TODO: Option B (fallback) — Copernicus CDS via cdsapi (needs ~/.cdsapirc):
    #   import cdsapi; c = cdsapi.Client(); c.retrieve("reanalysis-era5-...", {...}, "era5.nc")
    raise NotImplementedError(
        "Pick a source (packaged Zarr recommended). See TODO in this file."
    )


if __name__ == "__main__":
    main()
