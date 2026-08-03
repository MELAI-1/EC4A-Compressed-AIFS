"""Download CHIRPS + TAMSAT rainfall for the regional LoRA fine-tuning (Sahel)."""

import argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="sahel")
    ap.add_argument("--out", default="artifacts/regional_rain")
    args = ap.parse_args()

    # CHIRPS: https://data.chc.ucsb.edu/products/CHIRPS-2.0/  (NetCDF/GeoTIFF, open)
    # TAMSAT: https://www.tamsat.org.uk/data                  (NetCDF, open)
    # TODO: fetch the date range you need, crop to the Sahel bounding box, save NetCDF.
    raise NotImplementedError("Fill in CHIRPS + TAMSAT retrieval + Sahel crop.")


if __name__ == "__main__":
    main()
