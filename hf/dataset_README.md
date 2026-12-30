---
license: cc-by-4.0
tags:
  - weather
  - africa
  - sahel
  - era5
  - chirps
  - tamsat
pretty_name: EC4A Sahel Subsets
---

# EC4A — Regional datasets (Sahel)

Preprocessed subsets used to train/validate EC4A's regional LoRA adapter:
ERA5 × CHIRPS × TAMSAT cross-referenced over the Sahel.

- **Code**: https://github.com/MELAI-1/EC4A-Compressed-AIFS
- **Model**: https://huggingface.co/Astride1/EC4A

## Sources & licenses
ERA5 (Copernicus/ECMWF), CHIRPS (UCSB/CHC), TAMSAT (Univ. of Reading). Respect each source's
terms. Built with `data/scripts/build_sahel_dataset.py`.
