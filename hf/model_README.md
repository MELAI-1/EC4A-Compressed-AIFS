---
license: cc-by-4.0
base_model: ecmwf/aifs-single-1.1
tags:
  - weather-forecasting
  - model-compression
  - anemoi
  - aifs
  - lora
  - edge-ai
library_name: anemoi
---

# EC4A — Compressed AIFS

Compressed, offline-capable variant of ECMWF's **AIFS** (`ecmwf/aifs-single-1.1`) for
low-resource deployment in African NMHS. Part of ECMWF Code for Earth 2026, Challenge #40.

- **Code**: https://github.com/MELAI-1/ec4a-compressed-aifs
- **Dataset**: https://huggingface.co/datasets/Astride1/EC4A
- **Base model**: https://huggingface.co/ecmwf/aifs-single-1.1 (CC-BY-4.0, © ECMWF)

## Compression
Structured head pruning (magnitude / Taylor / relevance) → INT8 PTQ → distillation →
LoRA/QLoRA regional adaptation (Sahel). See the repo's `docs/model_card.md` for full results.

## License & attribution
Derived from AIFS weights (CC-BY-4.0). You must credit ECMWF. EC4A code is Apache-2.0.

> ⚠️ Do not upload large checkpoints via the web UI — use `huggingface_hub` (see below).
