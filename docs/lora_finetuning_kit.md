# LoRA Fine-tuning Kit (D3.1) — guide for an NMHS expert

Fine-tune the compact EC4A model to your region with 2-4 GB of RAM.

## Prerequisites
- Python 3.11+, a CUDA GPU (or Modal/Colab), `pip install ec4a[compress]`.
- Local regional data (rainfall/station) + the base checkpoint from Hugging Face.

## Steps
1. Prepare a `(initial_state, target)` dataset for your region (see `data/scripts/`).
2. Edit `configs/lora_sahel_config.yaml`: set `region`, `datasets`, keep `rank: 8`.
3. Run: `python -m ec4a.lora_finetune --config configs/<your>_config.yaml`.
4. The output is a small adapter (few MB). Ship the adapter, not the whole model.

## Tips
- If you hit OOM: lower batch size, keep `method: qlora` (4-bit), use a wider GPU.
- Keep `ram_budget_gb <= 4` to preserve the low-resource guarantee.
