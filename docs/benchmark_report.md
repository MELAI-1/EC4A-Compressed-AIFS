# Benchmark Report (D4.2) — placeholder

Full technical report generated in week 4. Contents:
1. Baseline (size, CPU/GPU latency, RAM, RMSE/ACC).
2. Pruning ablation: magnitude vs Taylor vs relevance, Pareto curves at 10/20/30%.
3. Quantization (PTQ INT8) latency/RAM deltas on CPU.
4. Distillation: skill recovered vs target (>=70% AIFS).
5. LoRA Sahel: regional skill, RAM footprint (<=4 GB), rank efficiency.
6. Case study (Sahel event): EC4A vs full AIFS.

Figures live in `paper/figures/`. Tabular results assembled with Polars from `artifacts/`.
