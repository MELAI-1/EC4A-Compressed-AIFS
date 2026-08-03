# Model Card — EC4A Compressed AIFS

## Base model
- Source: `ecmwf/aifs-single-1.1` (deterministic single forecast, GNN encoder-processor-decoder
  + graph-transformer). Weights CC-BY-4.0 (ECMWF).

## Compression applied
- Structured attention-head pruning (target 30%; criteria: magnitude / Taylor / relevance).
- Post-training INT8 quantization (ONNX Runtime dynamic).
- Teacher-student distillation (skill recovery).
- Regional adaptation: LoRA/QLoRA r=8 (Sahel).

## Results (to fill from artifacts/pareto.csv)
| Stage | Size (MB) | CPU latency (5-day) | RMSE vs baseline | ACC vs baseline |
|---|---|---|---|---|
| baseline | | | 1.00 | 1.00 |
| pruned 30% | | | | |
| + INT8 | | | | |
| + distilled | | | | |
| + LoRA (Sahel) | | | | |

## Intended use & limits
- Region: adapted to the Sahel; global elsewhere but not regionally tuned.
- Training period of the base model and drift risks apply.
- Not a replacement for AIFS; a low-resource, offline-capable approximation.
