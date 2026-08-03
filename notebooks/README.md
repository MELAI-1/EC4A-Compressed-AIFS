# Notebooks

Exécutés sur Kaggle / Colab / Modal (GPU). Les résultats (checkpoints, rapports) sont poussés
vers Hugging Face, pas versionnés ici.

| Notebook | Rôle | Semaine |
|---|---|---|
| `01_baseline_kaggle.ipynb` | baseline AIFS + module_map | 1 |
| `02_pruning_quantization_kaggle.ipynb` | pruning + PTQ INT8 | 2 |
| `03_distillation_lora_kaggle.ipynb` | distillation + LoRA Sahel | 3 |
| `04_case_study_validation.ipynb` | cas d'étude + validation | 4 |

Astuce : commence par `01` sur **Modal A100** (pas de galère mémoire), pas sur T4.
