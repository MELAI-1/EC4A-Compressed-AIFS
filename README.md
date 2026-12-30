<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/ec4a-logo-dark.svg">
    <img src="assets/brand/ec4a-logo.svg" alt="EC4A" height="88">
  </picture>
</p>

<p align="center"><b>Compresser le modèle AIFS d'ECMWF pour des prévisions météo sur CPU, adaptées à l'Afrique.</b></p>

# EC4A — Compressed AIFS

**Edge AI Weather Forecasting for Africa** · ECMWF Code for Earth 2026 · Challenge #40
*Compressing AI NWP Models for Edge Deployment.*

EC4A compresse le modèle **AIFS** d'ECMWF (`ecmwf/aifs-single-1.1`) en une version légère
capable de tourner sur CPU, avec une adaptation régionale (LoRA/QLoRA) pour l'Afrique, le tout
dans l'écosystème **Anemoi**.

Pipeline : `baseline → profiling → pruning → quantization → distillation → LoRA → export ONNX`.

---

## Vue d'ensemble

<p align="center"><img src="assets/diagrams/pipeline.svg" alt="Pipeline EC4A : poids AIFS, baseline, profilage, élagage, quantification, distillation, LoRA régional, export ONNX, puis inférence Rust sur CPU et tableau de bord" width="100%"></p>

<sub>Schéma réalisé avec [Excalidraw](https://excalidraw.com) ; la source modifiable est le fichier `.excalidraw` à côté du SVG.</sub>

## Quickstart

```bash
# 1. Installer (Python 3.11+)
pip install -e ".[dev]"

# 2. Récupérer les poids AIFS depuis Hugging Face (ouverts, CC-BY-4.0)
python data/scripts/fetch_aifs_weights.py

# 3. Baseline : une prévision + latence/RAM (fait tourner AIFS une fois)
python -m ec4a.baseline --repo ecmwf/aifs-single-1.1

# 4. Carte de sensibilité (magnitude / Taylor / relevance LRP-ε)
python -m ec4a.profiling --num-heads <N> --out artifacts/sensitivity.json

# 5. Pruning structuré à partir de la carte
python -m ec4a.pruning --scores artifacts/sensitivity.json --method taylor --ratio 0.3

# 6. Export ONNX + vérif ONNX Runtime (CPU)
python -m ec4a.export_onnx --ckpt artifacts/pruned.pt --out artifacts/ec4a.onnx
```

> ⚠️ **GPU :** sur Kaggle T4/P100, le backend flash-attn n'existe pas → EC4A bascule
> automatiquement sur SDPA (voir `ec4a/_backend.py`). Sur Modal A100/A10G (Ampere+), flash-attn
> fonctionne : préfère Modal pour la distillation et le QLoRA. Ne développe pas sur T4 si tu peux
> avoir un A100 (source récurrente d'OOM).

## Où sont les choses

| Dossier | Contenu |
|---|---|
| `src/ec4a/` | cœur du pipeline (baseline, profiling, pruning, quantization, distillation, LoRA, export, eval) |
| `configs/` | hyperparamètres (pruning 30 %, PTQ INT8, distillation, LoRA r=8 Sahel) |
| `data/scripts/` | téléchargement des poids/datasets (rien de lourd n'est versionné) |
| `notebooks/` | notebooks exécutés sur Kaggle/Modal, résultats poussés vers HF |
| `rust/ec4a-infer/` | CLI d'inférence ONNX native (déploiement offline, sans Python) |
| `dashboard/` | dashboard Streamlit local minimal |
| `docs/` | model card, rapport de benchmark, kit LoRA |
| `paper/` | manuscrit CCAI / NeurIPS |

## Données & checkpoints

Aucune donnée lourde ni checkpoint dans Git. Les scripts de `data/scripts/` les récupèrent depuis
Hugging Face / Copernicus. Voir `data/README.md`.

## Liens

- **Code** : https://github.com/MELAI-1/EC4A-Compressed-AIFS
- **Modèle EC4A (checkpoints)** : https://huggingface.co/Astride1/EC4A
- **Dataset EC4A (sous-ensembles Sahel)** : https://huggingface.co/datasets/Astride1/EC4A
- Modèle de départ : https://huggingface.co/ecmwf/aifs-single-1.1
- Workshop cible : Climate Change AI @ NeurIPS 2026 — https://www.climatechange.ai/events/neurips2026

## Licence

Code sous **Apache 2.0** (`LICENSE`). Les poids AIFS d'origine restent sous CC-BY-4.0 (ECMWF).
