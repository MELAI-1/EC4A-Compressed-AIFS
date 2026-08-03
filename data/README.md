# Data

**Aucune donnée lourde n'est versionnée dans Git.** Ce dossier ne contient que des scripts qui
récupèrent poids et jeux de données depuis leurs sources officielles, puis (pour les datasets
dérivés) les publient sur un repo Hugging Face « dataset » de l'équipe.

## Sources

| Donnée | Source | Licence / accès |
|---|---|---|
| Poids AIFS-single-1.1 | https://huggingface.co/ecmwf/aifs-single-1.1 | CC-BY-4.0, accès direct |
| ERA5 (sous-ensemble) | Copernicus CDS / Anemoi-Datasets | compte CDS requis |
| CHIRPS (précip. Afrique) | https://www.chc.ucsb.edu/data/chirps | ouvert |
| TAMSAT (Sahel/Afrique Est) | https://www.tamsat.org.uk | ouvert |
| GHCN / SYNOP (stations) | NOAA NCEI | ouvert |
| WeatherBench2 (climato) | https://github.com/google-research/weatherbench2 | ouvert |

## Scripts

```bash
python scripts/fetch_aifs_weights.py            # poids AIFS -> hf_home/ (cache)
python scripts/fetch_era5_subset.py --start 2020-06-01 --end 2020-08-31
python scripts/fetch_chirps_tamsat.py --region sahel
python scripts/build_sahel_dataset.py           # recoupe ERA5+CHIRPS+TAMSAT -> HF dataset
```
