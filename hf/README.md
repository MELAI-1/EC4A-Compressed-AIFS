# Fichiers pour Hugging Face

- `model_README.md`  -> à copier comme `README.md` dans https://huggingface.co/Astride1/EC4A
- `dataset_README.md` -> à copier comme `README.md` dans https://huggingface.co/datasets/Astride1/EC4A

Ne versionne jamais de gros checkpoints/données via l'UI web. Utilise `huggingface_hub` :

```python
from huggingface_hub import HfApi
api = HfApi()
# modèle
api.upload_file(path_or_fileobj="artifacts/ec4a_int8.onnx",
                path_in_repo="ec4a_int8.onnx",
                repo_id="Astride1/EC4A", repo_type="model")
# dataset
api.upload_folder(folder_path="artifacts/sahel", repo_id="Astride1/EC4A", repo_type="dataset")
```
