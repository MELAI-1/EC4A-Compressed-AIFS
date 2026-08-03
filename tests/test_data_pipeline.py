"""Data scripts are importable and expose a main() (smoke check, no network)."""
import importlib.util
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "data" / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scripts_have_main():
    for name in ["fetch_aifs_weights", "fetch_era5_subset",
                 "fetch_chirps_tamsat", "build_sahel_dataset"]:
        assert hasattr(_load(name), "main")
