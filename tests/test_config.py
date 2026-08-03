"""Configs must parse and carry the fields the pipeline reads."""
from pathlib import Path
import yaml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_all_configs_parse():
    files = list(CONFIGS.glob("*.yaml"))
    assert files, "no config files found"
    for f in files:
        with open(f) as fh:
            assert isinstance(yaml.safe_load(fh), dict)


def test_pruning_config_keys():
    cfg = yaml.safe_load(open(CONFIGS / "pruning_config.yaml"))
    for k in ("method", "target_ratio", "pareto_ratios"):
        assert k in cfg


def test_lora_config_keys():
    cfg = yaml.safe_load(open(CONFIGS / "lora_sahel_config.yaml"))
    assert cfg["rank"] == 8
    assert cfg["ram_budget_gb"] <= 4.0
