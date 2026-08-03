"""EC4A — Compressed AIFS for edge weather forecasting in Africa."""

__version__ = "0.1.0"

from ._backend import (  # noqa: F401
    load_aifs,
    load_config,
    discover_modules,
    suggest_lora_targets,
    write_module_map,
)
