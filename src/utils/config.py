"""Load YAML config files into simple namespaces."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml


def load_yaml(path: str | Path) -> SimpleNamespace:
    with open(path) as f:
        data = yaml.safe_load(f)
    return _to_namespace(data)


def _to_namespace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(i) for i in obj]
    return obj


def load_all_configs(config_dir: str | Path = "configs") -> SimpleNamespace:
    d = Path(config_dir)
    return SimpleNamespace(
        model=load_yaml(d / "model_config.yaml"),
        lora=load_yaml(d / "lora_config.yaml"),
        training=load_yaml(d / "training_config.yaml"),
    )
