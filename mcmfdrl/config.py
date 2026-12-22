"""Configuration loading.

All hyperparameters live in ``config/default.yaml``; nothing is hardcoded in
the algorithm modules (see AGENTS.md).  Deployment-specific overrides go in a
separate file and are merged on top of the defaults.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

__all__ = ["DEFAULT_CONFIG_PATH", "load_config", "get_in", "set_in"]

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "config" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config, falling back to ``config/default.yaml``."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"config root must be a mapping: {config_path}")
    return data


def get_in(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    """Read ``dqn.gamma`` style keys without chained ``.get`` calls."""
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node


def set_in(config: dict[str, Any], dotted_key: str, value: Any) -> dict[str, Any]:
    """Return a copy of ``config`` with ``dotted_key`` set to ``value``."""
    out = copy.deepcopy(config)
    node = out
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value
    return out
