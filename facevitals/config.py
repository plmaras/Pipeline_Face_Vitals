"""Settings: configs/default.yaml, optionally overridden by your own YAML file.

    cfg = load_config()                              # defaults
    cfg = load_config("my.yaml")                     # defaults + my.yaml
    cfg = load_config(overrides={"pulse": {"methods": ["pos"]}})
    cfg.signals.fs_hz                                # attribute access

A key that does not exist in default.yaml is an error, so a typo never
silently falls back to the default.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> SimpleNamespace:
    data = _read_yaml(DEFAULT_CONFIG)
    if path is not None:
        data = merge(data, _read_yaml(path))
    if overrides:
        data = merge(data, overrides)
    cfg = to_namespace(data)
    cfg._raw = data  # plain-dict copy, used for the config hash
    return cfg


def merge(base: dict, extra: dict, where: str = "config") -> dict:
    """Return ``base`` updated with ``extra``; unknown keys raise KeyError."""
    out = copy.deepcopy(base)
    for key, value in extra.items():
        if key not in out:
            raise KeyError(f"Unknown setting '{where}.{key}'. Allowed: {sorted(out)}")
        if isinstance(value, dict) and isinstance(out[key], dict):
            out[key] = merge(out[key], value, f"{where}.{key}")
        else:
            out[key] = value
    return out


def to_namespace(data: Any) -> Any:
    if isinstance(data, dict):
        return SimpleNamespace(**{k: to_namespace(v) for k, v in data.items()})
    return data


def config_hash(cfg: SimpleNamespace) -> str:
    """Short hash of the settings; reports are stamped with it."""
    blob = json.dumps(cfg._raw, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def _read_yaml(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}
