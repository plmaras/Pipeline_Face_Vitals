"""Config loading: defaults, YAML sync, strictness."""

from __future__ import annotations

from pathlib import Path

import pytest

from facevitals.core.config import ConfigError, FaceVitalsConfig, config_hash, load_config

DEFAULT_YAML = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def test_default_yaml_matches_dataclass_defaults() -> None:
    # If this fails, someone changed a default in one place but not the other.
    assert load_config(DEFAULT_YAML) == FaceVitalsConfig()


def test_overrides_and_type_conversion() -> None:
    cfg = load_config(None, {"synthetic": {"hr_bpm": 90, "jpeg_quality": 50}})
    assert cfg.synthetic.hr_bpm == 90.0 and isinstance(cfg.synthetic.hr_bpm, float)
    assert cfg.synthetic.jpeg_quality == 50


def test_unknown_key_is_an_error() -> None:
    with pytest.raises(ConfigError, match="unknown keys"):
        load_config(None, {"synthetic": {"hr_bmp": 90}})


def test_wrong_type_is_an_error() -> None:
    with pytest.raises(ConfigError, match="config.synthetic.width"):
        load_config(None, {"synthetic": {"width": "wide"}})
    with pytest.raises(ConfigError):
        load_config(None, {"synthetic": {"hr_bpm": True}})


def test_validation_runs() -> None:
    with pytest.raises(ConfigError, match="hr_bpm"):
        load_config(None, {"synthetic": {"hr_bpm": 500}})


def test_config_hash_is_stable_and_sensitive() -> None:
    a, b = FaceVitalsConfig(), load_config(DEFAULT_YAML)
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(load_config(None, {"synthetic": {"seed": 1}}))
