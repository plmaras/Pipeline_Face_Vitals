"""Evaluation configuration (configs/offline_eval.yaml).

Stage: eval. Dataset paths are NOT in this file: each dataset entry names keys
in ``configs/local_paths.yaml`` (git-ignored) through ``path_params``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from facevitals.core.config import build_dataclass
from facevitals.eval.reference import BeatDetectionConfig
from facevitals.regions.ita import DEFAULT_ITA_THRESHOLDS_DEG


@dataclass(frozen=True)
class DatasetEntry:
    name: str  # DATASETS registry name
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)  # loader keyword arguments
    # loader argument -> dotted key in local_paths.yaml, e.g. {root: datasets.ubfc_rppg}
    path_params: dict[str, str] = field(default_factory=dict)
    subgroup_columns: tuple[str, ...] = ()  # metadata columns to break metrics down by


@dataclass(frozen=True)
class EvalConfig:
    pipeline_config: str = "configs/default.yaml"
    pipeline_overrides: dict[str, Any] = field(default_factory=dict)
    paths_file: str = "configs/local_paths.yaml"
    output_dir: str = "outputs/eval"
    # Clinical tolerance: |error| <= max(tolerance_bpm, tolerance_pct % of reference).
    tolerance_bpm: float = 5.0
    tolerance_pct: float = 10.0
    beats: BeatDetectionConfig = field(default_factory=BeatDetectionConfig)
    sync_max_lag_sec: float = 2.0  # time-sync search range (+-), s
    ita_thresholds_deg: tuple[float, ...] = DEFAULT_ITA_THRESHOLDS_DEG
    # Lighting labels treated as "well lit" for subject-level ITA (Section 6.4 caveat).
    ita_well_lit_labels: tuple[str, ...] = ("bright", "unspecified")
    # Pre-specified acceptance tolerance for |MAE_stratum - MAE_all| (set BEFORE looking at
    # results). None = report the deviation without pass/fail.
    skin_tone_tolerance_bpm: float | None = None
    max_recordings: int | None = None  # per dataset, for quick runs; None = all
    datasets: list[DatasetEntry] = field(default_factory=list)


def load_eval_config(path: str | Path, overrides: dict | None = None) -> EvalConfig:
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    data.update(overrides or {})
    return build_dataclass(EvalConfig, data, "eval_config")


def load_local_paths(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def lookup_dotted(tree: dict[str, Any], dotted: str) -> Any | None:
    node: Any = tree
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node
