"""Per-stage debug dumps (``--debug-dump DIR``).

Stage: all (observability, design principle 6).
Inputs: arrays and small summary dicts from any stage.
Outputs, on disk:
    DIR/<stage>/<key>.npz          arrays (e.g. one file per window)
    DIR/<stage>/summary.jsonl      one JSON object per call to ``summary()``
    DIR/run.json                   run metadata (config, config hash, input)

Why it exists:
    When HR is wrong we must be able to see which stage caused it. Every stage
    writes its intermediate outputs through this one object. When dumping is
    disabled, every method is a cheap no-op, so stages can call it unconditionally.

Example:
    dumper = DebugDumper("dumps/run1")
    dumper.arrays("capture", "timestamps", t_sec=t, luminance=lum)
    dumper.summary("capture", {"n_frames": 600, "mean_fps": 29.97})
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from facevitals.core.log import STAGE_LOGGERS, get_logger

_log = get_logger("debug")


class DebugDumper:
    """Writes per-stage dumps under one directory. ``None`` directory = disabled."""

    def __init__(self, root: str | Path | None) -> None:
        self.root = Path(root) if root is not None else None
        if self.root is not None:
            self.root.mkdir(parents=True, exist_ok=True)
            _log.info("Debug dumps enabled: %s", self.root)

    @property
    def enabled(self) -> bool:
        return self.root is not None

    def arrays(self, stage: str, key: str, **arrays: np.ndarray) -> None:
        """Save named arrays to DIR/<stage>/<key>.npz (compressed)."""
        if self.root is None:
            return
        np.savez_compressed(self._stage_dir(stage) / f"{key}.npz", **arrays)

    def summary(self, stage: str, record: dict[str, Any]) -> None:
        """Append one JSON object to DIR/<stage>/summary.jsonl."""
        if self.root is None:
            return
        with open(self._stage_dir(stage) / "summary.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=_json_default) + "\n")

    def run_metadata(self, metadata: dict[str, Any]) -> None:
        """Write DIR/run.json (overwrites)."""
        if self.root is None:
            return
        with open(self.root / "run.json", "w", encoding="utf-8") as fh:
            json.dump(metadata, fh, indent=2, default=_json_default)

    def _stage_dir(self, stage: str) -> Path:
        if stage not in STAGE_LOGGERS:
            raise ValueError(f"Unknown stage '{stage}'. Known: {STAGE_LOGGERS}")
        assert self.root is not None
        path = self.root / stage
        path.mkdir(parents=True, exist_ok=True)
        return path


def _json_default(obj: Any) -> Any:
    """Make NumPy scalars/arrays and enums JSON-serialisable."""
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if hasattr(obj, "value"):  # Enum
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Not JSON serialisable: {type(obj).__name__}")
