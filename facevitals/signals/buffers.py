"""Ring buffer of per-frame ROI measurements.

Stage: 5 (traces).
Inputs: (t_sec, list[RoiMeasurement]) per frame. Outputs: per-ROI arrays for a
time range, used by ``traces.build_window``.

Why: windows overlap (10 s window, 1 s hop), so raw samples are kept for a
while and resampled per window. Responds to the subject manager's
BUFFER_RESET (hard rule 3) via ``reset()``.

Extension point (pass 3): ``truncate_after(t_sec)`` drops samples newer than
the last verified time when an identity switch is suspected.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from facevitals.core.types import RoiMeasurement


@dataclass(frozen=True, eq=False)
class RoiSeries:
    t_sec: np.ndarray  # (N,)
    rgb: np.ndarray  # (N, 3) RGB means (NaN where invalid)
    valid: np.ndarray  # (N,) bool
    n_pixels: np.ndarray  # (N,) int


class TraceBuffer:
    """Args:
    max_age_sec: samples older than (newest - max_age_sec) are dropped.
        None keeps everything (offline whole-clip analysis).
    """

    def __init__(self, max_age_sec: float | None) -> None:
        self.max_age_sec = max_age_sec
        self._t: deque[float] = deque()
        self._rows: deque[dict[str, RoiMeasurement]] = deque()

    def __len__(self) -> int:
        return len(self._t)

    @property
    def t_first(self) -> float | None:
        return self._t[0] if self._t else None

    def push(self, t_sec: float, measurements: list[RoiMeasurement]) -> None:
        if self._t and t_sec <= self._t[-1]:
            raise ValueError(f"Timestamps must increase: {t_sec} after {self._t[-1]}")
        self._t.append(t_sec)
        self._rows.append({m.key: m for m in measurements})
        if self.max_age_sec is not None:
            while self._t and self._t[0] < t_sec - self.max_age_sec:
                self._t.popleft()
                self._rows.popleft()

    def reset(self) -> None:
        self._t.clear()
        self._rows.clear()

    def truncate_after(self, t_sec: float) -> None:
        while self._t and self._t[-1] > t_sec:
            self._t.pop()
            self._rows.pop()

    def roi_keys(self) -> list[str]:
        keys: dict[str, None] = {}
        for row in self._rows:
            keys.update(dict.fromkeys(row))
        return list(keys)

    def series(self, key: str, t_from: float, t_to: float) -> RoiSeries:
        """Samples of one ROI with t_from <= t <= t_to."""
        t_list, rgb, valid, npx = [], [], [], []
        for t, row in zip(self._t, self._rows, strict=True):
            if t_from <= t <= t_to:
                m = row.get(key)
                t_list.append(t)
                rgb.append(m.mean_rgb if m is not None else np.full(3, np.nan))
                valid.append(bool(m is not None and m.valid))
                npx.append(m.n_pixels if m is not None else 0)
        return RoiSeries(
            np.asarray(t_list, dtype=np.float64),
            np.asarray(rgb, dtype=np.float64).reshape(-1, 3),
            np.asarray(valid, dtype=bool),
            np.asarray(npx, dtype=np.int64),
        )
