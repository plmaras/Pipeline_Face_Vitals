"""POS: Plane-Orthogonal-to-Skin (Wang, den Brinker, Stuijk & de Haan, IEEE TBME 2017).

Why it works: after temporal normalisation, intensity changes (brightness,
shading) move the RGB vector along the [1, 1, 1] direction. POS projects the
normalised RGB onto the plane orthogonal to [1, 1, 1]:

    S1 = G - B,     S2 = -2R + G + B          (projection P = [[0, 1, -1], [-2, 1, 1]])
    h  = S1 + (std(S1) / std(S2)) * S2        ("alpha tuning")

The pulse lies in that plane; the alpha tuning combines the two projections so
that remaining distortions cancel. Because P is orthogonal to [1, 1, 1],
projecting our relative traces (x / trend - 1) gives exactly the same result as
projecting the paper's C / mean(C).

As in the paper, the projection and alpha tuning are done on short overlapping
sub-windows (default 1.6 s, about one cardiac cycle at 40 BPM) and
overlap-added, so alpha can follow changes in lighting and motion.
"""

from __future__ import annotations

import numpy as np

from facevitals.core.registry import TRACE_EXTRACTORS
from facevitals.pulse.classical.base import TracePulseExtractor, check_rgb

_P = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])


@TRACE_EXTRACTORS.register("pos")
class PosExtractor(TracePulseExtractor):
    name = "pos"

    def __init__(self, subwindow_sec: float = 1.6) -> None:
        self.subwindow_sec = subwindow_sec

    def extract(self, rgb: np.ndarray, fs_hz: float) -> np.ndarray:
        check_rgb(rgb)
        c = rgb.astype(np.float64)
        n = c.shape[0]
        win = max(2, int(round(self.subwindow_sec * fs_hz)))
        if win >= n:
            return _pos_block(c)
        h = np.zeros(n)
        for start in range(n - win + 1):
            h[start : start + win] += _pos_block(c[start : start + win])
        return h


def _pos_block(c: np.ndarray) -> np.ndarray:
    """POS on one sub-window; returns a zero-mean pulse segment."""
    c = c - c.mean(axis=0)
    s = c @ _P.T  # (win, 2)
    std2 = s[:, 1].std()
    alpha = s[:, 0].std() / std2 if std2 > 0 else 0.0
    h = s[:, 0] + alpha * s[:, 1]
    return h - h.mean()
