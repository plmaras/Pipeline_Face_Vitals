"""CHROM: chrominance-based rPPG (de Haan & Jeanne, IEEE TBME 2013).

Why it works: specular reflection (shine) and intensity changes affect R, G
and B in the same proportion as the light source, while the pulse changes them
in a skin-specific proportion. Two chrominance signals that cancel a "white"
specular component are built:

    X = 3 R - 2 G           Y = 1.5 R + G - 1.5 B
    S = X - alpha * Y,      alpha = std(X) / std(Y)

alpha tunes the combination so that the remaining distortion (common to X and
Y) cancels. Input traces are already normalised by their trend and band-passed
(stage 6), which replaces the paper's own normalisation + band-pass step.
We apply CHROM to the whole window (the paper uses 1.6 s overlap-add; with our
detrended input the window-level alpha works well and is simpler to debug).
"""

from __future__ import annotations

import numpy as np

from facevitals.core.registry import TRACE_EXTRACTORS
from facevitals.pulse.classical.base import TracePulseExtractor, check_rgb


@TRACE_EXTRACTORS.register("chrom")
class ChromExtractor(TracePulseExtractor):
    name = "chrom"

    def extract(self, rgb: np.ndarray, fs_hz: float) -> np.ndarray:
        check_rgb(rgb)
        r, g, b = (rgb[:, i].astype(np.float64) for i in range(3))
        x = 3.0 * r - 2.0 * g
        y = 1.5 * r + g - 1.5 * b
        std_y = y.std()
        alpha = x.std() / std_y if std_y > 0 else 0.0
        return x - alpha * y
