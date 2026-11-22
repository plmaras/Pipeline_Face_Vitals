"""Zero-phase Butterworth band-pass filter.

Stage: 6 (conditioning) and pulse post-processing.
Inputs: (T,) or (T, C) signals. Outputs: same shape.

Why zero-phase (``sosfiltfilt``): we process whole windows, so a non-causal
filter inside a window is fine, and it does not delay the pulse relative to the
reference (important for the one-offset-per-recording time sync).
Second-order sections are numerically stable at low cutoff / fs ratios.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt


def bandpass(
    x: np.ndarray, fs_hz: float, low_hz: float = 0.7, high_hz: float = 3.5, order: int = 4
) -> np.ndarray:
    if not 0 < low_hz < high_hz < fs_hz / 2:
        raise ValueError(f"Need 0 < low < high < fs/2, got {low_hz}, {high_hz}, fs={fs_hz}")
    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, x, axis=0)
