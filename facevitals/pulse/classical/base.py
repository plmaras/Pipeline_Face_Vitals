"""Interface for trace-based (classical) pulse extractors.

Stage: 7 (pulse).
Input contract: CONDITIONED traces, i.e. (T, 3) float, RGB order, relative
variation r_c(t) = x_c / trend_c - 1 (zero mean, band-limited) as produced by
stage 6. Output: (T,) pulse signal (arbitrary scale; sign is aligned later in fusion).
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TracePulseExtractor(ABC):
    name: str = ""

    @abstractmethod
    def extract(self, rgb: np.ndarray, fs_hz: float) -> np.ndarray:
        """(T, 3) relative RGB traces -> (T,) pulse."""


def check_rgb(rgb: np.ndarray) -> None:
    if rgb.ndim != 2 or rgb.shape[1] != 3:
        raise ValueError(f"Expected (T, 3) RGB traces, got {rgb.shape}")
