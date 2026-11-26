"""From per-frame ROI colours to clean, uniformly sampled traces.

    buffer.add(t_sec, roi_samples)               # every frame
    window = buffer.window(t_end, window_sec, cfg) # every hop: {roi: (T, 3) RGB} on a uniform grid
    rel = condition(window.traces[roi], cfg)       # detrend + band-pass -> relative colour changes

Uniform resampling: frames arrive at irregular times, but spectra need equal
spacing. We interpolate linearly using the real timestamps. Short gaps are
filled; gaps longer than ``max_gap_sec`` make that ROI unusable in the window
(we do not invent data).

Detrending ("ratio"): r(t) = x(t) / trend(t) - 1. The pulse changes the
*fraction* of reflected light, so dividing by the slow trend removes
brightness and slow drifts and leaves relative changes (~0.1-1 %). This is the
normalisation that CHROM and POS need, so pulse.py works on these traces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.signal import butter, sosfiltfilt
from scipy.sparse.linalg import spsolve

from facevitals.roi import RoiSample


@dataclass
class TraceWindow:
    t_sec: np.ndarray  # (T,) uniform grid
    traces: dict[str, np.ndarray] = field(default_factory=dict)  # roi -> (T, 3) RGB
    pixels: dict[str, float] = field(default_factory=dict)  # roi -> mean skin pixel count
    dropped: dict[str, str] = field(default_factory=dict)  # roi -> why it was not used


class TraceBuffer:
    """Stores (time, ROI samples) for every frame since the last reset."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.t: list[float] = []
        self.samples: list[dict[str, RoiSample]] = []

    def add(self, t_sec: float, samples: dict[str, RoiSample]) -> None:
        self.t.append(t_sec)
        self.samples.append(samples)

    @property
    def duration_sec(self) -> float:
        return self.t[-1] - self.t[0] if self.t else 0.0

    def window(self, t_end: float, window_sec: float, cfg: SimpleNamespace) -> TraceWindow:
        n = int(round(window_sec * cfg.fs_hz))
        grid = t_end - (n - 1 - np.arange(n)) / cfg.fs_hz  # n points ending exactly at t_end
        out = TraceWindow(grid)
        t = np.asarray(self.t)
        in_range = (t >= grid[0] - cfg.max_gap_sec) & (t <= t_end)
        idx = np.flatnonzero(in_range)
        names = self.samples[-1].keys() if self.samples else []
        for name in names:
            valid = np.array([self.samples[i][name].valid for i in idx])
            if valid.size == 0 or 1 - valid.mean() > cfg.max_invalid_fraction:
                out.dropped[name] = "too often invalid (occluded / no skin)"
                continue
            rgb = np.array([self.samples[i][name].mean_rgb for i in idx])
            values, reason = resample(t[idx][valid], rgb[valid], grid, cfg.max_gap_sec)
            if values is None:
                out.dropped[name] = reason
                continue
            out.traces[name] = values
            out.pixels[name] = float(np.mean([self.samples[i][name].n_pixels for i in idx[valid]]))
        return out


def resample(
    t_sec: np.ndarray, values: np.ndarray, grid: np.ndarray, max_gap_sec: float
) -> tuple[np.ndarray | None, str]:
    """Linear interpolation of (t_sec (N,), values (N, C)) onto grid (T,).
    Returns (None, reason) if the samples do not cover the grid or a gap is too long."""
    if len(t_sec) < 2:
        return None, "fewer than 2 samples"
    edge = 0.1  # s; allowed distance between the grid ends and the first/last sample
    if grid[0] < t_sec[0] - edge or grid[-1] > t_sec[-1] + edge:
        return None, "samples do not cover the window"
    right = np.clip(np.searchsorted(t_sec, grid), 1, len(t_sec) - 1)
    longest_gap = (t_sec[right] - t_sec[right - 1]).max()
    if longest_gap > max_gap_sec:
        return None, f"gap of {longest_gap:.2f} s"
    return np.column_stack([np.interp(grid, t_sec, values[:, c]) for c in range(values.shape[1])]), ""


def condition(rgb: np.ndarray, cfg: SimpleNamespace) -> np.ndarray:
    """(T, 3) raw RGB means -> (T, 3) relative, band-limited colour changes."""
    return bandpass(ratio_detrend(rgb, cfg.fs_hz, cfg.trend_cutoff_hz), cfg.fs_hz,
                    cfg.band_hz, cfg.filter_order)  # fmt: skip


def ratio_detrend(x: np.ndarray, fs_hz: float, cutoff_hz: float) -> np.ndarray:
    """x / trend - 1, trend by smoothness priors (Tarvainen et al. 2002):
        trend = (I + lam^2 D2'D2)^-1 x,  D2 = second differences.
    Removing that trend is a high-pass filter whose -3 dB point is at
    lam = 1 / (2 - 2 cos(2 pi f_c / fs)), so the setting is the cutoff in Hz."""
    lam = 1.0 / (2.0 - 2.0 * np.cos(2 * np.pi * cutoff_hz / fs_hz))
    n = len(x)
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    trend = spsolve((sparse.identity(n) + lam**2 * (d2.T @ d2)).tocsc(), x).reshape(x.shape)
    return x / trend - 1.0


def bandpass(x: np.ndarray, fs_hz: float, band_hz=(0.7, 3.5), order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth band-pass (no delay), along axis 0."""
    sos = butter(order, list(band_hz), btype="bandpass", fs=fs_hz, output="sos")
    return sosfiltfilt(sos, x, axis=0)
