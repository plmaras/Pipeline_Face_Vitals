"""Time synchronisation between rPPG and the reference waveform.

Stage: eval (R2). Hard rule 5: ONE offset per recording, never per window.

    1. Stitch the per-window fused pulses into one continuous signal
       (Hann-weighted overlap-add of standardised windows).
    2. Cross-correlate with the band-passed reference on the same grid and take
       the lag with the largest |correlation| within +-max_lag_sec.

Convention: ``offset_sec`` is how much the reference LAGS the video. A video
window [a, b] is compared with the reference window [a + offset, b + offset].

Caveat: a pulse is nearly periodic, so lags one beat apart correlate almost as
well. For per-window HR comparison this does not matter (HR changes slowly);
keep ``max_lag_sec`` small (default 2 s) when the dataset is known to be
roughly synchronised.
"""

from __future__ import annotations

import numpy as np

from facevitals.eval.datasets.base import ReferenceWaveform
from facevitals.eval.reference import uniform_waveform
from facevitals.signals.bandpass import bandpass


def stitch_pulse(
    windows: list[tuple[np.ndarray, np.ndarray]], fs_hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Overlap-add windows given as (t_sec (T,), pulse (T,)) onto one grid."""
    if not windows:
        return np.empty(0), np.empty(0)
    t0 = min(t[0] for t, _ in windows)
    t1 = max(t[-1] for t, _ in windows)
    grid = t0 + np.arange(int(round((t1 - t0) * fs_hz)) + 1) / fs_hz
    acc, wsum = np.zeros_like(grid), np.zeros_like(grid)
    for t, p in windows:
        idx = np.clip(np.round((t - t0) * fs_hz).astype(int), 0, grid.size - 1)
        std = p.std()
        if std <= 0:
            continue
        w = np.hanning(p.size)
        acc[idx] += w * (p - p.mean()) / std
        wsum[idx] += w
    pulse = np.divide(acc, wsum, out=np.zeros_like(acc), where=wsum > 1e-9)
    return grid, pulse


def estimate_offset(
    t_pulse: np.ndarray,
    pulse: np.ndarray,
    ref: ReferenceWaveform,
    fs_hz: float,
    max_lag_sec: float,
    band_hz: tuple[float, float] = (0.7, 3.5),
) -> tuple[float, float]:
    """Returns (offset_sec, peak |correlation|). Offset 0 if there is too little overlap."""
    t_ref, v_ref = uniform_waveform(ref, fs_hz)
    v_ref = bandpass(v_ref, fs_hz, *band_hz)
    ref_on_grid = np.interp(t_pulse, t_ref, v_ref, left=np.nan, right=np.nan)
    max_lag = int(round(max_lag_sec * fs_hz))
    best_lag, best_corr = 0, 0.0
    for lag in range(-max_lag, max_lag + 1):
        a, b = _shifted(pulse, ref_on_grid, lag)
        ok = np.isfinite(b) & (a != 0)
        if ok.sum() < 3 * fs_hz:
            continue
        r = np.corrcoef(a[ok], b[ok])[0, 1]
        if np.isfinite(r) and abs(r) > abs(best_corr):
            best_lag, best_corr = lag, r
    return best_lag / fs_hz, abs(best_corr)


def _shifted(a: np.ndarray, b: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Pair a[t] with b[t + lag]."""
    if lag >= 0:
        return a[: a.size - lag], b[lag:]
    return a[-lag:], b[: b.size + lag]
