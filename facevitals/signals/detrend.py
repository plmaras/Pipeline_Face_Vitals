"""Detrending and normalisation of RGB traces.

Stage: 6 (conditioning). Constraint: C1.
Inputs: (T, C) raw mean-RGB traces. Outputs: (T, C) relative (AC/DC) traces.

Why "ratio" detrending:
    The pulse modulates the *fraction* of reflected light, so its absolute size
    scales with brightness. Dividing each channel by its slowly varying trend
    removes brightness (DC) and slow drifts (auto-exposure, slow head motion)
    and makes channels comparable:  r_c(t) = x_c(t) / trend_c(t) - 1.
    This is the temporal normalisation that CHROM and POS need (their C / mean(C)
    step); because it happens here, the classical extractors receive zero-mean
    relative traces directly (see docs/DESIGN_NOTES.md D1.4).

Trend estimator: smoothness priors (Tarvainen et al., 2002):
    trend = (I + lam^2 D2^T D2)^-1 x
    D2 = second-difference matrix. As a high-pass filter its -3 dB cutoff is at
    lam = 1 / (2 - 2 cos(2 pi f_c / fs)), so the config gives the cutoff in Hz
    (independent of fs) and we compute lam here.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def smoothness_priors_lambda(cutoff_hz: float, fs_hz: float) -> float:
    """lam giving a -3 dB high-pass cutoff at ``cutoff_hz`` for sampling rate ``fs_hz``."""
    if not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError(f"cutoff_hz must be in (0, fs/2), got {cutoff_hz}")
    return 1.0 / (2.0 - 2.0 * np.cos(2 * np.pi * cutoff_hz / fs_hz))


def smoothness_priors_trend(x: np.ndarray, lam: float) -> np.ndarray:
    """Trend of each column of x (T, C) by smoothness priors."""
    n = x.shape[0]
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    a = (sparse.identity(n) + lam**2 * (d2.T @ d2)).tocsc()
    trend = spsolve(a, x)
    return trend.reshape(x.shape)


def ratio_detrend(x: np.ndarray, fs_hz: float, trend_cutoff_hz: float) -> np.ndarray:
    """(T, C) positive intensities -> (T, C) relative variation x / trend - 1."""
    trend = smoothness_priors_trend(
        x.astype(np.float64), smoothness_priors_lambda(trend_cutoff_hz, fs_hz)
    )
    if np.any(trend <= 1e-6):
        raise ValueError("ratio_detrend: trend is ~0 (black ROI?); cannot normalise")
    return x / trend - 1.0
