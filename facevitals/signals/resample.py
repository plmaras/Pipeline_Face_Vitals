"""Resample irregularly timed samples onto a uniform time grid.

Stage: 5 (traces). Constraint: C4 (variable / low frame rate, dropped frames).

Why (design principle 4): frames arrive at irregular times (VFR phones, dropped
frames, low-bandwidth streams). Every spectral method and every deep model
assumes uniform sampling, so we interpolate onto a uniform grid using the REAL
timestamps. Short gaps are interpolated and *marked*; long gaps make the
signal unusable instead of silently inventing data.

Linear interpolation is used on purpose: it never overshoots (unlike cubic
splines across a gap), and at 30 fps the pulse (< 4 Hz) is heavily oversampled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class ResampleResult:
    values: np.ndarray  # (T, C) float64 on the grid (NaN if not ok)
    gap_mask: np.ndarray  # (T,) bool, True where the bracketing samples are > gap_mark_sec apart
    ok: bool
    reason: str = ""  # why not ok


def uniform_grid(t_end_sec: float, window_sec: float, fs_hz: float) -> np.ndarray:
    """Grid of round(window_sec * fs_hz) points ending exactly at t_end_sec."""
    n = int(round(window_sec * fs_hz))
    return t_end_sec - (n - 1 - np.arange(n)) / fs_hz


def resample_to_grid(
    t_sec: np.ndarray,
    values: np.ndarray,
    valid: np.ndarray,
    grid_t: np.ndarray,
    gap_mark_sec: float,
    max_gap_sec: float,
) -> ResampleResult:
    """Interpolate valid samples (t_sec (N,), values (N, C)) onto ``grid_t`` (T,).

    Fails (ok=False) if the valid samples do not cover the grid (no
    extrapolation beyond ``gap_mark_sec``) or if any gap is longer than ``max_gap_sec``.
    """
    n_grid, n_ch = grid_t.shape[0], values.shape[1]
    fail = np.full((n_grid, n_ch), np.nan), np.zeros(n_grid, bool)
    tv, vv = t_sec[valid], values[valid]
    if tv.shape[0] < 2:
        return ResampleResult(*fail, ok=False, reason="fewer than 2 valid samples")
    if grid_t[0] < tv[0] - gap_mark_sec or grid_t[-1] > tv[-1] + gap_mark_sec:
        return ResampleResult(*fail, ok=False, reason="samples do not cover the window")

    # Span between the valid samples that bracket each grid point.
    right = np.clip(np.searchsorted(tv, grid_t), 1, tv.shape[0] - 1)
    span = tv[right] - tv[right - 1]
    if span.max() > max_gap_sec:
        return ResampleResult(*fail, ok=False, reason=f"gap of {span.max():.2f} s")
    out = np.column_stack([np.interp(grid_t, tv, vv[:, c]) for c in range(n_ch)])
    return ResampleResult(out, span > gap_mark_sec, ok=True)
