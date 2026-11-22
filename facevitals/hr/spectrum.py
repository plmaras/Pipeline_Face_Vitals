"""Power spectrum and peak picking.

Stage: 8 (HR estimation); also used by stage 7 (SNR).
Inputs: (T,) pulse signal. Outputs: frequencies, power, interpolated peak.

Welch's method averages periodograms of overlapping segments: lower variance
than one periodogram, at the cost of resolution. Zero-padding (``nfft_min``)
only interpolates the spectrum on a finer grid; true resolution is
~1 / segment length. Parabolic interpolation of the peak's three bins
recovers sub-bin accuracy (e.g. 10 s window: bins 6 BPM apart without it).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import welch


def welch_spectrum(
    x: np.ndarray, fs_hz: float, segment_sec: float, overlap: float, nfft_min: int
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (freqs_hz (F,), power (F,)). Segment is clipped to the signal length."""
    nperseg = min(x.shape[0], max(8, int(round(segment_sec * fs_hz))))
    nfft = max(nfft_min, int(2 ** np.ceil(np.log2(nperseg))))
    freqs, power = welch(
        x - x.mean(),
        fs=fs_hz,
        window="hann",
        nperseg=nperseg,
        noverlap=int(overlap * nperseg),
        nfft=nfft,
        detrend=False,
    )
    return freqs, power


def peak_in_band(
    freqs_hz: np.ndarray, power: np.ndarray, band_hz: tuple[float, float]
) -> tuple[float, float]:
    """Highest peak inside ``band_hz`` with parabolic interpolation.

    Returns (peak_hz, peak_power). Parabolic fit through the log-power of the
    peak bin and its two neighbours (Gaussian-shaped peak assumption).
    """
    idx_band = np.flatnonzero((freqs_hz >= band_hz[0]) & (freqs_hz <= band_hz[1]))
    if idx_band.size == 0:
        raise ValueError(f"No spectrum bins inside {band_hz} Hz")
    k = int(idx_band[np.argmax(power[idx_band])])
    if k == 0 or k == power.size - 1:
        return float(freqs_hz[k]), float(power[k])
    a, b, c = np.log(np.maximum(power[k - 1 : k + 2], 1e-30))
    denom = a - 2 * b + c
    offset = 0.5 * (a - c) / denom if denom < 0 else 0.0
    offset = float(np.clip(offset, -0.5, 0.5))
    df = freqs_hz[1] - freqs_hz[0]
    return float(freqs_hz[k] + offset * df), float(power[k])
