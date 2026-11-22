"""Spectral SNR of a pulse candidate.

Stage: 7 (pulse scoring).

    SNR = 10 log10( P(peak +- d) + P(2 peak +- d)  /  P(rest of band) )

(de Haan & Jeanne 2013 use the same idea with the reference HR; here the
peak is the candidate's own strongest in-band peak, since no reference exists
at run time). A clean pulse puts most power at its fundamental and first
harmonic -> high SNR. Pure noise spreads power over the band -> about
10 log10(2 * 2d / (band width)) dB, e.g. -8 dB for d = 0.1 Hz, band 0.7-3.5 Hz.
"""

from __future__ import annotations

import numpy as np

from facevitals.hr.spectrum import peak_in_band


def spectral_snr_db(
    freqs_hz: np.ndarray,
    power: np.ndarray,
    band_hz: tuple[float, float],
    delta_hz: float,
) -> tuple[float, float]:
    """Returns (snr_db, peak_hz)."""
    peak_hz, _ = peak_in_band(freqs_hz, power, band_hz)
    in_band = (freqs_hz >= band_hz[0]) & (freqs_hz <= band_hz[1])
    signal = (np.abs(freqs_hz - peak_hz) <= delta_hz) | (np.abs(freqs_hz - 2 * peak_hz) <= delta_hz)
    p_signal = power[in_band & signal].sum()
    p_noise = power[in_band & ~signal].sum()
    if p_noise <= 0:
        return (np.inf if p_signal > 0 else -np.inf), peak_hz
    if p_signal <= 0:
        return -np.inf, peak_hz
    return float(10 * np.log10(p_signal / p_noise)), peak_hz
