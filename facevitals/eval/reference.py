"""Reference heart rate from a PPG / ECG waveform, per window.

Stage: eval (R2), waveform mode.

Method: band-pass the waveform, detect one peak per beat, and for each
prediction window compute HR = 60 / mean(inter-beat interval) over the beat
pairs that lie fully inside the SAME window as the prediction (Section 6:
reference over the same windows). Beats are detected once per recording.

PPG: peaks of the band-passed pulse wave (systolic peaks).
ECG: R peaks of the 5-30 Hz band-passed ECG (QRS energy band).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks

from facevitals.eval.datasets.base import ReferenceWaveform
from facevitals.signals.bandpass import bandpass


@dataclass(frozen=True)
class BeatDetectionConfig:
    resample_hz: float = 100.0  # waveform resampled to this uniform rate first, Hz
    ppg_band_hz: tuple[float, float] = (0.7, 3.5)  # PPG band-pass, Hz
    ecg_band_hz: tuple[float, float] = (5.0, 30.0)  # ECG band-pass (QRS), Hz
    max_bpm: float = 210.0  # minimum peak spacing = 60 / max_bpm seconds
    min_bpm: float = 40.0  # longer intervals are treated as missed beats and ignored
    prominence_std: float = 0.3  # peak prominence threshold, in units of the signal std
    min_beats: int = 3  # fewer beats in a window -> no reference HR for that window


def uniform_waveform(ref: ReferenceWaveform, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
    """Resample the (possibly irregular) waveform onto a uniform grid."""
    order = np.argsort(ref.t_sec)
    t, v = ref.t_sec[order], ref.values[order]
    keep = np.concatenate([[True], np.diff(t) > 0])  # drop duplicate timestamps
    t, v = t[keep], v[keep]
    grid = np.arange(t[0], t[-1], 1.0 / fs_hz)
    return grid, np.interp(grid, t, v)


def detect_beats(ref: ReferenceWaveform, cfg: BeatDetectionConfig) -> np.ndarray:
    """Beat times (s) for the whole recording."""
    t, v = uniform_waveform(ref, cfg.resample_hz)
    lo, hi = cfg.ppg_band_hz if ref.kind == "PPG" else cfg.ecg_band_hz
    x = bandpass(v, cfg.resample_hz, lo, min(hi, 0.45 * cfg.resample_hz))
    if ref.kind == "ECG":
        x = np.abs(x)  # R peaks may be inverted depending on lead placement
    distance = max(1, int(cfg.resample_hz * 60.0 / cfg.max_bpm))
    peaks, _ = find_peaks(x, distance=distance, prominence=cfg.prominence_std * x.std())
    return t[peaks]


def window_reference_hr(
    beat_times: np.ndarray, t_start: float, t_end: float, cfg: BeatDetectionConfig
) -> float | None:
    """HR (BPM) from beats inside [t_start, t_end]; None if too few plausible beats."""
    beats = beat_times[(beat_times >= t_start) & (beat_times <= t_end)]
    if beats.size < cfg.min_beats:
        return None
    ibi = np.diff(beats)
    ibi = ibi[(ibi >= 60.0 / cfg.max_bpm) & (ibi <= 60.0 / cfg.min_bpm)]
    if ibi.size < cfg.min_beats - 1:
        return None
    return float(60.0 / ibi.mean())
