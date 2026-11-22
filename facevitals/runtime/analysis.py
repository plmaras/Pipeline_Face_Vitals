"""Window analysis: stages 6-8 on one ``TraceWindow``.

Stage: 6 (conditioning) -> 7 (pulse + fusion) -> 8 (HR).
Inputs: ``WindowBuild`` (uniformly resampled traces). Outputs: ``WindowAnalysis``.

Why a separate class: the same analysis runs on the sliding 10 s windows
(online and offline) and on the whole clip (offline per-recording estimate),
so it must not depend on any per-frame state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from facevitals.core.config import FaceVitalsConfig
from facevitals.core.log import get_logger
from facevitals.core.registry import TRACE_EXTRACTORS
from facevitals.core.types import HrEstimate, PulseCandidate, StatusFlag
from facevitals.hr.estimator import HrEstimator
from facevitals.hr.spectrum import welch_spectrum
from facevitals.pulse.classical.base import TracePulseExtractor
from facevitals.pulse.fusion import fuse
from facevitals.pulse.snr import spectral_snr_db
from facevitals.signals.bandpass import bandpass
from facevitals.signals.conditioner import Conditioner
from facevitals.signals.traces import WindowBuild

_log = get_logger("pulse")

COMBINED_ROI = "combined"


@dataclass(frozen=True, eq=False)
class WindowAnalysis:
    build: WindowBuild
    conditioned: dict[str, np.ndarray] = field(default_factory=dict)  # key -> (T, 3)
    candidates: list[PulseCandidate] = field(default_factory=list)
    fused: np.ndarray | None = None  # (T,)
    freqs_hz: np.ndarray | None = None
    power: np.ndarray | None = None
    fused_snr_db: float | None = None
    hr: HrEstimate = HrEstimate(None, 0.0, None, (StatusFlag.NO_SIGNAL,))

    @property
    def kept_rois(self) -> set[str]:
        return set(self.build.window.traces)


class WindowAnalyzer:
    def __init__(self, cfg: FaceVitalsConfig) -> None:
        self.cfg = cfg
        self.conditioner = Conditioner(cfg.conditioning.steps)
        self.extractors: list[TracePulseExtractor] = [
            TRACE_EXTRACTORS.create(name) for name in cfg.pulse.classical
        ]
        self.hr_estimator = HrEstimator(cfg.hr, cfg.pulse.band_hz)

    def analyze(self, build: WindowBuild) -> WindowAnalysis:
        window = build.window
        if not window.traces:
            return WindowAnalysis(build)
        conditioned = self.conditioner.apply(window)
        inputs = dict(conditioned)
        if self.cfg.pulse.include_combined_roi and len(conditioned) >= 2:
            inputs[COMBINED_ROI] = combine_rois(conditioned, build.mean_pixels)
        candidates = [
            self._candidate(ext, key, rel, window.fs_hz)
            for key, rel in inputs.items()
            for ext in self.extractors
        ]
        fused, candidates = fuse(candidates, self.cfg.pulse.snr_floor_db)
        if fused is None:
            _log.debug("No candidate above the SNR floor")
            return WindowAnalysis(build, conditioned, candidates)
        freqs, power = self._spectrum(fused, window.fs_hz)
        snr_db, _ = spectral_snr_db(
            freqs, power, self.cfg.pulse.band_hz, self.cfg.pulse.snr_delta_hz
        )
        hr = self.hr_estimator.update(freqs, power, snr_db, n_valid_rois=len(conditioned))
        return WindowAnalysis(build, conditioned, candidates, fused, freqs, power, snr_db, hr)

    def _candidate(
        self, ext: TracePulseExtractor, roi: str, rel: np.ndarray, fs_hz: float
    ) -> PulseCandidate:
        # Re-band-limit: POS overlap-add and CHROM mixing can leak out-of-band energy.
        lo, hi = self.cfg.pulse.band_hz
        signal = bandpass(ext.extract(rel, fs_hz), fs_hz, lo, hi)
        freqs, power = self._spectrum(signal, fs_hz)
        snr_db, _ = spectral_snr_db(
            freqs, power, self.cfg.pulse.band_hz, self.cfg.pulse.snr_delta_hz
        )
        return PulseCandidate(signal.astype(np.float32), fs_hz, ext.name, roi, snr_db, 0.0)

    def _spectrum(self, x: np.ndarray, fs_hz: float) -> tuple[np.ndarray, np.ndarray]:
        h = self.cfg.hr
        return welch_spectrum(x, fs_hz, h.welch_segment_sec, h.welch_overlap, h.nfft_min)


def combine_rois(conditioned: dict[str, np.ndarray], mean_pixels: dict[str, float]) -> np.ndarray:
    """Pixel-count-weighted mean of relative traces: one big virtual ROI.

    Averaging more skin pixels reduces camera noise; relative traces from
    different ROIs are comparable because each is normalised by its own trend.
    """
    keys = list(conditioned)
    w = np.array([mean_pixels.get(k, 1.0) for k in keys], dtype=np.float64)
    w = w / w.sum()
    return np.tensordot(w, np.stack([conditioned[k] for k in keys]), axes=1)
