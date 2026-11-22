"""HR estimator: fused pulse -> HR (BPM) + confidence.

Stage: 8. Constraint: C4.
Inputs: fused pulse (T,), its spectrum and SNR, number of valid ROIs.
Outputs: ``HrEstimate``.

Pass 1 is stateless: HR = Welch peak (parabolic interpolation) of the fused
pulse. ``update()`` already takes the spectrum and SNR so that pass 2 can add
the harmonic check (f/2, 2f against the previous estimate), a 1-D Kalman filter
with R ~ 1/SNR, and a plausibility cap, inside this class only.
"""

from __future__ import annotations

import numpy as np

from facevitals.core.config import HrConfig
from facevitals.core.types import HrEstimate, StatusFlag
from facevitals.hr.confidence import hr_confidence
from facevitals.hr.spectrum import peak_in_band


class HrEstimator:
    def __init__(self, cfg: HrConfig, band_hz: tuple[float, float]) -> None:
        self.cfg = cfg
        self.band_hz = band_hz

    def update(
        self, freqs_hz: np.ndarray, power: np.ndarray, snr_db: float, n_valid_rois: int
    ) -> HrEstimate:
        peak_hz, _ = peak_in_band(freqs_hz, power, self.band_hz)
        conf = hr_confidence(
            snr_db,
            n_valid_rois,
            self.cfg.conf_snr_mid_db,
            self.cfg.conf_snr_scale_db,
            self.cfg.conf_rois_full,
        )
        if conf < self.cfg.min_confidence:
            return HrEstimate(None, conf, None, (StatusFlag.NO_SIGNAL,))
        return HrEstimate(60.0 * peak_hz, conf, None, (StatusFlag.OK,))

    def reset(self) -> None:
        """Called on BUFFER_RESET. Stateless in pass 1; pass 2 resets the Kalman state."""
