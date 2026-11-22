"""Confidence of an HR estimate (pass-1 formula).

Stage: 8.

    conf = sigmoid((SNR_fused - mid) / scale) * min(1, n_valid_rois / rois_full)

* SNR term: 0.5 at ``mid`` dB, -> 1 for clean pulses, -> 0 for noise.
* ROI term: fewer usable skin regions (mask, occlusion, beard) -> less
  evidence -> lower confidence.

Pass 2 adds agreement between classical and deep branches and the Kalman
variance (formula documented in docs/DESIGN_NOTES.md).
"""

from __future__ import annotations

import numpy as np


def hr_confidence(
    snr_db: float, n_valid_rois: int, mid_db: float, scale_db: float, rois_full: int
) -> float:
    if not np.isfinite(snr_db):
        snr_term = 1.0 if snr_db > 0 else 0.0
    else:
        snr_term = 1.0 / (1.0 + np.exp(-(snr_db - mid_db) / scale_db))
    roi_term = min(1.0, n_valid_rois / rois_full) if rois_full > 0 else 1.0
    return float(np.clip(snr_term * roi_term, 0.0, 1.0))
