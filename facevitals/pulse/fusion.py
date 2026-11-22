"""SNR-weighted fusion of pulse candidates.

Stage: 7. Constraints: C2, C7 (an occluded/invalid ROI simply gets weight 0).

    w_j ~ max(SNR_j - floor, 0) * pose_weight_j * 1[valid_j],  normalised to sum 1

Before summing, each candidate is standardised (zero mean, unit std) and its
sign is aligned with the strongest candidate (highest weight): extractors
produce pulses with arbitrary polarity (e.g. GREEN is inverted relative to
POS), and summing opposite signs would cancel the pulse.

If every weight is ~0 there is no usable signal: ``fuse`` returns None and the
supervisor reports NO_SIGNAL instead of a number (design principle 2).
"""

from __future__ import annotations

import dataclasses

import numpy as np

from facevitals.core.types import PulseCandidate

_EPS = 1e-9


def fusion_weights(
    snr_db: np.ndarray, pose_weights: np.ndarray, valid: np.ndarray, floor_db: float
) -> np.ndarray:
    """Raw (unnormalised) fusion weights, shape (J,)."""
    snr = np.where(np.isfinite(snr_db), snr_db, -np.inf)
    return np.maximum(snr - floor_db, 0.0) * pose_weights * valid.astype(float)


def _standardise(x: np.ndarray) -> np.ndarray:
    std = x.std()
    return (x - x.mean()) / std if std > 0 else np.zeros_like(x)


def fuse(
    candidates: list[PulseCandidate], floor_db: float, pose_weights: np.ndarray | None = None
) -> tuple[np.ndarray | None, list[PulseCandidate]]:
    """Returns (fused signal or None, candidates with normalised weights filled in)."""
    if not candidates:
        return None, []
    snr = np.array([c.snr_db for c in candidates])
    pose = np.ones(len(candidates)) if pose_weights is None else pose_weights
    raw = fusion_weights(snr, pose, np.ones(len(candidates), bool), floor_db)
    total = raw.sum()
    weights = raw / total if total > _EPS else np.zeros_like(raw)
    scored = [
        dataclasses.replace(c, weight=float(w)) for c, w in zip(candidates, weights, strict=True)
    ]
    if total <= _EPS:
        return None, scored
    ref = _standardise(candidates[int(np.argmax(weights))].signal)
    fused = np.zeros_like(ref)
    for cand, w in zip(candidates, weights, strict=True):
        if w <= 0:
            continue
        s = _standardise(cand.signal)
        fused += w * (s if np.dot(s, ref) >= 0 else -s)
    return fused, scored
