"""Agreement metrics between predicted and reference HR. Pure functions over arrays.

Stage: eval (R2). Required by the competition: MAE, RMSE, Pearson r and
Bland-Altman limits of agreement (bland_altman.py). Extras: MAPE and the
percentage of estimates within a clinical tolerance.

Tolerance: default "within 5 BPM or 10 %, whichever is greater", which is how
ANSI/AAMI EC13 is commonly summarised. The team must verify the exact
wording before quoting it (values come from config).
"""

from __future__ import annotations

import numpy as np


def _pairs(pred: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    if pred.shape != ref.shape:
        raise ValueError(f"pred and ref differ in shape: {pred.shape} vs {ref.shape}")
    ok = np.isfinite(pred) & np.isfinite(ref)
    return pred[ok], ref[ok]


def mae(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = _pairs(pred, ref)
    return float(np.mean(np.abs(p - r))) if p.size else float("nan")


def rmse(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = _pairs(pred, ref)
    return float(np.sqrt(np.mean((p - r) ** 2))) if p.size else float("nan")


def mape(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = _pairs(pred, ref)
    return float(100 * np.mean(np.abs(p - r) / r)) if p.size else float("nan")


def pearson_r(pred: np.ndarray, ref: np.ndarray) -> float:
    p, r = _pairs(pred, ref)
    if p.size < 3 or p.std() == 0 or r.std() == 0:
        return float("nan")
    return float(np.corrcoef(p, r)[0, 1])


def within_tolerance_pct(
    pred: np.ndarray, ref: np.ndarray, tol_bpm: float, tol_pct: float
) -> float:
    """% of pairs with |error| <= max(tol_bpm, tol_pct % of ref)."""
    p, r = _pairs(pred, ref)
    if not p.size:
        return float("nan")
    tol = np.maximum(tol_bpm, tol_pct / 100 * r)
    return float(100 * np.mean(np.abs(p - r) <= tol))


def summary(pred: np.ndarray, ref: np.ndarray, tol_bpm: float, tol_pct: float) -> dict[str, float]:
    """All metrics. ``coverage_pct`` = % of units with a reference that also got a prediction."""
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    has_ref = np.isfinite(ref)
    n_pairs = int((np.isfinite(pred) & has_ref).sum())
    return {
        "n": n_pairs,
        "coverage_pct": float(100 * n_pairs / has_ref.sum()) if has_ref.any() else float("nan"),
        "mae_bpm": mae(pred, ref),
        "rmse_bpm": rmse(pred, ref),
        "mape_pct": mape(pred, ref),
        "pearson_r": pearson_r(pred, ref),
        "within_tol_pct": within_tolerance_pct(pred, ref, tol_bpm, tol_pct),
    }
