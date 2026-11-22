"""Metrics per subgroup (skin tone, gender, age group, lighting, ...).

Stage: eval (R2, R3). Every subgroup table also reports the gap between the
best and worst group, because fairness across groups is a requirement (R3).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from facevitals.eval.bland_altman import bland_altman_stats
from facevitals.eval.metrics import summary


def subgroup_rows(
    rows: list[dict[str, Any]],
    group_col: str,
    pred_col: str,
    ref_col: str,
    tol_bpm: float,
    tol_pct: float,
) -> list[dict[str, Any]]:
    """One row per value of ``group_col``, with all metrics."""
    groups: dict[Any, list[dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault(r.get(group_col, "unknown"), []).append(r)
    out = []
    for value in sorted(groups, key=str):
        g = groups[value]
        pred = np.array([_num(r.get(pred_col)) for r in g])
        ref = np.array([_num(r.get(ref_col)) for r in g])
        out.append({
            "group_by": group_col, "group": value, "n_subjects": len({r["subject_id"] for r in g}),
            **summary(pred, ref, tol_bpm, tol_pct), **bland_altman_stats(pred, ref),
        })  # fmt: skip
    return out


def best_worst_gap(group_rows: list[dict[str, Any]], metric: str = "mae_bpm") -> float:
    vals = [r[metric] for r in group_rows if np.isfinite(r[metric])]
    return float(max(vals) - min(vals)) if len(vals) >= 2 else float("nan")


def _num(x: Any) -> float:
    return float(x) if x is not None else float("nan")
