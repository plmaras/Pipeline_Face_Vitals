"""Bland-Altman agreement analysis (Bland & Altman, Lancet 1986).

Stage: eval (R2). Required by the competition for every condition.

    d = pred - ref;  bias = mean(d);  limits of agreement = bias +- 1.96 * std(d)

The plot shows d against the mean of pred and ref, so you can see whether the
error depends on the HR level (e.g. underestimation at high HR).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from facevitals.eval.metrics import _pairs


def bland_altman_stats(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    p, r = _pairs(pred, ref)
    if p.size < 2:
        nan = float("nan")
        return {"ba_bias_bpm": nan, "ba_sd_bpm": nan, "ba_loa_low_bpm": nan, "ba_loa_high_bpm": nan}
    d = p - r
    bias, sd = float(d.mean()), float(d.std(ddof=1))
    return {
        "ba_bias_bpm": bias,
        "ba_sd_bpm": sd,
        "ba_loa_low_bpm": bias - 1.96 * sd,
        "ba_loa_high_bpm": bias + 1.96 * sd,
    }


def plot_bland_altman(pred: np.ndarray, ref: np.ndarray, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, r = _pairs(pred, ref)
    stats = bland_altman_stats(p, r)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter((p + r) / 2, p - r, s=10, alpha=0.6)
    for key, style in (("ba_bias_bpm", "-"), ("ba_loa_low_bpm", "--"), ("ba_loa_high_bpm", "--")):
        if np.isfinite(stats[key]):
            ax.axhline(stats[key], color="k", linestyle=style, linewidth=1)
            ax.annotate(f"{stats[key]:+.1f}", (1.0, stats[key]), xycoords=("axes fraction", "data"),
                        ha="right", va="bottom", fontsize=8)  # fmt: skip
    ax.set_xlabel("mean of rPPG and reference HR (BPM)")
    ax.set_ylabel("rPPG - reference (BPM)")
    ax.set_title(f"{title} (n={p.size})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
