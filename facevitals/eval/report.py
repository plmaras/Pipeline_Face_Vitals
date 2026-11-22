"""Evaluation report: Markdown + CSV + plots, stamped with config hash and git commit.

Stage: eval (R2).

Output, per dataset, in <output_dir>/<run_stamp>/<dataset>/:
    report.md            human-readable summary (read this first)
    per_window.csv       waveform mode: one row per prediction window
    per_recording.csv    scalar mode: one row per recording
    status.csv           one row per recording: ok / missing_video / failed (+ reason)
    summary.csv          overall metrics (per estimate in scalar mode)
    subgroups.csv        metrics per subgroup, with best-worst gap
    bland_altman_*.png   one per estimate
    error_vs_ita.png     scalar mode: |error| against subject ITA

Not yet included (pass 2): bootstrap confidence intervals over subjects.
Privacy: rows contain anonymised IDs and subgroup labels only (no vitals, no
free text). Reports go to outputs/ (git-ignored).
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from facevitals.eval.bland_altman import bland_altman_stats, plot_bland_altman
from facevitals.eval.config import EvalConfig
from facevitals.eval.metrics import summary
from facevitals.eval.runner import DatasetResults
from facevitals.eval.subgroups import best_worst_gap, subgroup_rows

SCALAR_ESTIMATES = {
    "a_median_window": "est_a_median_bpm",
    "b_whole_clip": "est_b_whole_clip_bpm",
    "c_final_window": "est_c_final_window_bpm",
}
WAVEFORM_ESTIMATES = {"window": "hr_pred_bpm"}
REF_COL = "hr_ref_bpm"


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                               text=True, check=True).stdout.strip()  # fmt: skip
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_dataset_report(
    res: DatasetResults,
    out_dir: Path,
    ecfg: EvalConfig,
    subgroup_cols: tuple[str, ...],
    stamp: dict[str, str],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    estimates = SCALAR_ESTIMATES if res.mode == "scalar" else WAVEFORM_ESTIMATES
    write_csv(
        out_dir / ("per_recording.csv" if res.mode == "scalar" else "per_window.csv"), res.rows
    )
    write_csv(out_dir / "status.csv", res.status)

    summaries, groups = [], []
    for label, col in estimates.items():
        summaries.extend(_summaries(res.rows, label, col, ecfg))
        for gcol in subgroup_cols:
            g = subgroup_rows(res.rows, gcol, col, REF_COL, ecfg.tolerance_bpm, ecfg.tolerance_pct)
            gap = best_worst_gap(g)
            groups.extend({"estimate": label, **r, "best_worst_mae_gap_bpm": gap} for r in g)
        ba_path = out_dir / f"bland_altman_{label}.png"
        plot_bland_altman(
            _col(res.rows, col), _col(res.rows, REF_COL), ba_path, f"{res.name}: {label}"
        )
    write_csv(out_dir / "summary.csv", summaries)
    write_csv(out_dir / "subgroups.csv", groups)
    if res.mode == "scalar":
        _plot_error_vs_ita(res.rows, out_dir / "error_vs_ita.png")
    skin = _skin_tone_check(groups, summaries, ecfg)
    (out_dir / "report.md").write_text(
        _markdown(res, summaries, groups, skin, stamp, ecfg), encoding="utf-8"
    )
    return {"dataset": res.name, "summaries": summaries}


def _summaries(rows: list[dict], label: str, col: str, ecfg: EvalConfig) -> list[dict[str, Any]]:
    out = []
    subsets = {"all": rows}
    if rows and "health_flag" in rows[0]:
        subsets["health_flag_excluded"] = [r for r in rows if not r["health_flag"]]
        subsets["health_flag_only"] = [r for r in rows if r["health_flag"]]
    for name, subset in subsets.items():
        pred, ref = _col(subset, col), _col(subset, REF_COL)
        out.append({
            "estimate": label, "subset": name,
            "n_subjects": len({r["subject_id"] for r in subset}),
            **summary(pred, ref, ecfg.tolerance_bpm, ecfg.tolerance_pct),
            **bland_altman_stats(pred, ref),
        })  # fmt: skip
    return out


def _skin_tone_check(groups: list[dict], summaries: list[dict], ecfg: EvalConfig) -> list[dict]:
    """Per ITA stratum: |MAE_k - MAE_all| and pass/fail against the pre-set tolerance."""
    overall = {s["estimate"]: s["mae_bpm"] for s in summaries if s["subset"] == "all"}
    out = []
    for g in groups:
        if g["group_by"] != "ita_stratum":
            continue
        dev = abs(g["mae_bpm"] - overall[g["estimate"]])
        tol = ecfg.skin_tone_tolerance_bpm
        verdict = "n/a (tolerance not set)" if tol is None else ("pass" if dev <= tol else "FAIL")
        out.append({"estimate": g["estimate"], "stratum": g["group"], "n": g["n"],
                    "mae_bpm": g["mae_bpm"], "deviation_bpm": dev, "verdict": verdict})  # fmt: skip
    return out


# ---------------------------------------------------------------------- output helpers
def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: dict[str, None] = {}
    for r in rows:
        keys.update(dict.fromkeys(r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(keys))
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(v) for k, v in r.items()})


def _fmt(v: Any) -> Any:
    if isinstance(v, float):
        return "" if not np.isfinite(v) else round(v, 4)
    return "" if v is None else v


def _col(rows: list[dict], col: str) -> np.ndarray:
    return np.array([float(r[col]) if r.get(col) is not None else np.nan for r in rows])


def _md_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return "_none_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(_md(r.get(c))) for c in cols) + " |\n" for r in rows)
    return head + body


def _md(v: Any) -> str:
    if isinstance(v, float):
        return "–" if not np.isfinite(v) else f"{v:.2f}"
    return "–" if v is None else str(v)


def _markdown(
    res: DatasetResults, summaries: list, groups: list, skin: list, stamp: dict, ecfg: EvalConfig
) -> str:
    n_status = {
        s: sum(r["status"] == s for r in res.status) for s in ("ok", "missing_video", "failed")
    }
    lines = [
        f"# Evaluation: {res.name} ({res.mode} reference)\n",
        f"- Date: {stamp['date']}  \n- Git commit: `{stamp['git']}`  \n"
        f"- Pipeline config hash: `{stamp['config_hash']}`  \n- Methods: {stamp['methods']}\n",
        f"- Recordings: {len(res.status)} (ok {n_status['ok']}, missing video "
        f"{n_status['missing_video']}, failed {n_status['failed']}); "
        f"subjects: {len({r['subject_id'] for r in res.status})}\n",
        f"- Tolerance for 'within': max({ecfg.tolerance_bpm} BPM, {ecfg.tolerance_pct} %). "
        "Confidence intervals: not yet computed (bootstrap over subjects, pass 2).\n",
        "\n## Overall\n",
        _md_table(
            summaries,
            [
                "estimate",
                "subset",
                "n",
                "n_subjects",
                "coverage_pct",
                "mae_bpm",
                "rmse_bpm",
                "pearson_r",
                "ba_bias_bpm",
                "ba_loa_low_bpm",
                "ba_loa_high_bpm",
                "within_tol_pct",
            ],
        ),
        "\n`coverage_pct`: % of units with a reference that also received an HR "
        "(NO_SIGNAL / TARGET_LOST count against coverage, not against MAE).\n",
        "\n## Skin tone (ITA strata, subject-level ITA from well-lit recordings)\n",
        _md_table(skin, ["estimate", "stratum", "n", "mae_bpm", "deviation_bpm", "verdict"]),
        "\n## Subgroups\n",
    ]
    by_col: dict[str, list] = {}
    for g in groups:
        by_col.setdefault(g["group_by"], []).append(g)
    group_cols = ["estimate", "group", "n", "n_subjects", "coverage_pct", "mae_bpm", "rmse_bpm",
                  "pearson_r", "best_worst_mae_gap_bpm"]  # fmt: skip
    for gcol, g in by_col.items():
        lines += [f"\n### {gcol}\n", _md_table(g, group_cols)]
    failed = [r for r in res.status if r["status"] != "ok"]
    lines += ["\n## Recordings not evaluated\n", _md_table(failed, ["rec_id", "status", "reason"])]
    return "".join(lines)


def _plot_error_vs_ita(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ita = _col(rows, "subject_ita_deg")
    ref = _col(rows, REF_COL)
    for label, col in SCALAR_ESTIMATES.items():
        err = np.abs(_col(rows, col) - ref)
        ok = np.isfinite(err) & np.isfinite(ita)
        ax.scatter(ita[ok], err[ok], s=12, alpha=0.6, label=label)
    ax.set_xlabel("subject ITA (degrees; higher = lighter skin)")
    ax.set_ylabel("|HR error| (BPM)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
