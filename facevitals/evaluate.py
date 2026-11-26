"""Metrics and the evaluation report (Markdown + CSV + Bland-Altman plots).

Required by the competition for every condition: MAE, RMSE, Pearson r and
Bland-Altman limits of agreement. Extras: MAPE, % within tolerance, coverage.

Three estimates per video are compared with the device PR value:
    a  median of the 10 s window HRs
    b  one estimate over the whole video
    c  the last 10 s
We pick the primary one after seeing results.

coverage_pct = % of recordings that got an HR at all. A NO_SIGNAL result lowers
coverage; it does not count as an error in MAE.
"""

from __future__ import annotations

import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from facevitals.roi import ita_stratum

ESTIMATES = {"a_median": "hr_a_bpm", "b_whole": "hr_b_bpm", "c_last10s": "hr_c_bpm"}


# ---------------------------------------------------------------- metrics
def _pairs(pred, ref) -> tuple[np.ndarray, np.ndarray]:
    pred, ref = np.asarray(pred, float), np.asarray(ref, float)
    ok = np.isfinite(pred) & np.isfinite(ref)
    return pred[ok], ref[ok]


def metrics(pred, ref, tol_bpm: float = 5.0, tol_pct: float = 10.0) -> dict:
    """All agreement numbers for one set of (prediction, reference) pairs."""
    p, r = _pairs(pred, ref)
    has_ref = np.isfinite(np.asarray(ref, float))
    out = {"n": len(p),
           "coverage_pct": 100 * len(p) / has_ref.sum() if has_ref.any() else np.nan}  # fmt: skip
    if len(p) == 0:
        return out | {k: np.nan for k in ("mae", "rmse", "mape", "r", "bias", "loa_low",
                                          "loa_high", "within_tol_pct")}  # fmt: skip
    d = p - r
    sd = d.std(ddof=1) if len(d) > 1 else np.nan
    return out | {
        "mae": np.abs(d).mean(),
        "rmse": np.sqrt((d**2).mean()),
        "mape": 100 * np.mean(np.abs(d) / r),
        "r": np.corrcoef(p, r)[0, 1] if len(p) >= 3 and p.std() > 0 and r.std() > 0 else np.nan,
        "bias": d.mean(),  # Bland-Altman: mean difference
        "loa_low": d.mean() - 1.96 * sd,  # limits of agreement
        "loa_high": d.mean() + 1.96 * sd,
        "within_tol_pct": 100 * np.mean(np.abs(d) <= np.maximum(tol_bpm, tol_pct / 100 * r)),
    }


def bland_altman_plot(pred, ref, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, r = _pairs(pred, ref)
    m = metrics(p, r)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter((p + r) / 2, p - r, s=12, alpha=0.6)
    for key, style in (("bias", "-"), ("loa_low", "--"), ("loa_high", "--")):
        if np.isfinite(m[key]):
            ax.axhline(m[key], color="k", linestyle=style, linewidth=1)
    ax.set_xlabel("mean of rPPG and reference HR (BPM)")
    ax.set_ylabel("rPPG - reference (BPM)")
    ax.set_title(f"{title} (n={len(p)})")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- skin tone
def add_subject_ita(rows: list[dict], well_lit: list[str]) -> None:
    """Skin tone per SUBJECT from their well-lit recordings (ITA depends on lighting,
    so a dim recording must not decide the skin-tone group), copied to all their rows."""
    by_subject: dict[str, list[dict]] = {}
    for r in rows:
        by_subject.setdefault(r["subject_id"], []).append(r)
    for recs in by_subject.values():
        lit = [r["ita_deg"] for r in recs if r.get("ita_deg") is not None and r["lighting"] in well_lit]
        anyl = [r["ita_deg"] for r in recs if r.get("ita_deg") is not None]
        ita = float(np.median(lit or anyl)) if (lit or anyl) else None
        for r in recs:
            r["subject_ita_deg"] = ita
            r["ita_stratum"] = ita_stratum(ita)


# ---------------------------------------------------------------- report
def write_report(rows: list[dict], out_dir: Path, rcfg: SimpleNamespace, stamp: dict) -> Path:
    """rows: one dict per recording (incl. those without video / failed, see 'status')."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = [r for r in rows if r["status"] == "ok"]
    tol = (rcfg.tolerance_bpm, rcfg.tolerance_pct)

    overall, groups = [], []
    for label, col in ESTIMATES.items():
        pred, ref = _col(done, col), _col(done, "hr_ref_bpm")
        bland_altman_plot(pred, ref, out_dir / f"bland_altman_{label}.png", label)
        for subset, sel in (
            ("all", done),
            ("health_flag excluded", [r for r in done if not r["health_flag"]]),
        ):
            overall.append({"estimate": label, "subset": subset,
                            **metrics(_col(sel, col), _col(sel, "hr_ref_bpm"), *tol)})  # fmt: skip
        for g in rcfg.subgroups:
            for value in sorted({str(r.get(g)) for r in done}):
                sel = [r for r in done if str(r.get(g)) == value]
                groups.append({"estimate": label, "group_by": g, "group": value,
                               "subjects": len({r["subject_id"] for r in sel}),
                               **metrics(_col(sel, col), _col(sel, "hr_ref_bpm"), *tol)})  # fmt: skip

    skin = _skin_check(groups, overall, rcfg.skin_tone_tolerance_bpm)
    _write_csv(out_dir / "per_recording.csv", rows)
    _write_csv(out_dir / "summary.csv", overall)
    _write_csv(out_dir / "subgroups.csv", groups)
    md = _markdown(rows, overall, groups, skin, stamp, rcfg)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    return out_dir / "report.md"


def _skin_check(groups: list[dict], overall: list[dict], tol: float | None) -> list[dict]:
    """Competition condition 2: each skin-tone group's MAE vs the overall MAE."""
    mae_all = {o["estimate"]: o["mae"] for o in overall if o["subset"] == "all"}
    out = []
    for g in groups:
        if g["group_by"] == "ita_stratum":
            dev = abs(g["mae"] - mae_all[g["estimate"]])
            verdict = "tolerance not set" if tol is None else ("pass" if dev <= tol else "FAIL")
            out.append({"estimate": g["estimate"], "ita_group": g["group"], "n": g["n"],
                        "mae": g["mae"], "deviation": dev, "verdict": verdict})  # fmt: skip
    return out


def _markdown(rows, overall, groups, skin, stamp, rcfg) -> str:
    status = {s: sum(r["status"] == s for r in rows) for s in ("ok", "no_video", "failed")}
    cols = ["estimate", "subset", "n", "coverage_pct", "mae", "rmse", "r", "bias", "loa_low",
            "loa_high", "within_tol_pct"]  # fmt: skip
    gcols = ["estimate", "group", "n", "subjects", "coverage_pct", "mae", "rmse", "r"]
    n_subjects = len({r["subject_id"] for r in rows if r["status"] == "ok"})
    parts = [
        f"# FaceVitals evaluation: clinical dataset\n\n"
        f"- {stamp['date']} | git `{stamp['git']}` | settings `{stamp['config_hash']}` | "
        f"methods: {stamp['methods']}\n"
        f"- Recordings: {len(rows)} (evaluated {status['ok']}, no video {status['no_video']}, "
        f"failed {status['failed']}), subjects evaluated: {n_subjects}\n"
        f"- Estimates: a = median of 10 s windows, b = whole video, c = last 10 s. "
        f"Errors in BPM. Within tolerance = max({rcfg.tolerance_bpm} BPM, {rcfg.tolerance_pct} %).\n",
        "\n## Overall\n", _md_table(overall, cols),
        "\n## Skin tone (ITA groups, from each subject's well-lit recordings)\n",
        _md_table(skin, ["estimate", "ita_group", "n", "mae", "deviation", "verdict"]),
    ]  # fmt: skip
    for g in rcfg.subgroups:
        parts += [f"\n## By {g}\n", _md_table([x for x in groups if x["group_by"] == g], gcols)]
    errors = [r for r in rows if r["status"] == "failed"]
    parts += ["\n## Failed recordings\n", _md_table(errors, ["rec_id", "error"])]
    return "".join(parts)


def _col(rows: list[dict], key: str) -> np.ndarray:
    return np.array([np.nan if r.get(key) is None else float(r[key]) for r in rows])


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return "–" if not np.isfinite(v) else f"{v:.2f}"
    return "–" if v is None else str(v)


def _md_table(rows: list[dict], cols: list[str]) -> str:
    if not rows:
        return "_none_\n"
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: ("" if v is None else _fmt(v) if isinstance(v, float) else v)
                     for k, v in r.items()} for r in rows)  # fmt: skip
