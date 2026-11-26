"""Run the pipeline on every recording of our clinical dataset and write a report.

    python scripts/evaluate.py
    python scripts/evaluate.py --limit 3          # quick check on 3 videos

Paths come from configs/local_paths.yaml (not committed):
    metadata: /path/to/PatientDetails_Normal.xlsx
    videos:   /path/to/Test-Videos
Settings: configs/eval.yaml. Output: outputs/eval/<date>_<settings hash>/report.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import subprocess
from pathlib import Path

import yaml

from facevitals.config import REPO_ROOT, config_hash, load_config, to_namespace
from facevitals.dataset import load_recordings
from facevitals.evaluate import add_subject_ita, write_report
from facevitals.pipeline import Pipeline, process_video

log = logging.getLogger("facevitals")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on the clinical dataset.")
    ap.add_argument("--eval-config", type=Path, default=REPO_ROOT / "configs/eval.yaml")
    ap.add_argument("--paths", type=Path, default=REPO_ROOT / "configs/local_paths.yaml")
    ap.add_argument("--limit", type=int, help="only the first N recordings that have a video")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")  # fmt: skip

    ecfg = to_namespace(yaml.safe_load(args.eval_config.read_text()))
    paths = yaml.safe_load(args.paths.read_text()) if args.paths.is_file() else {}
    if not paths.get("metadata"):
        raise SystemExit(f"Set 'metadata' (and 'videos') in {args.paths}; see local_paths.example.yaml")
    cfg = load_config(overrides=vars_dict(ecfg.pipeline_overrides))

    rows = load_recordings(paths["metadata"], paths.get("videos"), ecfg.dataset)
    with_video = [r for r in rows if r["video"] is not None]
    todo = with_video[: args.limit]
    for row in rows:
        row["status"] = "no_video" if row["video"] is None else "skipped"
    pipe = Pipeline(cfg)  # load models once, reuse for every video
    for n, row in enumerate(todo, 1):
        row["status"] = "ok"
        log.info("[%d/%d] %s", n, len(todo), row["rec_id"])
        try:
            res = process_video(row["video"], cfg, pipeline=pipe)
            row.update(hr_a_bpm=res.hr_median_bpm, hr_b_bpm=res.hr_whole_bpm,
                       hr_c_bpm=res.hr_last_window_bpm, ita_deg=res.ita_deg,
                       locked_pct=100 * res.locked_fraction, duration_sec=res.duration_sec)  # fmt: skip
            ests = [
                "none" if v is None else f"{v:.1f}"
                for v in (row["hr_a_bpm"], row["hr_b_bpm"], row["hr_c_bpm"])
            ]
            log.info("  reference %.0f BPM | a %s | b %s | c %s", row["hr_ref_bpm"], *ests)
        except Exception as exc:  # noqa: BLE001 - recorded in the report, run continues
            log.exception("%s failed", row["rec_id"])
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    rows = [r for r in rows if r["status"] != "skipped"]
    for r in rows:
        r["video"] = r["video"].name if r["video"] is not None else None  # no full paths in reports

    add_subject_ita(rows, ecfg.report.well_lit)
    stamp = {"date": dt.datetime.now().isoformat(timespec="seconds"), "git": git_commit(),
             "config_hash": config_hash(cfg), "methods": ", ".join(cfg.pulse.methods)}  # fmt: skip
    out_dir = Path(ecfg.output_dir) / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{stamp['config_hash']}"
    print(f"\nReport: {write_report(rows, out_dir, ecfg.report, stamp)}")


def vars_dict(ns) -> dict:
    """SimpleNamespace -> plain dict (for pipeline_overrides)."""
    return {k: vars_dict(v) if hasattr(v, "__dict__") else v for k, v in vars(ns).items()}


def git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             check=True, cwd=REPO_ROOT).stdout.strip()  # fmt: skip
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, cwd=REPO_ROOT).stdout.strip()  # fmt: skip
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


if __name__ == "__main__":
    main()
