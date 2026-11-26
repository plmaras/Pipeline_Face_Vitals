"""Run the pipeline on every recording of our clinical dataset and write a report.

    python scripts/evaluate.py
    python scripts/evaluate.py --limit 3          # quick check on 3 videos

Paths come from configs/local_paths.yaml (not committed):
    metadata: /path/to/PatientDetails_Normal.xlsx
    videos:   /path/to/Test-Videos
Settings: configs/eval.yaml. Output: outputs/eval/<date>_<settings hash>/report.md

    python scripts/evaluate.py --cached          # fast re-runs when only signal/pulse settings change

--cached stores each video's raw ROI traces in outputs/cache/traces/<face settings hash>/ the
first time (same speed as normal) and afterwards replays them in ~1 s per video. The results
are identical. Not for deep models (they need the frames).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import subprocess
from pathlib import Path

import numpy as np
import yaml

from facevitals.config import REPO_ROOT, config_hash, load_config, to_namespace
from facevitals.dataset import load_recordings
from facevitals.evaluate import add_subject_ita, write_report
from facevitals.pipeline import Pipeline, process_video
from facevitals.traces import extract_traces, replay

log = logging.getLogger("facevitals")


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate on the clinical dataset.")
    ap.add_argument("--eval-config", type=Path, default=REPO_ROOT / "configs/eval.yaml")
    ap.add_argument("--paths", type=Path, default=REPO_ROOT / "configs/local_paths.yaml")
    ap.add_argument("--limit", type=int, help="only the first N recordings that have a video")
    ap.add_argument("--split", type=Path, help="split.json from scripts/train.py")
    ap.add_argument("--subset", default="test", help="which part of --split to evaluate (default: test)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="change a pipeline setting, e.g. --set pulse.methods='[pos]'")  # fmt: skip
    ap.add_argument("--cached", action="store_true", help="reuse cached ROI traces (see above)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        datefmt="%H:%M:%S")  # fmt: skip

    raw = yaml.safe_load(args.eval_config.read_text())
    ecfg = to_namespace(raw)
    paths = yaml.safe_load(args.paths.read_text()) if args.paths.is_file() else {}
    if not paths.get("metadata"):
        raise SystemExit(f"Set 'metadata' (and 'videos') in {args.paths}; see local_paths.example.yaml")
    overrides = raw.get("pipeline_overrides") or {}
    for item in args.set:
        overrides = merge_dotted(overrides, item)
    cfg = load_config(overrides=overrides)

    rows = load_recordings(paths["metadata"], paths.get("videos"), ecfg.dataset)
    if args.split:  # only recordings of subjects the model was NOT trained on
        keep = set(json.loads(args.split.read_text())[args.subset])
        rows = [r for r in rows if r["rec_id"] in keep]
        log.info("evaluating the '%s' part of %s: %d recordings", args.subset, args.split, len(rows))
    with_video = [r for r in rows if r["video"] is not None]
    todo = with_video[: args.limit]
    for row in rows:
        row["status"] = "no_video" if row["video"] is None else "skipped"
    if args.cached and cfg.deep.models:
        raise SystemExit("--cached does not work with deep models (they need the video frames)")
    pipe = Pipeline(cfg)  # load models once, reuse for every video
    cache_dir = REPO_ROOT / "outputs/cache/traces" / face_settings_hash(cfg)
    for n, row in enumerate(todo, 1):
        row["status"] = "ok"
        log.info("[%d/%d] %s", n, len(todo), row["rec_id"])
        try:
            if args.cached:
                res = replay(cached_traces(row, cfg, cache_dir, pipe.face), cfg)
            else:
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
    deep = [f"{m['name']} ({Path(m.get('weights') or 'random init').name})" for m in cfg.deep.models]
    stamp = {"date": dt.datetime.now().isoformat(timespec="seconds"), "git": git_commit(),
             "config_hash": config_hash(cfg), "methods": ", ".join([*cfg.pulse.methods, *deep])}  # fmt: skip
    out_dir = Path(ecfg.output_dir) / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{stamp['config_hash']}"
    print(f"\nReport: {write_report(rows, out_dir, ecfg.report, stamp)}")


def face_settings_hash(cfg) -> str:
    """Cached traces stay valid while the face / ROI settings do not change."""
    blob = json.dumps({k: cfg._raw[k] for k in ("detector", "tracker", "landmarker", "roi")}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:8]


def cached_traces(row: dict, cfg, cache_dir: Path, face) -> dict:
    path = cache_dir / f"{row['rec_id']}.npz"
    if not path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **extract_traces(row["video"], cfg, face))
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def merge_dotted(overrides: dict, item: str) -> dict:
    """'deep.device=cpu' -> overrides['deep']['device'] = 'cpu' (value parsed as YAML)."""
    key, _, value = item.partition("=")
    node = overrides = dict(overrides)
    *parents, last = key.strip().split(".")
    for p in parents:
        node[p] = dict(node.get(p) or {})
        node = node[p]
    node[last] = yaml.safe_load(value)
    return overrides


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
