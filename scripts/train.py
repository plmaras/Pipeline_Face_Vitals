"""Fine-tune a deep rPPG model on our clinical videos.

    python scripts/train.py                         # settings: configs/train.yaml
    python scripts/train.py --epochs 1 --limit 5    # quick check

Output: outputs/train/<date>_<model>/ with best.pth, last.pth, log.csv (loss and MAE per
epoch), split.json (which recordings are train / val / test). Afterwards, evaluate on the
TEST subjects only, with the trained weights:

    python scripts/evaluate.py --split outputs/train/<run>/split.json --subset test \\
        --set deep.models='[{name: efficientphys, weights: outputs/train/<run>/best.pth}]'
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path

import yaml

from facevitals.config import REPO_ROOT, load_config, to_namespace
from facevitals.dataset import load_recordings
from facevitals.face import FaceTracker
from facevitals.train import cache_face_crops, save_split, split_by_subject, train

log = logging.getLogger("facevitals")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fine-tune a deep rPPG model.")
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/train.yaml")
    ap.add_argument("--paths", type=Path, default=REPO_ROOT / "configs/local_paths.yaml")
    ap.add_argument("--epochs", type=int, help="override 'epochs'")
    ap.add_argument("--limit", type=int, help="use only the first N videos (quick check)")
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    raw = yaml.safe_load(args.config.read_text())
    if args.epochs:
        raw["epochs"] = args.epochs
    tcfg = to_namespace(raw)
    cfg = load_config()
    ecfg = to_namespace(yaml.safe_load((REPO_ROOT / "configs/eval.yaml").read_text()))
    paths = yaml.safe_load(args.paths.read_text())
    rows = [r for r in load_recordings(paths["metadata"], paths["videos"], ecfg.dataset) if r["video"]]
    rows = rows[: args.limit]

    # 1. face crops, once per video
    cache = Path(tcfg.cache_dir) / f"crops{cfg.deep.crop_size}"
    face, files = FaceTracker(cfg), {}
    for i, row in enumerate(rows, 1):
        log.info("[%d/%d] face crops: %s", i, len(rows), row["rec_id"])
        try:
            files[row["rec_id"]] = cache_face_crops(row, cfg, cache, face)
        except Exception as exc:  # noqa: BLE001 - one bad video must not stop training
            log.warning("skipping %s: %s", row["rec_id"], exc)

    # 2. split by subject (or reuse a saved split)
    rows = [r for r in rows if r["rec_id"] in files]
    split_file = getattr(tcfg.split, "file", None)
    if split_file:
        split = json.loads(Path(split_file).read_text())
    else:
        split = split_by_subject(rows, tcfg.split.val_fraction, tcfg.split.test_fraction, tcfg.split.seed)
    run_dir = Path(tcfg.output_dir) / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{tcfg.model}"
    run_dir.mkdir(parents=True)
    save_split(split, run_dir / "split.json")
    (run_dir / "train_config.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    log.info(
        "split (recordings): train %d, val %d, test %d", *(len(split[k]) for k in ("train", "val", "test"))
    )

    # 3-5. train
    parts = {k: [files[r] for r in split[k] if r in files] for k in ("train", "val")}
    best = train(tcfg, cfg, parts, run_dir)
    print(f"\nBest checkpoint: {best}\nTraining log: {run_dir / 'log.csv'}")
    print(f"Evaluate on the test subjects:\n  python scripts/evaluate.py --split {run_dir / 'split.json'} "
          f"--subset test --set deep.models='[{{name: {tcfg.model}, weights: {best}}}]'")  # fmt: skip


if __name__ == "__main__":
    main()
