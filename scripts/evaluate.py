"""Evaluate the pipeline on datasets and write reports.

Usage:
    python scripts/evaluate.py --config configs/offline_eval.yaml
    python scripts/evaluate.py --config configs/offline_eval.yaml --datasets own_clinical --limit 5

Dataset paths come from configs/local_paths.yaml (git-ignored); datasets whose
paths are not configured are skipped with a warning and listed in index.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from facevitals.core.config import config_hash, load_config
from facevitals.core.log import get_logger, setup_logging
from facevitals.core.plugins import load_plugins
from facevitals.core.registry import DATASETS
from facevitals.eval.config import load_eval_config, load_local_paths, lookup_dotted
from facevitals.eval.report import git_commit, write_dataset_report
from facevitals.eval.runner import evaluate_dataset
from facevitals.runtime.core import PipelineComponents
from facevitals.runtime.offline import OfflineRunner

_log = get_logger("eval")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--config", type=Path, default=Path("configs/offline_eval.yaml"))
    p.add_argument("--datasets", nargs="*", default=None, help="only these dataset names")
    p.add_argument("--limit", type=int, default=None, help="max recordings per dataset")
    p.add_argument("--log-level", default="INFO")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging(args.log_level)
    load_plugins(include_eval=True)
    overrides = {"max_recordings": args.limit} if args.limit is not None else {}
    ecfg = load_eval_config(args.config, overrides)
    cfg = load_config(ecfg.pipeline_config, ecfg.pipeline_overrides)
    local = load_local_paths(ecfg.paths_file)
    stamp = {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "git": git_commit(),
        "config_hash": config_hash(cfg),
        "methods": ", ".join(cfg.pulse.classical),
    }
    run_dir = Path(ecfg.output_dir) / f"{dt.datetime.now():%Y%m%d_%H%M%S}_{stamp['config_hash']}"
    runner = OfflineRunner(cfg, PipelineComponents.build(cfg))
    index = [
        f"# Evaluation run {run_dir.name}\n\n",
        f"- git `{stamp['git']}`, config `{stamp['config_hash']}`\n\n",
    ]
    for entry in ecfg.datasets:
        if not entry.enabled or (args.datasets and entry.name not in args.datasets):
            continue
        params = dict(entry.params)
        missing = []
        for arg, key in entry.path_params.items():
            value = lookup_dotted(local, key)
            if value is None:
                missing.append(key)
            params[arg] = value
        if missing:
            _log.warning("Skipping %s: %s not set in %s", entry.name, missing, ecfg.paths_file)
            index.append(f"- **{entry.name}**: skipped (paths not configured: {missing})\n")
            continue
        loader = DATASETS.create(entry.name, **params)
        results = evaluate_dataset(loader, runner, cfg, ecfg)
        write_dataset_report(results, run_dir / entry.name, ecfg, entry.subgroup_columns, stamp)
        index.append(f"- **{entry.name}**: [report]({entry.name}/report.md)\n")
        _log.info("Wrote %s", run_dir / entry.name / "report.md")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "index.md").write_text("".join(index), encoding="utf-8")
    _log.info("Run index: %s", run_dir / "index.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
