"""Run the pipeline on a video file or live camera and write HR records.

Default: full pipeline (stages 1-9), one JSON line per hop to --out
(default outputs/<input name>.jsonl), plus per-recording estimates for files.
--capture-only: M0 behaviour, only log timestamps / luminance / timing stats.

Usage:
    python scripts/run_video.py --input clip.mp4
    python scripts/run_video.py --input clip.mp4 --debug-dump dumps/run1
    python scripts/run_video.py --input clip.mp4 --capture-only --log-every 1
    python scripts/run_video.py --camera 0 --max-frames 600
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from facevitals.core.config import FaceVitalsConfig, config_hash, config_to_dict, load_config
from facevitals.core.log import get_logger, setup_logging
from facevitals.core.plugins import load_plugins
from facevitals.core.registry import OUTPUT_SINKS
from facevitals.debug.dump import DebugDumper
from facevitals.io.sources import CameraSource, VideoFileSource, VideoSource
from facevitals.quality.frame_quality import assess_frame
from facevitals.runtime.offline import OfflineRunner

_log = get_logger("runtime")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="video file")
    src.add_argument("--camera", type=int, help="camera index (live)")
    parser.add_argument("--config", type=Path, default=None, help="YAML config")
    parser.add_argument("--debug-dump", type=Path, default=None, help="dump directory")
    parser.add_argument("--max-frames", type=int, default=None, help="stop after N frames")
    parser.add_argument("--log-every", type=int, default=30, help="log every N-th frame")
    parser.add_argument("--log-level", default=None, help="override logging.level")
    parser.add_argument("--out", type=Path, default=None, help="JSON-lines output path")
    parser.add_argument("--capture-only", action="store_true", help="M0 mode: no pipeline")
    return parser.parse_args(argv)


def open_source(args: argparse.Namespace, cfg: FaceVitalsConfig) -> VideoSource:
    if args.input is not None:
        return VideoFileSource(args.input, gap_warn_periods=cfg.capture.gap_warn_periods)
    return CameraSource(
        index=args.camera,
        width=cfg.capture.camera_width,
        height=cfg.capture.camera_height,
        fps=cfg.capture.camera_fps,
    )


def summarise_timing(t_sec: np.ndarray, nominal_fps: float) -> dict[str, float]:
    """Frame-timing statistics; this is how you spot a variable frame rate."""
    if t_sec.size < 2:
        return {"n_frames": int(t_sec.size)}
    dt_ms = np.diff(t_sec) * 1000.0
    return {
        "n_frames": int(t_sec.size),
        "duration_sec": float(t_sec[-1] - t_sec[0]),
        "nominal_fps": nominal_fps,
        "measured_fps": float((t_sec.size - 1) / (t_sec[-1] - t_sec[0])),
        "dt_ms_min": float(dt_ms.min()),
        "dt_ms_median": float(np.median(dt_ms)),
        "dt_ms_max": float(dt_ms.max()),
        "dt_ms_std": float(dt_ms.std()),
    }


def run_pipeline(args: argparse.Namespace, cfg: FaceVitalsConfig, dumper: DebugDumper) -> None:
    """Full pipeline; records go to a JSON-lines file and to the log."""
    load_plugins()
    stem = args.input.stem if args.input is not None else f"camera{args.camera}"
    out = args.out or Path(cfg.output.path or f"outputs/{stem}.jsonl")
    runner = OfflineRunner(cfg)
    with open_source(args, cfg) as source, OUTPUT_SINKS.create(cfg.output.sink, path=out) as sink:
        try:
            result = runner.run(source, dumper=dumper, max_frames=args.max_frames)
        except KeyboardInterrupt:
            _log.info("Interrupted by user")
            return
        for record in result.records:
            sink.write(record)
            if record.hr_bpm is not None or record.t_sec % 5 < cfg.signals.hop_sec:
                _log.info("%s", record.to_json_dict())
    est = {
        "a_median_window_hr_bpm": result.hr_median_bpm,
        "b_whole_clip_hr_bpm": result.whole_clip.hr.hr_bpm if result.whole_clip else None,
        "c_final_window_hr_bpm": result.final_window.hr.hr_bpm if result.final_window else None,
        "ita_deg": result.ita_deg,
        "locked_fraction": float(result.frame_locked.mean()) if result.frame_locked.size else 0.0,
    }
    _log.info("Per-recording estimates: %s", est)
    dumper.summary("runtime", est)
    dumper.arrays(
        "capture", "frames", t_sec=result.frame_t_sec, luminance=result.frame_luminance,
        locked=result.frame_locked,
    )  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides: dict = {}
    if args.debug_dump is not None:
        overrides["debug"] = {"dump_dir": str(args.debug_dump)}
    if args.log_level is not None:
        overrides["logging"] = {"level": args.log_level}
    cfg = load_config(args.config, overrides)
    setup_logging(cfg.logging.level, cfg.logging.stage_levels)
    dumper = DebugDumper(cfg.debug.dump_dir)
    dumper.run_metadata(
        {
            "script": "run_video.py",
            "input": str(args.input) if args.input else f"camera:{args.camera}",
            "config_hash": config_hash(cfg),
            "config": config_to_dict(cfg),
        }
    )

    if not args.capture_only:
        run_pipeline(args, cfg, dumper)
        return 0

    t_list: list[float] = []
    lum_list: list[float] = []
    with open_source(args, cfg) as source:
        try:
            for frame in source:
                quality = assess_frame(frame)
                t_list.append(frame.t_sec)
                lum_list.append(quality.luminance)
                if frame.index % args.log_every == 0:
                    _log.info(
                        "frame %6d  t=%9.4f s  luminance=%6.2f",
                        frame.index,
                        frame.t_sec,
                        quality.luminance,
                    )
                if args.max_frames is not None and frame.index + 1 >= args.max_frames:
                    break
        except KeyboardInterrupt:
            _log.info("Interrupted by user")
        nominal_fps = source.nominal_fps

    t_sec, luminance = np.asarray(t_list), np.asarray(lum_list)
    timing = summarise_timing(t_sec, nominal_fps)
    if luminance.size:
        timing["luminance_mean"] = float(luminance.mean())
        timing["luminance_min"] = float(luminance.min())
    _log.info("Summary: %s", ", ".join(f"{k}={v:.4g}" for k, v in timing.items()))
    dumper.arrays("capture", "frames", t_sec=t_sec, luminance=luminance)
    dumper.summary("capture", timing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
