"""Generate a synthetic video with a known heart rate, then verify it.

Writes a lossless FFV1 .avi plus ground-truth sidecars (.gt.npz, .gt.json).
After writing, it reads the file back, measures the green-channel spectral
peak inside the known skin patch, and checks that it matches the requested HR.

Usage:
    python scripts/make_synthetic.py --hr-bpm 72 --out outputs/synth_72.avi
    python scripts/make_synthetic.py --hr-bpm 95 --noise-std 6 --light-gain 0.2 \
        --drop-probability 0.1 --out outputs/synth_hard.avi
    python scripts/make_synthetic.py --config my.yaml --out outputs/x.avi
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from facevitals.core.config import load_config
from facevitals.core.log import get_logger, setup_logging
from facevitals.debug.synthetic import (
    dominant_hr_bpm,
    patch_green_trace,
    resample_uniform,
    write_synthetic_clip,
)
from facevitals.io.sources import VideoFileSource

_log = get_logger("debug")

# Command-line options that map 1:1 onto SyntheticConfig fields.
_FLOAT_OPTIONS = (
    "hr_bpm",
    "duration_sec",
    "fps",
    "pulse_amplitude",
    "noise_std",
    "flicker_hz",
    "flicker_amplitude",
    "motion_amplitude_px",
    "light_gain",
    "drop_probability",
    "timestamp_jitter_sec",
)
_INT_OPTIONS = ("width", "height", "jpeg_quality", "seed")

# The check passes if the measured HR is within this many BPM of the truth
# (milestone M1 target for the full pipeline is also 1 BPM).
CHECK_TOLERANCE_BPM = 1.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="output .avi path")
    parser.add_argument("--config", type=Path, default=None, help="YAML config (synthetic section)")
    for name in _FLOAT_OPTIONS:
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=float, default=None)
    for name in _INT_OPTIONS:
        parser.add_argument(f"--{name.replace('_', '-')}", dest=name, type=int, default=None)
    parser.add_argument("--no-check", action="store_true", help="skip the read-back check")
    return parser.parse_args(argv)


def verify_clip(video_path: Path, gt_npz: Path, hr_true_bpm: float, fps: float) -> float:
    """Read the written clip back and return |measured - true| HR in BPM.

    Uses the sidecar timestamps, because a written video has a constant frame
    rate even when frames were dropped during generation.
    """
    gt = np.load(gt_npz)
    with VideoFileSource(video_path) as source:
        images = [frame.image_bgr for frame in source]
    green = patch_green_trace(images, gt["patch_xyxy"])
    green_uniform = resample_uniform(gt["t_sec"], green, fs_hz=fps)
    hr_measured = dominant_hr_bpm(green_uniform, fs_hz=fps)
    error = abs(hr_measured - hr_true_bpm)
    _log.info(
        "Check: true HR %.2f BPM, measured %.2f BPM, error %.2f BPM",
        hr_true_bpm,
        hr_measured,
        error,
    )
    return error


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    synth_overrides = {
        name: getattr(args, name)
        for name in _FLOAT_OPTIONS + _INT_OPTIONS
        if getattr(args, name) is not None
    }
    cfg = load_config(args.config, {"synthetic": synth_overrides})
    setup_logging(cfg.logging.level, cfg.logging.stage_levels)

    gt_npz = write_synthetic_clip(cfg.synthetic, args.out)
    if args.no_check:
        return 0
    error = verify_clip(args.out, gt_npz, cfg.synthetic.hr_bpm, cfg.synthetic.fps)
    if error > CHECK_TOLERANCE_BPM:
        _log.warning(
            "Measured HR is off by %.2f BPM (> %.1f). Expected for very noisy settings; "
            "for default settings this indicates a bug.",
            error,
            CHECK_TOLERANCE_BPM,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
