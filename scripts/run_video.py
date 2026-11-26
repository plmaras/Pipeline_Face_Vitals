"""Estimate heart rate from one video (or a live camera).

    python scripts/run_video.py --input Test-Videos/S_N1_Resting.mov
    python scripts/run_video.py --input clip.mp4 --config my.yaml --debug
    python scripts/run_video.py --camera 0 --seconds 30
    python scripts/run_video.py --input clip.mp4 --plot   # + picture of the pulse (last 10 s)

Prints one line per second and the per-video estimates. Writes
outputs/<name>.jsonl (one record per second). --debug also writes
outputs/<name>.windows.jsonl: every pulse candidate with its SNR and weight, and
why ROIs were dropped. Look there first when an HR looks wrong.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

from facevitals.config import load_config
from facevitals.pipeline import Pipeline, process_video
from facevitals.pulse import plot_pulse
from facevitals.video import read_camera


def main() -> None:
    ap = argparse.ArgumentParser(description="Estimate heart rate from a video.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="video file")
    src.add_argument("--camera", type=int, help="camera index")
    ap.add_argument("--seconds", type=float, default=30.0, help="camera: how long to record")
    ap.add_argument("--config", type=Path, help="YAML with settings to change")
    ap.add_argument("--debug", action="store_true", help="also write per-window details")
    ap.add_argument("--plot", action="store_true", help="save a picture of the pulse in the last 10 s")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config(args.config)
    name = args.input.stem if args.input else f"camera{args.camera}"
    frames = None
    if args.camera is not None:
        cam = read_camera(args.camera)
        frames = itertools.takewhile(lambda f: f[1] <= args.seconds, cam)
    pipe = Pipeline(cfg)
    result = process_video(args.input, cfg, pipeline=pipe, frames=frames)

    out = Path("outputs") / f"{name}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w") as fh:
        for rec in result.records:
            print(rec.to_dict())
            fh.write(json.dumps(rec.to_dict()) + "\n")
    if args.debug:
        with open(out.with_suffix(".windows.jsonl"), "w") as fh:
            fh.writelines(json.dumps(w) + "\n" for w in result.windows)

    fmt = lambda x: "none" if x is None else f"{x:.1f}"  # noqa: E731
    print(f"\n{name}: (a) median {fmt(result.hr_median_bpm)} BPM | (b) whole video "
          f"{fmt(result.hr_whole_bpm)} | (c) last 10 s {fmt(result.hr_last_window_bpm)} | "
          f"ITA {fmt(result.ita_deg)} deg | face locked {100 * result.locked_fraction:.0f} % "
          f"of frames")  # fmt: skip
    print(f"Records: {out}")
    if args.plot and pipe.buffer.t:
        s = cfg.signals
        last = pipe.analyze(pipe.buffer.t[-1], s.window_sec)
        path = plot_pulse(last, s.fs_hz, cfg.pulse, s.band_hz, out.with_suffix(".pulse.png"),
                          title=f"{name}: last {s.window_sec:.0f} s")  # fmt: skip
        print(f"Pulse plot: {path}")


if __name__ == "__main__":
    main()
