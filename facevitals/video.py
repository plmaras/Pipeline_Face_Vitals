"""Read frames with their REAL timestamps (video file or camera).

Why real timestamps: phones record at a variable frame rate and streams drop
frames, so "frame index / fps" is wrong. Every frame carries the time it was
captured; signals.py resamples onto a uniform grid later.

Each function yields (image_bgr, t_sec): image is (H, W, 3) uint8 in OpenCV's
BGR order, t_sec starts at 0 for the first frame.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger("facevitals")


def read_video(path: str | Path) -> Iterator[tuple[np.ndarray, float]]:
    """Every frame of a video file, with container timestamps. Never drops frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    t_prev, n_repaired = None, 0
    try:
        while True:
            ok, image = cap.read()
            if not ok:
                break
            # Right after read(), POS_MSEC is the timestamp of the frame just decoded.
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t_prev is not None and t <= t_prev:
                t = t_prev + 1.0 / fps  # unusable timestamp: assume one frame period
                n_repaired += 1
            t_prev = t
            yield image, t
    finally:
        cap.release()
        if n_repaired:
            log.warning("%s: %d frames had unusable timestamps (repaired)", Path(path).name, n_repaired)


def read_camera(
    index: int = 0, width: int = 1280, height: int = 720, fps: float = 30.0
) -> Iterator[tuple[np.ndarray, float]]:
    """Live camera frames, timestamped right after capture (stops on Ctrl+C or camera error)."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise OSError(f"Cannot open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    t0 = None
    try:
        while cap.grab():  # grab() returns when the frame is captured; decode comes after
            t_now = time.monotonic()
            ok, image = cap.retrieve()
            if not ok:
                continue
            t0 = t_now if t0 is None else t0
            yield image, t_now - t0
    finally:
        cap.release()


def mean_luminance(image_bgr: np.ndarray) -> float:
    """Mean brightness (Rec. 601 luma, 0-255). A pixel statistic, not lux."""
    b, g, r = image_bgr.reshape(-1, 3).mean(axis=0)
    return float(0.114 * b + 0.587 * g + 0.299 * r)
