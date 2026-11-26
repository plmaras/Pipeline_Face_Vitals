"""Synthetic test video with a KNOWN heart rate, for tests and sanity checks.

    for image, t in synthetic_frames(hr_bpm=72, seconds=20): ...

The skin colour is modulated by a pulse:  skin_c(t) = skin_c * (1 + A * w_c * p(t)),
with w = (0.33, 0.77, 0.53), the blood-volume-pulse colour signature of skin
(de Haan & van Leest 2014; green strongest) and A = 0.5 % (real pulses are 0.1-1 %).

Two modes:
    * patch (default): a skin-coloured square on a grey background (no face;
      tests use stand-ins for the face stages).
    * face_image="face.png": a real face photo whose skin pixels get the pulse,
      so the real detector and landmarker can be tested.
"""

from __future__ import annotations

from collections.abc import Iterator

import cv2
import numpy as np

PULSE_RGB_WEIGHTS = np.array([0.33, 0.77, 0.53])
SKIN_RGB = (190.0, 140.0, 115.0)
BACKGROUND_RGB = (60.0, 60.0, 60.0)


def pulse_wave(t_sec: np.ndarray, hr_bpm: float) -> np.ndarray:
    """Pulse with a small 2nd harmonic (more realistic than a pure sine), peak ~1."""
    f = hr_bpm / 60.0
    return (np.sin(2 * np.pi * f * t_sec) + 0.25 * np.sin(4 * np.pi * f * t_sec)) / 1.25


def patch_box(width: int, height: int) -> tuple[int, int, int, int]:
    """The skin square in patch mode: centred, half the frame's shorter side."""
    side = min(width, height) // 2
    x0, y0 = (width - side) // 2, (height - side) // 2
    return x0, y0, x0 + side, y0 + side


def synthetic_frames(
    hr_bpm: float = 72.0,
    seconds: float = 20.0,
    fps: float = 30.0,
    width: int = 320,
    height: int = 240,
    amplitude: float = 0.005,
    noise_std: float = 2.0,
    drop_probability: float = 0.0,
    jitter_sec: float = 0.0,
    face_image: str | None = None,
    seed: int = 0,
) -> Iterator[tuple[np.ndarray, float]]:
    """Yields (image_bgr uint8, t_sec). Dropped frames are simply missing (timestamps
    stay real), jitter shifts timestamps by a little noise. Deterministic per seed."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fps)) / fps
    if jitter_sec:
        t = t + np.clip(rng.normal(0, jitter_sec, t.size), -0.49 / fps, 0.49 / fps)
    keep = rng.random(t.size) >= drop_probability
    keep[0] = True
    t = t[keep] - t[keep][0]

    if face_image is None:
        base = np.empty((height, width, 3))
        base[:] = BACKGROUND_RGB
        x0, y0, x1, y1 = patch_box(width, height)
        base[y0:y1, x0:x1] = SKIN_RGB
        skin = np.zeros((height, width), bool)
        skin[y0:y1, x0:x1] = True
    else:
        from facevitals.config import load_config
        from facevitals.roi import skin_mask

        img = cv2.imread(face_image)
        if img is None:
            raise FileNotFoundError(face_image)
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        skin = skin_mask(img, load_config().roi)
        base = img[..., ::-1].astype(np.float64)  # RGB

    gain = amplitude * PULSE_RGB_WEIGHTS / PULSE_RGB_WEIGHTS.max()
    for t_sec, p in zip(t, pulse_wave(t, hr_bpm), strict=True):
        frame = base.copy()
        frame[skin] *= 1.0 + gain * p
        frame += rng.normal(0.0, noise_std, frame.shape)  # also dithers 8-bit rounding
        yield np.clip(frame[..., ::-1], 0, 255).round().astype(np.uint8), float(t_sec)
