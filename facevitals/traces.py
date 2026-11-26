"""Cache of raw ROI traces, so signal processing can be tried without re-running face tracking.

    arrays = extract_traces("clip.mov", cfg)        # slow: face detection + landmarks + ROIs
    np.savez_compressed("clip.npz", **arrays)
    result = replay(np.load("clip.npz"), cfg)      # fast: same Pipeline, same outputs

Face tracking takes ~70 s per video; replaying the cached traces takes ~1 s, so signal
settings (detrending, band, SNR, cleaning) can be compared on the whole dataset quickly.
The replay gives exactly the records that process_video would give, as long as the
face/ROI settings (detector, tracker, landmarker, roi) are unchanged.

Saved per frame: t, locked, reset, box (4), and per ROI: rgb (3), n_pixels, skin_fraction,
valid. Plus `background_rgb`: mean colour of the frame outside the enlarged face box
(a reference for lighting changes that are not on the face).
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from facevitals.face import FaceResult, FaceTracker
from facevitals.pipeline import Pipeline, VideoResult, process_video
from facevitals.roi import RoiSample, measure_rois
from facevitals.video import read_video


def background_rgb(image_bgr: np.ndarray, box, margin: float = 0.5) -> np.ndarray:
    """Mean RGB of the frame outside the face box grown by `margin` on each side."""
    h, w = image_bgr.shape[:2]
    mask = np.ones((h, w), bool)
    if box is not None:
        x0, y0, x1, y1 = box
        mx, my = margin * (x1 - x0), margin * (y1 - y0)
        mask[max(0, int(y0 - my)) : int(y1 + my), max(0, int(x0 - mx)) : int(x1 + mx)] = False
    if not mask.any():
        return np.full(3, np.nan)
    return image_bgr[mask].mean(axis=0)[::-1]


def extract_traces(video: str | Path | None, cfg: SimpleNamespace, face=None, roi_fn=measure_rois,
                   frames=None) -> dict:  # fmt: skip
    """Face tracking + ROI colours of every frame (``face``, ``roi_fn``, ``frames``: as in Pipeline
    and process_video, replaceable for tests)."""
    face = face or FaceTracker(cfg)
    face.reset()
    names = list(cfg.roi.names)
    cols: dict[str, list] = {k: [] for k in ("t", "locked", "reset", "box", "rgb", "n_pixels",
                                              "skin_fraction", "valid", "background_rgb")}  # fmt: skip
    for image, t in frames if frames is not None else read_video(video):
        res = face.step(image, t)
        cols["t"].append(t)
        cols["locked"].append(res.locked)
        cols["reset"].append(res.reset)
        cols["box"].append(res.box if res.box is not None else (np.nan,) * 4)
        cols["background_rgb"].append(background_rgb(image, res.box))
        samples = roi_fn(image, res.landmarks, cfg.roi)[0] if res.locked else {}
        empty = RoiSample(np.full(3, np.nan), 0, 0.0, False)
        cols["rgb"].append([samples.get(n, empty).mean_rgb for n in names])
        cols["n_pixels"].append([samples.get(n, empty).n_pixels for n in names])
        cols["skin_fraction"].append([samples.get(n, empty).skin_fraction for n in names])
        cols["valid"].append([samples.get(n, empty).valid for n in names])
    out = {k: np.asarray(v) for k, v in cols.items()}
    out["roi_names"] = np.asarray(names)
    return out


class _ReplayFace:
    """Stands in for FaceTracker: returns the cached lock state of each frame."""

    def __init__(self, arrays) -> None:
        self.a, self.i = arrays, 0

    def reset(self) -> None:
        self.i = 0

    def step(self, image, t_sec, with_landmarks=True) -> FaceResult:
        a, i = self.a, self.i
        self.i += 1
        box = tuple(a["box"][i]) if a["locked"][i] else None
        return FaceResult(bool(a["locked"][i]), box, 0 if a["locked"][i] else None, i, bool(a["reset"][i]))


def _replay_rois(arrays):
    names = [str(n) for n in arrays["roi_names"]]

    def roi_fn(image, frame_index, roi_cfg):  # "landmarks" carries the frame index
        i = frame_index
        return {n: RoiSample(arrays["rgb"][i, k], int(arrays["n_pixels"][i, k]),
                             float(arrays["skin_fraction"][i, k]), bool(arrays["valid"][i, k]))
                for k, n in enumerate(names)}, None  # fmt: skip

    return roi_fn


def replay(arrays, cfg: SimpleNamespace) -> VideoResult:
    """Run the Pipeline on cached traces (no video, no face models). Deep models are not
    supported here (they need the frames)."""
    arrays = {k: arrays[k] for k in arrays.keys()} if not isinstance(arrays, dict) else arrays
    pipe = Pipeline(cfg, face=_ReplayFace(arrays), roi_fn=_replay_rois(arrays))
    pipe.deep_models = []
    dummy = np.zeros((2, 2, 3), np.uint8)
    return process_video(None, cfg, pipeline=pipe, frames=((dummy, float(t)) for t in arrays["t"]))
