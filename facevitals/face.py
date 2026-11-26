"""Find the target face in each frame and get its 478 landmarks.

    face = FaceTracker(cfg)
    result = face.step(image_bgr, t_sec)   # -> FaceResult

Steps per frame:
    1. YuNet detects all faces.
    2. Detections are matched to last frame's faces by box overlap (IoU,
       Hungarian assignment), so each face keeps an ID.
    3. Target: the first face seen for ``stable_frames`` frames, preferring
       large, central faces. If the target is missing for more than
       ``t_hold_sec`` it is LOST; ``reset=True`` tells the pipeline to clear its
       signal buffers, so pulses from two different faces are never mixed.
    4. MediaPipe landmarks are computed on the target's crop only, then smoothed over
       time (One-Euro filter). Raw landmarks shake by a few pixels every frame; the ROI
       edges move with them, and that changes the ROI colour by more than the pulse.

Later improvement (competition condition 3, crossing faces): add a Kalman
filter per track to predict boxes between detections (see git history, M1).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 in pixels


@dataclass
class FaceResult:
    locked: bool  # True when a target face is being measured
    box: Box | None = None
    track_id: int | None = None
    landmarks: np.ndarray | None = None  # (478, 2) pixel x, y; None if not found
    reset: bool = False  # target acquired or lost on this frame -> clear buffers


# ---------------------------------------------------------------- detection
class YunetDetector:
    """YuNet (OpenCV FaceDetectorYN, MIT licence, ~230 kB, fast on CPU)."""

    def __init__(self, model_path: str, score_thresh: float = 0.6, max_input_side: int = 640):
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"YuNet model not found: {model_path} (see README: Models)")
        self.net = cv2.FaceDetectorYN.create(model_path, "", (320, 320), score_thresh, 0.3, 5000)
        self.max_side = max_input_side

    def detect(self, image_bgr: np.ndarray) -> list[tuple[Box, float]]:
        h, w = image_bgr.shape[:2]
        scale = min(1.0, self.max_side / max(h, w))
        if scale < 1.0:
            image_bgr = cv2.resize(image_bgr, (round(w * scale), round(h * scale)), cv2.INTER_AREA)
        self.net.setInputSize((image_bgr.shape[1], image_bgr.shape[0]))
        _, faces = self.net.detect(image_bgr)
        if faces is None:
            return []
        out = []
        for x, y, bw, bh, *_, score in faces:  # row: x, y, w, h, 10 keypoint coords, score
            out.append(((x / scale, y / scale, (x + bw) / scale, (y + bh) / scale), float(score)))
        return out


# ---------------------------------------------------------------- tracking
def iou(a: Box, b: Box) -> float:
    """Overlap of two boxes: intersection area / union area (0-1)."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: Box
    hits: int  # frames this face was seen
    last_seen_t: float


class SimpleTracker:
    """IoU tracker with a target lock (see module docstring)."""

    def __init__(self, iou_min: float, stable_frames: int, t_hold_sec: float):
        self.iou_min, self.stable_frames, self.t_hold_sec = iou_min, stable_frames, t_hold_sec
        self.reset()

    def reset(self) -> None:
        self.tracks: list[Track] = []
        self.target_id: int | None = None
        self.next_id = 1

    def update(self, boxes: list[Box], t_sec: float, frame_wh: tuple[int, int]) -> tuple[Track | None, bool]:
        """Returns (target track or None, reset_buffers)."""
        self._match(boxes, t_sec)
        self.tracks = [tr for tr in self.tracks if t_sec - tr.last_seen_t <= self.t_hold_sec]
        target = next((tr for tr in self.tracks if tr.track_id == self.target_id), None)
        if self.target_id is not None and target is None:  # target gone for > t_hold_sec
            self.target_id = None
            return None, True
        if target is None:
            target = self._choose_target(t_sec, frame_wh)
            if target is not None:
                self.target_id = target.track_id
                return target, True
        return target, False

    def _match(self, boxes: list[Box], t_sec: float) -> None:
        matched: set[int] = set()
        if self.tracks and boxes:
            cost = np.array([[1.0 - iou(tr.box, b) for b in boxes] for tr in self.tracks])
            for i, j in zip(*linear_sum_assignment(cost), strict=True):
                if cost[i, j] <= 1.0 - self.iou_min:
                    tr = self.tracks[i]
                    tr.box, tr.hits, tr.last_seen_t = boxes[j], tr.hits + 1, t_sec
                    matched.add(j)
        for j, b in enumerate(boxes):
            if j not in matched:
                self.tracks.append(Track(self.next_id, b, 1, t_sec))
                self.next_id += 1

    def _choose_target(self, t_sec: float, frame_wh: tuple[int, int]) -> Track | None:
        """Largest + most central face among faces seen for ``stable_frames`` frames."""
        w, h = frame_wh
        stable = [tr for tr in self.tracks if tr.hits >= self.stable_frames and tr.last_seen_t == t_sec]
        if not stable:
            return None

        def score(tr: Track) -> float:
            x0, y0, x1, y1 = tr.box
            size = np.sqrt((x1 - x0) * (y1 - y0) / (w * h))
            dist = np.hypot((x0 + x1) / w - 1, (y0 + y1) / h - 1) / np.sqrt(2)  # 0 = centre
            return float(size - 0.5 * dist)

        return max(stable, key=score)


# ---------------------------------------------------------------- landmarks
class MediapipeLandmarker:
    """MediaPipe Face Landmarker on the target crop (IMAGE mode: deterministic)."""

    def __init__(self, model_path: str, crop_margin: float = 0.25):
        import mediapipe as mp  # imported here so the rest works without mediapipe
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Landmarker model not found: {model_path} (see README: Models)")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.mp = mp
        self.model = vision.FaceLandmarker.create_from_options(options)
        self.margin = crop_margin

    def landmarks(self, image_bgr: np.ndarray, box: Box) -> np.ndarray | None:
        h, w = image_bgr.shape[:2]
        x0, y0, x1, y1 = box
        mx, my = self.margin * (x1 - x0), self.margin * (y1 - y0)
        cx0, cy0 = int(max(0, x0 - mx)), int(max(0, y0 - my))
        cx1, cy1 = int(min(w, x1 + mx)), int(min(h, y1 + my))
        if cx1 - cx0 < 16 or cy1 - cy0 < 16:
            return None
        crop = np.ascontiguousarray(cv2.cvtColor(image_bgr[cy0:cy1, cx0:cx1], cv2.COLOR_BGR2RGB))
        result = self.model.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=crop))
        if not result.face_landmarks:
            return None
        cw, ch = cx1 - cx0, cy1 - cy0
        return np.array([(p.x * cw + cx0, p.y * ch + cy0) for p in result.face_landmarks[0]], np.float32)


class OneEuroFilter:
    """Smooths a point set over time (Casiez et al. 2012; MediaPipe uses the same filter).

    Low-pass with an adaptive cutoff: cutoff = min_cutoff + beta * speed. Still face ->
    heavy smoothing (no jitter); moving face -> higher cutoff (little lag). Speed is in
    face widths per second, so the settings do not depend on the video resolution.
    """

    def __init__(self, min_cutoff_hz: float = 0.3, beta: float = 5.0, d_cutoff_hz: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff_hz, beta, d_cutoff_hz
        self.reset()

    def reset(self) -> None:
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff_hz, dt: float):
        tau = 1.0 / (2 * np.pi * cutoff_hz)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, points: np.ndarray, t_sec: float, scale: float) -> np.ndarray:
        if self.x is None or t_sec <= self.t:
            self.x, self.dx, self.t = points.astype(np.float64), np.zeros_like(points, np.float64), t_sec
            return points
        dt, self.t = t_sec - self.t, t_sec
        dx = (points - self.x) / dt / scale  # face widths per second
        self.dx = self.dx + self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        self.x = self.x + self._alpha(cutoff, dt) * (points - self.x)
        return self.x.astype(np.float32)


# ---------------------------------------------------------------- all together
class FaceTracker:
    def __init__(self, cfg: SimpleNamespace):
        d, t, lm = cfg.detector, cfg.tracker, cfg.landmarker
        self.detector = YunetDetector(d.model_path, d.score_thresh, d.max_input_side)
        self.tracker = SimpleTracker(t.iou_min, t.stable_frames, t.t_hold_sec)
        self.landmarker = MediapipeLandmarker(lm.model_path, lm.crop_margin)
        self.smoother = OneEuroFilter(lm.smooth_min_cutoff_hz, lm.smooth_beta) if lm.smooth else None

    def reset(self) -> None:
        """New video: forget all faces (models stay loaded)."""
        self.tracker.reset()
        if self.smoother:
            self.smoother.reset()

    def step(self, image_bgr: np.ndarray, t_sec: float, with_landmarks: bool = True) -> FaceResult:
        """with_landmarks=False skips MediaPipe (faster; enough for deep-model face crops)."""
        boxes = [box for box, _ in self.detector.detect(image_bgr)]
        h, w = image_bgr.shape[:2]
        target, reset = self.tracker.update(boxes, t_sec, (w, h))
        if self.smoother and reset:
            self.smoother.reset()  # never smooth across two different faces
        if target is None:
            return FaceResult(locked=False, reset=reset)
        landmarks = self.landmarker.landmarks(image_bgr, target.box) if with_landmarks else None
        if landmarks is not None and self.smoother:
            landmarks = self.smoother(landmarks, t_sec, scale=target.box[2] - target.box[0])
        return FaceResult(True, target.box, target.track_id, landmarks, reset)
