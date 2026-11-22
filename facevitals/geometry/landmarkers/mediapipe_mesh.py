"""MediaPipe Face Landmarker (Face Mesh, 478 points).

Stage: 3 (face geometry). Plug-in name: ``mediapipe_facemesh``.
Inputs: BGR frame + target box. Outputs: ``FaceGeometry`` (478, 3).

Why:
    Dense landmarks let us define ROIs as polygons that follow the face
    (forehead, cheeks, under-eye) instead of fixed rectangles in the box.

Notes:
    * Runs on the *target crop* only (box + margin), so bystanders never get
      landmarks and the cost does not grow with frame size.
    * Uses the MediaPipe Tasks API in IMAGE mode: every call is independent,
      which keeps offline runs deterministic and lets us crop freely.
    * x, y are mapped back to full-frame pixels. z is MediaPipe's relative
      depth, scaled by the crop width (same scale as x).
    * Model: ``face_landmarker.task`` (Apache-2.0), see README.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from facevitals.core.registry import LANDMARKERS
from facevitals.core.types import BBoxXYXY, FaceGeometry
from facevitals.geometry.landmarkers.base import Landmarker


def expand_box(
    bbox: BBoxXYXY, margin: float, frame_wh: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Grow a box by ``margin`` x its size on each side, clip to the frame, round to ints."""
    x0, y0, x1, y1 = bbox
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    w, h = frame_wh
    return (
        int(max(0, np.floor(x0 - mx))),
        int(max(0, np.floor(y0 - my))),
        int(min(w, np.ceil(x1 + mx))),
        int(min(h, np.ceil(y1 + my))),
    )


@LANDMARKERS.register("mediapipe_facemesh")
class MediapipeFaceMesh(Landmarker):
    """Args:
    model_path: path to ``face_landmarker.task``.
    crop_margin: crop = box grown by this fraction of its size on each side.
    min_face_confidence: MediaPipe detection/presence confidence (0-1).
    """

    def __init__(
        self, model_path: str, crop_margin: float = 0.25, min_face_confidence: float = 0.5
    ) -> None:
        # Lazy import: mediapipe is an optional dependency (style rule 11).
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not Path(model_path).is_file():
            raise FileNotFoundError(f"Face landmarker model not found: {model_path}")
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=min_face_confidence,
            min_face_presence_confidence=min_face_confidence,
        )
        self._mp = mp
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._margin = crop_margin

    def landmarks(self, image_bgr: np.ndarray, bbox_xyxy: BBoxXYXY) -> FaceGeometry | None:
        h, w = image_bgr.shape[:2]
        x0, y0, x1, y1 = expand_box(bbox_xyxy, self._margin, (w, h))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        crop_rgb = np.ascontiguousarray(cv2.cvtColor(image_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
        result = self._landmarker.detect(
            self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=crop_rgb)
        )
        if not result.face_landmarks:
            return None
        cw, ch = x1 - x0, y1 - y0
        pts = np.array([(p.x * cw + x0, p.y * ch + y0, p.z * cw) for p in result.face_landmarks[0]])
        return FaceGeometry(landmarks_xyz=pts.astype(np.float32))
