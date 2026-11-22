"""YuNet face detector (OpenCV ``FaceDetectorYN``).

Stage: 2 (subject manager). Plug-in name: ``yunet``.
Inputs: BGR image. Outputs: ``Detection`` list with 5 keypoints.

Why YuNet: tiny (~230 kB ONNX), fast on CPU (~15 ms at 848x480 on a laptop),
ships with OpenCV (no extra dependency), MIT licence. Good first choice for a
Raspberry Pi. Model: opencv_zoo ``face_detection_yunet_2023mar.onnx``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from facevitals.core.log import get_logger
from facevitals.core.registry import DETECTORS
from facevitals.core.types import Detection
from facevitals.subject.detectors.base import FaceDetector

_log = get_logger("subject")


@DETECTORS.register("yunet")
class YunetDetector(FaceDetector):
    """Args:
    model_path: path to the YuNet ONNX file.
    score_thresh: minimum face score (0-1).
    nms_thresh: non-maximum suppression IoU threshold (0-1).
    top_k: maximum candidates before NMS.
    max_input_side: if > 0, images whose longer side exceeds this many pixels
        are downscaled before detection (boxes are scaled back). Saves time on
        HD video; faces stay large enough for YuNet. 0 = never downscale.
    """

    def __init__(
        self,
        model_path: str,
        score_thresh: float = 0.6,
        nms_thresh: float = 0.3,
        top_k: int = 5000,
        max_input_side: int = 640,
    ) -> None:
        if not Path(model_path).is_file():
            raise FileNotFoundError(f"YuNet model not found: {model_path} (see README: models)")
        self._net = cv2.FaceDetectorYN.create(
            model_path, "", (320, 320), score_thresh, nms_thresh, top_k
        )
        self._max_input_side = max_input_side
        self._input_size: tuple[int, int] | None = None

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        h, w = image_bgr.shape[:2]
        scale = 1.0
        if self._max_input_side > 0 and max(h, w) > self._max_input_side:
            scale = self._max_input_side / max(h, w)
            image_bgr = cv2.resize(image_bgr, (round(w * scale), round(h * scale)), cv2.INTER_AREA)
        size = (image_bgr.shape[1], image_bgr.shape[0])
        if size != self._input_size:
            self._net.setInputSize(size)
            self._input_size = size
        _, faces = self._net.detect(image_bgr)
        if faces is None:
            return []
        # Row layout: x, y, w, h, 5 x (kx, ky), score.
        detections = []
        for row in faces:
            x, y, bw, bh = (row[:4] / scale).tolist()
            keypoints = (row[4:14].reshape(5, 2) / scale).astype(np.float32)
            detections.append(Detection((x, y, x + bw, y + bh), float(row[14]), keypoints))
        return detections
