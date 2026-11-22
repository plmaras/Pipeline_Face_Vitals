"""Face detector interface.

Stage: 2 (subject manager).
Inputs: a BGR image. Outputs: list of ``Detection``.

Why it exists:
    Detectors are swappable by config (hard rule 6). Every detector returns the
    same ``Detection`` type, so the tracker never knows which one is running.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from facevitals.core.types import Detection


class FaceDetector(ABC):
    @abstractmethod
    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        """Detect faces in a (H, W, 3) uint8 BGR image."""
