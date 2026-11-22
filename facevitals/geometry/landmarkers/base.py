"""Landmarker interface.

Stage: 3 (face geometry).
Inputs: full BGR frame + target box. Outputs: ``FaceGeometry`` in full-frame
pixel coordinates, or None if no face was found in the box.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from facevitals.core.types import BBoxXYXY, FaceGeometry


class Landmarker(ABC):
    @abstractmethod
    def landmarks(self, image_bgr: np.ndarray, bbox_xyxy: BBoxXYXY) -> FaceGeometry | None:
        """Landmarks of the face inside ``bbox_xyxy`` (pixels, full frame)."""
