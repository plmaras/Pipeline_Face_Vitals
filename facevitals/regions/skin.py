"""Skin masks.

Stage: 4 (regions). Constraints: C2 (skin tone), C7 (occlusion).
Inputs: BGR pixels. Outputs: boolean mask, True = usable skin pixel.

Why:
    Inside an ROI polygon there can be hair, a beard, glasses, a face mask or
    the background. Averaging those pixels dilutes the pulse. The mask keeps
    only skin-coloured pixels; the fraction of skin pixels per ROI is what makes
    an ROI valid or invalid (occlusion.py logic lives in the region analyzer).

YCrCb thresholds (Chai & Ngan, 1999): skin clusters in a compact region of
the Cr/Cb chroma plane that is largely independent of brightness and, to a
first approximation, of skin tone, because melanin mostly changes luma (Y).
We also reject very dark pixels (chroma is pure noise there) and nearly
saturated pixels (specular highlights; clipped values carry no pulse).

Extension point (pass 4): an adaptive masker or a segmentation model is just
another ``SkinMasker`` registered under a new name.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import cv2
import numpy as np

from facevitals.core.registry import SKIN_MASKERS


class SkinMasker(ABC):
    @abstractmethod
    def mask(self, image_bgr: np.ndarray) -> np.ndarray:
        """(H, W, 3) uint8 BGR -> (H, W) bool skin mask."""


@SKIN_MASKERS.register("ycrcb")
class YCrCbSkinMasker(SkinMasker):
    """Fixed-threshold YCrCb skin mask. All bounds are inclusive, 8-bit units."""

    def __init__(
        self,
        cr_range: tuple[int, int] = (133, 173),
        cb_range: tuple[int, int] = (77, 127),
        y_min: int = 20,
        max_channel: int = 250,
    ) -> None:
        self.lower = np.array([y_min, cr_range[0], cb_range[0]], dtype=np.uint8)
        self.upper = np.array([255, cr_range[1], cb_range[1]], dtype=np.uint8)
        self.max_channel = max_channel

    def mask(self, image_bgr: np.ndarray) -> np.ndarray:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, self.lower, self.upper) > 0
        not_saturated = image_bgr.max(axis=2) < self.max_channel
        return skin & not_saturated
