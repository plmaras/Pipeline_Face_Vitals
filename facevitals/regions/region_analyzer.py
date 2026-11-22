"""Region & skin analysis: landmarks -> per-ROI mean RGB with validity.

Stage: 4. Constraints: C2, C6, C7, R3.
Inputs: raw ``Frame`` + ``FaceGeometry`` (or None).
Outputs: ``RegionResult`` = list of ``RoiMeasurement`` (+ polygons for overlays,
+ optional ITA sample).

Why:
    This is where pixels become numbers. Rules enforced here:
    * Means are computed from the RAW frame (hard rule 1); nothing in this
      module modifies pixels.
    * Only skin pixels inside the polygon are averaged.
    * An ROI whose skin fraction is below ``min_skin_fraction`` is INVALID, not
      just down-weighted. This is the basic occlusion / mask / beard handling (C7).

Extension points: ``RoiMeasurement.sub_id`` (pigment clusters, pass 4),
``pose_weight`` (pass 3), and extra reference traces (background patch, pass 2)
can be added to ``RegionResult`` without changing callers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from facevitals.core.config import RegionsConfig
from facevitals.core.registry import SKIN_MASKERS
from facevitals.core.types import FaceGeometry, Frame, RoiMeasurement
from facevitals.regions.ita import ita_from_pixels
from facevitals.regions.roi_definitions import ROI_POLYGONS
from facevitals.regions.skin import SkinMasker

_NAN_RGB = np.full(3, np.nan)


@dataclass(frozen=True, eq=False)
class RegionResult:
    measurements: list[RoiMeasurement]
    polygons_xy: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (K, 2) int32
    ita_deg: float | None = None  # sampled only on some frames (see RegionsConfig)


class RegionAnalyzer:
    def __init__(self, cfg: RegionsConfig, skin_masker: SkinMasker | None = None) -> None:
        unknown = [r for r in cfg.rois if r not in ROI_POLYGONS]
        if unknown:
            raise ValueError(f"Unknown ROIs {unknown}; defined: {sorted(ROI_POLYGONS)}")
        self.cfg = cfg
        self.skin_masker = skin_masker or SKIN_MASKERS.create(
            cfg.skin_masker.name, **cfg.skin_masker.params
        )

    def analyze(
        self, frame: Frame, geometry: FaceGeometry | None, want_ita: bool = False
    ) -> RegionResult:
        if geometry is None:
            return RegionResult([self._invalid(name) for name in self.cfg.rois])
        measurements, polygons, skin_pixels = [], {}, []
        for name in self.cfg.rois:
            poly = geometry.landmarks_xyz[list(ROI_POLYGONS[name]), :2].round().astype(np.int32)
            polygons[name] = poly
            meas, pixels = self._measure(frame.image_bgr, name, poly)
            measurements.append(meas)
            if meas.valid and want_ita:
                skin_pixels.append(pixels)
        ita = ita_from_pixels(np.concatenate(skin_pixels)) if skin_pixels else None
        return RegionResult(measurements, polygons, ita)

    def _measure(
        self, image_bgr: np.ndarray, name: str, poly: np.ndarray
    ) -> tuple[RoiMeasurement, np.ndarray]:
        """Mean RGB of skin pixels inside one polygon. Works on the polygon's
        bounding rectangle only, so cost scales with ROI size, not frame size."""
        h, w = image_bgr.shape[:2]
        x0, y0 = np.clip(poly.min(axis=0), 0, [w, h])
        x1, y1 = np.clip(poly.max(axis=0) + 1, 0, [w, h])
        if x1 - x0 < 2 or y1 - y0 < 2:
            return self._invalid(name), np.empty((0, 3), np.uint8)
        patch = image_bgr[y0:y1, x0:x1]
        inside = np.zeros(patch.shape[:2], np.uint8)
        cv2.fillPoly(inside, [poly - [x0, y0]], 1)
        inside = inside.astype(bool)
        n_inside = int(inside.sum())
        if n_inside == 0:
            return self._invalid(name), np.empty((0, 3), np.uint8)
        use = inside & self.skin_masker.mask(patch)
        pixels = patch[use]  # (N, 3) BGR
        n_skin = pixels.shape[0]
        skin_fraction = n_skin / n_inside
        valid = skin_fraction >= self.cfg.min_skin_fraction and n_skin >= self.cfg.min_pixels
        mean_rgb = pixels.mean(axis=0)[::-1].astype(np.float64) if n_skin else _NAN_RGB.copy()
        return RoiMeasurement(name, mean_rgb, n_skin, skin_fraction, valid), pixels

    @staticmethod
    def _invalid(name: str) -> RoiMeasurement:
        return RoiMeasurement(name, _NAN_RGB.copy(), 0, 0.0, False)
