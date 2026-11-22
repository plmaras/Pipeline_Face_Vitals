"""Stage 4: skin mask, ROI validity, ITA."""

from __future__ import annotations

import numpy as np

from facevitals.core.config import RegionsConfig
from facevitals.core.types import FaceGeometry, Frame
from facevitals.regions.ita import ita_deg, ita_from_pixels, ita_stratum
from facevitals.regions.region_analyzer import RegionAnalyzer
from facevitals.regions.roi_definitions import ROI_POLYGONS
from facevitals.regions.skin import YCrCbSkinMasker

SKIN_BGR = (115, 140, 190)


def test_skin_mask_accepts_skin_rejects_others() -> None:
    img = np.zeros((4, 4, 3), np.uint8)
    img[0] = SKIN_BGR
    img[1] = (60, 60, 60)  # grey wall
    img[2] = (200, 120, 40)  # blue shirt
    img[3] = (255, 255, 255)  # saturated highlight
    m = YCrCbSkinMasker().mask(img)
    assert m[0].all() and not m[1:].any()


def _geometry_with_polygon_at(name: str, x0: int, y0: int, size: int) -> FaceGeometry:
    """Place every landmark of ROI ``name`` on a circle inside the square at (x0, y0)."""
    lm = np.zeros((478, 3), np.float32)
    idx = list(ROI_POLYGONS[name])
    ang = np.linspace(0, 2 * np.pi, len(idx), endpoint=False)
    lm[idx, 0] = x0 + size / 2 + 0.45 * size * np.cos(ang)
    lm[idx, 1] = y0 + size / 2 + 0.45 * size * np.sin(ang)
    return FaceGeometry(lm)


def test_roi_valid_on_skin_invalid_when_occluded() -> None:
    img = np.full((200, 200, 3), 60, np.uint8)
    img[20:80, 20:80] = SKIN_BGR  # forehead on skin
    analyzer = RegionAnalyzer(RegionsConfig(rois=("forehead",)))
    on_skin = analyzer.analyze(
        Frame(img, 0.0, 0), _geometry_with_polygon_at("forehead", 20, 20, 60)
    )
    m = on_skin.measurements[0]
    assert m.valid and m.skin_fraction > 0.99
    np.testing.assert_allclose(m.mean_rgb, SKIN_BGR[::-1])  # RGB order, raw pixel values
    occluded = analyzer.analyze(
        Frame(img, 0.0, 0), _geometry_with_polygon_at("forehead", 120, 120, 60)
    )
    assert not occluded.measurements[0].valid
    none = analyzer.analyze(Frame(img, 0.0, 0), None)
    assert not none.measurements[0].valid


def test_ita_values_and_strata() -> None:
    assert abs(ita_deg(50.0, 10.0)) < 1e-9
    assert ita_deg(70.0, 10.0) > 55  # very light
    assert ita_stratum(60.0) == "I" and ita_stratum(30.0) == "III" and ita_stratum(-40.0) == "VI"
    light = ita_from_pixels(np.full((10, 3), (190, 205, 235), np.uint8))
    dark = ita_from_pixels(np.full((10, 3), (40, 60, 95), np.uint8))
    assert light > dark
