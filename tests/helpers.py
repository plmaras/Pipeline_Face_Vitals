"""Test helpers: synthetic signals and stub pipeline components.

The stubs replace the model-based stages (detector, landmarker, ROI polygons)
so stages 5-9 and the runtime can be tested end-to-end on the synthetic patch
video without downloading models or using any real face.
"""

from __future__ import annotations

import numpy as np

from facevitals.core.config import FaceVitalsConfig, SyntheticConfig
from facevitals.core.types import (
    FaceGeometry,
    Frame,
    LockState,
    RoiMeasurement,
    SubjectEvent,
    SubjectState,
)
from facevitals.debug.synthetic import patch_box
from facevitals.regions.region_analyzer import RegionResult
from facevitals.runtime.analysis import WindowAnalyzer
from facevitals.runtime.core import PipelineComponents

PBV = np.array([0.33, 0.77, 0.53])


def relative_rgb(hr_bpm: float, fs_hz: float, seconds: float, noise: float = 0.0, seed: int = 0,
                 intensity_noise: float = 0.0) -> np.ndarray:  # fmt: skip
    """(T, 3) relative RGB traces: pulse along the PBV direction + optional noise.

    ``intensity_noise`` is common to all channels (brightness changes), which
    POS and CHROM are designed to reject.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs_hz)) / fs_hz
    pulse = np.sin(2 * np.pi * hr_bpm / 60 * t)
    x = 0.005 * pulse[:, None] * PBV / PBV.max()
    x += noise * rng.standard_normal(x.shape)
    if intensity_noise:
        slow = np.convolve(rng.standard_normal(t.size), np.ones(15) / 15, "same")
        x += intensity_noise * slow[:, None]
    return x


class StubSubject:
    """Always LOCKED on track 1 (first frame emits TARGET_ACQUIRED + BUFFER_RESET)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._first = True

    def step(self, frame: Frame) -> SubjectState:
        h, w = frame.image_bgr.shape[:2]
        events = (SubjectEvent.TARGET_ACQUIRED, SubjectEvent.BUFFER_RESET) if self._first else ()
        self._first = False
        return SubjectState((0.0, 0.0, float(w), float(h)), 1, 1.0, LockState.LOCKED, events)


class StubLandmarker:
    def landmarks(self, image_bgr: np.ndarray, bbox_xyxy) -> FaceGeometry:
        return FaceGeometry(np.zeros((478, 3), np.float32))


class PatchRegions:
    """'forehead' = the synthetic skin patch. Optionally reports the cheeks as occluded."""

    def __init__(self, syn: SyntheticConfig, occlude_cheeks: bool = False) -> None:
        self.syn = syn
        self.occlude_cheeks = occlude_cheeks

    def analyze(self, frame: Frame, geometry, want_ita: bool = False) -> RegionResult:
        x0, y0, x1, y1 = patch_box(self.syn, frame.t_sec)
        patch = frame.image_bgr[y0 + 2 : y1 - 2, x0 + 2 : x1 - 2].reshape(-1, 3)
        rgb = patch.mean(axis=0)[::-1].astype(np.float64)
        meas = [RoiMeasurement("forehead", rgb, patch.shape[0], 1.0, True)]
        if self.occlude_cheeks:
            nan = np.full(3, np.nan)
            meas += [RoiMeasurement(n, nan, 0, 0.1, False) for n in ("left_cheek", "right_cheek")]
        return RegionResult(meas)


def stub_components(cfg: FaceVitalsConfig, occlude_cheeks: bool = False) -> PipelineComponents:
    return PipelineComponents(
        StubSubject(), StubLandmarker(), PatchRegions(cfg.synthetic, occlude_cheeks),
        WindowAnalyzer(cfg),
    )  # type: ignore[arg-type]  # fmt: skip
