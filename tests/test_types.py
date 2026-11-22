"""Data contracts: shape checks and hard rule 4 (no HR without confidence + flags)."""

from __future__ import annotations

import numpy as np
import pytest

from facevitals.core.types import (
    FaceGeometry,
    Frame,
    FrameQuality,
    OutputRecord,
    RoiMeasurement,
    StatusFlag,
    TraceWindow,
)


def test_frame_rejects_wrong_shape_and_dtype() -> None:
    with pytest.raises(ValueError):
        Frame(np.zeros((4, 4), np.uint8), 0.0, 0)
    with pytest.raises(ValueError):
        Frame(np.zeros((4, 4, 3), np.float32), 0.0, 0)
    Frame(np.zeros((4, 4, 3), np.uint8), 0.0, 0)


def test_extension_point_defaults() -> None:
    assert FrameQuality(luminance=10.0).noise is None
    geom = FaceGeometry(np.zeros((478, 3), np.float32))
    assert geom.pose_ypr_deg is None and geom.motion_vec is None
    roi = RoiMeasurement("forehead", np.zeros(3), 100, 0.9, True)
    assert roi.sub_id == 0 and roi.pose_weight == 1.0 and roi.key == "forehead"


def test_trace_window_shape_checks() -> None:
    t = np.arange(10) / 30.0
    TraceWindow(t, 30.0, {"forehead": np.zeros((10, 3))}, np.zeros(10, bool))
    with pytest.raises(ValueError):
        TraceWindow(t, 30.0, {"forehead": np.zeros((9, 3))}, np.zeros(10, bool))


def test_output_record_enforces_hard_rule_4() -> None:
    with pytest.raises(ValueError):
        OutputRecord(1.0, 0, 72.0, 0.8, flags=())
    with pytest.raises(ValueError):
        OutputRecord(1.0, 0, 72.0, 1.5, flags=(StatusFlag.OK,))
    with pytest.raises(ValueError):
        OutputRecord(1.0, 0, None, 0.0, flags=(StatusFlag.OK,))
    rec = OutputRecord(12.0, 3, 72.44, 0.81, (StatusFlag.MASKED_PARTIAL,), "F+LC")
    assert rec.to_json_dict() == {
        "t": 12.0,
        "id": 3,
        "hr": 72.4,
        "conf": 0.81,
        "flags": ["MASKED_PARTIAL"],
        "rois": "F+LC",
    }
