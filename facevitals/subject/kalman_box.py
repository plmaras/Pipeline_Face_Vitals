"""Constant-velocity Kalman filter on a face box.

Stage: 2 (subject manager). Used by the tracker, one filter per track.

State (7): [cx, cy, s, r, vcx, vcy, vs]
    cx, cy : box centre (pixels); s: area (pixels^2); r: aspect ratio w/h
    (assumed constant, so it has no velocity); v*: velocities per frame.
Measurement (4): [cx, cy, s, r].

Why: between detections, and when a detection is missed, the filter predicts
where the face is now, so association and ROI placement stay stable. This is
the SORT formulation (Bewley et al., "Simple Online and Realtime Tracking", 2016).
"""

from __future__ import annotations

import numpy as np

from facevitals.core.types import BBoxXYXY


def xyxy_to_z(bbox: BBoxXYXY) -> np.ndarray:
    """Box (x0, y0, x1, y1) -> measurement [cx, cy, s, r], shape (4,)."""
    x0, y0, x1, y1 = bbox
    w, h = max(x1 - x0, 1e-6), max(y1 - y0, 1e-6)
    return np.array([x0 + w / 2, y0 + h / 2, w * h, w / h])


def x_to_xyxy(x: np.ndarray) -> BBoxXYXY:
    """State vector -> box (x0, y0, x1, y1)."""
    cx, cy, s, r = x[:4]
    s = max(s, 1e-6)
    w = float(np.sqrt(s * r))
    h = s / w
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


class KalmanBox:
    """Kalman filter for one box. ``predict()`` once per frame, ``update()`` when matched."""

    def __init__(self, bbox: BBoxXYXY, process_noise: float, measurement_noise: float) -> None:
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1.0  # position += velocity
        self.H = np.eye(4, 7)
        self.R = np.eye(4) * measurement_noise
        self.R[2:, 2:] *= 10.0  # area and aspect ratio are noisier than the centre
        self.Q = np.eye(7) * process_noise
        self.Q[4:, 4:] *= 0.01  # velocities change slowly
        self.Q[6, 6] *= 0.01
        self.P = np.eye(7) * 10.0
        self.P[4:, 4:] *= 1000.0  # unknown initial velocity
        self.x = np.zeros(7)
        self.x[:4] = xyxy_to_z(bbox)

    def predict(self) -> BBoxXYXY:
        if self.x[2] + self.x[6] <= 0:  # area must stay positive
            self.x[6] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.bbox

    def update(self, bbox: BBoxXYXY) -> None:
        z = xyxy_to_z(bbox)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ self.H) @ self.P

    @property
    def bbox(self) -> BBoxXYXY:
        return x_to_xyxy(self.x)
