"""Video sources: recorded files and live cameras, with real timestamps.

Stage: 1 (capture).
Inputs: a video file path or a camera index.
Outputs: an iterator of ``Frame`` (raw BGR pixels + real timestamp + index).
Constraints: C4 (variable frame rate), R1 (offline and online).

Why it exists:
    Design principle 4: timestamps are ground truth for time. Phones and cheap
    webcams record at a *variable* frame rate, and low-bandwidth streams drop
    frames, so ``index / fps`` would be wrong. Every frame therefore carries the
    real time it was captured, and stage 5 resamples onto a uniform grid later.

    * ``VideoFileSource``: timestamps from the container (presentation
      timestamps). Reads every frame in order; never drops anything (offline
      runs must be deterministic, principle 8).
    * ``CameraSource``: timestamps from a monotonic clock taken right after the
      frame is grabbed. Accepts an optional camera controller (extension point,
      pass 2: exposure/gain/white-balance locking).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

import cv2

from facevitals.core.log import get_logger
from facevitals.core.types import Frame

_log = get_logger("capture")


class VideoSource(ABC):
    """Interface for anything that produces timestamped frames."""

    @abstractmethod
    def frames(self) -> Iterator[Frame]:
        """Yield frames in capture order. Timestamps are strictly increasing."""

    @property
    @abstractmethod
    def nominal_fps(self) -> float:
        """Frame rate claimed by the source. For information only; never used as time."""

    def close(self) -> None:  # noqa: B027 - optional hook, default no-op
        """Release resources. Safe to call more than once."""

    def __iter__(self) -> Iterator[Frame]:
        return self.frames()

    def __enter__(self) -> VideoSource:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class VideoFileSource(VideoSource):
    """Reads a video file frame by frame with container timestamps.

    Timestamp policy:
        OpenCV's ``CAP_PROP_POS_MSEC``, read right after ``read()``, gives the
        presentation timestamp of the frame just decoded (verified on CFR AVI
        and VFR MOV files). If a backend returns a non-increasing value, we
        cannot trust it for that frame: we use previous + one nominal period
        and log a warning (counted, reported at the end).
    """

    def __init__(self, path: str | Path, gap_warn_periods: float = 1.5) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise OSError(f"OpenCV could not open video: {self.path}")
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 0.0
        self._gap_warn_periods = gap_warn_periods
        self.n_fixed_timestamps = 0  # frames whose container timestamp was unusable
        self.n_gaps = 0  # timestamp steps longer than gap_warn_periods * nominal period
        _log.info(
            "Opened %s: %dx%d, nominal %.3f fps, %d frames (container estimate)",
            self.path.name,
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._fps,
            int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def frames(self) -> Iterator[Frame]:
        period_sec = 1.0 / self._fps if self._fps > 0 else 1.0 / 30.0
        t_prev: float | None = None
        index = 0
        while True:
            ok, image = self._cap.read()
            if not ok:
                break
            t_sec = self._cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            t_sec = self._checked_timestamp(t_sec, t_prev, period_sec, index)
            yield Frame(image_bgr=image, t_sec=t_sec, index=index)
            t_prev = t_sec
            index += 1
        _log.info(
            "Finished %s: %d frames, %d gaps, %d repaired timestamps",
            self.path.name,
            index,
            self.n_gaps,
            self.n_fixed_timestamps,
        )

    def _checked_timestamp(
        self, t_sec: float, t_prev: float | None, period_sec: float, index: int
    ) -> float:
        if t_prev is None:
            return t_sec
        if t_sec <= t_prev:
            self.n_fixed_timestamps += 1
            if self.n_fixed_timestamps == 1:
                _log.warning(
                    "Non-increasing container timestamp at frame %d (%.4f s <= %.4f s); "
                    "using previous + nominal period. Further cases are only counted.",
                    index,
                    t_sec,
                    t_prev,
                )
            return t_prev + period_sec
        if t_sec - t_prev > self._gap_warn_periods * period_sec:
            self.n_gaps += 1
            _log.debug("Timestamp gap at frame %d: %.1f ms", index, 1000 * (t_sec - t_prev))
        return t_sec

    def close(self) -> None:
        self._cap.release()


class CameraSource(VideoSource):
    """Live camera with capture-clock timestamps.

    Args:
        index: OpenCV device index.
        width, height, fps: requested settings; the driver may ignore them
            (the actual values are logged).
        controller: extension point (pass 2). Any object with an
            ``attach(capture: cv2.VideoCapture) -> None`` method, e.g. a
            controller that locks exposure, gain and white balance. None = no-op.
    """

    def __init__(
        self,
        index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        controller: Any | None = None,
    ) -> None:
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise OSError(f"OpenCV could not open camera {index}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_FPS, fps)
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or fps
        self.controller = controller
        if controller is not None:
            controller.attach(self._cap)
        _log.info(
            "Opened camera %d: requested %dx%d@%.1f, got %dx%d@%.1f",
            index,
            width,
            height,
            fps,
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            self._fps,
        )

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def frames(self) -> Iterator[Frame]:
        t0: float | None = None
        index = 0
        while True:
            # grab() returns as soon as the frame is captured; take the clock
            # right after it, before the (slower) decode in retrieve().
            if not self._cap.grab():
                _log.warning("Camera grab failed after %d frames; stopping", index)
                break
            t_now = time.monotonic()
            ok, image = self._cap.retrieve()
            if not ok:
                _log.warning("Camera retrieve failed at frame %d; skipping", index)
                continue
            if t0 is None:
                t0 = t_now
            yield Frame(image_bgr=image, t_sec=t_now - t0, index=index)
            index += 1

    def close(self) -> None:
        self._cap.release()


class ImageSequenceSource(VideoSource):
    """Frames stored as image files with timestamps in their names (e.g. PURE).

    Args:
        paths: image files (any order; sorted by timestamp here).
        timestamps_sec: one timestamp per path in seconds (any origin; shifted so
            the first frame is at t = 0).
    """

    def __init__(self, paths: list[Path], timestamps_sec: list[float]) -> None:
        if len(paths) != len(timestamps_sec) or not paths:
            raise ValueError("ImageSequenceSource needs one timestamp per image (and >= 1 image)")
        order = sorted(range(len(paths)), key=lambda i: timestamps_sec[i])
        self._paths = [paths[i] for i in order]
        t = [timestamps_sec[i] for i in order]
        self._t = [ti - t[0] for ti in t]
        span = self._t[-1] if len(self._t) > 1 else 0.0
        self._fps = (len(self._t) - 1) / span if span > 0 else 0.0
        _log.info("Image sequence: %d frames, %.2f s, ~%.2f fps", len(self._t), span, self._fps)

    @property
    def nominal_fps(self) -> float:
        return self._fps

    def frames(self) -> Iterator[Frame]:
        for index, (path, t_sec) in enumerate(zip(self._paths, self._t, strict=True)):
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise OSError(f"Cannot read image {path}")
            yield Frame(image_bgr=image, t_sec=t_sec, index=index)
