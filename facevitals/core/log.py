"""Logging setup: one logger per stage.

Stage: all (infrastructure).

Why it exists:
    Library code never uses ``print`` (Section 7). Each stage logs to its own
    logger, ``facevitals.<stage>``, so you can turn on DEBUG for one stage only:

        logging.getLogger("facevitals.capture").setLevel(logging.DEBUG)

    Convention: INFO for state changes and summaries, DEBUG for per-frame details.
"""

from __future__ import annotations

import logging

STAGE_LOGGERS = (
    "capture",
    "quality",
    "subject",
    "geometry",
    "regions",
    "signals",
    "pulse",
    "hr",
    "supervisor",
    "runtime",
    "eval",
    "debug",
    "core",
)

_FORMAT = "%(asctime)s %(levelname)-7s %(name)-22s %(message)s"


def get_logger(stage: str) -> logging.Logger:
    """Return the logger for a pipeline stage, e.g. ``get_logger("capture")``."""
    if stage not in STAGE_LOGGERS:
        raise ValueError(f"Unknown stage logger '{stage}'. Known: {STAGE_LOGGERS}")
    return logging.getLogger(f"facevitals.{stage}")


def setup_logging(level: str = "INFO", stage_levels: dict[str, str] | None = None) -> None:
    """Configure the root ``facevitals`` logger once, from scripts (not library code).

    Args:
        level: default level for all stages, e.g. "INFO" or "DEBUG".
        stage_levels: per-stage overrides, e.g. {"capture": "DEBUG"}.
    """
    root = logging.getLogger("facevitals")
    root.setLevel(level.upper())
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_FORMAT, datefmt="%H:%M:%S"))
        root.addHandler(handler)
    root.propagate = False
    for stage, stage_level in (stage_levels or {}).items():
        get_logger(stage).setLevel(stage_level.upper())
