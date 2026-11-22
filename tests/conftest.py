"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from facevitals.core.config import SyntheticConfig

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def small_synth_cfg() -> SyntheticConfig:
    """A short, small synthetic clip so tests run fast."""
    return SyntheticConfig(hr_bpm=72.0, duration_sec=12.0, fps=30.0, width=96, height=72)
