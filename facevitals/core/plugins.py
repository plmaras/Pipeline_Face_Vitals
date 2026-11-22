"""Explicit import of every plug-in module, so registries get filled.

Stage: all (infrastructure).

Why it exists:
    Plug-ins register themselves when their module is imported. Instead of
    hidden auto-discovery, this file lists every plug-in module by hand, so
    "where does detector 'yunet' come from?" is always answered here.

    Plug-ins with heavy optional dependencies (mediapipe, torch, jax,
    onnxruntime) must import those libraries *lazily inside the class*, so
    importing the module itself never fails. If a dependency is missing, only
    that plug-in fails when it is created, with a clear error.
"""

from __future__ import annotations

import importlib
import logging

_log = logging.getLogger("facevitals.core")

# Add one line per plug-in module as milestones add them.
PLUGIN_MODULES: tuple[str, ...] = (
    # Stage 2: face detectors
    "facevitals.subject.detectors.yunet",
    # Stage 3: landmarkers (mediapipe itself is imported lazily inside the class)
    "facevitals.geometry.landmarkers.mediapipe_mesh",
    # Stage 4: skin maskers
    "facevitals.regions.skin",
    # Stage 7: classical pulse extractors
    "facevitals.pulse.classical.green",
    "facevitals.pulse.classical.chrom",
    "facevitals.pulse.classical.pos",
    # Stage 9: output sinks
    "facevitals.supervisor.output",
)

# Evaluation-only plug-ins (dataset loaders); need the eval extra (pandas, matplotlib).
EVAL_PLUGIN_MODULES: tuple[str, ...] = (
    "facevitals.eval.datasets.ubfc",
    "facevitals.eval.datasets.pure",
    "facevitals.eval.datasets.own",
)

_loaded: set[str] = set()


def load_plugins(include_eval: bool = False) -> None:
    """Import all plug-in modules once. Safe to call many times."""
    modules = PLUGIN_MODULES + (EVAL_PLUGIN_MODULES if include_eval else ())
    for module_name in modules:
        if module_name not in _loaded:
            importlib.import_module(module_name)
            _loaded.add(module_name)
            _log.debug("Loaded plug-in module %s", module_name)
