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
PLUGIN_MODULES: tuple[str, ...] = ("facevitals.supervisor.output",)

_loaded = False


def load_plugins() -> None:
    """Import all plug-in modules once. Safe to call many times."""
    global _loaded
    if _loaded:
        return
    for module_name in PLUGIN_MODULES:
        importlib.import_module(module_name)
        _log.debug("Loaded plug-in module %s", module_name)
    _loaded = True
