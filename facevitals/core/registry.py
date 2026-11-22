"""Plug-in registries: map a config name to an implementation class.

Stage: all (infrastructure).
Inputs: a name from config, e.g. ``detector: {name: yunet, ...}``.
Outputs: an instance of the registered class.

Why it exists:
    Detectors, landmarkers, pulse extractors, backends and dataset loaders must
    be swappable by changing config only (design principle 5, hard rule 6).
    A registry is just a dict from name to class. There is deliberately no
    auto-discovery: every plug-in module is imported explicitly in
    ``facevitals/core/plugins.py``, so you can always see where a class comes from.

Example:
    >>> DETECTORS = Registry("detector")
    >>> @DETECTORS.register("yunet")
    ... class YunetDetector(FaceDetector): ...
    >>> det = DETECTORS.create("yunet", model_path="...", score_thresh=0.6)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any


class RegistryError(KeyError):
    """Raised for unknown or duplicate plug-in names."""


class Registry:
    """A named mapping from plug-in name to class."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self._classes: dict[str, type] = {}

    def register(self, name: str) -> Callable[[type], type]:
        """Class decorator that registers ``cls`` under ``name``."""

        def decorator(cls: type) -> type:
            if name in self._classes:
                raise RegistryError(
                    f"{self.kind} '{name}' is already registered by {self._classes[name]!r}"
                )
            self._classes[name] = cls
            return cls

        return decorator

    def get(self, name: str) -> type:
        """Return the class registered under ``name``; loud error if missing."""
        if name not in self._classes:
            raise RegistryError(
                f"Unknown {self.kind} '{name}'. Registered: {self.names()}. "
                f"If it should exist, check that its module is imported in "
                f"facevitals/core/plugins.py and that its optional dependency is installed."
            )
        return self._classes[name]

    def create(self, name: str, **kwargs: Any) -> Any:
        """Instantiate the plug-in ``name`` with keyword arguments from config."""
        return self.get(name)(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._classes)

    def __contains__(self, name: str) -> bool:
        return name in self._classes


# One registry per kind of plug-in. Plug-ins register themselves into these
# when their module is imported (see plugins.py).
DETECTORS = Registry("detector")
LANDMARKERS = Registry("landmarker")
SKIN_MASKERS = Registry("skin masker")
TRACE_EXTRACTORS = Registry("trace pulse extractor")
VIDEO_EXTRACTORS = Registry("video pulse extractor")
BACKENDS = Registry("inference backend")
DATASETS = Registry("dataset loader")
OUTPUT_SINKS = Registry("output sink")
