"""Plug-in registry behaviour."""

from __future__ import annotations

import pytest

from facevitals.core.plugins import load_plugins
from facevitals.core.registry import OUTPUT_SINKS, Registry, RegistryError


def test_register_get_create() -> None:
    reg = Registry("thing")

    @reg.register("a")
    class A:
        def __init__(self, x: int) -> None:
            self.x = x

    assert reg.get("a") is A
    assert reg.create("a", x=3).x == 3
    assert "a" in reg and reg.names() == ["a"]


def test_duplicate_and_unknown_names_are_loud() -> None:
    reg = Registry("thing")
    reg.register("a")(type("A", (), {}))
    with pytest.raises(RegistryError):
        reg.register("a")(type("B", (), {}))
    with pytest.raises(RegistryError, match="Unknown thing 'zzz'"):
        reg.get("zzz")


def test_plugins_fill_registries() -> None:
    load_plugins()
    assert "jsonl" in OUTPUT_SINKS
