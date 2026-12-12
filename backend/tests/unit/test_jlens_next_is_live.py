"""Every `next` a J-Lens gate refusal can carry names a live tool with arguments it accepts (050 FR-050.8, US-3).

Derived from `jlens_next.JLENS_NEXT` (filled by the constructors themselves), checked against the REAL server's
registry and each tool's input schema (`tests/support/next_calls.assert_next_calls_are_live`).
"""
from __future__ import annotations

import pytest

from src.services import jlens_next
from tests.support.next_calls import assert_next_calls_are_live, live_input_schemas


def test_the_registry_is_filled_by_the_constructors():
    assert len(jlens_next.JLENS_NEXT) >= 3


@pytest.mark.parametrize("name", sorted(jlens_next.JLENS_NEXT))
def test_each_constructor_names_a_live_tool_with_valid_arguments(name):
    constructor = jlens_next.JLENS_NEXT[name]
    entry = constructor.example()
    assert entry["tool"] == constructor.tool
    assert constructor.tool in live_input_schemas(), f"{name} names {constructor.tool!r}, not in the live registry"
    assert_next_calls_are_live([entry])
