"""The `math_fixes` how-to topic (057 FTASKS 15.2, 15.5): it resolves through the live tool, teaches the three read
tools and the λ advice, names only live tools and real codes, and names every "math fixes" refusal a route sends."""
from __future__ import annotations

import re

from src.core.error_codes import CODES
from src.core.math_fixes import FIXES
from src.mcp_server.tools import howto
from tests.support import mcp_drive
from tests.support.next_calls import live_input_schemas

TAUGHT = {"list_math_fixes", "list_math_rerun_items", "get_math_fix_stamps", "get_l1_advice"}


def _named(text: str) -> set:
    return set(re.findall(r"`([a-z][a-z0-9_.-]+)`", text))


def test_the_topic_resolves_through_the_tool():
    from tests.unit.test_howto_topics import _jobs_server

    result = mcp_drive.call(_jobs_server(), "miworkbench_howto", {"topic": "math_fixes"})
    assert not result.is_error
    body = result.structured_content
    assert body["topic"] == "math_fixes" and body["guidance"] == howto.TOPICS["math_fixes"]


def test_the_overview_advertises_the_topic():
    assert re.search(r"^  math_fixes ", howto.TOPICS["overview"], re.M)


def test_every_named_tool_is_live_and_the_read_tools_are_taught():
    text = howto.TOPICS["math_fixes"]
    names = _named(text)
    assert TAUGHT <= names, sorted(TAUGHT - names)
    live = set(live_input_schemas())
    assert TAUGHT <= live, sorted(TAUGHT - live)
    from src.core.config import RUNTIME_KEYS

    fix_names = {f.split(".", 1)[1] for f in FIXES} | {"057.rung2", "057.<name>", "faithfulness/2"}
    unknown = names - live - set(CODES) - set(RUNTIME_KEYS) - fix_names - {
        "all", "generated", "top_n", "not_measurable", "interval_method", "relative_push", "nonunit_decoder",
        "cluster-definition", "circuit-definition", "steering-definition", "steering_v2_export_enabled",
        "activation_fn_kwargs.k", "count", "missing", "scope", "target_layer", "unchecked_kinds"}
    assert not unknown, sorted(unknown)


def test_every_sent_math_fixes_code_is_taught():
    codes = {c for c, e in CODES.items() if "math fixes" in e.families and not e.reserved}
    assert codes, "no live math-fixes codes: the guard would check nothing"
    text = howto.TOPICS["math_fixes"]
    missing = sorted(c for c in codes if f"`{c}`" not in text)
    assert not missing, missing
