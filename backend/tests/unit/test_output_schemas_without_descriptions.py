"""No output schema carries a `description` keyword (ENH-014 PW3 FR-3a.0, decision Q-A1 (a), 2026-11-30).

The generator (`scripts/generate_output_schemas.tool_schema`) drops every `description` keyword from every tool's
output schema, embedded documents included; a property NAMED `description` stays. Measured at W-6 (353 deployed tools):
`tools/list` 2,348,400 → 2,036,995 bytes. No deferring client loads an output schema (BRD Q17); the descriptions stay
in the contracts and in the input schemas and tool descriptions, which clients do load.

Read on the DEPLOYED server's `tools/list` (`live_registry.deployed_settings`), as a client receives it.

Control (record `0xcc/reviews/train_pw3a_2026-11-30.md`, P0): the generator's `without_descriptions(...)` call removed
and the schemas regenerated → red here.
"""
from __future__ import annotations

import asyncio
from typing import Any

import pytest

from tests.support import live_registry as lr


def _description_keywords(schema: Any, where: str) -> list[str]:
    """The dotted paths of every `description` KEYWORD (a string value outside a `properties` map)."""
    found: list[str] = []
    if isinstance(schema, list):
        for i, item in enumerate(schema):
            found += _description_keywords(item, f"{where}[{i}]")
    elif isinstance(schema, dict):
        for key, value in schema.items():
            if key == "description" and isinstance(value, str):
                found.append(f"{where}.description")
            elif key in ("properties", "$defs", "patternProperties", "dependentSchemas") and isinstance(value, dict):
                for name, sub in value.items():
                    found += _description_keywords(sub, f"{where}.{key}.{name}")
            else:
                found += _description_keywords(value, f"{where}.{key}")
    return found


@pytest.fixture(scope="module")
def listing():
    from src.mcp_server.server import build_server

    mp = pytest.MonkeyPatch()
    try:
        mcp, _client = build_server(lr.deployed_settings(mp), stdio=True)
        tools = asyncio.run(mcp.list_tools())
    finally:
        mp.undo()
    return [t.model_dump(mode="json", by_alias=True, exclude_none=True) for t in tools]


def test_no_output_schema_on_the_deployed_server_carries_a_description(listing):
    with_schema = [t for t in listing if t.get("outputSchema")]
    assert len(with_schema) > 300, len(with_schema)
    hits = {t["name"]: _description_keywords(t["outputSchema"], "outputSchema")[:3] for t in with_schema}
    hits = {name: paths for name, paths in hits.items() if paths}
    assert not hits, f"{len(hits)} output schemas carry a description keyword: {dict(sorted(hits.items())[:5])}"


def test_a_property_named_description_is_kept():
    from src.mcp_server.tool_classes import without_descriptions

    schema = {"type": "object", "description": "gone",
              "properties": {"description": {"type": "string", "description": "gone too"}}}
    assert without_descriptions(schema) == {"type": "object", "properties": {"description": {"type": "string"}}}


def test_the_input_schemas_and_tool_descriptions_keep_theirs(listing):
    """FR-3a.0 touches the output schemas only: what a client loads is unchanged."""
    assert all(t.get("description") for t in listing)
    assert sum(len(_description_keywords(t.get("inputSchema", {}), "in")) for t in listing) > 500
