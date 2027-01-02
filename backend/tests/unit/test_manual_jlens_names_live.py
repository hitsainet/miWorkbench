"""050 FR-050.34, FR-050.35 (FTASKS 8.3, 8.4): every tool, refusal code and route the J-Lens manual page and the Agent
Operator Guide name exists in the LIVE app.

* A J-lens call written `tool(arg, ...)` in the guide names a registered tool, and each argument is a property of that
  tool's input schema (from the built server, `live_input_schemas`).
* Every back-quoted name containing `jlens` is a registered tool or a registered error code (`CODES`).
* Every `METHOD /api/v1/...` the J-Lens page names is served by the real app (`app.openapi()`).

Fail-closed: each page must yield names to check, so a moved page or a changed quoting style cannot pass by matching
nothing. Negative controls (050 controls file, P8): a tool's registration removed -> red; a refusal code renamed in
the page -> red; a route path mistyped in the page -> red.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.core.error_codes import CODES
from src.mcp_server.route_map import normalise
from tests.support.next_calls import live_input_schemas

DOCS = Path(__file__).resolve().parents[3] / "manual" / "docs"
JLENS_PAGE = DOCS / "core-workflow" / "jlens.md"
GUIDE = DOCS / "advanced" / "agent-operator-guide.md"
PAGES = [JLENS_PAGE, GUIDE]

_CALL = re.compile(r"`([a-z][a-z0-9_]+)\(([^`)]*)\)`")
_QUOTED = re.compile(r"`((?:[a-z][a-z0-9_]*_)?jlens(?:_[a-z0-9_]+)?)`")
_ROUTE = re.compile(r"`(GET|POST|PUT|PATCH|DELETE) (/api/v1/[^`\s?]+)`")


def _text(page: Path) -> str:
    assert page.is_file(), page
    return page.read_text()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_quoted_jlens_name_is_a_live_tool_or_code(page):
    names = set(_QUOTED.findall(_text(page)))
    assert len(names) >= 5, (page.name, sorted(names))  # fail closed
    live = set(live_input_schemas())
    from src.core.config import Settings

    # ENH-016 055 (train 2): the page quotes the two runtime-budget settings by their keys; a key is a field of the
    # live Settings model, read from the model, not a hand list.
    import typing

    from src.schemas.wsp_scoring import JlensBundleKind

    # 056: the page names the two J-Lens WSP bundle kinds by value, read from the live answer type.
    kinds = set(typing.get_args(JlensBundleKind))
    unknown = sorted(names - live - set(CODES) - set(Settings.model_fields) - kinds)
    assert not unknown, (page.name, unknown)


def test_every_written_jlens_call_names_a_live_tool_and_its_arguments():
    """The guide writes J-lens calls as `tool(arg, ...)`; each is a live tool and each argument one of its inputs."""
    calls = [(tool, args) for tool, args in _CALL.findall(_text(GUIDE)) if "jlens" in tool]
    assert len(calls) >= 3, calls  # fail closed
    schemas = live_input_schemas()
    for tool, args in calls:
        assert tool in schemas, tool
        properties = set(schemas[tool].get("properties", {}))
        for arg in (a.strip().split("=")[0] for a in args.split(",")):
            if re.fullmatch(r"[a-z_]+", arg):
                assert arg in properties, (tool, arg, sorted(properties))


def test_every_route_the_jlens_page_names_is_served():
    from src.main import app

    served = {(m.upper(), normalise(p)) for p, ops in app.openapi()["paths"].items() for m in ops}
    routes = _ROUTE.findall(_text(JLENS_PAGE))
    assert len(routes) >= 8, routes  # fail closed: the gate, override and replication routes
    missing = sorted((m, p) for m, p in routes if (m, normalise(p)) not in served)
    assert not missing, missing
