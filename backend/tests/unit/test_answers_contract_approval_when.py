"""ENH-015 helper A, item 4 (2026-12-01): the answers contract publishes WHEN each gated route waits.

miAssist ran miWorkbench's code to learn which gates are armed per call (`approval_gate.armed_routes(app)`; its
`adapters/routes.py` `MIWORKBENCH_CONDITIONAL_GATES`, train M-5 review R-1). Every gated entry of
`docs/schemas/miworkbench-answers-v1.json` now carries `x-approval-when` beside `x-approval-action`, in the suite's
convention (miDataworks `core/agent_origin.WHEN_MARKERS`, 022 FR-022.30; miAssist `classify_marker`/`when_tokens`):
`always`, or comma-separated `field:<location>.<name>` / `state:<name>` tokens. The text is derived from each arm's own
declaration (`approval_gate.declares`), resolved per route; nothing is listed by hand.

Proven here, on the COMMITTED file against the live app:
- every gated entry carries the marker, and no ungated entry does;
- the entries whose marker is not `always` are exactly `armed_routes(app)`;
- each `field:` token names a real parameter of the route at that location, read from the app's OpenAPI document
  (not from the resolver), and each `state:` token is a declared state;
- the marker parses as miAssist parses it (`always` alone, or only `field:`/`state:` tokens);
- the classifier rates the marker's arrival on a gated entry additive and any other change of it breaking.

Controls (record): an arm's declaration dropped (`require_consumed_approval` refuses it: the app does not import); the
marker not written in `contract_from` → red; `approval_when` answering `always` for an armed gate → red; the classifier
row dropped from `ADDITIVE_ROWS` → red.
"""
from __future__ import annotations

import json

import pytest

from src.api import contract_tools as tools
from src.api.answers_contract import DEFAULT_PATH


@pytest.fixture(scope="module")
def committed() -> dict:
    return json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def app():
    from src.main import app

    return app


def _key(method: str, path: str) -> str:
    return f"{method} {path}"


def _tokens(when: str) -> tuple[str, ...]:
    """miAssist's `when_tokens`, verbatim in effect: split on commas, strip, drop empties."""
    return tuple(t.strip() for t in str(when).split(",") if t.strip())


def test_every_gated_entry_says_when_it_waits(committed, app):
    from src.core.approval_gate import gate_conditions, gated_routes

    gated = {_key(m, p) for (m, p) in gated_routes(app)}
    conditions = {_key(m, p): w for (m, p), w in gate_conditions(app).items()}
    responses = committed["responses"]
    marked = {k for k, entry in responses.items() if tools.WHEN_MARKER in entry}
    assert marked == {k for k, entry in responses.items() if tools.APPROVAL_MARKER in entry}
    assert marked and marked <= gated
    for key in marked:
        assert responses[key][tools.WHEN_MARKER] == conditions[key], key


def test_the_conditional_entries_are_the_armed_routes(committed, app):
    """The question miAssist answered by running this app's code, now answered by the contract."""
    from src.core.approval_gate import WHEN_ALWAYS, armed_routes

    conditional = {k for k, entry in committed["responses"].items()
                   if entry.get(tools.WHEN_MARKER, WHEN_ALWAYS) != WHEN_ALWAYS}
    assert conditional == {_key(m, p) for (m, p) in armed_routes(app)}
    assert len(conditional) == 6, conditional  # recut, training control, settings PUT and DELETE, WSP evaluation, re-score


def _parameter_names(operation: dict, spec: dict, location: str) -> set[str]:
    if location in ("path", "query"):
        return {p["name"] for p in operation.get("parameters", []) if p.get("in") == location}
    schema = ((operation.get("requestBody") or {}).get("content") or {}).get("application/json", {}).get("schema", {})
    ref = schema.get("$ref", "")
    if ref.startswith("#/components/schemas/"):
        schema = spec["components"]["schemas"][ref.rsplit("/", 1)[1]]
    return set(schema.get("properties") or {})


def test_each_token_names_a_real_parameter_or_a_declared_state(committed, app):
    from src.core.approval_gate import STATE_CONDITIONS, WHEN_ALWAYS

    spec = app.openapi()
    checked = 0
    for key, entry in committed["responses"].items():
        when = entry.get(tools.WHEN_MARKER)
        if when is None:
            continue
        tokens = _tokens(when)
        if tokens == (WHEN_ALWAYS,):
            continue
        assert tokens and all(t.startswith(("field:", "state:")) for t in tokens), (key, when)
        method, path = key.split(" ", 1)
        operation = spec["paths"][path][method.lower()]
        for token in tokens:
            kind, _, rest = token.partition(":")
            if kind == "state":
                assert rest in STATE_CONDITIONS, (key, token)
            else:
                location, _, name = rest.partition(".")
                assert location in ("path", "query", "body"), (key, token)
                assert name in _parameter_names(operation, spec, location), (key, token)
            checked += 1
    assert checked == 6


def _gated_doc(**extra) -> dict:
    entry = {"200": {"type": "object"}, "202": {"type": "object"}, tools.APPROVAL_MARKER: "act", **extra}
    return {"responses": {"POST /x": entry}, "excluded": {}, "not_covered": {}, "$defs": {}}


def _rows(old: dict, new: dict) -> set[tuple[str, str, bool]]:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new)}


def test_the_marker_arriving_on_a_gated_entry_is_additive():
    assert tools.APPROVAL_CONDITION_PUBLISHED in tools.ADDITIVE_ROWS
    assert _rows(_gated_doc(), _gated_doc(**{tools.WHEN_MARKER: "always"})) == {
        (f"responses.POST /x.{tools.WHEN_MARKER}", tools.APPROVAL_CONDITION_PUBLISHED, False)}


@pytest.mark.parametrize("old,new", [
    ({tools.WHEN_MARKER: "always"}, {tools.WHEN_MARKER: "field:body.key"}),  # a gate's condition moved
    ({tools.WHEN_MARKER: "always"}, {}),  # the marker dropped
])
def test_any_other_change_of_the_marker_is_breaking(old, new):
    rows = _rows(_gated_doc(**old), _gated_doc(**new))
    assert rows and all(breaking for _, _, breaking in rows), rows


def test_the_marker_on_an_ungated_entry_is_breaking():
    old = {"responses": {"GET /y": {"200": {"type": "object"}}}, "excluded": {}, "not_covered": {}, "$defs": {}}
    new = json.loads(json.dumps(old))
    new["responses"]["GET /y"][tools.WHEN_MARKER] = "always"
    rows = _rows(old, new)
    assert rows and all(breaking for _, _, breaking in rows), rows
