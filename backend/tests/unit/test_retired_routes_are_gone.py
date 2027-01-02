"""ENH-014's ten retired routes are gone (PW3 FPRD Q-E3 (a), FR-3b.14, FR-3b.15; ENH-015 train debt, 2026-12-01).

PW3b marked them deprecated and served them one more release with `Deprecation: true`; Q-E3 (a) removes them in the
next miWorkbench train, as one breaking answers-contract revision, with miAssist's re-pin in the same release round.
They had no caller: no mounted UI call, no MCP tool, and no runtime caller in miAssist, miServer, miDataworks or miForge
(grep of their `origin/main` heads on 2026-12-01, recorded in the train record). `deprecation.RETIRED_ROUTES` names
each with the route that stays.

Pinned per route, on the live app:
* the OpenAPI document does not list it, and a request to it, with or without the agent header, answers 404 or 405
  (nothing matched it, so nothing ran; a retired path that fell through to another route would answer something else);
* the route that stays is still served;
* the committed answers contract, the UI call index, the approval vectors, the parity baseline and its sealed origin
  do not name it, and no frontend source sends it.

Controls (train record): each retired route's decorator put back (one at a time): red here and in the parity guard.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest

from src.core.approval_gate import AGENT_HEADER
from src.core.deprecation import DEPRECATED_ROUTES, RETIRED_ROUTES
from src.mcp_server.route_map import normalise

REPO = Path(__file__).resolve().parents[3]
ROUTES = sorted(RETIRED_ROUTES)


def _app():
    from src.main import app

    return app


def _concrete(path: str) -> str:
    return re.sub(r"\{[^}]+\}", "x0", path)


def test_the_ten_routes_are_the_decisions():
    """FR-3b.14 (A 45) and FR-3b.15's nine aliases, B 121 excepted (it un-dismisses, PW3b's finding)."""
    assert len(RETIRED_ROUTES) == 10
    assert ("POST", "/api/v1/datasets") in RETIRED_ROUTES and RETIRED_ROUTES[("POST", "/api/v1/datasets")] is None
    assert not any("/task-queue/" in p for _m, p in RETIRED_ROUTES)
    assert DEPRECATED_ROUTES == {}, "a route is deprecated again: list it, and remove it in the next train (Q-E3 (a))"


def test_no_retired_route_is_in_the_openapi_document():
    paths = _app().openapi()["paths"]
    served = {(m.upper(), p) for p, ops in paths.items() for m in ops}
    assert sorted(set(ROUTES) & served) == []
    marked = sorted((m.upper(), p) for p, ops in paths.items() for m, op in ops.items()
                    if isinstance(op, dict) and op.get("deprecated"))
    assert marked == [], f"routes marked deprecated but not listed in DEPRECATED_ROUTES: {marked}"


def test_the_contract_writer_accepts_exactly_these_removals():
    """`contract_tools.RETIRED_UNDER_V1` (standard library only, so literal) is this list, read from `not_covered`."""
    from src.api import contract_tools

    assert contract_tools.RETIRED_UNDER_V1 == {f"not_covered.{m} {p}" for m, p in RETIRED_ROUTES}


def _planted(tmp_path, extra: dict) -> tuple[Path, dict]:
    """A contract file one revision back: the committed body plus `extra` rows in `not_covered`."""
    from src.api import answers_contract as ac
    from src.api.contract_tools import render

    committed = ac.body_of(json.loads(ac.DEFAULT_PATH.read_text(encoding="utf-8")))
    old = json.loads(json.dumps(committed))
    old["not_covered"].update(extra)
    old["not_covered"] = dict(sorted(old["not_covered"].items()))
    path = tmp_path / ac.CONTRACT_FILENAME
    path.write_text(render(ac.finished(old, 5)), encoding="utf-8")
    return path, committed


def test_the_writer_takes_exactly_these_removals_as_one_revision(tmp_path):
    """Q-E3 (a)'s "one breaking answers-contract revision", on a planted file: the ten rows leaving `not_covered` are
    written as revision + 1; a removal of any other route is still refused, and the file is left as it was."""
    from src.api import answers_contract as ac

    reason = {"reason": "no tool or sibling calls it"}
    path, committed = _planted(tmp_path, {f"{m} {p}": reason for m, p in ROUTES})
    assert ac.write_contract(path, body=committed)["revision"] == 6
    (tmp_path / "other").mkdir()
    other, _ = _planted(tmp_path / "other", {"POST /api/v1/__not_retired": reason})
    before = other.read_bytes()
    with pytest.raises(ac.BreakingAnswerChange):
        ac.write_contract(other, body=committed)
    assert other.read_bytes() == before


def test_the_two_delete_twins_still_wait_for_the_operator():
    """The aliases B 85 and B 114 deleted with no gate (ENH-014 train review F1); their twins are gated."""
    from src.core.approval_gate import gated_routes

    gated = gated_routes(_app())
    assert gated[("DELETE", "/api/v1/saes/{sae_id}")] == "delete_sae"
    assert gated[("DELETE", "/api/v1/steering/experiments/{experiment_id}")] == "delete_experiment"


def test_each_twin_is_still_served():
    paths = _app().openapi()["paths"]
    for route, twin in RETIRED_ROUTES.items():
        if twin is None:
            continue
        method, path = twin.split(" ", 1)
        assert method.lower() in paths.get(path, {}), f"{route}: its twin {twin} is not served"


@pytest.mark.parametrize("route", ROUTES, ids=lambda r: f"{r[0]} {r[1]}")
@pytest.mark.parametrize("headers", [{}, {AGENT_HEADER: "mcp"}], ids=["ui", "agent"])
async def test_a_request_to_a_retired_route_matches_nothing(route, headers):
    method, path = route
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        r = await c.request(method, _concrete(path), json={}, headers=headers)
    assert r.status_code in (404, 405), (route, r.status_code, r.text[:300])


def _named(text: str) -> list[tuple[str, str]]:
    return [r for r in ROUTES if f'"{r[1]}"' in text or f'"{normalise(r[1])}"' in text]


def test_no_committed_document_names_a_retired_route():
    contract = json.loads((REPO / "docs/schemas/miworkbench-answers-v1.json").read_text(encoding="utf-8"))
    keys = {k for s in ("responses", "excluded", "not_covered") for k in contract[s]}
    assert sorted(f"{m} {p}" for m, p in ROUTES if f"{m} {p}" in keys) == []
    index = json.loads((REPO / "frontend/parity/ui-call-index.json").read_text(encoding="utf-8"))
    calls = {(e["method"], normalise(e["path"])) for e in index["entries"] + index.get("unmounted", [])}
    assert sorted(calls & {(m, normalise(p)) for m, p in ROUTES}) == []
    vectors = json.loads((REPO / "docs/schemas/miworkbench-approval-payload-vectors-v1.json").read_text(encoding="utf-8"))
    assert sorted({v["route"] for v in vectors["vectors"]} & {p for _m, p in ROUTES}) == []
    for name in ("baseline.json", "baseline_origin.json"):
        rows = json.loads((REPO / "backend/tests/support/parity" / name).read_text(encoding="utf-8"))["rows"]
        assert sorted({(r["method"], r["path"]) for r in rows} & {(m, normalise(p)) for m, p in ROUTES}) == [], name


def test_no_frontend_source_sends_a_retired_route():
    """The dead client functions went with their routes (`deleteSAEsBatch`, `deleteExperimentsBatch`). Read as text:
    the index above is the authority for what is SENT; this catches a function kept but never mounted."""
    needles = {"/saes/delete", "/steering/experiments/delete", "/settings/bulk", "/cluster-profiles/export-bundle",
               "deleteSAEsBatch", "deleteExperimentsBatch"}
    src = REPO / "frontend" / "src"
    assert src.is_dir(), src
    hits = [f"{p.relative_to(REPO)}: {n}" for p in src.rglob("*.ts*") for n in needles
            if n in p.read_text(encoding="utf-8")]
    assert hits == [], hits
