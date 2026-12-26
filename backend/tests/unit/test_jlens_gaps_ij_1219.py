"""Gaps G-I and G-J found 2026-12-19 (suite `0xcc/HANDOFF_2026-12-19.md`).

G-I `export_jlens_handoff` told an agent its call waited for the operator, but the call ran directly. The design is
    045 FR-13 (A12): the REST GPU gate files an approval for an agent OTHER than the MCP pod, and the pod is exempt
    (as for fit_jlens_artifact and start_jlens_pass_at_k, whose tools are plain posts). So the description now says the
    MCP call queues at once, and this file pins description and gate TOGETHER: change either alone and it goes red.
G-J `get_jlens_interventions` answered every record whole (~100 KB) and no record key. It now answers one compact row
    per record with `record_key`, paged (`view=summary`, offset, limit, total); `get_jlens_intervention_record`
    (`GET /jlens/interventions/{record_key}`) reads one whole; the full REST list carries `record_key` too. The UI
    twin is the handoff card's "Record" button (`HandoffExportCard.gapJ.test.tsx`).

Wiring controls (2026-12-19, each RED, restored by cp + cmp): see the commit message of the commit adding this file.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

KEY_FIELDS = {"record_key", "primitive", "direction_token", "layers", "evidence_rung", "separated_from_control",
              "eligible", "intervened_top1_rate", "control_top1_rate"}


def _record(token: str, layers: list[int], rate: float = 0.5) -> dict:
    return {
        "steering_recipe": {"primitive": "coordinate_swap", "direction_token": token, "target_token": " Juniper",
                            "layers": layers, "positions": "all", "strength": None,
                            "direction_basis": "jacobian_pullback", "direction_source": "token"},
        "evidence": {"intervened_top1": {"rate": rate, "low": 0.1, "high": 0.9},
                     "control_top1": {"rate": 0.0, "low": 0.0, "high": 0.1},
                     "baseline_top1": {"rate": 0.0}, "separated_from_control": True,
                     "per_seed_padding": "x" * 4000},
        "evidence_rung": 2, "n_trials": 24, "control": {"seed": 3, "k": 1, "seeds": [3, 4, 5]},
        "gate": {"state": "go"},
    }


@pytest.fixture
def lens(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.support.jlens_gate_fixtures import make_artifact

    ref = make_artifact(tmp_path, "org/m")
    service = JLensArtifactService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    for i in range(3):
        service.record_intervention_result("org/m", _record(f" Cisco{i}", [16 + i], rate=0.1 * (i + 1)))
    return SimpleNamespace(ref=ref, service=service)


# ── G-J: the compact list, paging, the full record by key ─────────────────────────────────────────────────────────


async def test_the_summary_is_compact_keyed_and_paged(lens):
    from src.api.v1.endpoints.jlens import intervention_records
    from src.services import jlens_handoff_builder as hb

    whole = await intervention_records(lens.ref.slug, view="full", offset=0, limit=None)
    assert whole.total == 3 and len(whole.records) == 3
    keys = [hb.record_key(r) for r in lens.service.intervention_results(lens.ref)]
    assert [r["record_key"] for r in whole.records] == keys  # the full list names its records too
    page = await intervention_records(lens.ref.slug, view="summary", offset=1, limit=1)
    assert (page.view, page.total, page.offset) == ("summary", 3, 1)
    [row] = page.records
    assert row["record_key"] == keys[1] and KEY_FIELDS <= set(row)
    assert row["intervened_top1_rate"] == pytest.approx(0.2) and row["control_top1_rate"] == 0.0
    assert "evidence" not in row and "gate" not in row and "steering_recipe" not in row
    assert len(str(page.records)) * 5 < len(str(whole.records[1]))  # the bulk stays in the full record


def test_one_record_whole_by_key(lens):
    from src.api.v1.endpoints.jlens import intervention_record_route
    from src.services import jlens_handoff_builder as hb

    record = lens.service.intervention_results(lens.ref)[2]
    read = intervention_record_route(hb.record_key(record))
    assert read.slug == lens.ref.slug and read.record == record
    with pytest.raises(HTTPException) as caught:
        intervention_record_route("ir_ffffffffffffffff")
    assert caught.value.status_code == 404
    assert caught.value.detail["code"] == "jlens_intervention_record_unknown"


def test_a_refit_drops_the_record_from_the_read(lens):
    from src.api.v1.endpoints.jlens import intervention_record_route
    from src.services import jlens_handoff_builder as hb

    key = hb.record_key(lens.service.intervention_results(lens.ref)[0])
    lens.ref.lens_path.write_bytes(b"refit")
    with pytest.raises(HTTPException):
        intervention_record_route(key)


def test_the_record_route_is_live():
    from src.core.approval_gate import iter_routes
    from src.main import app

    live = {(p, m) for p, r in iter_routes(app) for m in (r.methods or ())}
    assert ("/api/v1/jlens/interventions/{record_key}", "GET") in live


def test_the_tools_read_the_summary_and_one_record_once(monkeypatch):
    from tests.support import result_language_drive as drive
    from tests.support.live_registry import deployed_tools

    key = "ir_0123456789abcdef"
    tools = deployed_tools(monkeypatch)
    assert {"get_jlens_interventions", "get_jlens_intervention_record"} <= tools
    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/api/v1/jlens/artifacts/org--m/interventions$", status=200, body={
            "slug": "org--m", "lens_sha256": "1" * 64, "records": [], "view": "summary", "total": 0, "offset": 0})
        router.on("GET", rf"/api/v1/jlens/interventions/{key}$", status=200, body={
            "record_key": key, "slug": "org--m", "lens_sha256": "1" * 64, "record": {"n_trials": 24}})
        mcp = drive.build("read,jlens")
        listed = drive.call(mcp, "get_jlens_interventions", {"slug": "org--m", "offset": 5, "limit": 20})
        one = drive.call(mcp, "get_jlens_intervention_record", {"record_key": key})
    assert not listed.is_error, listed.content
    assert not one.is_error, one.content
    [get] = router.calls("GET", r"/interventions$")
    assert dict(get.url.params) == {"view": "summary", "offset": "5", "limit": "20"}
    assert len(router.calls("GET", rf"/interventions/{key}$")) == 1


# ── G-I: the export's description agrees with its gate ────────────────────────────────────────────────────────────


def _tool_description(monkeypatch, name: str) -> str:
    import asyncio

    from tests.support import result_language_drive as drive

    mcp = drive.build("read,jlens")
    [tool] = [t for t in asyncio.run(mcp.list_tools()) if t.name == name]
    return tool.description or ""


def test_the_export_says_what_its_gate_does(monkeypatch):
    """The live route's approval gate exempts the MCP pod, and the live tool says its call queues at once and takes
    no approval id; neither may change without the other."""
    from src.core.approval_gate import MCP_POD_AGENTS, _flat_dependencies, iter_routes
    from src.main import app
    from src.mcp_server.tools import howto

    gates = [dep.call for path, route in iter_routes(app)
             if path == "/api/v1/jlens/handoffs" and "POST" in (route.methods or ())
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    [gate] = gates
    assert gate.approval_action == "export_jlens_handoff"
    assert MCP_POD_AGENTS <= gate.exempt_agents  # the pod's call is not gated

    text = _tool_description(monkeypatch, "export_jlens_handoff")
    assert "QUEUES AT ONCE" in text
    assert "waits for the operator's approval" not in text and "an agent's call waits" not in text
    guide = "\n".join(howto.TOPICS.values())
    assert "`export_jlens_handoff` (a GPU start, queued at once" in guide
    assert "`export_jlens_handoff` (a GPU start: it waits for the operator" not in guide
    assert "re-call with the same arguments plus `approval_request_id`). Read the stored reports" not in guide
