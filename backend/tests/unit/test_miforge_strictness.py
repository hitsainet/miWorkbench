"""What the run-time check of miForge's answers refuses and what it lets through (046 MF6, FR-046.34, as amended by
the operator's MF6-STRICTNESS decision, 2026-11-28).

* **Breakage is refused** (`contract_mismatch`): a missing required field or a wrong type, at its JSON pointer, never
  the value.
* **An undeclared key passes**, logged (`miforge_undeclared_keys`, naming the tool, the route and the key's path) and
  counted (`miforge_client.DRIFT`, shown on the MCP pod's `/health` as `miforge_answers`).
* **Tests stay strict:** the same undeclared key in a JUDGED fake (an `httpx.MockTransport`) fails the fake check,
  so an invented key still fails CI. Only a test that names why its answer is off the contract
  (`mcp_drive.OffContractTransport`) reaches the run-time check with it.

Controls (0xcc/reviews/train_w1_review_2026-11-28.md):
  the check refuses on the strict form again (MF6 as first built)        → the two pass tests red
  the undeclared keys are not logged                                    → test_..._passes_logged_and_counted red
  `DRIFT.checked` not called                                            → the pass tests and the health test red
  the `/health` line dropped                                            → test_health_shows_the_undeclared_keys red
  `MiForgeReader.get` skips the check                                   → the refusal tests red
  `(MiForgeReader, "get", "miforge")` dropped from the fake check        → test_an_undeclared_key_still_fails_a_judged_fake red
"""
from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from src.mcp_server import miforge_client

CID = "wspc_31853e0db322"
SUMMARY_PATH = f"/api/v1/wsp/candidates/{CID}"
OFF = "an answer carrying a key miForge's vendored contract does not declare (MF6-STRICTNESS: it passes at run time)"


@pytest.fixture
def drift(monkeypatch):
    """A fresh count for this test (the process's `DRIFT` is module state)."""
    fresh = miforge_client.Drift()
    monkeypatch.setattr(miforge_client, "DRIFT", fresh)
    return fresh


def _get(handler, path: str, *, off_contract: "str | None" = OFF, tool: str = "t", **params):
    from tests.support.miforge_fakes import reader

    async def go():
        forge = reader("http://miforge.invalid", handler, tool, off_contract)
        try:
            return await forge.get(path, **params)
        finally:
            await forge.aclose()

    return asyncio.run(go())


def _runs(**top):
    from tests.support.miforge_fakes import run_row, runs_answer

    return {**runs_answer([run_row("run_a", "running", new_row_field="row value never logged")], "running"), **top}


def _summary(**top):
    from tests.support.miforge_fakes import candidate

    whole = candidate(CID, "wsp_c142ae55c756", "b" * 64)["summary"]
    return {**whole, **top}


# ── an undeclared key passes, logged and counted ──────────────────────────────────────────────────────────────────


def test_an_undeclared_key_passes_logged_and_counted(drift, caplog):
    body = _runs(invented_key="top value never logged")
    with caplog.at_level(logging.WARNING, logger="src.mcp_server.miforge_client"):
        response = _get(lambda r: httpx.Response(200, json=body), "/api/v1/runs", tool="gpu_preflight",
                        status="running")
    assert response.status_code == 200 and response.json() == body  # the answer is used as miForge sent it
    [record] = [r for r in caplog.records if r.getMessage().startswith(miforge_client.UNDECLARED)]
    line = record.getMessage()
    assert "tool=gpu_preflight" in line and "route='GET /api/v1/runs'" in line, line
    assert "keys=/invented_key,/runs/*/new_row_field" in line, line
    assert record.miforge_undeclared == {"tool": "gpu_preflight", "route": "GET /api/v1/runs", "status": 200,
                                         "revision": miforge_client.answer_checks().revision,
                                         "keys": ["/invented_key", "/runs/*/new_row_field"]}
    assert "never logged" not in caplog.text
    assert not [r for r in caplog.records if r.getMessage().startswith(miforge_client.REFUSED)]
    snap = miforge_client.drift_snapshot()
    assert (snap["answers_checked"], snap["answers_refused"], snap["answers_with_undeclared_keys"]) == (1, 0, 1)
    assert snap["undeclared_keys"] == [
        {"tool": "gpu_preflight", "route": "GET /api/v1/runs", "path": "/invented_key", "count": 1},
        {"tool": "gpu_preflight", "route": "GET /api/v1/runs", "path": "/runs/*/new_row_field", "count": 1}]


def test_a_whole_answer_is_counted_and_logs_nothing(drift, caplog):
    with caplog.at_level(logging.WARNING, logger="src.mcp_server.miforge_client"):
        from tests.support.miforge_fakes import run_row, runs_answer

        whole = runs_answer([run_row("run_a", "running")], "running")
        _get(lambda r: httpx.Response(200, json=whole), "/api/v1/runs", off_contract=None)  # a judged fake: whole
    assert not caplog.records
    assert (drift.answers_checked, drift.answers_with_undeclared_keys, drift.rows) == (1, 0, {})


def test_an_undeclared_key_inside_a_nullable_object_is_read_through_its_branch(drift, caplog):
    """`verdict` is `anyOf [WspVerdictReading, null]`: the key is found in the object branch (the one the published
    form accepted), not reported as the whole `anyOf` failing."""
    body = _summary()
    body["verdict"] = {**body["verdict"], "added_later": True}
    with caplog.at_level(logging.WARNING, logger="src.mcp_server.miforge_client"):
        _get(lambda r: httpx.Response(200, json=body), SUMMARY_PATH)
    assert "keys=/verdict/added_later" in caplog.text, caplog.text
    assert [row["path"] for row in drift.snapshot()["undeclared_keys"]] == ["/verdict/added_later"]


def test_the_count_keeps_a_bounded_number_of_rows(drift, monkeypatch):
    monkeypatch.setattr(miforge_client, "DRIFT_ROWS", 2)
    from tests.support.miforge_fakes import runs_answer

    for key in ("a", "b", "c", "a"):
        _get(lambda r, key=key: httpx.Response(200, json={**runs_answer([], "running"), key: 1}), "/api/v1/runs")
    snap = drift.snapshot()
    rows = {row["path"]: row["count"] for row in snap["undeclared_keys"]}
    assert rows["/a"] == 2 and "/c" not in rows and snap["undeclared_keys_other"] == 1, snap


# ── breakage is refused ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("change", "pointer", "rule"), [
    (lambda b: {**b, "runs": [{k: v for k, v in b["runs"][0].items() if k != "run_type"}]}, "/runs/0", "required"),
    (lambda b: {k: v for k, v in b.items() if k != "total"}, "/", "required"),
    (lambda b: {**b, "total": "SECRET text where a count belongs"}, "/total", "type"),
    (lambda b: {**b, "runs": [{**b["runs"][0], "last_step": "SECRET step"}]}, "/runs/0/last_step", "type"),
])
def test_breakage_is_refused_at_its_pointer_without_the_value(drift, caplog, change, pointer, rule):
    from tests.support.miforge_fakes import run_row, runs_answer

    body = change(runs_answer([run_row("run_a", "running")], "running"))
    with caplog.at_level(logging.WARNING, logger="src.mcp_server.miforge_client"), pytest.raises(
            miforge_client.ContractMismatch) as caught:
        _get(lambda r: httpx.Response(200, json=body), "/api/v1/runs", tool="gpu_preflight")
    answer = caught.value.answer()
    assert (answer["refused"], answer["pointer"], answer["miforge_route"]) == ("contract_mismatch", pointer,
                                                                               "GET /api/v1/runs")
    assert caught.value.rule == rule
    assert "SECRET" not in json.dumps(answer) + caplog.text
    assert (drift.answers_checked, drift.answers_refused, drift.answers_with_undeclared_keys) == (1, 1, 0)


def test_an_undeclared_key_beside_breakage_is_still_refused(drift):
    body = _runs(invented_key=1)
    body.pop("total")
    with pytest.raises(miforge_client.ContractMismatch):
        _get(lambda r: httpx.Response(200, json=body), "/api/v1/runs")
    assert drift.rows == {}


# ── the tools: an undeclared key passes, breakage is refused ──────────────────────────────────────────────────────


def _preflight(monkeypatch, handler, off_contract=OFF):
    from tests.unit import test_mcp_gpu_ops as g

    monkeypatch.delenv("MILLM_API_URL", raising=False)
    g._sibling_transports(monkeypatch, forge_handler=handler, forge_off_contract=off_contract)
    return g._call(g._tools(g.Recorder(g._studio()), miforge_api_url_override="http://forge.test"),
                   "gpu_preflight", gpu=g.CARD)


def test_gpu_preflight_uses_an_answer_with_an_undeclared_key(drift, monkeypatch, caplog):
    def handler(request):
        status = request.url.params["status"]
        from tests.support.miforge_fakes import run_row, runs_answer

        rows = [run_row(f"run_{status}", status)]
        return httpx.Response(200, json={**runs_answer(rows, status), "added_in_a_later_revision": [1]})

    with caplog.at_level(logging.WARNING, logger="src.mcp_server.miforge_client"):
        out = _preflight(monkeypatch, handler)
    block = out["miforge"]
    assert block["reachable"] is True and "refused" not in block, block
    assert [r["run_id"] for r in block["active_runs"]] == ["run_running", "run_pending"]
    assert block["active_run_count"] == 2
    assert caplog.text.count("miforge_undeclared_keys: tool=gpu_preflight") == 2, caplog.text
    assert drift.rows == {("gpu_preflight", "GET /api/v1/runs", "/added_in_a_later_revision"): 2}


def test_gpu_preflight_refuses_a_run_row_missing_a_required_field(drift, monkeypatch):
    from tests.support.miforge_fakes import run_row, runs_answer

    def handler(request):
        status = request.url.params["status"]
        row = {k: v for k, v in run_row("run_secret_text", status).items() if k != "run_type"}
        return httpx.Response(200, json=runs_answer([row], status))

    out = _preflight(monkeypatch, handler, off_contract="a run row without its run_type, which the reader refuses")
    block = out["miforge"]
    assert block["refused"] == "contract_mismatch" and block["pointer"] == "/runs/0", block
    assert "active_runs" not in block and out["verdict"] == "uncertain"
    assert "run_secret_text" not in json.dumps(out)


def test_import_wsp_candidate_uses_a_summary_with_an_undeclared_key(drift, monkeypatch, caplog):
    """The candidate summary gains a key: the import resolves and files its one approval as with a whole summary."""
    from tests.unit import test_wsp_tools_registered as w

    state = {"forge": w._Forge(summary={**w.SUMMARY, "added_in_a_later_revision": "x"}, off_contract=OFF)}

    def factory(url):
        from tests.support.miforge_fakes import reader

        return reader(url, lambda request: state["forge"].handler(request), "import_wsp_candidate", OFF)

    from src.mcp_server.tools import wsp

    monkeypatch.setattr(wsp, "_forge_client", factory)
    backend = w._Backend()
    with caplog.at_level(logging.WARNING, logger="src.mcp_server.miforge_client"):
        result = w._by_id(backend, {"candidate_id": w.CID, "acknowledgement": w.ACK})
    assert result["status"] == "pending_approval" and "refused" not in result, result
    assert [(c["method"], c["path"]) for c in backend.calls] == [("POST", "/mcp/approvals")]
    assert backend.calls[0]["json"] == {"tool_name": "import_wsp_candidate", "payload": w.CAND_FILED}
    assert "miforge_undeclared_keys: tool=import_wsp_candidate" in caplog.text
    assert drift.rows == {("import_wsp_candidate", "GET /api/v1/wsp/candidates/{candidate_id}",
                           "/added_in_a_later_revision"): 1}


# ── tests stay strict ─────────────────────────────────────────────────────────────────────────────────────────────


def test_an_undeclared_key_still_fails_a_judged_fake(drift):
    """The same answer the run-time check lets through fails the fake check when the fake does not say why it is off
    its contract: an invented key in a test fake is red in CI."""
    from tests.support import contract_fakes

    body = _runs(invented_key=1)
    try:
        with pytest.raises(contract_fakes.FakeAnswerError, match="fake miforge answer for GET /api/v1/runs"):
            _get(lambda r: httpx.Response(200, json=body), "/api/v1/runs", off_contract=None)
        assert contract_fakes.FAILURES and contract_fakes.FAILURES[-1].product == "miforge"
    finally:
        contract_fakes.FAILURES.clear()
    assert drift.answers_checked == 0, "the fake check must judge the answer before the run-time check sees it"


# ── the operator sees it ──────────────────────────────────────────────────────────────────────────────────────────


def test_health_shows_the_undeclared_keys(drift):
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_http_app, build_server

    _get(lambda r: httpx.Response(200, json=_runs(invented_key=1)), "/api/v1/runs", tool="gpu_preflight")
    settings = MCPSettings(auth_token="x" * 32, _env_file=None)
    mcp, client = build_server(settings)
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(204)),  # noqa: SLF001
                                     base_url="http://backend/api/v1")  # the legacy-names push /health schedules
    app = build_http_app(mcp, settings)

    async def health():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as c:
            body = (await c.get("/health")).json()
        task = mcp.legacy_names_push.task
        if task is not None:
            await task
        return body

    body = asyncio.run(health())
    shown = body["miforge_answers"]
    assert shown["contract"] == "miforge-answers-v1.json" and shown["answers_with_undeclared_keys"] == 1, shown
    assert {"tool": "gpu_preflight", "route": "GET /api/v1/runs", "path": "/invented_key", "count": 1} in shown[
        "undeclared_keys"]


# ── the boundary: a pinned document's OWN closure is its format's rule, not an undeclared key ─────────────────────


def test_a_pinned_documents_own_closure_is_breakage_and_an_open_place_is_not(drift):
    """The answer contract leaves its objects open, so a key it does not declare passes. A pinned WSP document
    (`miforge-wsp-patch-v1.json`) CLOSES its own objects (`additionalProperties: false` in miForge's published schema):
    a key there breaks the document format itself, which the backend's import refuses too (`wsp_patch.py` validates
    the manifest against the same vendored schema), so the reader refuses it at once rather than file an import that
    must fail. The run document's top level is open in its published form: an added key there passes, counted."""
    from tests.support.miforge_fakes import candidate

    whole = candidate(CID, "wsp_c142ae55c756", "b" * 64)
    _get(lambda r: httpx.Response(200, json={**whole["run"], "added_later": 1}), SUMMARY_PATH + "/run-document")
    assert [row["path"] for row in drift.snapshot()["undeclared_keys"]] == ["/added_later"]
    with pytest.raises(miforge_client.ContractMismatch) as caught:
        _get(lambda r: httpx.Response(200, json={**whole["manifest"], "added_later": 1}),
             SUMMARY_PATH + "/patch/patch.json")
    assert (caught.value.pointer, caught.value.rule) == ("", "additionalProperties")
