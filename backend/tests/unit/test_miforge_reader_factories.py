"""The two PRODUCTION miForge reader factories hand each tool the checked reader (W1 review, 2026-11-28).

Every tool test replaces `gpu_ops._forge_client` / `wsp._forge_client` with a fake (`tests/support/miforge_fakes.py`),
so the factories themselves ran in no test: a factory that named the other tool, or handed in a check that does
nothing, stayed green (controls R16, R16b, R17, R17b survived). Here each real factory is read for its wiring (the
tool's name, the process's compiled checks, the URL and the timeout), and each tool runs through its REAL factory with
only miForge's transport faked (`mcp_drive.patched_http`), so the run-time check refuses breakage and counts an
undeclared key under the tool's own name.

Controls (0xcc/reviews/train_w1_review_2026-11-28.md): R16, R16b, R17, R17b → red.
"""
from __future__ import annotations

import httpx
import pytest

from src.mcp_server import miforge_client
from tests.support import mcp_drive

OFF = "a planted miForge answer, judged by the run-time check only"


@pytest.mark.parametrize(("module", "tool", "timeout"), [("gpu_ops", "gpu_preflight", "SIBLING_TIMEOUT_S"),
                                                         ("wsp", "import_wsp_candidate", "FORGE_TIMEOUT_S")])
def test_each_factory_builds_the_checked_reader_for_its_tool(module, tool, timeout):
    import importlib

    mod = importlib.import_module(f"src.mcp_server.tools.{module}")
    reader = mod._forge_client("http://forge.test")
    try:
        assert isinstance(reader, miforge_client.MiForgeReader)
        assert reader.tool == tool
        assert reader.checks is miforge_client.answer_checks(), "the reader must use the process's compiled checks"
        assert type(reader.checks) is miforge_client.AnswerChecks
        assert str(reader._http.base_url) == "http://forge.test"  # noqa: SLF001
        assert reader._http.timeout == httpx.Timeout(getattr(mod, timeout))  # noqa: SLF001
    finally:
        import asyncio

        asyncio.run(reader.aclose())


@pytest.fixture
def drift(monkeypatch):
    fresh = miforge_client.Drift()
    monkeypatch.setattr(miforge_client, "DRIFT", fresh)
    return fresh


def test_gpu_preflight_through_its_real_factory(monkeypatch, drift):
    from tests.support.miforge_fakes import run_row, runs_answer
    from tests.unit import test_mcp_gpu_ops as g

    monkeypatch.delenv("MILLM_API_URL", raising=False)
    monkeypatch.delenv("MISERVER_API_URL", raising=False)

    seen = []

    def forge(request):
        seen.append(request.url.path)
        if request.url.path != "/api/v1/runs":
            return httpx.Response(200, json={"status": "healthy"})  # a health probe, not a miForge read
        status = request.url.params["status"]
        return httpx.Response(200, json={**runs_answer([run_row(f"r_{status}", status)], status), "added": 1})

    with mcp_drive.patched_http(monkeypatch, off_contract=OFF) as backend:
        backend.handler = forge  # only miForge is read here (no miServer URL; miWorkbench is the Recorder)
        out = g._call(g._tools(g.Recorder(g._studio()), miforge_api_url_override="http://forge.test"),
                      "gpu_preflight", gpu=g.CARD)
    assert out["miforge"]["reachable"] is True and out["miforge"]["active_run_count"] == 2, out["miforge"]
    assert drift.rows == {("gpu_preflight", "GET /api/v1/runs", "/added"): 2}
    assert drift.answers_checked == 2 and seen.count("/api/v1/runs") == 2, seen


def test_import_wsp_candidate_through_its_real_factory(monkeypatch, drift):
    """A summary missing a required key is refused by the real factory's reader, and nothing is filed."""
    from tests.unit import test_wsp_tools_registered as w

    broken = {k: v for k, v in w.SUMMARY.items() if k != "patch_sha256"}
    with mcp_drive.patched_http(monkeypatch, off_contract=OFF) as backend:
        backend.handler = lambda request: httpx.Response(200, json=broken)
        api = w._Backend()
        result = w._by_id(api, {"candidate_id": w.CID})
    assert result["refused"] == "contract_mismatch" and result["tool"] == "import_wsp_candidate", result
    assert api.calls == [] and (drift.answers_checked, drift.answers_refused) == (1, 1)
