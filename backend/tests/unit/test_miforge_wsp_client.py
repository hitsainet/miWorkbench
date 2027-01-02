"""ENH-010 044 FR-11 (FTASKS 12.1): the backend's miForge client, `services/miforge_wsp_client.py` (train W-2).

* not configured, refused, or answering a page that is not JSON is `Unavailable` with a reason — never an empty answer
  (the `miforge_block` lesson of `mcp_server/tools/gpu_ops.py`);
* a 4xx is miForge's own refusal by its code (`{"error": {"code", "message", "details"}}`);
* every request carries `X-Miforge-Agent: agent:miworkbench`, or miForge treats this app as the operator and a run it
  starts skips the operator's approval (P39, R1B-X2): asserted over a whole experiment in `test_wsp_experiments.py`,
  and per call here;
* a served file whose `X-Content-SHA256` does not match its bytes is not used.

Control (record `0xcc/reviews/train_w2_wsp_ui_2026-11-28.md`): drop the header from `MiForgeWsp`'s client → red here
and in `test_wsp_experiments.py::test_every_call_carries_the_agent_header`.
"""
from __future__ import annotations

import hashlib
import json

import httpx
import pytest

from src.services import miforge_wsp_client as mc

URL = "http://forge.test:8000"


def _client(handler, seen=None):
    def recording(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return handler(request)

    return mc.MiForgeWsp(URL, transport=httpx.MockTransport(recording))


def test_unset_url_answers_unavailable(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miforge_api_url", "")
    with pytest.raises(mc.Unavailable) as down:
        mc.MiForgeWsp()
    assert "MIFORGE_API_URL is not set" in down.value.reason
    assert down.value.answer() == {"unavailable": "miforge", "reason": down.value.reason}


def test_connection_refused_answers_unavailable_with_reason():
    def refuse(request):
        raise httpx.ConnectError("Connection refused", request=request)

    with pytest.raises(mc.Unavailable) as down:
        _client(refuse).list_endpoints()
    assert "unreachable" in down.value.reason and "Connection refused" in down.value.reason
    assert "/api/v1/wsp/endpoints" in down.value.reason


def test_non_json_is_not_an_empty_answer():
    page = lambda request: httpx.Response(200, text="<html>ingress</html>")  # noqa: E731
    with pytest.raises(mc.Unavailable) as down:
        _client(page).list_runs()
    assert "no JSON object" in down.value.reason


def test_a_5xx_is_unavailable_not_a_refusal():
    with pytest.raises(mc.Unavailable):
        _client(lambda r: httpx.Response(502, json={"error": {"code": "x"}})).get_run("wsr_1")


def test_a_4xx_is_miforges_refusal_by_its_code():
    body = {"error": {"code": "wsp_bundle_not_imported", "message": "not yet", "details": {"bundle": "b"}}}
    with pytest.raises(mc.Refused) as refused:
        _client(lambda r: httpx.Response(409, json=body)).start_run({"kind": "repair"})
    assert (refused.value.status, refused.value.code, refused.value.message) == (409, "wsp_bundle_not_imported",
                                                                                "not yet")
    assert refused.value.detail == {"bundle": "b"}


def test_every_call_carries_the_agent_header_and_its_route():
    seen = []
    client = _client(lambda r: httpx.Response(200, json={"runs": [], "endpoints": [], "ok": True}), seen)
    client.import_bundle("wsb_1", "a" * 64)
    client.get_bundle("a" * 64)
    client.start_run({"kind": "repair"})
    client.list_runs(7)
    client.get_run("wsr_1")
    client.get_run_record("wsr_1")
    client.get_approval("ap_1")
    client.evaluate("wspc_000000000001", "c" * 64)
    client.get_verdict("wspc_000000000001")
    client.list_endpoints()
    assert [r.headers.get("X-Miforge-Agent") for r in seen] == ["agent:miworkbench"] * 10   # miForge's literal
    assert [(r.method, r.url.path) for r in seen] == [
        ("POST", "/api/v1/wsp/bundles/import"), ("GET", f"/api/v1/wsp/bundles/{'a' * 64}"),
        ("POST", "/api/v1/wsp/runs"), ("GET", "/api/v1/wsp/runs"), ("GET", "/api/v1/wsp/runs/wsr_1"),
        ("GET", "/api/v1/wsp/runs/wsr_1/record"), ("GET", "/api/v1/approvals/ap_1"),
        ("POST", "/api/v1/wsp/candidates/wspc_000000000001/evaluate"),
        ("GET", "/api/v1/wsp/candidates/wspc_000000000001/verdict"), ("GET", "/api/v1/wsp/endpoints")]
    assert json.loads(seen[0].content) == {"owner": "miworkbench", "bundle_id": "wsb_1", "bundle_sha256": "a" * 64}
    assert json.loads(seen[7].content) == {"request_sha256": "c" * 64}
    assert seen[3].url.params["limit"] == "7"


def test_a_served_file_is_checked_against_its_stated_digest():
    data = b'{"run_id": "wsr_1"}'
    good = lambda r: httpx.Response(200, content=data, headers={"X-Content-SHA256": hashlib.sha256(data).hexdigest()})  # noqa: E731
    seen = []
    snapshot, stated = _client(good, seen).get_run_document_snapshot("wspc_000000000001", "wsv_1")
    assert snapshot == data and stated == hashlib.sha256(data).hexdigest()
    assert seen[0].url.params["verdict_id"] == "wsv_1"
    bad = lambda r: httpx.Response(200, content=data, headers={"X-Content-SHA256": "0" * 64})  # noqa: E731
    with pytest.raises(mc.Unavailable):
        _client(bad).get_patch("wspc_000000000001", "edit.npz")
    with pytest.raises(ValueError):
        _client(good).get_patch("wspc_000000000001", "../x")


def test_the_heldout_uses_read_carries_the_agent_header_too():
    """Review W-2: the bundle route's read of miForge's held-out uses (`wsp_heldout_uses`) is a call of this app to
    miForge like the client's, so it carries the same header. Control: drop `headers=` there → red."""
    import httpx

    from src.services.wsp_heldout_uses import read_heldout_uses

    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"heldout_uses": []})

    assert read_heldout_uses("http://miforge.test", transport=httpx.MockTransport(handler)) == []
    (request,) = seen
    assert request.url.path == "/api/v1/wsp/heldout-uses"
    assert request.headers.get("X-Miforge-Agent") == "agent:miworkbench"
