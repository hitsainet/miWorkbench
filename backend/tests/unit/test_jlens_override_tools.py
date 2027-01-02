"""050 P4 task 4.4 (FR-050.15; D20; the operator's UI and MCP parity rule): the three override tools, on the LIVE
registry, against scripted backend answers.

* `request_jlens_override`, `revoke_jlens_override` and `list_jlens_overrides` are on the server as the deployed
  manifest builds it (`live_registry.deployed_tools`), not only importable.
* Each sends exactly one request, to its route, with exactly the body the route reads (payload and call count).
* An agent's request answers the route's pending 202 in the result language: `approval` pending, decided in
  miWorkbench, and never a `call_again_with` that would send an `approval_request_id` (an override is recorded at
  approval, never consumed).
* `get_approval_status` on an approved override (stored `acknowledge_jlens_ungated`) or revocation says it is recorded
  and names `list_jlens_overrides`; it never tells the agent to re-call with the id.
* A `jlens_ungated` refusal's first `next` is `request_jlens_override` for the refused use.

Controls (050_implementation_controls, P4 4.4): each tool's registration line, each tool's route call, the
`STORED_ACTIONS` row and the refusal's `next` entry.
"""
from __future__ import annotations

import pytest

from tests.support import result_language_drive as drive

CATEGORIES = "read,jlens"
SLUG = "org--model"
APPROVAL = "8b0e6f2c-1d1a-4f53-9f4c-0a1b2c3d4e5f"


def _pending(action: str) -> dict:
    from src.services.jlens_overrides import OverridePending

    return OverridePending(APPROVAL, action, {"slug": SLUG, "path_class": "intervention"}, duplicate=False).body()


def _record(**extra) -> dict:
    return {"approval_id": APPROVAL, "approved_at": "2026-12-09T20:00:00+00:00", "reason": "pilot",
            "lens_sha256": "a" * 64, "path_class": "intervention", "slug": SLUG, "requested_by": "agent:mcp",
            "decided_in": "miworkbench", **extra}


def test_the_three_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    tools = deployed_tools(monkeypatch)
    assert {"request_jlens_override", "revoke_jlens_override", "list_jlens_overrides"} <= tools


def test_request_sends_the_body_once_and_relays_the_pending_answer(monkeypatch):
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/overrides$", status=202, body=_pending("acknowledge_jlens_ungated"))
        mcp = drive.build(CATEGORIES)
        result = drive.call(mcp, "request_jlens_override",
                            {"slug": SLUG, "path_class": "intervention", "reason": "pilot run"})
    assert not result.is_error, result.content
    sent = router.calls("POST", r"/api/v1/jlens/overrides$")
    assert len(sent) == 1 and len(router.calls("POST", r"/jlens/")) == 1
    assert router.body(sent[0]) == {"slug": SLUG, "path_class": "intervention", "reason": "pilot run"}
    answer = result.structured_content
    assert answer["approval_request_id"] == APPROVAL and answer["status"] == "pending_approval"
    assert answer["action"] == "acknowledge_jlens_ungated"
    approval = answer["approval"]
    assert (approval["id"], approval["status"], approval["decide_in"], approval["then"]) == (
        APPROVAL, "pending", "miworkbench", "call_again_with")
    assert "call_again_with" not in approval  # never re-called with the id: the approval is not consumed
    assert "get_approval_status" in approval["summary"] and "header" not in approval["summary"]


def test_request_passes_a_standing_answer_through(monkeypatch):
    body = {"status": "standing", "override": _record(), "gate": {"state": "no_go"}}
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/overrides$", status=200, body=body)
        mcp = drive.build(CATEGORIES)
        result = drive.call(mcp, "request_jlens_override",
                            {"slug": SLUG, "path_class": "decomposition", "reason": "again"})
    assert not result.is_error, result.content
    assert result.structured_content["status"] == "standing"
    assert result.structured_content["override"]["approval_id"] == APPROVAL
    assert "approval" not in result.structured_content
    assert router.body(router.calls("POST", r"/api/v1/jlens/overrides$")[0])["path_class"] == "decomposition"


def test_revoke_sends_the_reason_to_the_grants_route_once(monkeypatch):
    with drive.routed(monkeypatch) as router:
        router.on("POST", rf"/api/v1/jlens/overrides/{APPROVAL}/revoke$", status=202,
                  body=_pending("revoke_jlens_override"))
        mcp = drive.build(CATEGORIES)
        result = drive.call(mcp, "revoke_jlens_override", {"approval_id": APPROVAL, "reason": "done"})
    assert not result.is_error, result.content
    sent = router.calls("POST", r"/jlens/")
    assert len(sent) == 1 and sent[0].url.path == f"/api/v1/jlens/overrides/{APPROVAL}/revoke"
    assert router.body(sent[0]) == {"reason": "done"}
    approval = result.structured_content["approval"]
    assert approval["status"] == "pending" and "call_again_with" not in approval
    # the tool side's MCP form (relayed), not the route's REST wording about an approval header
    assert "get_approval_status" in approval["summary"] and "header" not in approval["summary"]


@pytest.mark.parametrize("args,query", [({"slug": SLUG}, {"slug": SLUG}), ({}, {})])
def test_list_reads_the_listing_with_its_filter(monkeypatch, args, query):
    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/api/v1/jlens/overrides$", body={"overrides": [_record(revoked_at=None, standing=True)]})
        mcp = drive.build(CATEGORIES)
        result = drive.call(mcp, "list_jlens_overrides", args)
    assert not result.is_error, result.content
    sent = router.calls("GET", r"/api/v1/jlens/overrides$")
    assert len(sent) == 1 and dict(sent[0].url.params) == query
    assert result.structured_content["overrides"][0]["standing"] is True


def _status(monkeypatch, stored: str, native: str) -> dict:
    row = {"id": APPROVAL, "tool_name": stored, "status": native, "reason": None,
           "payload": {"slug": SLUG, "path_class": "intervention", "lens_sha256": "a" * 64, "reason": "pilot"},
           "created_at": "2026-12-09T00:00:00Z", "expires_at": None}
    with drive.routed(monkeypatch) as router:
        router.on("GET", rf"/mcp/approvals/{APPROVAL}$", body=row)
        mcp = drive.build(CATEGORIES)
        result = drive.call(mcp, "get_approval_status", {"approval_request_id": APPROVAL})
    assert not result.is_error, result.content
    return result.structured_content


@pytest.mark.parametrize("stored,tool", [("acknowledge_jlens_ungated", "request_jlens_override"),
                                         ("revoke_jlens_override", "revoke_jlens_override")])
def test_an_approved_override_reads_recorded_not_recall(monkeypatch, stored, tool):
    from src.mcp_server.result_language import NO_RECALL_APPROVED

    answer = _status(monkeypatch, stored, "approved")
    approval = answer["approval"]
    assert (approval["status"], approval["decide_in"], approval["action"]) == ("approved", "miworkbench", stored)
    assert "call_again_with" not in approval
    assert approval["summary"] == NO_RECALL_APPROVED[tool].format(tool=tool)
    assert answer["next"] == NO_RECALL_APPROVED[tool].format(tool=tool)
    assert [(s["tool"], s["args"]) for s in answer["next_steps"]] == [("list_jlens_overrides", {"slug": SLUG})]


def test_a_pending_override_polls(monkeypatch):
    answer = _status(monkeypatch, "acknowledge_jlens_ungated", "pending")
    assert answer["approval"]["status"] == "pending"
    assert [s["tool"] for s in answer["next_steps"]] == ["get_approval_status"]


def test_the_ungated_refusal_asks_for_the_override_of_the_refused_use():
    from src.services import jlens_gate
    from src.services.jlens_gate import GateBlock, PathClass

    block = GateBlock(applies=True, slug=SLUG, lens_sha256="a" * 64, state="no_go", decision="no_go",
                      identity_check="match")
    refusal = jlens_gate.ungated_refusal(block, PathClass.DECOMPOSITION)
    assert refusal.code == "jlens_ungated"
    first = refusal.next[0]
    assert first["tool"] == "request_jlens_override"
    assert first["arguments"] == {"slug": SLUG, "path_class": "decomposition"}
    assert first["needs"] == ["reason"]
