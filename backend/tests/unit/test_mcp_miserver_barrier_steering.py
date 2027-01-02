"""ENH-019 070-C (FR-070.10; FTASKS 14.1, 14.2; D8, D38): the five barrier-steering relays.

`miserver_preview_barrier_steering` (070 debt TD-056-1), `miserver_arm_barrier_steering`,
`miserver_disarm_barrier_steering`, `miserver_barrier_steering_status` and `miserver_barrier_steering_captures` are in
the LIVE registry, each sends exactly ONE request to miServer 056's route (method, path, body and query asserted) and
answers miServer's body unchanged: a pending approval (actions `barrier_steer_arm` / `barrier_steer_disarm`) and a
`BARRIER_STEER_*` refusal keep their fields and codes; miServer absent reads `{"unavailable": "miserver", "reason"}`.
No local α check, no local refusal code. The captures relay returns user text: it neither logs it nor caches it. The
preview relay withholds miServer's `confirm_token` (D35: only the operator's dialog sends it back).

070 debt (D48): the two GATED relays read miServer's approval queue first (`GET /api/approvals/actions`, ENH-008) and
fail closed: a miServer without the queue, or whose queue does not gate the action, is refused and sent nothing. The
reads do not read the queue.

Controls (FTASKS 14.5) are recorded in the 070-C report: registration removed → live-registry red; wrong path →
payload red; a local α check refusing α = 1 → `test_refusal_returned_verbatim` red.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from src.mcp_server.tools import miserver_probes as probe_tools
from tests.support.external_ctx import make_ctx

TOOLS = ("miserver_preview_barrier_steering", "miserver_arm_barrier_steering", "miserver_disarm_barrier_steering",
         "miserver_barrier_steering_status", "miserver_barrier_steering_captures")
BARRIER_ACTIONS = ["barrier_steer_arm", "barrier_steer_disarm"]
QUEUE = "/api/approvals/actions"
SENTINEL = "SENTINEL-steered-reply-7f3a91"
STATUS = {"enabled": True, "fail_mode": "refuse", "limits": {"max_armed": 4}, "layers": [], "standing": [],
          "recent_disarms": []}
CAPTURES = {"captures": [{"id": 1, "probe_id": "pr_b1", "prompt": SENTINEL, "reply": SENTINEL, "created_at": "2026-12-27T20:00:00Z"}],
            "retention_days": 7, "capture_active": {"probe_ids": ["pr_b1"], "until": None}}


class _MiServer:
    """One answer per call; every request recorded whole. The approval queue's action list (`GET
    /api/approvals/actions`) is answered from `actions` (None: no queue, 404) and recorded in `queue_reads`, apart
    from the steering requests in `seen`."""

    def __init__(self, status: int = 200, body: Any = None, headers: dict | None = None, down: bool = False,
                 actions: Any = "barrier"):
        self.status, self.body, self.headers, self.down = status, body, headers or {}, down
        self.actions = list(BARRIER_ACTIONS) if actions == "barrier" else actions
        self.seen: list[tuple[str, str, dict, Any]] = []
        self.queue_reads = 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        from tests.support.miserver_fakes import approval_actions, envelope, pending_data

        if self.down:
            raise httpx.ConnectError("miServer is not there")
        if request.url.path == QUEUE:
            self.queue_reads += 1
            if self.actions is None:
                return httpx.Response(404, json={"detail": "Not Found"})
            return httpx.Response(200, json=envelope(approval_actions(self.actions)))
        self.seen.append((request.method, request.url.path, dict(request.url.params),
                          json.loads(request.content) if request.content else None))
        body = self.body
        if self.status < 300 and not (isinstance(body, dict) and "success" in body):
            # miServer's answer as its contract has it (FR-046.24): the management envelope around `data`, `data`
            # completed by the route's definition (a 202 is its `ApprovalPending`). The client unwraps the envelope.
            body = envelope(pending_data(**body) if self.status == 202 else answer_for(request.url.path, body))
        return httpx.Response(self.status, json=body, headers=self.headers)


def answer_for(path: str, body: Any) -> Any:
    """`body` completed by the contract definition of the barrier-steering route at `path`."""
    from tests.support.miserver_fakes import complete_def

    for suffix, name in (("/steer/preview", "BarrierSteerPreview"), ("/steer/disarm", "BarrierSteerDisarmOutcome"),
                         ("/steer", "BarrierSteerArmOutcome"), ("/steering/captures", "BarrierSteerCaptures"),
                         ("/steering", "BarrierSteeringStatus")):
        if path.endswith(suffix):
            return complete_def(name, body)
    raise AssertionError(f"no barrier-steering definition for {path}")


def _registered(fake: _MiServer, gate_ok: bool = True):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.client import MiWorkbenchClient
    from src.mcp_server.miserver_client import MiServerClient
    from tests.support.mcp_drive import transport_for

    miserver = MiServerClient("http://millm.test")
    miserver._http = httpx.AsyncClient(base_url="http://millm.test",  # noqa: SLF001
                                       transport=transport_for(fake.handler))
    gate = MagicMock()
    gate.check = AsyncMock(return_value=(gate_ok, None if gate_ok else "miServer health check failed"))
    mcp = MCPServer("test")
    probe_tools.register(mcp, miserver, gate, make_ctx(MiWorkbenchClient("http://miworkbench.test")))
    return mcp, gate


def _call(mcp, name: str, **kwargs):
    return asyncio.run(mcp._tool_manager._tools[name].fn(**kwargs))  # noqa: SLF001


@pytest.mark.parametrize("name", TOOLS)
def test_the_tool_is_in_the_live_registry(monkeypatch, name):
    from tests.support.live_registry import deployed_tools

    assert name in deployed_tools(monkeypatch)


# ── one request each, payload asserted ──────────────────────────────────────────────────────────────────────────────

def test_miserver_arm_barrier_steering_relays_once_with_payload():
    answer = {"probe_id": "pr_b1", "state": "armed", "alpha": 0.05}
    fake = _MiServer(body=answer)
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_arm_barrier_steering", probe_id="pr_b1", alpha=0.05)
    assert fake.seen == [("POST", "/api/probes/pr_b1/steer", {}, {"alpha": 0.05})]
    assert fake.queue_reads == 1
    assert out == answer_for("/steer", answer)


def test_miserver_arm_barrier_steering_without_alpha_sends_an_empty_body():
    """miServer's default (the definition's `alpha_recommended`) applies: no α is invented here."""
    fake = _MiServer(body={"state": "armed"})
    mcp, _ = _registered(fake)
    _call(mcp, "miserver_arm_barrier_steering", probe_id="pr_b1")
    assert fake.seen == [("POST", "/api/probes/pr_b1/steer", {}, {})]


def test_miserver_disarm_barrier_steering_relays_once_with_payload():
    answer = {"changed": True, "state": "disarmed", "reason": "operator"}
    fake = _MiServer(body=answer)
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_disarm_barrier_steering", probe_id="pr_b1")
    assert fake.seen == [("POST", "/api/probes/pr_b1/steer/disarm", {}, None)]
    assert fake.queue_reads == 1
    assert out == answer_for("/steer/disarm", answer)


PREVIEW = {"probe_id": "pr_b1", "alpha": 0.1, "refusal": None,
           "facts": {"probe": "pr_b1", "alpha": 0.1, "alpha_range": [0.001, 0.3], "parity": {"passed": True}},
           "confirm_token": "tok-only-the-operator-sends-this"}


def test_miserver_preview_barrier_steering_relays_once_with_payload():
    """TD-056-1: the gates' verdict before an arm is filed. One GET with the α; no queue read (a read files nothing);
    miServer's answer unchanged but for `confirm_token`, which only the operator's dialog sends back (D35): it is
    answered `null`, so the answer keeps the shape miServer's contract requires (revision 30) without the token."""
    fake = _MiServer(body=PREVIEW)
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_preview_barrier_steering", probe_id="pr_b1", alpha=0.1)
    assert fake.seen == [("GET", "/api/probes/pr_b1/steer/preview", {"alpha": "0.1"}, None)]
    assert fake.queue_reads == 0
    assert out == {**answer_for("/steer/preview", PREVIEW), "confirm_token": None}
    assert "tok-only-the-operator-sends-this" not in json.dumps(out)


def test_preview_without_alpha_sends_no_alpha_and_relays_a_refusal_in_the_answer():
    """miServer's default α applies (none invented here); a gate's refusal is IN the answer (`refusal`), not raised."""
    refusal = {"code": "BARRIER_STEER_PARITY_REQUIRED", "message": "no passing parity", "details": {"probe_id": "pr_b1"}}
    fake = _MiServer(body={"probe_id": "pr_b1", "alpha": None, "refusal": refusal, "facts": None,
                           "confirm_token": None})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_preview_barrier_steering", probe_id="pr_b1")
    assert fake.seen == [("GET", "/api/probes/pr_b1/steer/preview", {}, None)]
    assert out == answer_for("/steer/preview", {"probe_id": "pr_b1", "alpha": None, "refusal": refusal, "facts": None,
                                                "confirm_token": None})


def test_preview_out_of_range_alpha_is_miservers_422_verbatim():
    error = {"code": "VALIDATION_ERROR", "message": "alpha must be in (0, 1]", "details": {"field": "alpha"}}
    fake = _MiServer(status=422, body={"success": False, "data": None, "error": error})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_preview_barrier_steering", probe_id="pr_b1", alpha=7.5)
    assert fake.seen == [("GET", "/api/probes/pr_b1/steer/preview", {"alpha": "7.5"}, None)]
    assert out["refused"] == "VALIDATION_ERROR" and out["status_code"] == 422


# ── the gated relays fail closed (070 debt, D48) ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name, action", [("miserver_arm_barrier_steering", "barrier_steer_arm"),
                                          ("miserver_disarm_barrier_steering", "barrier_steer_disarm")])
@pytest.mark.parametrize("actions", [None, "without"])
def test_a_miserver_that_does_not_gate_the_action_is_refused_and_sent_nothing(name, action, actions):
    listed = None if actions is None else [a for a in BARRIER_ACTIONS if a != action]
    fake = _MiServer(body={"state": "armed"}, actions=listed)
    mcp, _ = _registered(fake)
    out = _call(mcp, name, probe_id="pr_b1")
    assert out["refused"] == "millm_has_no_approval_queue", out
    assert fake.seen == [], f"{name} sent its request to a miServer that cannot gate {action}"
    assert fake.queue_reads == 1


@pytest.mark.parametrize("name, args", [("miserver_preview_barrier_steering", {"probe_id": "pr_b1"}),
                                        ("miserver_barrier_steering_status", {}),
                                        ("miserver_barrier_steering_captures", {})])
def test_the_reads_need_no_queue(name, args):
    fake = _MiServer(body={}, actions=None)
    mcp, _ = _registered(fake)
    _call(mcp, name, **args)
    assert fake.queue_reads == 0 and len(fake.seen) == 1


def test_miserver_barrier_steering_status_relays_once_with_payload():
    fake = _MiServer(body=STATUS)
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_barrier_steering_status")
    assert fake.seen == [("GET", "/api/probes/steering", {}, None)]
    assert out == answer_for("/steering", STATUS)


def test_miserver_barrier_steering_captures_relays_once_with_payload():
    fake = _MiServer(body=CAPTURES)
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_barrier_steering_captures", probe_id="pr_b1", since="2026-12-27T00:00:00Z",
                until="2026-12-28T00:00:00Z", limit=50)
    assert fake.seen == [("GET", "/api/probes/steering/captures",
                          {"probe_id": "pr_b1", "since": "2026-12-27T00:00:00Z", "until": "2026-12-28T00:00:00Z",
                           "limit": "50"}, None)]
    assert out == answer_for("/steering/captures", CAPTURES)


def test_captures_neither_logs_nor_caches_the_text(caplog):
    """D38: the text passes through once. Nothing at any level of any logger carries it, and a second call goes to
    miServer again (no copy kept here)."""
    fake = _MiServer(body=CAPTURES)
    mcp, _ = _registered(fake)
    with caplog.at_level(logging.DEBUG):
        first = _call(mcp, "miserver_barrier_steering_captures")
        second = _call(mcp, "miserver_barrier_steering_captures")
    assert first == second == answer_for("/steering/captures", CAPTURES)
    assert len(fake.seen) == 2, "the relay answered from a cache"
    assert SENTINEL not in caplog.text
    assert all(SENTINEL not in str(r.args) and SENTINEL not in str(r.msg) for r in caplog.records)


# ── miServer's answers, unchanged ───────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name, action, path", [
    ("miserver_arm_barrier_steering", "barrier_steer_arm", "/api/probes/pr_b1/steer"),
    ("miserver_disarm_barrier_steering", "barrier_steer_disarm", "/api/probes/pr_b1/steer/disarm"),
])
def test_a_pending_approval_is_returned_with_its_fields(name, action, path):
    pending = {"approval_id": "apr_" + "9" * 32, "status": "pending", "action": action}
    fake = _MiServer(status=202, body=pending, headers={"X-miLLM-Approval": "pending"})
    mcp, _ = _registered(fake)
    out = _call(mcp, name, probe_id="pr_b1")
    assert [s[:2] for s in fake.seen] == [("POST", path)]
    assert {k: out[k] for k in pending} == pending
    assert out["decide_in"] == "miserver"


@pytest.mark.parametrize("alpha", [1.0, 0.05, 7.5])
def test_refusal_returned_verbatim(alpha):
    """Any α is sent as given (α = 1 included: miServer owns the range), and miServer's refusal comes back with its
    own code, message and details."""
    error = {"code": "BARRIER_STEER_ALPHA_OUT_OF_RANGE", "message": "alpha must be in (0, 1]",
             "details": {"alpha": alpha, "lo": 0.0, "hi": 1.0}}
    fake = _MiServer(status=422, body={"success": False, "data": None, "error": error})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_arm_barrier_steering", probe_id="pr_b1", alpha=alpha)
    assert fake.seen == [("POST", "/api/probes/pr_b1/steer", {}, {"alpha": alpha})]
    assert out["refused"] == "BARRIER_STEER_ALPHA_OUT_OF_RANGE"
    assert {k: out[k] for k in error} == error
    assert out["status_code"] == 422


def test_a_409_barrier_refusal_keeps_its_code_and_next():
    error = {"code": "BARRIER_STEER_ARMED", "message": "disarm first", "details": {"probe_id": "pr_b1"},
             "next": "miserver_disarm_barrier_steering"}
    fake = _MiServer(status=409, body={"success": False, "data": None, "error": error})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_arm_barrier_steering", probe_id="pr_b1")
    assert out["refused"] == "BARRIER_STEER_ARMED" and {k: out[k] for k in error} == error


@pytest.mark.parametrize("name, args", [
    ("miserver_preview_barrier_steering", {"probe_id": "pr_b1", "alpha": 0.1}),
    ("miserver_arm_barrier_steering", {"probe_id": "pr_b1", "alpha": 0.1}),
    ("miserver_disarm_barrier_steering", {"probe_id": "pr_b1"}),
    ("miserver_barrier_steering_status", {}),
    ("miserver_barrier_steering_captures", {}),
])
def test_absent_miserver(name, args):
    fake = _MiServer()
    mcp, _ = _registered(fake, gate_ok=False)
    assert _call(mcp, name, **args) == {"unavailable": "miserver", "reason": "miServer health check failed"}
    assert fake.seen == []


def test_unreachable_mid_call_reads_unavailable():
    fake = _MiServer(down=True)
    mcp, gate = _registered(fake)
    out = _call(mcp, "miserver_barrier_steering_status")
    assert out["unavailable"] == "miserver" and out["reason"]
    gate.invalidate.assert_called_once_with("miserver")


# ── 070 follow-up: gate 8's `details.part` (miServer 056, amendment 2026-12-28) ────────────────────────────────────

def _gate8(part: str, **details) -> dict:
    return {"code": "BARRIER_STEER_PARITY_REQUIRED", "message": f"gate 8: {part}",
            "details": {"part": part, "fix": "…", "next": details.pop("next", None), **details}}


@pytest.mark.parametrize("part, details, steps", [
    ("steer_parity_file", {"steer_parity_state": "awaiting_sidecar", "bytes": 3000,
                           "route": "PUT /api/probes/pr_b1/weights?file=steer_parity",
                           "next": "miserver_upload_probe_weights"},
     [("miserver_upload_probe_weights", {"probe_id": "pr_b1", "file": "steer_parity"})]),
    ("scoring", {"passed": False, "base_epoch": 3, "parity_epoch": 2, "next": "miserver_probe_parity"},
     [("miserver_probe_parity", {"probe_id": "pr_b1"})]),
    ("steer_parity", {"reason": "not_run", "base_epoch": 3, "next": "miserver_probe_parity"},
     [("miserver_probe_parity", {"probe_id": "pr_b1"})]),
    ("steer_parity", {"reason": "failed", "cases": 8, "mismatched": [2], "max_abs_err": 0.01}, []),
])
def test_gate_8_is_relayed_verbatim_with_the_call_that_fixes_its_part(part, details, steps):
    """The arm's `BARRIER_STEER_PARITY_REQUIRED` comes back with its code, message and `details` (the `part`, miServer's
    own `next`, the counts) unchanged; `next_steps` adds the call that fixes that part with the arguments THIS server's
    tool takes (`file="steer_parity"` for the sidecar, which miServer's bare tool name cannot carry); a failed steering
    case has no call (re-export in miWorkbench). Control (070 follow-up): `_with_parity_steps` removed → red."""
    error = _gate8(part, **dict(details))
    fake = _MiServer(status=409, body={"success": False, "data": None, "error": error})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_arm_barrier_steering", probe_id="pr_b1")
    assert fake.seen == [("POST", "/api/probes/pr_b1/steer", {}, {})]
    assert out["refused"] == "BARRIER_STEER_PARITY_REQUIRED" and out["status_code"] == 409
    assert out["details"] == error["details"] and out["message"] == error["message"]
    assert [(s["tool"], s["args"]) for s in out["next_steps"]] == steps
    assert all(s["why"] for s in out["next_steps"])


def test_the_preview_names_the_same_call_for_gate_8():
    refusal = _gate8("steer_parity_file", steer_parity_state="awaiting_sidecar", next="miserver_upload_probe_weights")
    fake = _MiServer(body={"probe_id": "pr_b1", "alpha": 0.1, "refusal": refusal, "facts": None,
                           "confirm_token": None})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_preview_barrier_steering", probe_id="pr_b1")
    assert out["refusal"] == refusal
    assert [(s["tool"], s["args"]) for s in out["next_steps"]] == [
        ("miserver_upload_probe_weights", {"probe_id": "pr_b1", "file": "steer_parity"})]


def test_another_refusal_gains_no_steps():
    error = {"code": "BARRIER_STEER_ACCEPTANCE_REQUIRED", "message": "no acceptance", "details": {"part": "x"}}
    fake = _MiServer(status=409, body={"success": False, "data": None, "error": error})
    mcp, _ = _registered(fake)
    out = _call(mcp, "miserver_arm_barrier_steering", probe_id="pr_b1")
    assert "next_steps" not in out
