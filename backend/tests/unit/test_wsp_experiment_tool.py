"""PW3a's WSP slice through the LIVE registry (ENH-014 FR-3a.19, FR-3a.20; train W-ENH014c; 047a-wsp TD-1 to TD-6).

Every call goes through the SDK's own client, which validates the answer against the tool's advertised output schema,
over the REAL `MiWorkbenchClient` and a per-route fake (`mcp_drive.ContractBackend`):

- `manage_wsp_experiment`: each action's ONE request (method, path, query, exact body) and only that one; a foreign
  or missing argument and a secret in `options` send nothing; the experiment is answered under `experiment`, and a
  start's relayed miForge approval becomes the suite's `approval` (`decide_in: "miforge"`, `then: "server_runs"`)
  with the experiment read as the poll; the evaluation's route 202 is relayed with `call_again_with` and the re-call
  carries the id in the approval-request header; miForge absent answers `unavailable` after ONE request, nothing filed;
- `import_wsp_candidate(experiment_id=…)`: a candidate or document beside it, an unknown or unverdicted experiment and
  an unreachable miForge are refused after AT MOST the one experiment read, nothing filed; otherwise ONE approval is
  filed whose payload is the route gate's (the literal the route test pins); the approved re-call sends that body to
  the experiment import route with the id in the header, reads nothing first, and names its poll;
- the registry: the tool is on the `wsp` server and the deployed one, its rows are the FPRD's, its annotations its
  strictest action's.

Controls: record `0xcc/reviews/train_w-enh014c_2026-11-30.md` §6.
"""
from __future__ import annotations

from typing import Any

import pytest

from tests.support import mcp_drive

TOOL = "manage_wsp_experiment"
API = "/api/v1"
X = "wsx_0123456789ab"
PROBE, BUNDLE = "pm_000000000001", "wspb_000000000001"


def view(**over: Any) -> dict:
    """One experiment as `services/wsp_experiments.view` answers it (every key it always sends)."""
    base = {
        "id": X, "probe_id": PROBE, "bundle_id": BUNDLE, "origin": "miworkbench", "kind": "repair", "mode": "session",
        "status": "pending_approval", "open": True, "task": "cut false alarms", "objective": "fewer false alarms",
        "endpoint_id": "ep_local",
        "primary_sets": ["eval-a"], "sensitivity": "not_sensitive", "miforge_run_id": None, "request_sha256": None,
        "approval": {"approval_id": "ap_1", "status": "pending", "action": "wsp_session",
                     "expires_at": "2026-12-01T00:00:00+00:00", "request_digest": "sha256:" + "e" * 64,
                     "decide_in": "miforge"},
        "run": None, "verdict": None, "verdict_id": None, "standing": None, "heldout_uses": [],
        "program_sha256": None, "reruns": [], "evaluation_task_id": None,
        "jobs": {"evaluation": None, "import": None}, "imported_probe_id": None, "imported_lens_slug": None, "import_acknowledgement": None,
        "error": None, "last_synced_at": None, "created_at": "2026-11-30T12:00:00+00:00",
    }
    return {**base, **over}


REACHABLE = {"reachable": True, "reason": None}

START = {"action": "start", "probe_id": PROBE, "bundle_id": BUNDLE, "kind": "repair", "task": "cut false alarms",
         "objective": "fewer false alarms", "endpoint_id": "ep_local", "primary_sets": ["eval-a"], "mode": "session",
         "options": {"budgets": {"forward_passes": 100}}}

#: (arguments) → (METHOD, path under /api/v1, query, JSON body). One row per action.
CASES: list[tuple[dict[str, Any], tuple[str, str, dict[str, str], Any]]] = [
    (START, ("POST", "/wsp/experiments", {},
             {"budgets": {"forward_passes": 100}, "probe_id": PROBE, "bundle_id": BUNDLE, "kind": "repair",
              "task": "cut false alarms", "objective": "fewer false alarms", "endpoint_id": "ep_local",
              "primary_sets": ["eval-a"], "mode": "session"})),
    ({"action": "list", "probe_id": PROBE}, ("GET", "/wsp/experiments/rows", {"probe_id": PROBE}, None)),
    ({"action": "get", "experiment_id": X}, ("GET", f"/wsp/experiments/{X}", {}, None)),
    ({"action": "evaluate", "experiment_id": X}, ("POST", f"/wsp/experiments/{X}/evaluate", {}, None)),
    # 2026-12-26 (miForge run contract revision 10).
    ({"action": "rescore", "experiment_id": X, "min_gain_pp": 2.0, "B": 500},
     ("POST", f"/wsp/experiments/{X}/rescore", {}, {"min_gain_pp": 2.0, "B": 500})),
    ({"action": "rescores", "experiment_id": X}, ("GET", f"/wsp/experiments/{X}/rescores", {}, None)),
    ({"action": "submit", "experiment_id": X, "program": "print(1)", "support_kind": "practice"},
     ("POST", f"/wsp/experiments/{X}/submissions", {}, {"program": "print(1)", "support_kind": "practice"})),
]


@pytest.fixture(scope="module")
def world():
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.ContractBackend()
        with mcp_drive.patched_routes(mp, backend):
            yield backend, mcp_drive.build_category("wsp")
            backend.unmapped.clear()


def _reset(backend) -> None:
    backend.routes.clear(), backend.calls.clear(), backend.requests.clear(), backend.unmapped.clear()


def _calls(backend) -> list:
    return [(m, p, b) for m, p, b in backend.calls if not p.endswith("/health")]


def _requests(backend) -> list:
    return [r for r in backend.requests if not r.url.path.endswith("/health")]


def _call(world, tool: str, args: dict, answers: tuple = ()):
    backend, mcp = world
    _reset(backend)
    from tests.support.fake_clients import workbench_answer

    for method, path, body, status in answers:
        if status is not None and 200 <= status < 300 and isinstance(body, dict) and "/mcp/approvals" in path:
            body = workbench_answer(method, path, body)  # every field the route always sends, ours kept
        backend.answer(method, path, body, status=status)
    result = mcp_drive.call(mcp, tool, args)
    assert not backend.unmapped, sorted(backend.unmapped)
    return result


# ── manage_wsp_experiment: the one request of each action ────────────────────────────────────────────────────────


@pytest.mark.parametrize("case", CASES, ids=lambda c: c[0]["action"])
def test_each_action_sends_its_one_request(case, world):
    args, (method, path, query, body) = case
    result = _call(world, TOOL, args)
    assert not result.is_error, result.content[0].text[:400]
    assert "refused" not in (result.structured_content or {}), result.structured_content
    backend, _ = world
    assert _calls(backend) == [(method, API + path, body)]
    [request] = _requests(backend)
    assert dict(request.url.params) == query
    assert "X-MiStudio-Approval-Request" not in request.headers


def test_every_action_has_a_case_and_its_fprd_class():
    from src.mcp_server.tool_classes import ACTION_CLASSES

    rows = ACTION_CLASSES[TOOL]
    assert {a["action"] for a, _ in CASES} == set(rows)
    # FPRD FR-3a.19 (written out, not read from the table under test): start class 1 decided in miForge, so no
    # miWorkbench approval action; evaluate class 1 gated in the route; the two reads class 4.
    assert {a: (r.kind, r.gate, r.approval_action) for a, r in rows.items()} == {
        "start": ("write", 1, None), "list": ("read", 4, None), "get": ("read", 4, None),
        "evaluate": ("write", 1, "evaluate_wsp_experiment"), "rescore": ("write", 1, "rescore_wsp_experiment"),
        "rescores": ("read", 4, None), "submit": ("write", 1, None)}
    assert rows["start"].arm and "miforge" in rows["start"].arm.lower()
    for action, (method, path, _q, _b) in ((a["action"], c) for a, c in CASES):
        assert rows[action].route == f"{method} {path.replace(X, '{}')}"


# ── refused before anything is sent ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("args,code,argument", [
    ({"action": "start", **{k: v for k, v in START.items() if k != "action"}, "experiment_id": X},
     "argument_not_for_action", "experiment_id"),
    ({"action": "evaluate", "experiment_id": X, "probe_id": PROBE}, "argument_not_for_action", "probe_id"),
    ({"action": "get", "experiment_id": X, "approval_request_id": "apr_1"}, "argument_not_for_action",
     "approval_request_id"),
    ({"action": "list", "experiment_id": X}, "argument_not_for_action", "experiment_id"),
    ({"action": "start", **{k: v for k, v in START.items() if k not in ("action", "task")}},
     "argument_missing_for_action", "task"),
    ({"action": "start", **{k: v for k, v in START.items() if k not in ("action", "objective")}},
     "argument_missing_for_action", "objective"),
    ({"action": "evaluate"}, "argument_missing_for_action", "experiment_id"),
    ({"action": "list"}, "argument_missing_for_action", "probe_id"),
    ({"action": "list", "full": True, "miforge_run_id": "wsp_000000000001"}, "argument_missing_for_action",
     "probe_id"),
    ({"action": "get"}, "argument_missing_for_action", "experiment_id"),
    ({"action": "get", "experiment_id": X, "miforge_run_id": "wsp_000000000001"}, "argument_missing_for_action",
     "experiment_id"),
    ({"action": "evaluate", "experiment_id": X, "miforge_run_id": "wsp_000000000001"}, "argument_not_for_action",
     "miforge_run_id"),
    ({**START, "options": {"api_key": "sk-secret"}}, "secret_not_accepted", "options.api_key"),
    ({**START, "options": {"kind": "inspect"}}, "argument_not_for_action", "options.kind"),
])
def test_a_refused_call_sends_nothing(args, code, argument, world):
    result = _call(world, TOOL, args)
    answer = result.structured_content
    assert answer["refused"] == code and answer["argument"] == argument, answer
    assert "Nothing was sent" in answer["message"] and "sk-secret" not in result.content[0].text
    assert _calls(world[0]) == []


# ── the answers ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_start_relays_miforges_approval_as_the_suite_approval(world):
    started = view()
    result = _call(world, TOOL, START, (("POST", API + "/wsp/experiments", started, 201),))
    assert not result.is_error, result.content[0].text[:400]
    answer = result.structured_content
    assert answer["experiment"] == started  # TD-2: the view under `experiment`, unchanged
    approval = answer["approval"]
    assert {k: approval[k] for k in ("id", "status", "decide_in", "then", "action", "expires_at")} == {
        "id": "ap_1", "status": "pending", "decide_in": "miforge", "then": "server_runs", "action": "wsp_session",
        "expires_at": "2026-12-01T00:00:00+00:00"}
    assert "call_again_with" not in approval and "never re-submit" in approval["summary"]
    assert answer["next_steps"][0] == {
        "tool": TOOL, "args": {"action": "get", "experiment_id": X},
        "why": answer["next_steps"][0]["why"]}
    assert "approval_request_id" not in answer and len(_calls(world[0])) == 1


def test_a_start_miforge_ran_without_an_approval_carries_none(world):
    running = view(status="running", approval={"needed": False, "decide_in": "miforge"}, miforge_run_id="wsr_direct")
    result = _call(world, TOOL, START, (("POST", API + "/wsp/experiments", running, 201),))
    answer = result.structured_content
    assert "approval" not in answer and answer["experiment"]["status"] == "running"
    assert [s["tool"] for s in answer["next_steps"]] == [TOOL]


def test_a_decided_experiment_reads_its_decided_approval_and_no_poll(world):
    done = {**view(status="verdicted", open=False, miforge_run_id="wsr_1", verdict_id="wsv_1",
                   approval={**view()["approval"], "status": "executed"}), "miforge": REACHABLE}
    result = _call(world, TOOL, {"action": "get", "experiment_id": X},
                   (("GET", f"{API}/wsp/experiments/{X}", done, 200),))
    answer = result.structured_content
    assert answer["experiment"] == done
    assert answer["approval"]["status"] == "executed" and answer["approval"]["decide_in"] == "miforge"
    assert not any(s["tool"] == TOOL for s in answer.get("next_steps") or [])


def test_a_rejected_start_reads_rejected_with_the_reason(world):
    refused = {**view(status="refused", open=False, error="miForge's approval ap_1 was rejected",
                      approval={**view()["approval"], "status": "rejected"}), "miforge": REACHABLE}
    answer = _call(world, TOOL, {"action": "get", "experiment_id": X},
                   (("GET", f"{API}/wsp/experiments/{X}", refused, 200),)).structured_content
    assert (answer["approval"]["status"], answer["approval"]["reason"]) == (
        "rejected", "miForge's approval ap_1 was rejected")


def test_the_list_is_its_routes_body_unchanged(world):
    listed = {"rows": [], "miforge": REACHABLE, "total": 0, "limit": 20, "offset": 0, "next_offset": None}
    answer = _call(world, TOOL, {"action": "list", "probe_id": PROBE},
                   (("GET", API + "/wsp/experiments/rows", listed, 200),)).structured_content
    assert {k: answer[k] for k in listed} == listed and "approval" not in answer


def _pending(experiment_id: str = X) -> dict:
    from src.core.approval_gate import PendingApproval, pending_approval_body

    return pending_approval_body(PendingApproval("apr_ev1", "evaluate_wsp_experiment", {
        "_method": "POST", "_route": API + "/wsp/experiments/{experiment_id}/evaluate", "experiment_id": experiment_id}))


def test_an_evaluation_relays_the_routes_pending_answer_and_the_recall_carries_the_id(world):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    args = {"action": "evaluate", "experiment_id": X}
    result = _call(world, TOOL, args, (("POST", f"{API}/wsp/experiments/{X}/evaluate", _pending(), 202),))
    answer = result.structured_content
    assert (answer["status"], answer["approval_request_id"], answer["action"]) == (
        "pending_approval", "apr_ev1", "evaluate_wsp_experiment")
    again = answer["approval"]["call_again_with"]
    assert again["tool"] == TOOL
    assert {k: v for k, v in again["args"].items() if v is not None} == {**args, "approval_request_id": "apr_ev1"}
    assert answer["approval"]["decide_in"] == "miworkbench" and answer["approval"]["then"] == "call_again_with"
    assert len(_calls(world[0])) == 1
    accepted = view(status="evaluating", open=True, approval=None, evaluation_task_id="celery-1")
    recall = _call(world, TOOL, {**args, "approval_request_id": "apr_ev1"},
                   (("POST", f"{API}/wsp/experiments/{X}/evaluate", accepted, 202),))
    [request] = _requests(world[0])
    assert request.headers[APPROVAL_REQUEST_HEADER] == "apr_ev1"
    assert (request.method, request.url.path, request.content) == ("POST", f"{API}/wsp/experiments/{X}/evaluate", b"")
    assert recall.structured_content["experiment"] == accepted


def test_a_recall_the_route_will_not_spend_answers_its_status(world):
    result = _call(world, TOOL, {"action": "evaluate", "experiment_id": X, "approval_request_id": "apr_x"},
                   (("POST", f"{API}/wsp/experiments/{X}/evaluate", {"detail": {"status": "pending",
                                                                                "reason": None}}, 409),))
    assert result.structured_content["status"] == "pending", result.structured_content


@pytest.mark.parametrize("code,says", [
    ("approval_not_applicable", "needs no approval now"),
    ("mismatch", "for other arguments or another action"),
])
def test_a_recall_the_arm_no_longer_gates_is_not_called_a_mismatch_of_arguments(code, says, world):
    """Train W-ENH014c review: an approved evaluation re-sent after its experiment moved on (`evaluating`) is unarmed
    and refused 422 `approval_not_applicable`; the agent is told the call needs no approval now, not that its
    arguments differ from what was approved (which stays the hint of a real `mismatch`)."""
    result = _call(world, TOOL, {"action": "evaluate", "experiment_id": X, "approval_request_id": "apr_x"},
                   (("POST", f"{API}/wsp/experiments/{X}/evaluate",
                     {"detail": {"code": code, "action": "evaluate_wsp_experiment"}}, 422),))
    answer = result.structured_content
    assert answer["status"] == "mismatch" and answer["reason"]["code"] == code, answer
    assert says in answer["hint"], answer


@pytest.mark.parametrize("closed,says,never", [
    (True, "now closed (status failed) and can never run later", "left as it was"),
    (False, "left as it was", "now closed"),
])
def test_the_agent_is_told_whether_its_inapplicable_approval_was_closed(closed, says, never, world):
    """ENH-015 helper A, item 7: the route closes an approval for exactly this call (`approval_closed: true`) and
    leaves any other id as it was; the agent's hint says which, never "not spent" for a closed one.
    Control (record): the hint's two branches swapped → red."""
    detail = {"code": "approval_not_applicable", "action": "evaluate_wsp_experiment", "approval_closed": closed}
    result = _call(world, TOOL, {"action": "evaluate", "experiment_id": X, "approval_request_id": "apr_x"},
                   (("POST", f"{API}/wsp/experiments/{X}/evaluate", {"detail": detail}, 422),))
    answer = result.structured_content
    assert answer["status"] == "mismatch" and answer["reason"] == detail, answer
    assert says in answer["hint"] and never not in answer["hint"] and "not spent" not in answer["hint"], answer


@pytest.mark.parametrize("args,method,path", [
    (START, "POST", "/wsp/experiments"),
    ({"action": "evaluate", "experiment_id": X}, "POST", f"/wsp/experiments/{X}/evaluate"),
])
def test_miforge_absent_answers_unavailable_after_one_request(args, method, path, world):
    down = {"detail": {"code": "miforge_unavailable", "unavailable": "miforge",
                       "reason": "MIFORGE_API_URL is not set", "message": "MIFORGE_API_URL is not set"}}
    answer = _call(world, TOOL, args, ((method, API + path, down, 503),)).structured_content
    assert answer == {"unavailable": "miforge", "reason": "MIFORGE_API_URL is not set", "filed": False,
                      "note": "Nothing was filed or started."}
    assert [(m, p) for m, p, _ in _calls(world[0])] == [(method, API + path)]


def test_another_route_refusal_reaches_the_agent_by_its_code(world):
    refused = {"detail": {"code": "experiment_not_awaiting_evaluation", "message": "experiment is verdicted"}}
    result = _call(world, TOOL, {"action": "evaluate", "experiment_id": X},
                   (("POST", f"{API}/wsp/experiments/{X}/evaluate", refused, 409),))
    assert result.is_error and "experiment_not_awaiting_evaluation" in result.content[0].text


# ── import_wsp_candidate(experiment_id=…) (FR-3a.20) ────────────────────────────────────────────────────────────

ACK = {"verdict": "not_significant", "reason": "a starting point for another repair"}
ROUTE_PAYLOAD = {"_method": "POST", "_route": API + "/wsp/experiments/{experiment_id}/import", "experiment_id": X,
                 "acknowledgement": ACK}


@pytest.mark.parametrize("beside", [{"candidate_id": "wspc_000000000009"}, {"run_document": {"run_id": "r"}},
                                    {"patch_manifest": {}}, {"edit_npz_b64": "QUJD"}])
def test_an_experiment_import_refuses_a_candidate_or_document_beside_it(beside, world):
    answer = _call(world, "import_wsp_candidate", {"experiment_id": X, **beside}).structured_content
    assert answer["refused"] == "experiment_excludes_documents" and answer["arguments"] == list(beside), answer
    assert answer["filed"] is False and _calls(world[0]) == []


@pytest.mark.parametrize("found,status,code", [
    ({"detail": {"code": "experiment_not_found", "message": X}}, 404, "experiment_not_found"),
    ({**view(status="running"), "miforge": REACHABLE}, 200, "experiment_not_verdicted"),
    ({**view(status="imported", open=False), "miforge": REACHABLE}, 200, "experiment_not_verdicted"),
    # Review C3: an import already queued or running is refused before filing (the route would refuse it after the
    # approval was spent).
    ({**view(status="verdicted", open=False, jobs={"evaluation": None, "import": {
        "task_id": "t-1", "task_queue_id": "tq_1", "status": "running", "progress": 0.5, "error_message": None,
        "entity_id": PROBE, "handed_off": None, "refusal": None}}), "miforge": REACHABLE}, 200,
     "experiment_import_in_progress"),
])
def test_an_experiment_that_cannot_be_imported_is_refused_before_filing(found, status, code, world):
    answer = _call(world, "import_wsp_candidate", {"experiment_id": X},
                   (("GET", f"{API}/wsp/experiments/{X}", found, status),)).structured_content
    assert answer["refused"] == code and answer["filed"] is False and answer["experiment_id"] == X, answer
    assert [(m, p) for m, p, _ in _calls(world[0])] == [("GET", f"{API}/wsp/experiments/{X}")]


def test_an_experiment_read_that_fails_is_not_called_not_found(world):
    """Train W-ENH014c review, survivor I7: only the read's 404 is `experiment_not_found`; any other failure of the
    experiment read reaches the agent as that error (here a 500), and nothing is filed."""
    broken = {"detail": {"code": "internal_error", "message": "database unavailable"}}
    result = _call(world, "import_wsp_candidate", {"experiment_id": X},
                   (("GET", f"{API}/wsp/experiments/{X}", broken, 500),))
    assert result.is_error, result.structured_content
    assert "experiment_not_found" not in result.content[0].text, result.content[0].text
    assert [(m, p) for m, p, _ in _calls(world[0])] == [("GET", f"{API}/wsp/experiments/{X}")]


def test_an_experiment_import_with_miforge_unreachable_is_unavailable_before_filing(world):
    found = {**view(status="verdicted", open=False), "miforge": {"reachable": False, "reason": "connect refused"}}
    answer = _call(world, "import_wsp_candidate", {"experiment_id": X},
                   (("GET", f"{API}/wsp/experiments/{X}", found, 200),)).structured_content
    assert answer["unavailable"] == "miforge" and "connect refused" in answer["reason"] and answer["filed"] is False
    assert len(_calls(world[0])) == 1


def test_an_experiment_import_files_one_approval_with_the_route_gates_payload(world):
    from src.mcp_server.tools.wsp import experiment_payload

    assert experiment_payload(X, {"acknowledgement": ACK}) == ROUTE_PAYLOAD
    found = {**view(status="verdicted", open=False, verdict_id="wsv_1"), "miforge": REACHABLE}
    result = _call(world, "import_wsp_candidate", {"experiment_id": X, "acknowledgement": ACK},
                   (("GET", f"{API}/wsp/experiments/{X}", found, 200),
                    ("POST", API + "/mcp/approvals", {"id": "apr_im1", "status": "pending"}, 201)))
    answer = result.structured_content
    assert (answer["approval_request_id"], answer["status"]) == ("apr_im1", "pending_approval"), answer
    assert answer["approval"]["call_again_with"]["args"]["experiment_id"] == X
    assert _calls(world[0]) == [("GET", f"{API}/wsp/experiments/{X}", None),
                                ("POST", API + "/mcp/approvals",
                                 {"tool_name": "import_wsp_candidate", "payload": ROUTE_PAYLOAD})]


def test_the_approved_recall_sends_the_body_to_the_experiment_route_and_reads_nothing_first(world):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    approved = {"id": "apr_im1", "tool_name": "import_wsp_candidate", "payload": ROUTE_PAYLOAD, "status": "approved"}
    importing = {"bundle_id": BUNDLE, "parent_probe_id": PROBE, "miforge_run_id": "wsr_9", "score_call_id": "wsc_1",
                 "task_id": "celery-1", "task_queue_id": "tq_1", "status": "importing", "experiment_id": X,
                 "verdict_id": "wsv_1"}
    result = _call(world, "import_wsp_candidate",
                   {"experiment_id": X, "acknowledgement": ACK, "approval_request_id": "apr_im1"},
                   (("GET", API + "/mcp/approvals/apr_im1", approved, 200),
                    ("POST", f"{API}/wsp/experiments/{X}/import", importing, 202)))
    answer = result.structured_content
    assert {k: answer[k] for k in importing} == importing
    assert answer["next_steps"][0]["tool"] == "get_task_status"
    assert answer["next_steps"][0]["args"] == {"task_id": "celery-1"}
    backend, _ = world
    assert [(m, p) for m, p, _ in _calls(backend)] == [("GET", API + "/mcp/approvals/apr_im1"),
                                                       ("POST", f"{API}/wsp/experiments/{X}/import")]
    sent = _requests(backend)[-1]
    assert sent.headers[APPROVAL_REQUEST_HEADER] == "apr_im1"
    assert backend.calls[-1][2] == {"acknowledgement": ACK}


# ── the registry ─────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_tool_is_on_the_wsp_server_with_its_rows_annotations(world):
    _backend, mcp = world
    wire = {t.name: t for t in mcp_drive.wire_tools(mcp)}
    tool = wire[TOOL]
    assert set(tool.input_schema["properties"]["action"]["enum"]) == {"start", "list", "get", "evaluate", "rescore", "rescores", "submit"}
    assert "action" in tool.input_schema["required"]
    assert tool.annotations.read_only_hint is False and tool.annotations.destructive_hint is False
    assert "experiment_id" in wire["import_wsp_candidate"].input_schema["properties"]
    from src.mcp_server.tool_classes import TOOL_CLASSES

    row = TOOL_CLASSES[TOOL]
    assert (row.kind, row.approval, row.decide_in) == ("write", "call_again_with", "miworkbench")


def test_the_tool_is_on_the_deployed_server():
    from tests.support.live_registry import deployed_tools

    mp = pytest.MonkeyPatch()
    try:
        assert TOOL in deployed_tools(mp)
    finally:
        mp.undo()


def test_the_tool_calls_exactly_its_rows_routes():
    """The one route walker reads every route the rows name, and no other: the covered set and the parity guard see
    B 143 and B 144 through this tool, and B 145 through `import_wsp_candidate`."""
    from src.mcp_server.route_map import tool_routes
    from src.mcp_server.tool_classes import ACTION_CLASSES

    walked = {f"{m} {p}" for _product, m, p in tool_routes()[TOOL]}
    assert walked == {r for row in ACTION_CLASSES[TOOL].values() for r in (row.route, *row.extra_routes)}
    assert ("miworkbench", "POST", "/wsp/experiments/{}/import") in tool_routes()["import_wsp_candidate"]


# ── finding an experiment by its run or candidate (MCP gap, 2026-12-18) ─────────────────────────────────────────
# Controls: drop the tool's `filters` pass-through → the payload test red; `full` sent to the rows route → red;
# get-by-run-id without the rows lookup → red.

RUN, CAND = "wsp_85e19f679756", "wspc_23526f109704"
ROWS = {"rows": [{"id": X, "probe_id": PROBE, "miforge_run_id": RUN, "candidate_id": CAND, "kind": "create",
                  "mode": "program", "origin": "miforge", "status": "verdicted", "open": False,
                  "verdict": "regressed", "standing": "regressed", "construction": "not_constructed",
                  "created_at": "2026-12-18T08:17:18+00:00"}],
        "miforge": REACHABLE, "total": 1, "limit": 1, "offset": 0, "next_offset": None}


def test_list_passes_every_filter_to_the_rows_route_once(world):
    args = {"action": "list", "probe_id": PROBE, "miforge_run_id": RUN, "candidate_id": CAND, "status": "verdicted",
            "kind": "construct", "mode": "program", "limit": 5, "offset": 10}
    _call(world, TOOL, args, (("GET", API + "/wsp/experiments/rows", ROWS, 200),))
    backend, _ = world
    assert _calls(backend) == [("GET", API + "/wsp/experiments/rows", None)]
    [request] = _requests(backend)
    assert dict(request.url.params) == {"probe_id": PROBE, "miforge_run_id": RUN, "candidate_id": CAND,
                                        "status": "verdicted", "kind": "construct", "mode": "program",
                                        "limit": "5", "offset": "10"}


def test_list_by_run_id_needs_no_probe(world):
    answer = _call(world, TOOL, {"action": "list", "miforge_run_id": RUN},
                   (("GET", API + "/wsp/experiments/rows", ROWS, 200),)).structured_content
    [request] = _requests(world[0])
    assert dict(request.url.params) == {"miforge_run_id": RUN}
    assert answer["rows"][0]["id"] == X


def test_full_list_is_explicit_and_reads_whole_experiments(world):
    listed = {"probe_id": PROBE, "experiments": [view()], "miforge": REACHABLE, "total": 1, "limit": 20,
              "offset": 0, "next_offset": None}
    _call(world, TOOL, {"action": "list", "probe_id": PROBE, "full": True, "status": "running"},
          (("GET", API + "/wsp/experiments", listed, 200),))
    assert _calls(world[0]) == [("GET", API + "/wsp/experiments", None)]
    [request] = _requests(world[0])
    assert dict(request.url.params) == {"probe_id": PROBE, "status": "running"}


def test_get_by_run_id_finds_the_row_then_reads_the_experiment(world):
    answer = _call(world, TOOL, {"action": "get", "miforge_run_id": RUN},
                   (("GET", API + "/wsp/experiments/rows", ROWS, 200),
                    ("GET", f"{API}/wsp/experiments/{X}", {**view(miforge_run_id=RUN), "miforge": REACHABLE},
                     200))).structured_content
    backend, _ = world
    assert _calls(backend) == [("GET", API + "/wsp/experiments/rows", None),
                               ("GET", f"{API}/wsp/experiments/{X}", None)]
    first, _second = _requests(backend)
    assert dict(first.url.params) == {"miforge_run_id": RUN, "limit": "1"}
    assert answer["experiment"]["id"] == X and answer["experiment"]["miforge_run_id"] == RUN


def test_get_by_an_unknown_run_id_is_refused_after_one_lookup(world):
    empty = {**ROWS, "rows": [], "total": 0, "limit": 1}
    answer = _call(world, TOOL, {"action": "get", "miforge_run_id": RUN},
                   (("GET", API + "/wsp/experiments/rows", empty, 200),)).structured_content
    assert answer["refused"] == "experiment_not_found" and RUN in answer["message"]
    assert _calls(world[0]) == [("GET", API + "/wsp/experiments/rows", None)]
