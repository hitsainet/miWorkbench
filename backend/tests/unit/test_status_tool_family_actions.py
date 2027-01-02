"""`get_approval_status` on a family action's request (ENH-014 PW3; train W-ENH014c, 047a-wsp TD-9).

A family action's route files under the ACTION's name (`evaluate_wsp_experiment`, `delete_sae`, PW3b's
`set_checkpoint_prune_policy`), which names no tool. Two defects, fixed here:

- `result_language.STORED_ACTIONS` named only PW3b's two, by hand: PW3a's family actions read through the status tool
  with no `approval` at all. The family entries are now derived from `ACTION_CLASSES` (one table since ENH-015 item A);
- `tools/approvals.describe` read EVERY stored action as a code rule: an approved PW3b request said "Retry the call that
  was refused code_rule_not_approved" and named no next call. Now only the code rule (`NO_RECALL`) reads so; an approved
  family request names its family tool to call again with the id.

Through the SDK client against scripted answers (`result_language_drive`), on a server with the status tool and the
family tools registered. Controls: record `0xcc/reviews/train_w-enh014c_2026-11-30.md` §6.
"""
from __future__ import annotations

import pytest

from tests.support import result_language_drive as drive

CATEGORIES = "read,wsp,saes,settings"


def test_every_family_approval_action_names_its_family_tool():
    from src.mcp_server.result_language import STORED_ACTIONS

    # Written out (not derived): one per table and the WSP slice's.
    assert STORED_ACTIONS["evaluate_wsp_experiment"] == "manage_wsp_experiment"
    assert STORED_ACTIONS["delete_sae"] == "manage_sae"
    assert STORED_ACTIONS["retry_task"] == "manage_failed_tasks"
    assert STORED_ACTIONS["delete_circuit_capture"] == "delete_circuit_run"
    assert STORED_ACTIONS["delete_cluster_profile"] == "manage_cluster_profile"
    assert STORED_ACTIONS["set_checkpoint_prune_policy"] == "manage_setting"
    assert STORED_ACTIONS["code_rule_approve"] == "request_code_rule_approval"
    assert STORED_ACTIONS["acknowledge_jlens_ungated"] == "request_jlens_override"  # 050 P4
    # 24 PW3a actions + the WSP evaluation + PW3b's two + the code rule + the J-lens override
    assert len(STORED_ACTIONS) == 30  # + rescore_wsp_experiment (2026-12-26), sorted(STORED_ACTIONS)


def _status(monkeypatch, stored: str, native: str) -> dict:
    row = {"id": "apr_f1", "tool_name": stored, "status": native, "reason": None, "payload": {"_method": "POST"},
           "created_at": "2026-11-30T00:00:00Z", "expires_at": "2026-12-01T00:00:00Z"}
    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/mcp/approvals/apr_f1$", body=row)
        mcp = drive.build(CATEGORIES)
        result = drive.call(mcp, "get_approval_status", {"approval_request_id": "apr_f1"})
    assert not result.is_error, result.content
    return result.structured_content


@pytest.mark.parametrize("stored,family", [("evaluate_wsp_experiment", "manage_wsp_experiment"),
                                           ("delete_sae", "manage_sae"),
                                           ("set_checkpoint_prune_policy", "manage_setting")])
def test_an_approved_family_request_names_its_family_tool_not_a_code_rule(monkeypatch, stored, family):
    from src.mcp_server.tools.approvals import CODE_RULE_APPROVED, NEXT_STEP

    answer = _status(monkeypatch, stored, "approved")
    approval = answer["approval"]
    assert (approval["status"], approval["decide_in"], approval["then"], approval["action"]) == (
        "approved", "miworkbench", "call_again_with", stored)
    assert family in approval["summary"]
    assert answer["next"] == NEXT_STEP["approved"] and answer["next"] != CODE_RULE_APPROVED
    assert [(s["tool"], s["args"]) for s in answer["next_steps"]] == [(family, {"approval_request_id": "apr_f1"})]


def test_a_pending_family_request_reads_pending_with_its_poll(monkeypatch):
    answer = _status(monkeypatch, "evaluate_wsp_experiment", "pending")
    assert answer["approval"]["status"] == "pending" and answer["approval"]["action"] == "evaluate_wsp_experiment"
    assert [s["tool"] for s in answer["next_steps"]] == ["get_approval_status"]


def test_the_code_rule_still_reads_as_a_code_rule(monkeypatch):
    from src.mcp_server.tools.approvals import CODE_RULE_APPROVED

    answer = _status(monkeypatch, "code_rule_approve", "approved")
    assert answer["next"] == CODE_RULE_APPROVED and answer["next_steps"] == []


def test_an_action_filed_by_two_family_tools_is_refused_at_import(monkeypatch):
    """Train W-ENH014c review, survivor S6: the derivation refuses an approval action two family tools would file (the
    status tool could name only one of them to call again). Driven on a planted second filer in each table; the real
    tables give one filer per action (the derived map is built at import, so a duplicate stops the server)."""
    from src.mcp_server import result_language, tool_classes

    planted = dict(tool_classes.ACTION_CLASSES)
    planted["manage_twin"] = {"evaluate": tool_classes._a("POST /wsp/experiments/{}/evaluate", "write", 1,
                                                          ("experiment_id",),
                                                          approval_action="evaluate_wsp_experiment")}
    monkeypatch.setattr(tool_classes, "ACTION_CLASSES", planted)
    with pytest.raises(RuntimeError, match="evaluate_wsp_experiment is filed by two family tools"):
        result_language._family_stored_actions()
    monkeypatch.undo()
    # PW3b's rows are in the same table since ENH-015 item A.
    planted_b = dict(tool_classes.ACTION_CLASSES)
    [(b_tool, b_rows)] = [(t, r) for t, r in tool_classes.ACTION_CLASSES.items()
                          if any(row.approval_action == "delete_cluster_profile" for row in r.values())]
    planted_b["manage_twin_b"] = dict(b_rows)
    monkeypatch.setattr(tool_classes, "ACTION_CLASSES", planted_b)
    with pytest.raises(RuntimeError, match="delete_cluster_profile is filed by two family tools"):
        result_language._family_stored_actions()
    monkeypatch.undo()
    assert result_language._family_stored_actions()["delete_cluster_profile"] == b_tool


def test_the_poll_is_named_while_miforges_approval_waits_even_on_a_closed_experiment():
    """Train W-ENH014c review, survivor T9: `experiment_answer` names its poll while the experiment is open OR
    miForge's approval still waits (`pending`, `approved`, `executing`); a decided approval on a closed experiment
    names none."""
    from src.mcp_server.tools.wsp_experiments import experiment_answer

    base = {"id": "wsx_0123456789ab", "status": "refused", "open": False, "error": None}
    for raw, polled in (("pending", True), ("executing", True), ("executed", False), ("rejected", False)):
        answer = experiment_answer({**base, "approval": {"approval_id": "apr_1", "status": raw,
                                                         "action": "wsp_session"}})
        steps = answer.get("next_steps") or []
        assert bool(steps) is polled, (raw, answer)
        if polled:
            assert steps[0]["tool"] == "manage_wsp_experiment" and steps[0]["args"] == {
                "action": "get", "experiment_id": "wsx_0123456789ab"}, steps
