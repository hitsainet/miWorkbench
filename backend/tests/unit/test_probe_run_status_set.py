"""ENH-015 helper A, item 5 (miAssist M-2 producer finding 4, its M-4 record §3.2): the three answer fields miAssist read
as free strings are typed in the answers contract from the sets the code can actually produce.

`tests/unit/test_answers_code_sets.py` holds each published `enum` equal to its authority read live. This file holds
each authority to the code that WRITES the field, so the authority is the real set and not a guess:

- a probe run's `status`: `models.probe_monitor.ProbeRunStatus`. The model refuses any other ORM write
  (`status_known`); the cancel scope's terminal and cancelled values (what `core/cancellation` writes in bulk) and the
  column default are in it. The one other bulk write, the task's start (`running`,
  `workers/probe_monitor_tasks.train_probe_monitor`), is a literal of the set and is not pinned here (recorded);
- an approval's `status`: `models.agent_approval.ApprovalStatus` (the enum every writer uses);
- a view's `role`: `schemas.probe_monitor.DatasetRole`, the type of the registration's `role` (the one writer).

Controls (record): `status_known` dropped → red; a status added to the Literal without the contract → red in
`test_answers_code_sets.py` (the live authority grows); the published `enum` edited → red there too.
"""
from __future__ import annotations

import typing

import pytest


def test_the_probe_run_status_set_is_its_writers():
    from src.core.cancellation import get_scope
    from src.models.probe_monitor import PROBE_RUN_STATUSES, ProbeMonitorRun

    assert set(PROBE_RUN_STATUSES) == {"pending", "running", "completed", "failed", "cancelled"}
    assert get_scope("probe_monitor_run").terminal_values <= set(PROBE_RUN_STATUSES)
    assert get_scope("probe_monitor_run").cancelled_values <= set(PROBE_RUN_STATUSES)
    assert ProbeMonitorRun.__table__.c.status.default.arg in PROBE_RUN_STATUSES


@pytest.mark.parametrize("status", ["queued", "cancelling", "refused", "done", ""])
def test_an_orm_write_outside_the_set_is_refused(status):
    from src.models.probe_monitor import ProbeMonitorRun

    with pytest.raises(ValueError, match="probe run status"):
        ProbeMonitorRun(status=status)
    row = ProbeMonitorRun(status="pending")
    with pytest.raises(ValueError, match="probe run status"):
        row.status = status
    for ok in ("pending", "running", "completed", "failed", "cancelled"):
        row.status = ok


def test_the_approval_status_authority_is_the_enum_the_writers_use():
    from src.api.v1.endpoints import mcp_approvals
    from src.models.agent_approval import ApprovalStatus

    assert [s.value for s in ApprovalStatus] == ["pending", "approved", "denied", "expired", "consumed", "failed"]
    assert mcp_approvals.ApprovalResponse.model_json_schema()["properties"]["status"]["enum"] == [
        s.value for s in ApprovalStatus]


def test_the_view_role_authority_is_the_registrations_type():
    from src.schemas.probe_monitor import DatasetRole, ProbeDatasetCreate

    assert ProbeDatasetCreate.model_fields["role"].annotation is DatasetRole
    assert set(typing.get_args(DatasetRole)) == {"train", "eval", "calibration", "blend_fit", "everyday_text",
                                                  "nonsense_text", "supplement"}
