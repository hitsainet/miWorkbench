"""An experiment's re-scores and program submissions (2026-12-26; miForge run contract revision 10).

* `request_rescore` sends the experiment's CANDIDATE and only the settings given to the `wsp` worker, once, and
  refuses a candidate whose verdict never reached the scorer (nothing sent).
* `rescore_wsp_experiment` (the task) calls miForge's `rescore` with that candidate and those settings.
* `list_rescores` reads miForge's re-scores of the experiment's candidate.
* `submit_program` sends the program LIKE the experiment's run (`like_run_id` = its miForge run), and relays miForge's
  pending approval with `decide_in: miforge`.

Controls (2026-12-26, each red then restored): send `row.id` as the candidate → red; drop the `rescorable` check →
red; send `like_run_id` from the wrong field → red.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from tests.support.wsp_world import sync_db  # noqa: F401 (fixture)

ANSWERED = {"value": "improved", "scorer": {"call_id": "call_1"}}
UNANSWERED = {"value": "unmeasured", "scorer": {"call_id": None}}


def _experiment(db, verdict, run_id="wsp_000000000007"):
    from src.models.wsp import WspExperiment

    row = WspExperiment(kind="repair", status="verdicted", origin="miforge", miforge_run_id=run_id,
                        run={"candidate_id": "wspc_000000000009"}, verdict=verdict)
    db.add(row)
    db.commit()
    return row.id


@pytest.fixture
def sent(monkeypatch):
    from src.workers import wsp_tasks

    calls = []
    monkeypatch.setattr(wsp_tasks.rescore_wsp_experiment, "apply_async",
                        lambda kwargs=None, task_id=None, **_: calls.append((kwargs, task_id))
                        or SimpleNamespace(id=task_id))
    return calls


class _Forge:
    def __init__(self, answer=None):
        self.calls, self.answer = [], answer or {}

    def rescore(self, candidate_id, settings):
        self.calls.append(("rescore", candidate_id, settings))
        return {"verdict_id": "wsv_r", "value": "not_significant", "_status": 200}

    def list_rescores(self, candidate_id):
        self.calls.append(("list_rescores", candidate_id))
        return [{"verdict_id": "wsv_r", "per_set": [{"name": "eval-a", "groups": {"key": "source"}}]}]

    def submit_program(self, like_run_id, program, support_kind):
        self.calls.append(("submit_program", like_run_id, program, support_kind))
        return dict(self.answer)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None


def test_a_rescore_sends_the_candidate_and_only_the_given_settings_once(sync_db, sent):
    from src.services import wsp_experiments as wx

    experiment_id = _experiment(sync_db, ANSWERED)
    answer = wx.request_rescore(sync_db, experiment_id, {"min_gain_pp": 2.0, "B": None, "primary_sets": None})
    assert len(sent) == 1
    kwargs, task_id = sent[0]
    assert kwargs == {"experiment_id": experiment_id, "candidate_id": "wspc_000000000009",
                      "settings": {"min_gain_pp": 2.0}}
    assert answer["task_id"] == task_id and answer["status"] == "queued"


def test_an_unanswered_verdict_is_not_rescored_and_nothing_is_sent(sync_db, sent):
    from src.services import wsp_experiments as wx

    experiment_id = _experiment(sync_db, UNANSWERED)
    with pytest.raises(wx.ExperimentRefused) as refused:
        wx.request_rescore(sync_db, experiment_id, {"B": 500})
    assert refused.value.code == "experiment_not_rescorable" and sent == []


def test_a_rescore_with_no_setting_is_refused(sync_db, sent):
    from src.services import wsp_experiments as wx

    experiment_id = _experiment(sync_db, ANSWERED)
    with pytest.raises(wx.ExperimentRefused) as refused:
        wx.request_rescore(sync_db, experiment_id, {})
    assert refused.value.code == "rescore_settings_missing" and sent == []


def test_the_task_asks_miforge_to_rescore_that_candidate(monkeypatch):
    from src.services import miforge_wsp_client
    from src.workers import wsp_tasks

    forge = _Forge()
    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", lambda: forge)
    result = wsp_tasks.rescore_wsp_experiment.run("wsx_000000000001", "wspc_000000000009", {"B": 500})
    assert forge.calls == [("rescore", "wspc_000000000009", {"B": 500})]
    assert result["verdict_id"] == "wsv_r"


def test_the_rescores_are_miforges_for_the_candidate(sync_db):
    from src.services import wsp_experiments as wx

    forge = _Forge()
    experiment_id = _experiment(sync_db, ANSWERED)
    answer = wx.list_rescores(sync_db, forge, experiment_id)
    assert forge.calls == [("list_rescores", "wspc_000000000009")]
    assert answer["count"] == 1 and answer["items"][0]["per_set"][0]["groups"]["key"] == "source"


def test_a_submission_is_like_the_experiments_run_and_relays_miforges_approval(sync_db):
    from src.services import wsp_experiments as wx

    forge = _Forge({"_status": 202, "approval_id": "apr_1", "status": "pending", "action": "wsp_session"})
    experiment_id = _experiment(sync_db, ANSWERED, run_id="wsp_000000000042")
    answer = wx.submit_program(sync_db, forge, experiment_id, "print(1)", "practice")
    assert forge.calls == [("submit_program", "wsp_000000000042", "print(1)", "practice")]
    assert answer["status"] == "pending_approval"
    assert answer["approval"]["approval_id"] == "apr_1" and answer["approval"]["decide_in"] == "miforge"
