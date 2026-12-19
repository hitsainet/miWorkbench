"""Feature 057 phase 10: each J-Lens producer stamps its fix, and each (fix, kind) pair has a predicate."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.services import math_fix_stamps
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import _run_task, _task_kwargs, registry  # noqa: F401 - fixture
from tests.unit.test_jlens_handoff_routes import worker_registry  # noqa: F401 - fixture


def test_the_gate_record_task_stamps_the_gate_once(registry):  # noqa: F811
    ref = make_artifact(registry, "org/task", seed=0)
    spy = MagicMock(return_value=True)
    with patch.object(math_fix_stamps, "stamp_artifact_sync", spy):
        _run_task(registry, "org/task", **_task_kwargs())
    assert spy.call_count == 1
    assert spy.call_args.args == ("jlens_gate", ref.slug, ["057.jlens_gate"])


def test_every_phase_10_fix_kind_has_a_predicate():
    for pair in [("057.jlens_document", "jlens_publication"), ("057.jlens_document", "jlens_handoff"),
                 ("057.jlens_gate", "jlens_gate"), ("057.jlens_control", "jlens_intervention"),
                 ("057.watchlist_family", "watchlist_calibration")]:
        assert pair in math_fix_stamps.PREDICATES, pair
        assert pair[0] in math_fix_stamps.FIXES


def test_a_failed_stamp_is_logged_not_raised():
    def broken():
        raise RuntimeError("db down")
    with patch("src.core.database.get_sync_db", broken):
        assert math_fix_stamps.stamp_artifact_sync("jlens_gate", "x", ["057.jlens_gate"]) is False


def test_the_handoff_task_stamps_the_document_once(worker_registry):
    from types import SimpleNamespace

    from src.workers import jlens_handoff_tasks as T
    from src.workers import jlens_progress
    from tests.unit.test_jlens_gate_workers import _db
    from tests.unit.test_jlens_handoff_routes import _published_go, _ticket

    ref = _published_go(worker_registry, "org/task")
    doc = {"handoff_id": "ho_" + "1" * 16, "watchlists": [], "profiles": [], "lens_gate": "go"}
    from src.services import jlens_handoff_builder as hb
    row = SimpleNamespace(id="m_1", repo_id="org/task", name="org/task")
    spy = MagicMock(return_value=True)
    with patch("src.core.database.get_sync_db", _db(row)), \
            patch.object(jlens_progress, "place_on_card", MagicMock(return_value=None)), \
            patch.object(jlens_progress, "update_row", MagicMock()), \
            patch.object(jlens_progress, "mark_running", MagicMock()), \
            patch.object(jlens_progress, "release_card", MagicMock()), \
            patch.object(jlens_progress, "complete_as", MagicMock()), \
            patch("src.services.jspace_documents.artifact_document", MagicMock()), \
            patch("src.services.jspace_documents.dump_document", MagicMock(return_value={})), \
            patch("src.services.jlens_model_registry.load_for_readout", MagicMock()), \
            patch("src.api.v1.endpoints.jlens._jacobian_transport", MagicMock()), \
            patch("src.services.jlens_readout_service.ReadoutService", MagicMock()), \
            patch.object(hb, "build", MagicMock(return_value=doc)), \
            patch.object(hb, "write", MagicMock(return_value=ref.directory / "h.json")), \
            patch.object(math_fix_stamps, "stamp_artifact_sync", spy):
        T.build_jlens_handoff_task.run(model_id="m_1", gate_ticket=_ticket(ref))
    assert spy.call_count == 1
    assert spy.call_args.args == ("jlens_handoff", doc["handoff_id"], ["057.jlens_document"])


def test_the_pass_at_k_run_stamps_the_gate_once(registry, monkeypatch):  # noqa: F811
    from types import SimpleNamespace

    from src.api.v1.endpoints import jlens as endpoint
    from src.services import jlens_eval_sets
    from src.workers import jlens_progress
    from src.workers import jlens_replication_tasks as W
    from tests.unit.test_jlens_replication_runs import MULTIHOP, POETRY
    from tests.unit.test_jlens_replication_runs import _jlens as tiny_jlens
    from tests.unit.test_jlens_replication_runs import _loaded as tiny_loaded

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: tiny_jlens())
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(jlens_eval_sets, "load_items", lambda name: {"multihop": MULTIHOP, "poetry": POETRY}[name])
    spy = MagicMock(return_value=True)
    monkeypatch.setattr(math_fix_stamps, "stamp_artifact_sync", spy)
    task = SimpleNamespace(request=SimpleNamespace(id="t-pk"), update_state=MagicMock())
    W.pass_at_k_run(task, loaded=tiny_loaded(), slug=ref.slug, sets=["multihop", "poetry"], gpu=None)
    assert spy.call_count == 1
    assert spy.call_args.args == ("jlens_gate", ref.slug, ["057.jlens_gate"])


def test_the_publish_worker_stamps_the_publication_once(tmp_path):
    from tests.unit.test_jlens_acquire_worker import TestThePublishWorkerRuns

    spy = MagicMock(return_value=True)
    with TestThePublishWorkerRuns()._harness(tmp_path) as h, patch.object(math_fix_stamps, "stamp_artifact_sync", spy):
        h.task.run(model_id="m_1", target_repo="you/lenses")
    assert spy.call_count == 1
    kind, artifact_id, fixes = spy.call_args.args
    assert kind == "jlens_publication" and fixes == ["057.jlens_document"]
    assert artifact_id.startswith("model/") and artifact_id != "model/None"


def test_an_intervention_run_stamps_its_control_once():
    import types

    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.unit.test_jlens_intervention_task import _run

    class _Svc:
        _recipe_key = staticmethod(JLensArtifactService._recipe_key)

        def __init__(self, _root):
            pass

        def record_intervention_result(self, repo_id, record):
            pass

        def find(self, key):
            return types.SimpleNamespace(slug="org--model")

    spy = MagicMock(return_value=True)
    transport = types.SimpleNamespace(lens_type="JACOBIAN_LENS", covers=lambda ls: list(ls),
                                      pullback=lambda v, layer: v)
    with patch("src.services.jlens_artifact_service.JLensArtifactService", _Svc), \
            patch("src.api.v1.endpoints.jlens._jacobian_transport", return_value=transport), \
            patch.object(math_fix_stamps, "stamp_artifact_sync", spy):
        _run(artifact_id="model", prompts=["abcd", "efgh"])
    assert spy.call_count == 1
    kind, artifact_id, fixes = spy.call_args.args
    assert kind == "jlens_intervention" and fixes == ["057.jlens_control"]
    assert artifact_id.startswith("org--model:") and len(artifact_id) > len("org--model:")


@pytest.mark.asyncio
async def test_a_calibration_stamps_the_family_rate(async_session):
    from sqlalchemy import select

    from src.core.database import get_sync_db
    from src.models.math_fix_stamp import MathFixStamp
    from tests.unit.test_jlens_watchlist_calibration import _calibration, _run, fixture_rows

    rows = fixture_rows()
    _wid, cid = await _calibration(rows)
    _run(cid, rows)
    with get_sync_db() as s:
        stamps = s.execute(select(MathFixStamp.fixes).where(MathFixStamp.artifact_kind == "watchlist_calibration",
                                                           MathFixStamp.artifact_id == cid)).scalars().all()
    assert stamps == [["057.watchlist_family"]]
