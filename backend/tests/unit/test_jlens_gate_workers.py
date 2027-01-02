"""050 P3 (3.5): each BR-104 worker re-checks the gate before it claims a card or reads anything (FTDD 6.4, FTID 3.7).

Each task body is called directly, as a caller that skipped the route would: with no ticket it is refused
`gate_ticket_missing`; with a ticket for a lens refitted since, `jlens_lens_changed_since_queued`; with a ticket on a
gate that turned NO-GO while queued, `jlens_ungated`; and with a good ticket it proceeds to claim the card (the card
claim is replaced by a marker that stops the run, so reaching it is the pass). Nothing is claimed on a refusal.

Control (050_implementation_controls): M4, delete `recheck` in each of the four workers; its tests go red.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.services.jlens_gate import JLensRefusal
from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate, replace_lens

REPO = "org/worker"


class Claimed(Exception):
    """The run got past the gate and asked for a card (or, for publish, its token)."""


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.core.config import Settings

    clear_digest_cache()
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


def _db(row, sae=None):
    db = MagicMock()

    def query(model):
        q = MagicMock()
        q.filter.return_value.first.return_value = sae if (sae is not None and model.__name__ == "ExternalSAE") \
            else row
        return q

    db.query.side_effect = query

    @contextmanager
    def fake():
        yield db

    return fake


def _ticket(ref):
    return {"applies": True, "slug": ref.slug, "lens_sha256": file_digest(ref.lens_path)}


ROW = SimpleNamespace(id="m_1", repo_id=REPO, name=REPO)


def _intervention(ticket):
    from src.workers.jlens_intervention_tasks import run_intervention_task

    return run_intervention_task.run(model_id="m_1", prompt="p", primitive="additive", layers=[0],
                                     direction_token="x", artifact_id="worker", gate_ticket=ticket)


def _decomposition(ticket):
    from src.workers.jlens_probe_tasks import compute_decomposition

    return compute_decomposition.run(model_id="m_1", prompt="p", layers=[0], artifact_id="worker",
                                     gate_ticket=ticket)


def _sweep(ticket):
    from src.workers.jlens_annotation_tasks import sweep_annotations

    return sweep_annotations.run(sae_id="sae_1", gate_ticket=ticket)


def _publish(ticket):
    from src.workers.jlens_acquire_tasks import publish_jlens_artifact_task

    return publish_jlens_artifact_task.run(model_id="m_1", target_repo="org/out", access_token="hf_x",
                                           gate_ticket=ticket)


WORKERS = {"intervention": _intervention, "decomposition": _decomposition, "annotation_sweep": _sweep,
           "publish": _publish}


def _quiet_progress():
    """Each task's own `update_state` silenced (another test may have left an instance attribute on the task object,
    which a class-level patch would not reach)."""
    from contextlib import ExitStack

    from src.workers.jlens_acquire_tasks import publish_jlens_artifact_task
    from src.workers.jlens_annotation_tasks import sweep_annotations
    from src.workers.jlens_intervention_tasks import run_intervention_task
    from src.workers.jlens_probe_tasks import compute_decomposition

    stack = ExitStack()
    for task in (publish_jlens_artifact_task, sweep_annotations, run_intervention_task, compute_decomposition):
        stack.enter_context(patch.object(task, "update_state", lambda *a, **k: None))
    return stack


@contextmanager
def _harness():
    """The database answers the fixture row; the first thing past the gate raises `Claimed`."""
    sae = SimpleNamespace(id="sae_1", layer=0, model_id="m_1")
    claim = MagicMock(side_effect=Claimed())
    with _quiet_progress(), patch("src.core.database.get_sync_db", _db(ROW, sae)), \
            patch("src.workers.jlens_progress.place_on_card", claim), \
            patch("src.services.circuit_capture_service._load_sae_sync", claim), \
            patch("src.services.huggingface_sae_service.resolve_hf_token", claim), \
            patch("src.services.jlens_artifact_service.JLensArtifactService.stored_report",
                  lambda self, ref: {"passed": True, "serviceable": True}), \
            patch("src.workers.jlens_progress.update_row", MagicMock(return_value=True)), \
            patch("src.workers.jlens_progress.mark_running", MagicMock()):
        yield claim


def _run(worker, ticket):
    task = WORKERS[worker]
    with _harness() as claim:
        try:
            task(ticket)
        except Claimed:
            return claim, None
        except JLensRefusal as refusal:
            return claim, refusal
    return claim, None


@pytest.mark.parametrize("worker", sorted(WORKERS))
def test_a_good_ticket_proceeds_to_claim(registry, worker):
    ref = make_artifact(registry, REPO)
    record_gate(ref, "go")
    claim, refusal = _run(worker, _ticket(ref))
    assert refusal is None and claim.call_count == 1


@pytest.mark.parametrize("worker", sorted(WORKERS))
def test_no_ticket_is_refused_before_any_claim(registry, worker):
    ref = make_artifact(registry, REPO)
    record_gate(ref, "go")
    claim, refusal = _run(worker, None)
    assert refusal is not None and refusal.code == "gate_ticket_missing"
    assert claim.call_count == 0


@pytest.mark.parametrize("worker", sorted(WORKERS))
def test_a_lens_refitted_since_queued_is_refused(registry, worker):
    ref = make_artifact(registry, REPO)
    record_gate(ref, "go")
    ticket = _ticket(ref)
    replace_lens(ref)
    clear_digest_cache()
    claim, refusal = _run(worker, ticket)
    assert refusal is not None and refusal.code == "jlens_lens_changed_since_queued"
    assert claim.call_count == 0


@pytest.mark.parametrize("worker", sorted(WORKERS))
def test_a_gate_that_turned_no_go_while_queued_is_refused(registry, worker):
    ref = make_artifact(registry, REPO)
    record_gate(ref, "go")
    ticket = _ticket(ref)
    record_gate(ref, "no_go")
    claim, refusal = _run(worker, ticket)
    assert refusal is not None and refusal.code == "jlens_ungated"
    assert claim.call_count == 0


def test_a_decomposition_result_carries_the_gate(registry):
    """The block the re-check returned is stamped on the result (FR-050.10)."""
    from src.workers.jlens_probe_tasks import compute_decomposition

    ref = make_artifact(registry, REPO)
    record_gate(ref, "go_at_larger_scale")
    with _quiet_progress(), patch("src.core.database.get_sync_db", _db(ROW)), \
            patch("src.workers.jlens_progress.place_on_card", MagicMock(return_value=None)), \
            patch("src.workers.jlens_progress.release_card", MagicMock()), \
            patch("src.workers.jlens_progress.update_row", MagicMock(return_value=True)), \
            patch("src.services.jlens_model_registry.estimate_weights_mb", MagicMock(return_value=1)), \
            patch("src.services.jlens_model_registry.load_for_readout", MagicMock(return_value=object())), \
            patch("src.workers.jlens_probe_tasks._decompose", MagicMock(return_value={"decompositions": []})):
        result = compute_decomposition.run(model_id="m_1", prompt="p", layers=[0], artifact_id="worker",
                                           gate_ticket=_ticket(ref))
    assert result["gate"]["decision"] == "go_at_larger_scale" and result["gate"]["note"]


PATH_CLASS = {"intervention": "intervention", "decomposition": "decomposition", "annotation_sweep": "annotation",
              "publish": "export_hf"}


@pytest.mark.parametrize("worker", sorted(WORKERS))
def test_a_standing_override_of_the_workers_own_use_lets_a_no_go_lens_run(registry, worker):
    """050 P4 (debt D-050-4 closed): each worker's re-check consults the standing override, for ITS path class and this
    lens file. The publish task's `standing=` had no test; removing it from any worker turns this red."""
    ref = make_artifact(registry, REPO)
    record_gate(ref, "no_go")
    digest = file_digest(ref.lens_path)
    asked = []

    def standing(lens_sha256, path_class):
        value = getattr(path_class, "value", path_class)
        asked.append((lens_sha256, value))
        if lens_sha256 == digest and value == PATH_CLASS[worker]:
            return {"approval_id": "ov-1", "path_class": value, "lens_sha256": digest, "reason": "pilot"}
        return None

    with patch("src.services.jlens_overrides.standing", standing):
        claim, refusal = _run(worker, _ticket(ref))
    assert refusal is None and claim.call_count == 1
    assert (digest, PATH_CLASS[worker]) in asked


@pytest.mark.parametrize("worker", sorted(WORKERS))
def test_an_override_of_another_use_does_not_open_the_worker(registry, worker):
    ref = make_artifact(registry, REPO)
    record_gate(ref, "no_go")
    other = next(v for k, v in PATH_CLASS.items() if k != worker)

    def standing(lens_sha256, path_class):
        value = getattr(path_class, "value", path_class)
        return {"approval_id": "ov-2", "path_class": value} if value == other else None

    with patch("src.services.jlens_overrides.standing", standing):
        claim, refusal = _run(worker, _ticket(ref))
    assert refusal is not None and refusal.code == "jlens_ungated" and claim.call_count == 0
