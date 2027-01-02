"""ENH-019 071 FTASKS 5.1 – 5.3 (FR-071.8): an MLP candidate imported as a NEW probe, on a REAL `mlp_probe` bundle
(`tests.support.wsp_nonlinear_world`), the candidate scored by the REAL nonlinear scorer (`nonlinear_wsp_score`) so
P23 checks against a recorded call, exactly as miForge's evaluate makes it score.

* the derived row is `mlp` with the parent's `architecture_params`; its file is the trained layout (every tensor the
  architecture declares, the parent's metadata, no `bias`); P23 passes; the parent row and file are unchanged; the
  rung starts at 0 and comes from the derived probe's own evaluations;
* a row that does not read its file as the head it is (no architecture copy) is refused `persistence_mismatch`;
* P23 re-scores on the device kind the score call recorded (`rescoring_device`), and a card that is gone is named
  (`device`) when the bits then differ;
* the experiment import (`POST /wsp/experiments/{id}/import`) of an MLP experiment queues ONE task with the documents
  of the verdict it evaluated, and that task imports the MLP probe naming the experiment.

Controls (071 controls record): drop `architecture=architecture` in `create_derived_probe` → the import test red
(`persistence_mismatch`); drop `architecture_params` → red; empty the non-linear metadata in `write_head` → the layout
test red; re-score without `device` in `persistence_check` → the device test red; drop `DEVICE_FIELD` from the host's
record → the named-device test red; drop the reload refusal → the misread-row test red; drop
`kwargs["experiment_id"]` in `queue_import` → the route test red.
"""
from __future__ import annotations

import base64
import hashlib
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("datasets")

from src.models.probe_monitor import ProbeMonitor  # noqa: E402
from src.services import nonlinear_wsp_score as nws  # noqa: E402
from src.services import wsp_import  # noqa: E402
from tests.support.wsp_candidate import Candidate, run_document  # noqa: E402
from tests.support.wsp_nonlinear_score import baselines_of, mlp_patch, patch_body, request  # noqa: E402
from tests.support.wsp_nonlinear_world import (  # noqa: E402,F401 (fixtures)
    mlp_built,
    mlp_captures,
    mlp_gate_on,
    mlp_probe,
    mlp_world,
)
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_data_dir,
)


@pytest.fixture(autouse=True)
def gate_on():
    """`wsp_mlp_enabled` on for each test (the scorer's gate; `apply` replaces the overlay); cleared after."""
    from src.core import runtime_settings

    runtime_settings.apply({"wsp_mlp_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture
def bundle(mlp_built):
    row, result = mlp_built
    assert row.status == "ready" and row.bundle_kind == "mlp_probe", (row.error, result)
    return row


def _cards(*free):
    from src.services.gpu_placement import GpuCard

    return [GpuCard(index=i, uuid=f"GPU-{i:08d}-aaaa-bbbb-cccc-000000000000", name="card", total_mb=24576, free_mb=f)
            for i, f in enumerate(free)]


@pytest.fixture
def inventory(monkeypatch):
    """A fake 1+n inventory: a chosen card's torch device is this CPU (no CUDA here), its UUID recorded in `chosen`."""
    import torch

    from src.services import gpu_placement

    state = SimpleNamespace(cards=[], chosen=[])
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: list(state.cards))
    monkeypatch.setattr(gpu_placement, "torch_device",
                        lambda card: state.chosen.append(card.uuid) or torch.device("cpu"))
    return state


def _scored(db, bundle, *, entries):
    """A candidate patch on `layers.0.weight`, scored by the nonlinear scorer for its run as miForge's evaluate asks
    (parent, candidate, a control, every fitted baseline; the candidate bound locally), and the run document carrying
    it. The held-out budget is emptied first (each test scores the module's one bundle)."""
    from src.models.wsp import WspHeldoutRowHead

    db.query(WspHeldoutRowHead).delete()
    db.commit()
    run_id = f"wsp_{uuid.uuid4().hex[:12]}"
    manifest, npz, edited = mlp_patch(bundle, entries=list(entries), run_id=run_id)
    control, control_npz, _ = mlp_patch(bundle, entries=[e + 1 for e in entries], delta=-0.25, run_id=run_id)
    heads = [{"label": "parent"}, {"label": "candidate", "patch": patch_body(manifest, npz)},
             {"label": "control", "patch": patch_body(control, control_npz)}, *baselines_of(bundle)]
    response = nws.score_request(db, request(bundle, heads, run_id=run_id, patch_sha256_=manifest["patch_sha256"]))
    return Candidate(run=run_document(bundle, manifest, run_id=run_id), manifest=manifest, npz=npz,
                     edited=edited), response


def _import(db, candidate, **kwargs):
    return wsp_import.import_candidate(db, run_document=candidate.run, patch_manifest=candidate.manifest,
                                       edit_npz=candidate.npz, **kwargs)


def _refused(db, candidate, code):
    before = db.query(ProbeMonitor).count()
    with pytest.raises(wsp_import.ImportRefused) as refused:
        _import(db, candidate)
    db.rollback()
    assert refused.value.code == code, refused.value.message
    assert db.query(ProbeMonitor).count() == before, "a refused import registered a probe"
    return refused.value


def _derived(db, probe_id):
    db.expire_all()
    return db.get(ProbeMonitor, probe_id)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bump_output_bias(monkeypatch):
    """The head as WRITTEN differs from the scored candidate (the output layer's bias moved by 1, which moves every
    score), so P23 fails."""
    real = wsp_import.write_head

    def bumped(path, arrays, *layout):
        last = max(int(n.split(".")[1]) for n in arrays if n.startswith("layers.") and n.endswith(".bias"))
        name = f"layers.{last}.bias"
        return real(path, {**arrays, name: arrays[name] + np.asarray(1.0, dtype=arrays[name].dtype)}, *layout)

    monkeypatch.setattr(wsp_import, "write_head", bumped)


# ── 5.1 / 5.2 ─────────────────────────────────────────────────────────────────


def test_an_mlp_candidate_imports_as_a_new_mlp_probe(pipeline_db, bundle, mlp_probe, monkeypatch, request):
    """FR-071.8's acceptance: P23 passes on the re-loaded MLP head; the new row is `mlp` with the parent's params; the
    parent row and file are unchanged; the probe starts at rung 0 (the parent stands at 2 here) and its rung is
    recomputed from its own `wsp_capture` evaluations."""
    from src.models.probe_monitor import ProbeMonitorEvaluation
    from src.services import probe_monitor_run

    parent_sha = _sha256(mlp_probe.weights_path)
    held = pipeline_db.get(ProbeMonitor, mlp_probe.id)
    saved_rung, held.rung = held.rung, 2
    pipeline_db.commit()

    def restore():
        pipeline_db.rollback()
        pipeline_db.get(ProbeMonitor, mlp_probe.id).rung = saved_rung
        pipeline_db.commit()

    request.addfinalizer(restore)
    columns = [c.name for c in ProbeMonitor.__table__.columns]
    pipeline_db.expire_all()
    parent_before = {c: getattr(pipeline_db.get(ProbeMonitor, mlp_probe.id), c) for c in columns}
    created_rungs, checked = [], []
    real_rung, real_p23 = probe_monitor_run.recompute_rung, wsp_import.persistence_check

    def spy_rung(db, probe_id):
        created_rungs.append(db.get(ProbeMonitor, probe_id).rung)
        return real_rung(db, probe_id)

    def spy_p23(db, probe, checked_, sets, **kwargs):
        checked.append(probe.id)
        return real_p23(db, probe, checked_, sets, **kwargs)

    monkeypatch.setattr(probe_monitor_run, "recompute_rung", spy_rung)
    monkeypatch.setattr(wsp_import, "persistence_check", spy_p23)
    candidate, scored = _scored(pipeline_db, bundle, entries=[0])
    done = _import(pipeline_db, candidate)

    assert checked == [done["probe_id"]], "P23 ran once, on the new probe"
    assert done["score_call_id"] == scored["call_id"]
    derived = _derived(pipeline_db, done["probe_id"])
    assert derived.architecture == "mlp" and derived.architecture_params == mlp_probe.architecture_params
    assert derived.id != mlp_probe.id and derived.selected is False and derived.run_id == mlp_probe.run_id
    assert derived.derived_from["parent_probe_id"] == mlp_probe.id
    head, _trained = probe_monitor_run.load_probe(pipeline_db, derived.id)
    assert type(head).__name__ == "MlpHead"
    assert created_rungs == [0], "the derived probe starts at rung 0, never the parent's"
    evaluations = pipeline_db.query(ProbeMonitorEvaluation).filter(
        ProbeMonitorEvaluation.probe_id == derived.id).all()
    assert evaluations and {e.metrics["source"] for e in evaluations} == {"wsp_capture"}
    for evaluation in evaluations:   # the five G5 arrays, each on disk
        for column in ("scores_path", "positions_path", "n_scored_path", "labels_path", "truncated_path"):
            assert Path(getattr(evaluation, column)).is_file()
    assert done["rung"] == real_rung(pipeline_db, derived.id)["rung"]
    assert _sha256(mlp_probe.weights_path) == parent_sha
    pipeline_db.expire_all()
    assert {c: getattr(pipeline_db.get(ProbeMonitor, mlp_probe.id), c) for c in columns} == parent_before


def test_the_derived_file_is_the_trained_layout(pipeline_db, bundle, mlp_probe):
    """5.1: `write_head` for an MLP writes every tensor the architecture declares and the parent's own metadata (069's
    `probe_weights_metadata`, no `bias`); the edited tensor is the candidate's bits and every other tensor the
    parent's."""
    from safetensors import safe_open

    from src.ml.probe_architectures import tensor_manifest

    candidate, _ = _scored(pipeline_db, bundle, entries=[2])
    derived = _derived(pipeline_db, _import(pipeline_db, candidate)["probe_id"])
    with safe_open(str(mlp_probe.weights_path), framework="np") as handle:
        parent_meta, parent = handle.metadata(), {n: handle.get_tensor(n) for n in handle.keys()}
    with safe_open(str(derived.weights_path), framework="np") as handle:
        meta, written = handle.metadata(), {n: handle.get_tensor(n) for n in handle.keys()}
    declared = [s.name for s in tensor_manifest("mlp", mlp_probe.architecture_params, parent["mean"].shape[0])]
    assert sorted(written) == sorted(declared) == sorted(parent)
    assert meta == parent_meta and meta["architecture"] == "mlp" and "bias" not in meta
    edited = candidate.edited["layers.0.weight"]
    assert written["layers.0.weight"].tobytes() == edited.bits.tobytes()
    assert written["layers.0.weight"].tobytes() != parent["layers.0.weight"].tobytes()
    for name in set(declared) - {"layers.0.weight"}:
        assert written[name].dtype == parent[name].dtype and written[name].tobytes() == parent[name].tobytes(), name


def test_a_row_that_misreads_its_file_is_refused_persistence_mismatch(pipeline_db, bundle, monkeypatch):
    """A derived row that does not read its file as the head it is (here: the architecture copy lost, so `load_probe`
    reads an MLP file as linear) is P23's `persistence_mismatch`, rolled back, its file removed."""
    from src.services.probe_monitor_run import artifact_dir_for

    real = wsp_import.create_derived_probe

    def lost_copy(db, checked, experiment_id=None):
        probe = real(db, checked, experiment_id)
        probe.architecture, probe.architecture_params = "linear", None
        db.flush()
        return probe

    monkeypatch.setattr(wsp_import, "create_derived_probe", lost_copy)
    candidate, _ = _scored(pipeline_db, bundle, entries=[3])
    directory = artifact_dir_for(pipeline_db.get(ProbeMonitor, bundle.probe_id).run_id)
    before = set(directory.glob("*.safetensors"))
    refused = _refused(pipeline_db, candidate, "persistence_mismatch")
    assert "cannot be re-loaded" in refused.message
    assert set(directory.glob("*.safetensors")) == before, "the refused import left its head on disk"


# ── P23 on the recorded device (FR-071.7a's record, read by the import) ───────


def test_rescoring_device_follows_the_record(inventory):
    """`cpu`, no record or a linear call's record (no `device`) → the CPU without a card; the recorded card when this
    process sees it; else the most-free visible card; else the CPU."""
    import torch

    def call(record):
        return SimpleNamespace(arithmetic=record)

    inventory.cards = _cards(9000, 20000)
    assert wsp_import.rescoring_device(call(None)) == ("cpu", None)
    assert wsp_import.rescoring_device(call({"scorer_threads": 3})) == ("cpu", None)
    assert wsp_import.rescoring_device(call({"device": "cpu"})) == ("cpu", None)
    assert inventory.chosen == []
    first, most_free = inventory.cards[0].uuid, inventory.cards[1].uuid
    assert wsp_import.rescoring_device(call({"device": first})) == (first, torch.device("cpu"))
    gone = "GPU-99999999-aaaa-bbbb-cccc-000000000000"
    assert wsp_import.rescoring_device(call({"device": gone})) == (most_free, torch.device("cpu"))
    inventory.cards = []
    assert wsp_import.rescoring_device(call({"device": first})) == ("cpu", None)
    assert inventory.chosen == [first, most_free]


def test_p23_rescores_on_the_card_the_call_recorded(pipeline_db, bundle, inventory, monkeypatch):
    """The call scored on a card records its UUID; the import's P23 re-scores on that same card: the head moved there
    and every P23 `_aggregate_rows_many` call handed that device (one per non-calibration set); calibration and the
    evaluations stay on the CPU path."""
    import torch

    from src.services import probe_monitor_run

    inventory.cards = _cards(3000, 20000)
    candidate, scored = _scored(pipeline_db, bundle, entries=[4])
    card = inventory.cards[1].uuid
    assert scored["device"] == card and inventory.chosen == [card]
    devices = []
    real_many = probe_monitor_run._aggregate_rows_many

    def spy(heads, *args, **kwargs):
        devices.append(kwargs.get("device"))
        return real_many(heads, *args, **kwargs)

    monkeypatch.setattr(probe_monitor_run, "_aggregate_rows_many", spy)
    done = _import(pipeline_db, candidate)
    assert done["probe_id"] and inventory.chosen == [card, card]
    eval_sets = [s for s in bundle.manifest["heldout_ref"]["sets"] if s["role"] != "calibration"]
    assert [d for d in devices if d is not None] == [torch.device("cpu")] * len(eval_sets)
    assert devices.count(None) >= len(eval_sets)   # the evaluations (and the bar) on the CPU path


def test_a_card_that_is_gone_is_named_when_p23_fails(pipeline_db, bundle, inventory, monkeypatch):
    """Scored on a card this process no longer sees and P23 misses: `persistence_mismatch_arithmetic_differs` names
    `device` (the card's UUID at scoring, `cpu` now) and nothing else (same host otherwise)."""
    inventory.cards = _cards(20000)
    candidate, scored = _scored(pipeline_db, bundle, entries=[5])
    card = scored["device"]
    assert card == inventory.cards[0].uuid
    inventory.cards = []
    _bump_output_bias(monkeypatch)
    refused = _refused(pipeline_db, candidate, "persistence_mismatch_arithmetic_differs")
    assert refused.extra["differs"] == [{"field": "device", "at_scoring": card, "now": "cpu"}]
    assert f"device was {card!r} at scoring and is 'cpu' now" in refused.message


# ── 5.3: the experiment import of an MLP experiment ───────────────────────────


class _Ctx:
    def __init__(self, session):
        self.session = session

    def __enter__(self):
        return self.session

    def __exit__(self, *exc):
        self.session.close()


@pytest.mark.asyncio
async def test_the_experiment_import_of_an_mlp_experiment(client, pipeline_db, bundle, mlp_probe, monkeypatch):
    """`POST /wsp/experiments/{id}/import` for an MLP experiment: the route fetches the verdict's documents from
    miForge, runs FR-8's checks on them, and queues ONE import task whose kwargs are those documents and the
    experiment; that task imports a NEW `mlp` probe naming the experiment, P23 passed, the parent unchanged."""
    import json

    import rfc8785
    from sqlalchemy.orm import sessionmaker

    from src.api.v1.endpoints import wsp as wsp_routes
    from src.api.v1.endpoints import wsp_experiments as experiment_routes
    from src.models.wsp import WspExperiment
    from src.workers import wsp_tasks
    from tests.support.wsp_forge import FakeForge

    make = sessionmaker(bind=pipeline_db.get_bind())
    monkeypatch.setattr(wsp_routes, "_session", make)
    monkeypatch.setattr(experiment_routes, "_session", make)
    candidate, _ = _scored(pipeline_db, bundle, entries=[6])
    run = candidate.run
    forge = FakeForge().install(monkeypatch)
    forge.snapshots[run["verdict"]["verdict_id"]] = bytes(rfc8785.dumps(
        {k: v for k, v in run.items() if k not in experiment_routes.SNAPSHOT_OMITS}))
    forge.patch_json = json.dumps(candidate.manifest).encode()
    forge.edit_npz = candidate.npz
    row = WspExperiment(probe_id=mlp_probe.id, bundle_id=bundle.id, kind="repair", status="verdicted",
                        origin="miworkbench", miforge_run_id=run["run_id"], verdict_id=run["verdict"]["verdict_id"],
                        verdict=run["verdict"], reruns=[], run={"candidate_id": run["candidate_id"]})
    pipeline_db.add(row)
    pipeline_db.commit()
    parent_sha = _sha256(mlp_probe.weights_path)
    sent, ids = [], []
    monkeypatch.setattr(wsp_tasks.import_wsp_candidate, "apply_async",
                        lambda kwargs=None, task_id=None, **_: sent.append(kwargs) or ids.append(task_id)
                        or SimpleNamespace(id=task_id))

    response = await client.post(f"/api/v1/wsp/experiments/{row.id}/import", json={})
    assert response.status_code == 202, response.text
    assert response.json()["experiment_id"] == row.id and response.json()["task_id"] == ids[0]
    assert len(sent) == 1
    assert sent[0] == {"run_document": run, "patch_manifest": candidate.manifest,
                       "edit_npz_b64": base64.b64encode(candidate.npz).decode(), "acknowledgement": None,
                       "experiment_id": row.id}
    monkeypatch.setattr(wsp_tasks.import_wsp_candidate, "get_db", lambda: _Ctx(make()), raising=False)
    result = wsp_tasks.import_wsp_candidate.apply(kwargs=sent[0], task_id=ids[0]).get()
    assert result.get("probe_id"), result
    derived = _derived(pipeline_db, result["probe_id"])
    assert derived.architecture == "mlp" and derived.architecture_params == mlp_probe.architecture_params
    assert derived.wsp_experiment_id == row.id and derived.derived_from["miforge_run_id"] == run["run_id"]
    assert _sha256(mlp_probe.weights_path) == parent_sha


@pytest.mark.parametrize("ending", ["imported", "refused", "crashed"])
def test_an_import_hands_the_card_back_however_it_ends(monkeypatch, ending):
    """Live, 2027-01-01: after one import and one refusal the idle `wsp` worker kept 5.6 GB of the one card, and the
    next model load in miServer failed `INSUFFICIENT_MEMORY`. The release runs once, after the heads are gone: an
    exception's traceback holds the import's frames, which hold them, so a release before that frees nothing."""
    import gc
    import weakref

    from src.services import nonlinear_wsp_score
    from src.workers import wsp_tasks

    class Head:
        """Stands for a head on the card."""

    heads, alive_at_release = [], []

    def import_candidate(_db, **_kwargs):
        head = Head()
        heads.append(weakref.ref(head))
        if ending == "refused":
            raise wsp_import.ImportRefused("coverage_regressed", "one row lost")
        if ending == "crashed":
            raise RuntimeError("CUDA error")
        return {"probe_id": "pm_new"}

    monkeypatch.setattr(wsp_import, "import_candidate", import_candidate)
    monkeypatch.setattr(wsp_tasks.import_wsp_candidate, "get_db", lambda: _Ctx(SimpleNamespace(close=lambda: None)),
                        raising=False)
    monkeypatch.setattr(nonlinear_wsp_score, "release_cards",
                        lambda: alive_at_release.append(heads[0]() is not None))
    kwargs = {"run_document": {}, "patch_manifest": {}, "edit_npz_b64": base64.b64encode(b"x").decode()}
    gc.disable()   # a release cannot count on a collection having just run
    try:
        if ending == "crashed":
            with pytest.raises(RuntimeError, match="CUDA error"):
                wsp_tasks.import_wsp_candidate.run(**kwargs)
        else:
            answer = wsp_tasks.import_wsp_candidate.run(**kwargs)
            assert answer == {"probe_id": "pm_new"} if ending == "imported" else answer["refused"] == "coverage_regressed"
    finally:
        gc.enable()
    assert alive_at_release == [False]
