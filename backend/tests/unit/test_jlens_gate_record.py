"""050 P1: a recorded gate is BOUND, an old gate reads as no gate, and recording refuses what it cannot bind.

FR-050.2 (bound fields, schema 2), FR-050.3 (legacy `gate.json` reads `legacy_unbound`), FR-050.4 (the cited
replication report resolved and bound to this lens file; refusals dispatch nothing), FR-050.5 (a band report without
its control seed is refused, a stored seed of 0 is a seed).

The route tests go through the real app (`client`), with the Celery `delay` patched where the handler resolves it
(the task object's own attribute) and its call count and kwargs asserted. The task tests call the task body
directly, so a refusal that only the route made would not pass them.

Controls (050_implementation_controls): M10 (restore `or 0` for the seed), M5-at-record (bind_gate skips the
report's lens comparison).
"""
from __future__ import annotations

import json
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.services.jlens_band_report import GateDecision, decide_gate, build_band_report
from src.services.jlens_band_service import GATE_SCHEMA, load_gate, save_gate
from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import (
    hub_identity,
    loaded_weights,
    make_artifact,
    replace_lens,
    write_replication_report,
)

BOUND = {"lens_sha256": "a" * 64, "band_report_sha256": "b" * 64, "replication_report_id": None, "identity": None}


@pytest.fixture(autouse=True)
def _fresh_digests():
    clear_digest_cache()
    yield
    clear_digest_cache()


def _gate(decision=GateDecision.NO_GO):
    claim, larger = {GateDecision.GO: (True, False), GateDecision.GO_AT_LARGER_SCALE: (False, True),
                     GateDecision.NO_GO: (False, False)}[decision]
    return decide_gate("m1", build_band_report("m1", [], control_seed=0), claim, larger, "why")


# ── FR-050.2 / .3: the file ────────────────────────────────────────────────────────────────────────────────────


def test_a_gate_is_written_bound(tmp_path: Path):
    save_gate(tmp_path, _gate(), bound=BOUND, decided_by="agent:claude", approval_id="apr_1")
    stored = json.loads((tmp_path / "gate.json").read_text())
    assert stored["schema"] == GATE_SCHEMA == 2
    assert stored["bound"] == BOUND
    assert stored["decided_by"] == "agent:claude" and stored["approval_id"] == "apr_1"
    assert stored["decided_at"].endswith("Z")
    loaded = load_gate(tmp_path)
    assert loaded["legacy_unbound"] is False and loaded["bound"] == BOUND


@pytest.mark.parametrize("broken", [
    {k: v for k, v in BOUND.items() if k != "identity"},
    {**BOUND, "lens_sha256": None},
    {**BOUND, "band_report_sha256": ""},
])
def test_an_unbound_gate_cannot_be_written(tmp_path: Path, broken):
    with pytest.raises(ValueError):
        save_gate(tmp_path, _gate(), bound=broken, decided_by="operator")
    assert not (tmp_path / "gate.json").exists()


def test_a_gate_without_a_decider_cannot_be_written(tmp_path: Path):
    with pytest.raises(ValueError, match="who decided"):
        save_gate(tmp_path, _gate(), bound=BOUND, decided_by="")


def test_a_legacy_gate_reads_unbound_with_its_decision_shown(tmp_path: Path):
    """FR-050.3: today's shape (no `schema`, no `bound`) is listed with its decision and read as NO gate."""
    (tmp_path / "gate.json").write_text(json.dumps({
        "model_id": "m1", "decision": "go", "rationale": "old", "blocking": False, "has_bands": True,
        "replication_report_id": "free text"}))
    loaded = load_gate(tmp_path)
    assert loaded["legacy_unbound"] is True
    assert loaded["decision"] == "go"


def test_a_schema_2_file_that_lost_its_binding_reads_unbound(tmp_path: Path):
    (tmp_path / "gate.json").write_text(json.dumps({"schema": 2, "decision": "go", "bound": {"lens_sha256": "x"}}))
    assert load_gate(tmp_path)["legacy_unbound"] is True


# ── the route: refusals before queuing, payload on success ─────────────────────────────────────────────────────


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_artifact_service import JLensArtifactService

    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    loaded_weights(monkeypatch)
    return tmp_path


async def _model(async_session, repo_id: str) -> str:
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name=repo_id, repo_id=repo_id, architecture="llama", params_count=1,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.commit()
    return model_id


def _body(model_id, *, claim=False, larger=False, report_id=None):
    return {"model_id": model_id, "claim_set_replicated": claim, "larger_scale_indicated": larger,
            "rationale": "the finding", "replication_report_id": report_id}


async def _post(client, body, headers=None):
    from src.workers.jlens_band_tasks import record_gate_task

    with patch.object(record_gate_task, "delay", return_value=MagicMock(id="t1")) as delay:
        response = await client.post("/api/v1/jlens/gate", json=body, headers=headers or {})
    return response, delay


@pytest.mark.asyncio
async def test_no_go_without_a_report_queues_once_with_the_decider(client, async_session, registry):
    make_artifact(registry, "org/nogo")
    model_id = await _model(async_session, "org/nogo")
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    kwargs = delay.call_args.kwargs
    assert kwargs["decided_by"] == "operator" and kwargs["approval_id"] is None
    assert kwargs["model_id"] == model_id and kwargs["replication_report_id"] is None


@pytest.mark.asyncio
async def test_an_agent_cannot_record_on_the_operators_route(client, async_session, registry):
    """050 4.5 (FR-050.7): an agent's record waits for the operator on POST /gate-requests, where the approved re-call
    names the agent as the decider (`test_jlens_gate_requests.py`)."""
    make_artifact(registry, "org/agent")
    model_id = await _model(async_session, "org/agent")
    response, delay = await _post(client, _body(model_id), headers={"X-MiStudio-Agent": "claude-desktop"})
    assert response.status_code == 403, response.text
    assert response.json()["detail"]["code"] == "jlens_gate_record_needs_approval"
    assert delay.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(("claim", "larger"), [(True, False), (False, True)])
async def test_go_and_go_at_larger_scale_without_a_report_are_refused(client, async_session, registry, claim, larger):
    ref = make_artifact(registry, f"org/go-{claim}")
    model_id = await _model(async_session, f"org/go-{claim}")
    response, delay = await _post(client, _body(model_id, claim=claim, larger=larger))
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_gate_replication_unbound"
    assert detail["lens_sha256"] == file_digest(ref.lens_path)
    assert detail["next"][0]["tool"] == "get_jlens_replication_report"
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_an_unknown_report_id_is_refused_naming_it(client, async_session, registry):
    make_artifact(registry, "org/unknown")
    model_id = await _model(async_session, "org/unknown")
    response, delay = await _post(client, _body(model_id, report_id="rr_20261209T200000_deadbeef"))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "jlens_gate_replication_unknown"
    assert response.json()["detail"]["replication_report_id"] == "rr_20261209T200000_deadbeef"
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_a_report_measured_on_another_lens_file_is_refused(client, async_session, registry):
    ref = make_artifact(registry, "org/refit")
    report_id = write_replication_report(ref, lens_sha256=file_digest(ref.lens_path))
    replace_lens(ref)  # the lens was refitted after the report
    model_id = await _model(async_session, "org/refit")
    response, delay = await _post(client, _body(model_id, claim=True, report_id=report_id))
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_gate_replication_unbound"
    assert detail["report_lens_sha256"] != detail["lens_sha256"]
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_go_citing_a_report_on_this_lens_queues(client, async_session, registry):
    ref = make_artifact(registry, "org/bound")
    report_id = write_replication_report(ref, lens_sha256=file_digest(ref.lens_path))
    model_id = await _model(async_session, "org/bound")
    response, delay = await _post(client, _body(model_id, claim=True, report_id=report_id))
    assert response.status_code == 202, response.text
    assert delay.call_count == 1 and delay.call_args.kwargs["replication_report_id"] == report_id


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", [None, ...])
async def test_a_band_report_without_its_seed_is_refused(client, async_session, registry, seed):
    make_artifact(registry, "org/seedless", seed=seed)
    model_id = await _model(async_session, "org/seedless")
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "jlens_band_report_seed_missing"
    assert response.json()["detail"]["next"][0]["tool"] == "compute_jlens_band_report"
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_no_band_report_is_refused(client, async_session, registry):
    make_artifact(registry, "org/noreport", band_report=False)
    model_id = await _model(async_session, "org/noreport")
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "jlens_band_report_missing"
    assert delay.call_count == 0


# ── the task: binds again, writes the bound gate ──────────────────────────────────────────────────────────────


def _run_task(registry, repo_id, **kwargs):
    """The task body with the database and artifact service pointed at the fixtures."""
    from contextlib import contextmanager

    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_band_tasks

    row = MagicMock(repo_id=repo_id)
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = row

    @contextmanager
    def fake_db():
        yield db

    with patch("src.core.database.get_sync_db", fake_db):
        return jlens_band_tasks.record_gate_task.run(**kwargs)


def _task_kwargs(**over):
    base = dict(model_id="m1", claim_set_replicated=False, larger_scale_indicated=False, rationale="why",
                replication_report_id=None, decided_by="operator", approval_id=None)
    base.update(over)
    return base


def test_the_task_writes_the_bound_gate(registry):
    ref = make_artifact(registry, "org/task", seed=0)
    result = _run_task(registry, "org/task", **_task_kwargs(decided_by="agent:x", approval_id="apr_9"))
    stored = load_gate(ref.directory)
    assert stored["legacy_unbound"] is False
    assert stored["bound"]["lens_sha256"] == file_digest(ref.lens_path)
    assert stored["bound"]["band_report_sha256"] == file_digest(Path(ref.directory) / "band-report.json")
    assert stored["decided_by"] == "agent:x" and stored["approval_id"] == "apr_9"
    assert result["bound"] == stored["bound"]
    # A stored seed of 0 is a seed: the report was rebuilt under 0, not refused.
    assert result["decision"] == "no_go"


@pytest.mark.parametrize("seed", [None, ...])
def test_the_task_refuses_a_seedless_band_report(registry, seed):
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, "org/taskseed", seed=seed)
    with pytest.raises(JLensRefusal) as refused:
        _run_task(registry, "org/taskseed", **_task_kwargs())
    assert refused.value.code == "jlens_band_report_seed_missing"
    assert load_gate(ref.directory) is None


def test_the_task_refuses_a_report_on_another_lens(registry):
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, "org/taskrefit")
    report_id = write_replication_report(ref, lens_sha256=file_digest(ref.lens_path))
    replace_lens(ref)
    with pytest.raises(JLensRefusal) as refused:
        _run_task(registry, "org/taskrefit", **_task_kwargs(claim_set_replicated=True, replication_report_id=report_id))
    assert refused.value.code == "jlens_gate_replication_unbound"
    assert load_gate(ref.directory) is None


def test_the_task_refuses_an_unknown_report(registry):
    from src.services.jlens_gate import JLensRefusal

    make_artifact(registry, "org/taskunknown")
    with pytest.raises(JLensRefusal) as refused:
        _run_task(registry, "org/taskunknown", **_task_kwargs(replication_report_id="rr_20261209T200000_00000000"))
    assert refused.value.code == "jlens_gate_replication_unknown"


# ── FR-050.21 / .22: the weights identity at gate record (route and task) ────────────────────────────────────


@pytest.mark.asyncio
async def test_a_stale_lens_is_refused_at_the_route_naming_both_values(client, async_session, registry, monkeypatch):
    make_artifact(registry, "org/stale")
    model_id = await _model(async_session, "org/stale")
    loaded_weights(monkeypatch, revision="b" * 40)
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_stale_lens" and detail["changed"] == ["revision"]
    assert detail["lens"] == {"revision": "a" * 40} and detail["current"] == {"revision": "b" * 40}
    assert [n["tool"] for n in detail["next"]] == ["fit_jlens_artifact"]
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_a_lens_without_identity_cannot_be_gated(client, async_session, registry):
    make_artifact(registry, "org/unrecorded", identity=None)
    model_id = await _model(async_session, "org/unrecorded")
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_identity_unrecorded" and detail["identity_check"] == "not_checked"
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_the_gate_binds_the_lens_identity(client, async_session, registry):
    ref = make_artifact(registry, "org/bound", seed=0)
    model_id = await _model(async_session, "org/bound")
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 202 and delay.call_count == 1
    result = _run_task(registry, "org/bound", **_task_kwargs(model_id=model_id))
    assert result["bound"]["identity"] == hub_identity(repo_id="org/bound").model_dump(mode="json")
    assert load_gate(ref.directory)["bound"]["identity"]["repo_id"] == "org/bound"


def test_the_task_refuses_a_stale_lens(registry, monkeypatch):
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, "org/taskstale")
    loaded_weights(monkeypatch, dtype="float16")
    with pytest.raises(JLensRefusal) as refused:
        _run_task(registry, "org/taskstale", **_task_kwargs())
    assert refused.value.code == "jlens_stale_lens"
    assert load_gate(ref.directory) is None


def test_the_task_refuses_an_unrecorded_identity(registry):
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, "org/taskunrec", identity=None)
    with pytest.raises(JLensRefusal) as refused:
        _run_task(registry, "org/taskunrec", **_task_kwargs())
    assert refused.value.code == "jlens_identity_unrecorded"
    assert load_gate(ref.directory) is None


def test_the_task_has_no_default_decider():
    import inspect

    from src.workers.jlens_band_tasks import record_gate_task

    param = inspect.signature(record_gate_task.run).parameters["decided_by"]
    assert param.default is inspect.Parameter.empty and param.kind is inspect.Parameter.KEYWORD_ONLY


# ── ENH-016 B5 review: a queued gate is bound to the FILE the route judged ────────────────────────────────────


@pytest.mark.asyncio
async def test_the_route_queues_the_lens_file_it_judged(client, async_session, registry):
    ref = make_artifact(registry, "org/queuedsha")
    model_id = await _model(async_session, "org/queuedsha")
    response, delay = await _post(client, _body(model_id))
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    assert delay.call_args.kwargs["queued_lens_sha256"] == file_digest(ref.lens_path)


def test_the_task_refuses_when_another_file_is_under_the_id_now(registry):
    """record_gate_task opens no task_queue row, so make-default's busy refusal cannot see it: a swap (or a publish)
    between queue and run would credit the operator's decision to a lens nobody judged."""
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, "org/swapped", seed=0)
    queued = file_digest(ref.lens_path)
    replace_lens(ref)
    with pytest.raises(JLensRefusal) as refused:
        _run_task(registry, "org/swapped", **_task_kwargs(queued_lens_sha256=queued))
    assert refused.value.code == "jlens_lens_changed_since_queued"
    assert load_gate(ref.directory) is None
    # The same file as queued records normally.
    result = _run_task(registry, "org/swapped", **_task_kwargs(queued_lens_sha256=file_digest(ref.lens_path)))
    assert result["bound"]["lens_sha256"] == file_digest(ref.lens_path)


def test_the_task_reads_a_band_report_written_by_the_real_writer(registry):
    """2026-12-14 (task a47c6776): the fixture's band report carries `profiles: []`, so no test ever read back a
    profile `save_band_report` wrote. The real writer adds the DERIVED `excess_autocorrelation`, which is not a
    `LayerProfile` field, and the task crashed on `LayerProfile(**p)` for every real report, after the operator's
    approval was spent. Write the report the production way and record the gate."""
    from src.ml.jlens_metrics import LayerProfile
    from src.services.jlens_band_service import BAND_REPORT_FILENAME, load_band_report, save_band_report
    from src.services.jlens_band_report import BandReport

    ref = make_artifact(registry, "org/realreport", seed=0)
    profiles = [LayerProfile(layer=i, kurtosis=1.0 + i, autocorrelation=0.5, autocorrelation_null=0.1,
                             effective_dimensionality=10.0, excess_fve=0.2) for i in range(3)]
    report = BandReport(model_id="org/realreport", boundaries=None, derivation="real writer", profiles=profiles,
                        control_seed=53053, cross_layer_cka={})
    save_band_report(ref.directory, report)
    written = json.loads((Path(ref.directory) / BAND_REPORT_FILENAME).read_text())
    assert "excess_autocorrelation" in written["profiles"][0], "the writer no longer adds the derived key"
    assert load_band_report(ref.directory) is not None

    result = _run_task(registry, "org/realreport", **_task_kwargs(decided_by="agent:x", approval_id="apr_real"))
    stored = load_gate(ref.directory)
    assert stored["approval_id"] == "apr_real" and result["decision"] == "no_go"
