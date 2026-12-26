"""050 P3 (3.3, 3.4): every BR-104 route checks the gate FIRST, through the real app.

Per route x state: the three blocking states (no gate, NO-GO, stale) answer 409 `jlens_ungated` and dispatch nothing;
GO and GO-AT-LARGER-SCALE dispatch once, carrying the gate's ticket (the lens by slug and digest). The override states
are P4's (`test_jlens_overrides.py`).

The dispatch is patched where the handler resolves it, and its call count and `gate_ticket` are asserted. The gate
file, digests and identity comparison are real; only the read of the model cache is replaced (`loaded_weights`).

Controls (050_implementation_controls): M2 (the intervention route's `require_jlens_gate` removed), M3 (the same for
annotate, annotation-sweeps, decompose and publish, one at a time).
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate, replace_lens

BLOCKING = ("none", "no_go", "stale")
OPEN = ("go", "go_at_larger_scale")


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.core.config import Settings
    from src.services.jlens_artifact_service import JLensArtifactService

    clear_digest_cache()
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


def _lens(registry, repo_id, state):
    ref = make_artifact(registry, repo_id)
    if state == "stale":
        record_gate(ref, "go")
        replace_lens(ref)
        clear_digest_cache()
    elif state != "none":
        record_gate(ref, state)
    return ref


async def _model(async_session, repo_id):
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name=repo_id, repo_id=repo_id, architecture="llama", params_count=1,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY,
                            # 055's price check runs before the gate on /decompose: a small, readable shape
                            # keeps these rows about the gate, not jlens_unpriced.
                            architecture_config={"hidden_size": 64, "vocab_size": 256, "num_hidden_layers": 2}))
    await async_session.commit()
    return model_id


def _queued():
    return MagicMock(return_value=MagicMock(id="t1"))


# ── one dispatcher per route: (path, body, patch target and its call record) ──────────────────────────────────


async def _intervention(client, model_id, slug, artifact=True):
    queued = _queued()
    body = {"model_id": model_id, "prompt": "p", "primitive": "additive", "layers": [0],
            "direction_token": "x", "artifact_id": slug if artifact else None}
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/interventions", json=body)
    return response, queued


async def _decompose(client, model_id, slug, artifact=True):
    queued = _queued()
    body = {"model_id": model_id, "prompt": "p", "layers": [0], "control_seed": 1,
            "artifact_id": slug if artifact else None}
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/decompose", json=body)
    return response, queued


async def _publish(client, model_id, slug, artifact=True):
    from src.services.jlens_artifact_service import JLensArtifactService

    queued = _queued()
    body = {"model_id": model_id, "target_repo": "org/lens-out", "access_token": "hf_x"}
    with patch("src.api.v1.endpoints.jlens.dispatch_gpu_task", queued), \
            patch.object(JLensArtifactService, "stored_report", lambda self, ref: {"passed": True}), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/publish", json=body)
    return response, queued


async def _sweep(client, model_id, slug, artifact=True, *, async_session=None):
    from src.models.external_sae import ExternalSAE

    sae_id = f"sae_{uuid.uuid4().hex[:8]}"
    async_session.add(ExternalSAE(id=sae_id, name="s", source="trained", model_id=model_id, layer=0))
    await async_session.commit()
    queued = _queued()
    from src.services.jlens_artifact_service import JLensArtifactService

    # 055 route A: the sweep needs a lens with a serviceable verdict (it never falls back to the logit lens).
    with patch("src.workers.jlens_annotation_tasks.sweep_annotations.delay", queued), \
            patch.object(JLensArtifactService, "stored_report", lambda self, ref: {"serviceable": True}), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/annotation-sweeps", json={"sae_id": sae_id})
    return response, queued


async def _annotate(client, model_id, slug, artifact=True):
    """Synchronous: no dispatch. Reaching the handler's own work is the 'dispatch' (the weights read is replaced by
    a marker refusal, so a call that passed the gate answers it)."""
    from src.services.jlens_model_registry import ModelNotAvailable

    reached = MagicMock(side_effect=ModelNotAvailable("handler reached"))
    with patch("src.services.jlens_annotation_store.unembedding_and_tokenizer", reached):
        response = await client.post("/api/v1/jlens/annotate", json={
            "model_id": model_id, "sae_id": "sae_x", "layer": 0, "feature_id": "1", "direction": [1.0, 0.0]})
    return response, reached


ROUTES = {
    "intervention": _intervention,
    "decompose": _decompose,
    "publish": _publish,
    "annotation-sweeps": _sweep,
    "annotate": _annotate,
}


async def _call(route, client, async_session, model_id, slug, **kw):
    if route == "annotation-sweeps":
        return await _sweep(client, model_id, slug, async_session=async_session, **kw)
    return await ROUTES[route](client, model_id, slug, **kw)


@pytest.mark.asyncio
@pytest.mark.parametrize("state", BLOCKING)
@pytest.mark.parametrize("route", sorted(ROUTES))
async def test_a_blocking_state_refuses_and_dispatches_nothing(client, async_session, registry, route, state):
    repo_id = f"org/{route.replace('-', '')}{state.replace('_', '')}"
    ref = _lens(registry, repo_id, state)
    model_id = await _model(async_session, repo_id)
    response, dispatched = await _call(route, client, async_session, model_id, ref.slug)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_ungated"
    assert detail["gate"]["state"] == ("stale" if state == "stale" else state)
    assert dispatched.call_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("state", OPEN)
@pytest.mark.parametrize("route", sorted(ROUTES))
async def test_an_open_gate_dispatches_once_with_its_ticket(client, async_session, registry, route, state):
    repo_id = f"org/{route.replace('-', '')}{state.replace('_', '')}"
    ref = _lens(registry, repo_id, state)
    model_id = await _model(async_session, repo_id)
    response, dispatched = await _call(route, client, async_session, model_id, ref.slug)
    assert dispatched.call_count == 1
    if route == "annotate":
        assert response.status_code == 409 and response.json()["detail"] == "handler reached"
        return
    assert response.status_code == 202, response.text
    sent = dispatched.call_args.kwargs
    if route == "publish":
        sent = sent["kwargs"]
    assert sent["gate_ticket"] == {"applies": True, "slug": ref.slug, "lens_sha256": file_digest(ref.lens_path)}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["intervention", "decompose"])
async def test_a_lens_less_request_runs_stamped_on_a_no_go_model(client, async_session, registry, route):
    """FR-050.9: without `artifact_id` no lens is used, so a NO-GO lens on the model does not refuse it."""
    repo_id = f"org/lensless{route}"
    ref = _lens(registry, repo_id, "no_go")
    model_id = await _model(async_session, repo_id)
    response, dispatched = await _call(route, client, async_session, model_id, ref.slug, artifact=False)
    assert response.status_code == 202, response.text
    assert dispatched.call_count == 1
    assert dispatched.call_args.kwargs["gate_ticket"] == {"applies": False}


@pytest.mark.asyncio
async def test_the_gate_runs_before_the_approval_gate(client, async_session, registry):
    """An agent's request on a blocked lens is refused by the gate; no approval is filed for it."""
    from sqlalchemy import func, select

    from src.models.agent_approval import AgentApprovalRequest

    ref = _lens(registry, "org/agentorder", "none")
    model_id = await _model(async_session, "org/agentorder")
    queued = _queued()
    before = (await async_session.execute(select(func.count()).select_from(AgentApprovalRequest))).scalar_one()
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued):
        response = await client.post(
            "/api/v1/jlens/interventions", headers={"X-MiStudio-Agent": "claude-test"},
            json={"model_id": model_id, "prompt": "p", "primitive": "additive", "layers": [0],
                  "direction_token": "x", "artifact_id": ref.slug})
    after = (await async_session.execute(select(func.count()).select_from(AgentApprovalRequest))).scalar_one()
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_ungated"
    assert after == before and queued.call_count == 0


def test_the_live_router_gates_exactly_the_br104_routes():
    """Read from the live app: each BR-104 route carries `require_jlens_gate` with its path class."""
    from src.api.v1.endpoints.jlens_gate_deps import jlens_gated_routes
    from src.main import app

    assert jlens_gated_routes(app) == {
        ("POST", "/api/v1/jlens/interventions"): "intervention",
        ("POST", "/api/v1/jlens/decompose"): "decomposition",
        ("POST", "/api/v1/jlens/annotate"): "annotation",
        ("POST", "/api/v1/jlens/annotation-sweeps"): "annotation",
        ("POST", "/api/v1/jlens/publish"): "export_hf",
        ("POST", "/api/v1/jlens/watchlists/{watchlist_id}/calibrate"): "watchlist",  # 054
        ("POST", "/api/v1/jlens/handoffs"): "export_miserver",  # 051-B
        ("POST", "/api/v1/jlens/swap-demos/{demo_id}/runs"): "intervention",  # 054
        ("POST", "/api/v1/jlens/steering-comparisons"): "intervention",  # 055
    }


def test_the_gate_dependency_comes_before_the_approval_dependency():
    from src.core.approval_gate import iter_routes
    from src.main import app

    for path, route in iter_routes(app):
        calls = [d.call for d in route.dependant.dependencies]
        gate = [i for i, c in enumerate(calls) if getattr(c, "is_require_jlens_gate", False)]
        approval = [i for i, c in enumerate(calls) if getattr(c, "is_require_consumed_approval", False)]
        if gate and approval:
            assert gate[0] < approval[0], path


# ── GET /artifacts/{slug}/gate (3.8) ────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("state", BLOCKING + OPEN)
async def test_the_gate_route_answers_the_block_the_routes_enforce(client, async_session, registry, state):
    """The block the gate route shows is the block a BR-104 route judged by (same state, decision and digest)."""
    repo_id = f"org/gateroute{state.replace('_', '')}"
    ref = _lens(registry, repo_id, state)
    await _model(async_session, repo_id)
    response = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/gate")
    assert response.status_code == 200, response.text
    body = response.json()
    listed = {a["slug"]: a["gate"] for a in (await client.get("/api/v1/jlens/artifacts")).json()}
    assert listed[ref.slug]["state"] == state and listed[ref.slug]["identity_check"] == "match"
    assert listed[ref.slug]["lens_sha256"] == file_digest(ref.lens_path)
    if state == "none":
        assert body is None  # v1 shape: no recorded gate answers null; the block is on the listing
    else:
        assert body["gate"] == listed[ref.slug]
        recorded = "go" if state == "stale" else state
        assert body["decision"] == recorded and body["legacy_unbound"] is False
        assert body["blocking"] is (recorded == "no_go")
        assert body["decided_by"] == "operator" and body["bound"]["lens_sha256"]


@pytest.mark.asyncio
async def test_a_lens_with_no_model_row_reads_not_checked(client, registry):
    ref = _lens(registry, "org/orphanlens", "none")
    listed = {a["slug"]: a["gate"] for a in (await client.get("/api/v1/jlens/artifacts")).json()}
    assert listed[ref.slug]["identity_check"] == "not_checked"
    assert listed[ref.slug]["warnings"] == ["identity_unrecorded"]
