"""The GPU-start preflight (2026-12-21, "fix the gap comprehensively"): a GPU start whose deterministic preconditions
fail is refused BEFORE its approval is filed, and before an approved one is spent.

The live gap: `manage_feature_extraction start` filed an approval, the operator approved, and the job failed 18 s
later, "No ready tokenization found for dataset … with model …". Each route test below asserts the refusal code, its
`next`, and that NO approval row exists; the pass-through tests assert the approval IS filed when the preconditions
hold (so a preflight that refuses everything is red too).

Controls (recorded in the hand-back of this change; each was run and went red):
  drop the gate's `run_gpu_start_preflight` call       → every test_route_refuses_* and test_recall_* red
  drop the `/mcp/approvals` preflight call              → test_mcp_layer_filing_refuses_probe_training red
  refuse on free memory instead of total                → test_memory_short_now_is_a_warning_not_a_refusal red
  take the shortest tokenization instead of the longest → test_the_tokenization_the_worker_would_pick_must_be_ready red
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import select

pytestmark = pytest.mark.gpu_start_preflight

AGENT = {"X-MiStudio-Agent": "agent:miassist"}
DEPTH = 4


@pytest.fixture
async def world(async_session, monkeypatch):
    """A ready model (4 layers), a ready SAE on it, a ready dataset with NO tokenization; the gate's own sessions
    are the test's session, so the approval queue is read in the same transaction."""
    from src.core import database
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.external_sae import ExternalSAE
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.services import gpu_placement

    @asynccontextmanager
    async def same_session():
        yield async_session

    monkeypatch.setattr(database, "AsyncSessionLocal", same_session)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [])
    tag = uuid.uuid4().hex[:8]
    model = Model(id=f"m_pf{tag}", name=f"pf-{tag}", architecture="llama", params_count=1_000_000,
                  quantization=QuantizationFormat.FP16, status=ModelStatus.READY,
                  architecture_config={"num_hidden_layers": DEPTH})
    async_session.add(model)
    await async_session.flush()
    sae = ExternalSAE(id=f"sae_pf{tag}", name="L2", source="trained", status="ready", model_id=model.id, layer=2,
                      hook_type="residual", n_features=16, d_model=8, local_path="/nonexistent/sae",
                      sae_metadata={}, progress=100.0)
    dataset = Dataset(id=uuid.uuid4(), name=f"corpus-{tag}", source="local", status=DatasetStatus.READY,
                      raw_path="/nonexistent", extra_metadata={})
    async_session.add_all([sae, dataset])
    await async_session.commit()
    return {"model": model.id, "sae": sae.id, "dataset": str(dataset.id), "session": async_session}


async def _approvals(session, action: str) -> int:
    from src.models.agent_approval import AgentApprovalRequest

    rows = (await session.execute(select(AgentApprovalRequest).where(AgentApprovalRequest.tool_name == action)))
    return len(list(rows.scalars()))


async def _tokenize(world, *, status="ready", max_length=512, path="/nonexistent/tok"):
    from src.models.dataset_tokenization import DatasetTokenization, TokenizationStatus

    world["session"].add(DatasetTokenization(
        id=f"tok_{uuid.uuid4().hex[:10]}", dataset_id=uuid.UUID(world["dataset"]), model_id=world["model"],
        max_length=max_length, tokenized_path=path, tokenizer_repo_id="org/tok",
        status=TokenizationStatus(status)))
    await world["session"].commit()


def _refusal(response, code):
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == code, detail
    assert detail["approval"]["spent"] is False
    return detail


# ── per GPU-start route: refused before filing (no approval row), passes through when satisfied ─────────────────


@pytest.mark.asyncio
async def test_route_refuses_extract_features_without_tokenization(client, world):
    r = await client.post(f"/api/v1/saes/{world['sae']}/extract-features", headers=AGENT,
                          json={"dataset_ids": [world["dataset"]]})
    detail = _refusal(r, "tokenization_missing")
    assert detail["next"][0]["tool"] == "manage_tokenization"
    assert detail["next"][0]["arguments"] == {"action": "create", "dataset_id": world["dataset"],
                                              "model_id": world["model"]}
    assert await _approvals(world["session"], "extract_features") == 0


@pytest.mark.asyncio
async def test_extract_features_files_its_approval_once_tokenized(client, world):
    await _tokenize(world)
    r = await client.post(f"/api/v1/saes/{world['sae']}/extract-features", headers=AGENT,
                          json={"dataset_ids": [world["dataset"]]})
    assert r.status_code == 202, r.text
    assert await _approvals(world["session"], "extract_features") == 1


@pytest.mark.asyncio
async def test_route_refuses_batch_extract_features_without_tokenization(client, world):
    r = await client.post("/api/v1/saes/batch-extract-features", headers=AGENT,
                          json={"sae_ids": [world["sae"]], "dataset_id": world["dataset"]})
    _refusal(r, "tokenization_missing")
    assert await _approvals(world["session"], "batch_extract_features") == 0
    await _tokenize(world)
    r = await client.post("/api/v1/saes/batch-extract-features", headers=AGENT,
                          json={"sae_ids": [world["sae"]], "dataset_id": world["dataset"]})
    assert r.status_code == 202, r.text
    assert await _approvals(world["session"], "batch_extract_features") == 1


@pytest.mark.asyncio
async def test_route_refuses_extract_activations_on_a_layer_beyond_the_model(client, world):
    await _tokenize(world)
    r = await client.post(f"/api/v1/models/{world['model']}/extract-activations", headers=AGENT,
                          json={"dataset_id": world["dataset"], "layer_indices": [DEPTH], "hook_types": ["residual"],
                                "max_samples": 10})
    detail = _refusal(r, "layer_out_of_range")
    assert detail["refusals"][0]["details"]["layers"] == [DEPTH]
    assert await _approvals(world["session"], "extract_activations") == 0


@pytest.mark.asyncio
async def test_route_refuses_extract_activations_without_tokenization_and_passes_with_it(client, world):
    body = {"dataset_id": world["dataset"], "layer_indices": [1], "hook_types": ["residual"], "max_samples": 10}
    r = await client.post(f"/api/v1/models/{world['model']}/extract-activations", headers=AGENT, json=body)
    _refusal(r, "tokenization_missing")
    assert await _approvals(world["session"], "extract_activations") == 0
    await _tokenize(world)
    r = await client.post(f"/api/v1/models/{world['model']}/extract-activations", headers=AGENT, json=body)
    assert r.status_code == 202, r.text
    assert await _approvals(world["session"], "extract_activations") == 1


@pytest.mark.asyncio
async def test_route_refuses_train_sae_on_a_model_not_ready(client, world):
    from src.models.model import Model, ModelStatus

    row = (await world["session"].execute(select(Model).where(Model.id == world["model"]))).scalar_one()
    row.status = ModelStatus.DOWNLOADING
    await world["session"].commit()
    r = await client.post("/api/v1/trainings", headers=AGENT,
                          json={"model_id": world["model"], "dataset_ids": [world["dataset"]]})
    _refusal(r, "model_not_ready")
    assert await _approvals(world["session"], "train_sae") == 0


@pytest.mark.asyncio
async def test_route_refuses_steering_on_an_sae_not_ready(client, world):
    from src.models.external_sae import ExternalSAE

    row = (await world["session"].execute(select(ExternalSAE).where(ExternalSAE.id == world["sae"]))).scalar_one()
    row.status = "downloading"
    await world["session"].commit()
    r = await client.post("/api/v1/steering/async/compare", headers=AGENT,
                          json={"sae_id": world["sae"], "prompt": "hi", "selected_features": []})
    _refusal(r, "sae_not_ready")
    assert await _approvals(world["session"], "steer_compare") == 0


@pytest.mark.asyncio
async def test_route_refuses_circuit_capture_without_tokenization(client, world):
    r = await client.post("/api/v1/circuit-capture", headers=AGENT,
                          json={"dataset_id": world["dataset"], "layers": [{"layer": 2, "sae_id": world["sae"]}]})
    _refusal(r, "tokenization_missing")
    assert await _approvals(world["session"], "start_circuit_capture") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("route,action", [("/api/v1/jlens/readout", "jlens_readout"),
                                          ("/api/v1/jlens/fit", "fit_jlens_artifact")])
async def test_route_refuses_jlens_layers_beyond_the_model(client, world, route, action):
    r = await client.post(route, headers=AGENT, json={"model_id": world["model"], "layers": [0, DEPTH + 3]})
    _refusal(r, "layer_out_of_range")
    assert await _approvals(world["session"], action) == 0


@pytest.mark.asyncio
async def test_route_refuses_dashboard_logit_lens_for_a_missing_sae(client, world):
    r = await client.post("/api/v1/neuronpedia/compute-dashboard-data", headers=AGENT,
                          json={"sae_id": "sae_gone", "include_logit_lens": True})
    _refusal(r, "referenced_id_missing")
    assert await _approvals(world["session"], "compute_dashboard_data") == 0


@pytest.mark.asyncio
async def test_mcp_layer_filing_refuses_probe_training(client, world):
    """The MCP-layer gates (probe GPU starts, steering) file through `POST /mcp/approvals`: refused there too."""
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "start_probe_training_run",
        "payload": {"model_id": world["model"], "config": {"layers": [DEPTH + 1]}}})
    _refusal(r, "layer_out_of_range")
    assert await _approvals(world["session"], "start_probe_training_run") == 0
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "start_probe_training_run", "payload": {"model_id": world["model"], "config": {"layers": [1]}}})
    assert r.status_code == 201, r.text
    assert await _approvals(world["session"], "start_probe_training_run") == 1


# ── ENH-019 070 (PR #19 CI fold-in, 2026-12-28): a barrier probe's steering acceptance ───────────────────────────


def _acceptance_url(probe_id: str) -> str:
    return f"/api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances"


@pytest.mark.asyncio
async def test_route_refuses_a_barrier_acceptance_of_a_missing_probe(client, world, tmp_path):
    from tests.unit.test_barrier_acceptance_routes import body, seed

    w = await seed(world["session"], tmp_path)
    detail = _refusal(await client.post(_acceptance_url("pm_gone"), headers=AGENT, json=body(w)),
                      "referenced_id_missing")
    assert detail["next"][0]["tool"] == "list_probe_monitors" and detail["details"] == {"probe_id": "pm_gone"}
    assert await _approvals(world["session"], "start_barrier_acceptance") == 0


@pytest.mark.asyncio
async def test_route_refuses_a_barrier_acceptance_whose_model_is_not_ready(client, world, tmp_path):
    from src.models.model import Model, ModelStatus
    from src.models.probe_monitor import ProbeMonitor, ProbeMonitorRun
    from tests.unit.test_barrier_acceptance_routes import body, seed

    w = await seed(world["session"], tmp_path)
    session = world["session"]
    probe = (await session.execute(select(ProbeMonitor).where(ProbeMonitor.id == w["probe"]))).scalar_one()
    run = (await session.execute(select(ProbeMonitorRun).where(ProbeMonitorRun.id == probe.run_id))).scalar_one()
    model = (await session.execute(select(Model).where(Model.id == run.model_id))).scalar_one()
    model.status = ModelStatus.DOWNLOADING
    await session.commit()
    _refusal(await client.post(_acceptance_url(w["probe"]), headers=AGENT, json=body(w)), "model_not_ready")
    assert await _approvals(session, "start_barrier_acceptance") == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("seeded,over,code", [
    ({"architecture": "linear"}, {}, "barrier_acceptance_not_barrier"),
    ({"view_role": "train"}, {}, "barrier_acceptance_view_invalid"),
    ({}, {"limits": {"capability_drop_max": 0.05}}, "barrier_acceptance_limits_required"),
    ({}, {"alpha_grid": [0.5, 2.0]}, "barrier_acceptance_grid_invalid"),
])
async def test_route_refusals_of_a_barrier_acceptance_file_no_approval(client, world, tmp_path, seeded, over, code):
    """The route's own refusals (`barrier_acceptance_refusal`) answer an agent's call BEFORE an approval is filed, with
    the route's own status and detail: an approval is never asked for an acceptance the route would refuse."""
    from tests.unit.test_barrier_acceptance_routes import body, seed

    w = await seed(world["session"], tmp_path, **seeded)
    r = await client.post(_acceptance_url(w["probe"]), headers=AGENT, json=body(w, **over))
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == code
    assert await _approvals(world["session"], "start_barrier_acceptance") == 0


@pytest.mark.asyncio
async def test_a_barrier_acceptance_files_its_approval_when_its_preconditions_hold(client, world, tmp_path):
    from tests.unit.test_barrier_acceptance_routes import body, seed

    w = await seed(world["session"], tmp_path)
    r = await client.post(_acceptance_url(w["probe"]), headers=AGENT, json=body(w))
    assert r.status_code == 202, r.text
    assert await _approvals(world["session"], "start_barrier_acceptance") == 1


@pytest.mark.asyncio
async def test_mcp_layer_filing_refuses_a_barrier_acceptance(client, world, tmp_path):
    """The MCP tool files through `POST /mcp/approvals` with the route's canonical payload: refused there too."""
    from tests.unit.test_barrier_acceptance_routes import body, seed

    linear = await seed(world["session"], tmp_path, architecture="linear")
    route = "/api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances"
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "start_barrier_acceptance",
        "payload": {"_method": "POST", "_route": route, "probe_id": linear["probe"], **body(linear)}})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "barrier_acceptance_not_barrier", r.text
    assert await _approvals(world["session"], "start_barrier_acceptance") == 0
    barrier = await seed(world["session"], tmp_path)
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "start_barrier_acceptance",
        "payload": {"_method": "POST", "_route": route, "probe_id": barrier["probe"], **body(barrier)}})
    assert r.status_code == 201, r.text
    assert await _approvals(world["session"], "start_barrier_acceptance") == 1


# ── probe starts name probe dataset VIEWS (`pmd_…`), not datasets (live defect, 2026-12-28) ─────────────────────
# `check_dataset` read only the `datasets` table, so `evaluate_probe_monitor` (and every probe start naming
# `dataset_ids`) was refused "No dataset has the id 'pmd_…'" for every real view, live since 2026-12-23.


@pytest.mark.asyncio
async def test_mcp_layer_filing_of_a_probe_evaluation_accepts_a_probe_dataset_view(client, world, tmp_path):
    from tests.unit.test_barrier_acceptance_routes import seed

    w = await seed(world["session"], tmp_path, architecture="mlp")
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "evaluate_probe_monitor",
        "payload": {"probe_id": w["probe"], "dataset_ids": [w["unsafe"], w["capability"]]}})
    assert r.status_code == 201, r.text
    assert await _approvals(world["session"], "evaluate_probe_monitor") == 1


@pytest.mark.asyncio
async def test_a_missing_probe_dataset_view_is_refused_and_names_the_view_list(client, world, tmp_path):
    from tests.unit.test_barrier_acceptance_routes import seed

    w = await seed(world["session"], tmp_path, architecture="mlp")
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "evaluate_probe_monitor", "payload": {"probe_id": w["probe"], "dataset_ids": ["pmd_gone"]}})
    detail = _refusal(r, "referenced_id_missing")
    assert detail["next"][0]["tool"] == "list_probe_datasets"
    assert detail["details"] == {"dataset_id": "pmd_gone"}
    assert await _approvals(world["session"], "evaluate_probe_monitor") == 0
    # an id that is neither a UUID nor a view keeps the dataset wording
    r = await client.post("/api/v1/mcp/approvals", json={
        "tool_name": "evaluate_probe_monitor", "payload": {"probe_id": w["probe"], "dataset_ids": ["not-an-id"]}})
    assert _refusal(r, "referenced_id_missing")["next"][0]["tool"] == "list_datasets"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["evaluate_probe_monitor", "start_probe_judge_run", "score_probe_monitor_batch"])
async def test_a_probe_view_whose_dataset_is_not_ready_is_refused(world, tmp_path, action):
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.probe_monitor import ProbeMonitorDataset
    from src.services.gpu_start_preflight import run_preflight
    from tests.unit.test_barrier_acceptance_routes import seed

    session = world["session"]
    w = await seed(session, tmp_path, architecture="mlp")
    ok = await run_preflight(action, {"probe_id": w["probe"], "dataset_ids": [w["unsafe"]]}, db=session)
    assert ok.ok, ok.to_dict()
    assert any(w["unsafe"] in line for line in ok.checked)
    view = (await session.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == w["unsafe"]))
            ).scalar_one()
    dataset = (await session.execute(select(Dataset).where(Dataset.id == view.dataset_id))).scalar_one()
    dataset.status = DatasetStatus.DOWNLOADING
    await session.commit()
    bad = await run_preflight(action, {"probe_id": w["probe"], "dataset_ids": [w["unsafe"]]}, db=session)
    assert [f.code for f in bad.refusals] == ["dataset_not_ready"], bad.to_dict()


# ── an approved re-call whose precondition broke is refused WITHOUT spending the approval ────────────────────────


@pytest.mark.asyncio
async def test_recall_refused_by_the_preflight_leaves_the_approval_unspent(client, world):
    from src.models.agent_approval import AgentApprovalRequest, ApprovalStatus
    from src.models.dataset_tokenization import DatasetTokenization

    await _tokenize(world)
    url = f"/api/v1/saes/{world['sae']}/extract-features"
    body = {"dataset_ids": [world["dataset"]]}
    filed = await client.post(url, headers=AGENT, json=body)
    approval_id = filed.json()["approval_request_id"]
    session = world["session"]
    row = (await session.execute(select(AgentApprovalRequest).where(AgentApprovalRequest.id == approval_id))).scalar_one()
    row.status = ApprovalStatus.APPROVED.value
    for tok in (await session.execute(select(DatasetTokenization).where(
            DatasetTokenization.model_id == world["model"]))).scalars():
        await session.delete(tok)
    await session.commit()

    r = await client.post(url, headers={**AGENT, "X-MiStudio-Approval-Request": approval_id}, json=body)
    detail = _refusal(r, "tokenization_missing")
    assert detail["approval"]["id"] == approval_id and "NOT spent" in detail["approval"]["retry"]
    await session.refresh(row)
    assert row.status == ApprovalStatus.APPROVED.value


# ── the shared checks ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_tokenization_the_worker_would_pick_must_be_ready(world):
    """The worker takes the LONGEST tokenization; a READY short one beside a running long one does not pass."""
    from src.services.gpu_start_preflight import run_preflight

    await _tokenize(world, max_length=256)
    await _tokenize(world, status="processing", max_length=2048)
    result = await run_preflight("extract_features", {"sae_id": world["sae"], "dataset_id": world["dataset"]},
                                 db=world["session"])
    assert [f.code for f in result.refusals] == ["tokenization_not_ready"]
    assert result.refusals[0].details["max_length"] == 2048


class _Card:
    def __init__(self, total, free):
        self.index, self.uuid, self.name, self.total_mb, self.free_mb = 0, "GPU-x", "card", total, free

    def to_dict(self):
        return {"index": 0, "total_mb": self.total_mb, "free_mb": self.free_mb}


@pytest.mark.asyncio
async def test_memory_beyond_every_card_total_is_refused(world, monkeypatch):
    from src.services import gpu_placement
    from src.services.gpu_start_preflight import run_preflight

    await _tokenize(world)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [_Card(total=1, free=1)])
    result = await run_preflight("extract_features", {"sae_id": world["sae"], "dataset_id": world["dataset"]},
                                 db=world["session"])
    assert [f.code for f in result.refusals] == ["gpu_memory_exceeds_card"]


@pytest.mark.asyncio
async def test_memory_short_now_is_a_warning_not_a_refusal(world, monkeypatch):
    from src.services import gpu_placement
    from src.services.gpu_start_preflight import run_preflight

    await _tokenize(world)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [_Card(total=10_000_000, free=1)])
    result = await run_preflight("extract_features", {"sae_id": world["sae"], "dataset_id": world["dataset"]},
                                 db=world["session"])
    assert result.ok and [w.code for w in result.warnings] == ["gpu_memory_short_now"]


@pytest.mark.asyncio
async def test_jlens_steering_comparison_refuses_another_models_sae(world):
    from src.services.gpu_start_preflight import run_preflight

    result = await run_preflight("run_jlens_steering_comparison", {"model_id": "m_other", "sae_id": world["sae"]},
                                 db=world["session"])
    assert {f.code for f in result.refusals} == {"referenced_id_missing"}
    result = await run_preflight("run_jlens_steering_comparison", {"model_id": world["model"], "sae_id": world["sae"]},
                                 db=world["session"])
    assert result.ok


@pytest.mark.asyncio
async def test_the_preflight_endpoint_answers_before_submitting(client, world):
    r = await client.post("/api/v1/gpu-starts/preflight", json={
        "action": "extract_features", "args": {"sae_id": world["sae"], "dataset_id": world["dataset"]}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["known"] and not body["ok"] and body["refusals"][0]["code"] == "tokenization_missing"
    await _tokenize(world)
    r = await client.post("/api/v1/gpu-starts/preflight", json={
        "action": "extract_features", "args": {"sae_id": world["sae"], "dataset_id": world["dataset"]}})
    assert r.json()["ok"] is True


def test_every_gpu_start_action_has_a_preflight():
    """The wiring of the registry: each GPU-start action named in the inventory has its preflight."""
    from src.services.gpu_start_preflight import PREFLIGHTS

    expected = {"extract_features", "batch_extract_features", "extract_activations", "retry_extraction", "train_sae",
                "steer_compare", "steer_sweep", "steer_combined", "start_circuit_capture", "fit_jlens_artifact",
                "jlens_readout", "jlens_probe", "jlens_decompose", "build_jlens_template_lens", "run_jlens_intervention",
                "revalidate_jlens_artifact", "compute_jlens_band_report", "run_jlens_steering_comparison",
                "compute_dashboard_data", "start_probe_training_run", "start_barrier_acceptance"}
    assert expected <= set(PREFLIGHTS)


# ── 2026-12-23 debt "uncovered preflight paths": every GPU start, derived from the live app ───────────────────────


def test_every_gpu_route_runs_a_preflight():
    """Derived, not listed: every live route whose walk reaches a GPU start (`route_walk`, the same walk
    `test_rest_gpu_gate` uses) is gated under an action the preflight registry holds. A new GPU route without a
    preflight is red here."""
    from src.core.approval_gate import gated_routes
    from src.services.gpu_start_preflight import PREFLIGHTS
    from tests.support import route_walk
    from tests.unit.test_rest_gpu_gate import _app

    app = _app()
    live = gated_routes(app)
    gpu_routes = {k for k, v in route_walk.walk_routes(app).items() if "gpu" in v}
    assert len(gpu_routes) > 50                                  # the walk found the GPU starts at all
    uncovered = sorted((k, live.get(k)) for k in gpu_routes if live.get(k) and live[k] not in PREFLIGHTS)
    assert uncovered == [], f"a GPU start runs no preflight: {uncovered}"


@pytest.mark.asyncio
async def test_route_refuses_nlp_analysis_for_a_missing_extraction(client, world):
    """`trigger_nlp_analysis` (it can release a queued batch extraction onto the GPU) is preflighted like the rest."""
    r = await client.post("/api/v1/extractions/extr_gone/analyze-nlp", headers=AGENT, json={})
    _refusal(r, "referenced_id_missing")
    assert await _approvals(world["session"], "trigger_nlp_analysis") == 0


@pytest.mark.asyncio
async def test_a_redownload_needs_its_model_to_exist_not_to_be_ready(client, world):
    from src.models.model import Model, ModelStatus

    row = await world["session"].get(Model, world["model"])
    row.status = ModelStatus.ERROR
    await world["session"].commit()
    ok = await client.post("/api/v1/gpu-starts/preflight", json={"action": "redownload_model",
                                                                 "args": {"model_id": world["model"]}})
    assert ok.json()["ok"] is True, ok.json()
    gone = await client.post("/api/v1/gpu-starts/preflight", json={"action": "redownload_model",
                                                                   "args": {"model_id": "m_gone"}})
    assert gone.json()["refusals"][0]["code"] == "referenced_id_missing"


# ── 2026-12-23 debt "labeling model download check": local labeling checks its model before filing ─────────────────


def _availability(monkeypatch, on_disk, reason):
    from src.services import local_labeling_service

    calls = []

    def fake(name):
        calls.append(name)
        return (name or "default/judge"), on_disk, reason

    monkeypatch.setattr(local_labeling_service, "labeling_model_availability", fake)
    return calls


@pytest.mark.asyncio
async def test_local_labeling_with_an_unfetchable_model_is_refused(client, world, monkeypatch):
    calls = _availability(monkeypatch, False, "GatedRepoError: access to org/judge is restricted")
    r = await client.post("/api/v1/gpu-starts/preflight", json={"action": "start_labeling", "args": {
        "labeling_method": "local", "local_model": "org/judge"}})
    body = r.json()
    assert body["ok"] is False and body["refusals"][0]["code"] == "labeling_model_unavailable"
    assert "GatedRepoError" in body["refusals"][0]["message"] and calls == ["org/judge"]


@pytest.mark.asyncio
async def test_local_labeling_off_disk_but_fetchable_is_a_warning(client, world, monkeypatch):
    calls = _availability(monkeypatch, False, None)
    r = await client.post("/api/v1/gpu-starts/preflight", json={"action": "start_labeling", "args": {
        "labeling_method": "local", "local_model": "org/judge"}})
    body = r.json()
    assert body["ok"] is True and body["warnings"][0]["code"] == "labeling_model_downloads_at_start"
    assert calls == ["org/judge"]


@pytest.mark.asyncio
async def test_remote_labeling_never_checks_a_local_model(client, world, monkeypatch):
    calls = _availability(monkeypatch, False, "never asked")
    r = await client.post("/api/v1/gpu-starts/preflight", json={"action": "start_labeling", "args": {
        "labeling_method": "openai", "local_model": "org/judge"}})
    assert r.json()["ok"] is True and calls == []


def test_availability_reads_the_cache_then_the_hub(monkeypatch, tmp_path):
    import huggingface_hub

    from src.services.local_labeling_service import labeling_model_availability

    assert labeling_model_availability(str(tmp_path)) == (str(tmp_path), True, None)   # a local directory
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda repo, f: "/c/" + f)
    assert labeling_model_availability("org/judge")[1:] == (True, None)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache",
                        lambda repo, f: "/c/config.json" if f == "config.json" else None)   # config, no weights

    from src.core import hub_auth

    seen_tokens = []
    monkeypatch.setattr(hub_auth, "hub_token", lambda policy, explicit=None: f"token-under-{policy}")

    class Api:
        def __init__(self, token=None):
            seen_tokens.append(token)

        def auth_check(self, name):
            raise PermissionError("gated")

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    name, on_disk, reason = labeling_model_availability("org/judge")
    assert (on_disk, reason) == (False, "PermissionError: gated")
    # The job loads with the deployment's credentials, so the check asks the Hub with the same ones.
    assert seen_tokens == ["token-under-stored"]
