"""055 route A (operator decision 2026-12-17): the annotation sweep reads through a J-lens, never the logit lens.

Found in live MCP use: with both Gemma overrides approved, `start_jlens_annotation_sweep` on gemma-2-2b ran through the
LOGIT lens with no warning, all 1,024 features came back `unknown`, and `propose_jlens_steering_concepts` answered
`items: []` with no reason. Here:

1. `jlens_sweep_lens.resolve` names the lens (default, a lens id in any case) or refuses with a registered code and a
   `next`; an unknown variant is refused, never read as the default.
2. The route resolves before the queue and sends the lens id to the worker (payload and call count); no lens: 409
   `jlens_sweep_no_lens`, nothing queued. The MCP tool sends `artifact_id` and `acknowledge_ungated`.
3. The worker reads through the lens's matrices (a permutation, so the logit lens would give other tokens) and its
   band report, and records the lens on each row.
4. An empty proposer answer carries `reason`.
5. `compute_jlens_band_report` takes a lens id; mixed-case lens ids resolve; a completed task has `started_at`.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi import HTTPException

from src.services import jlens_sweep_lens
from src.services.jlens_artifact_service import JLensArtifactService, slug_for
from src.services.jlens_gate import JLensRefusal

REPO = "Org/Sweep-Model"
SLUG = slug_for(REPO)  # "sweep-model"
WORDS = ["a", " dog", " paris", " cat", " red", " blue"]


def _lens(root: Path, *, variant=None, layers=(4,), matrix=None, bands=None, config_layers=None, scales=None) -> Path:
    name = SLUG if variant is None else f"{SLUG}@{variant}"
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    j = matrix if matrix is not None else torch.eye(6)
    torch.save({int(layer): j.clone() for layer in layers}, d / "lens_jacobian_lens.pt")
    lines = []
    if config_layers is not None:
        lines.append(f"fitted_layers: [{', '.join(str(x) for x in config_layers)}]")
    if scales:
        lines.append("layer_scales:")
        lines += [f"  {k}: {v}" for k, v in scales.items()]
    if lines:
        (d / "config.yaml").write_text("\n".join(lines) + "\n")
    if bands is not None:
        (d / "band-report.json").write_text(json.dumps({"model_id": REPO, "profiles": [], "boundaries": bands,
                                                       "control_seed": 1}))
    return d


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """A real registry root; validation verdicts are 'serviceable' unless a test says otherwise."""
    from src.core.config import settings

    monkeypatch.setattr(settings, "data_dir", Path(tmp_path))
    root = settings.jlens_artifacts_dir
    root.mkdir(parents=True, exist_ok=True)
    verdict = {"value": {"passed": True, "serviceable": True}}
    monkeypatch.setattr(JLensArtifactService, "stored_report", lambda self, ref: verdict["value"])
    service = JLensArtifactService(root)
    from src.api.v1.endpoints import jlens as routes

    monkeypatch.setattr(routes, "_service", lambda: service)
    return SimpleNamespace(root=root, service=service, verdict=verdict)


ROW = SimpleNamespace(id="m_1", repo_id=REPO, name=REPO)


# ── 1. resolution ──────────────────────────────────────────────────────────────────────────────────────────────


def test_the_default_lens_resolves(registry):
    _lens(registry.root)
    lens = jlens_sweep_lens.resolve(registry.service, ROW, None, 4)
    assert lens.lens_id == SLUG


def test_a_named_lens_resolves_in_any_case(registry):
    _lens(registry.root)
    _lens(registry.root, variant="merge-20261217")
    assert jlens_sweep_lens.resolve(registry.service, ROW, f"Sweep-Model@Merge-20261217", 4).lens_id == \
        f"{SLUG}@merge-20261217"


def test_no_lens_is_refused_and_never_the_logit_lens(registry):
    with pytest.raises(JLensRefusal) as caught:
        jlens_sweep_lens.resolve(registry.service, ROW, None, 4)
    detail = caught.value.as_detail()
    assert caught.value.status == 409 and detail["code"] == "jlens_sweep_no_lens"
    assert "logit lens" in detail["message"]
    assert [n["tool"] for n in detail["next"]] == ["list_jlens_artifacts", "fit_jlens_artifact"]


def test_an_unknown_variant_is_refused_not_read_as_the_default(registry):
    _lens(registry.root)
    with pytest.raises(JLensRefusal) as caught:
        jlens_sweep_lens.resolve(registry.service, ROW, f"{SLUG}@nope", 4)
    assert caught.value.status == 404 and caught.value.code == "jlens_artifact_unknown"


def test_another_models_lens_is_refused(registry):
    _lens(registry.root)
    with pytest.raises(JLensRefusal) as caught:
        jlens_sweep_lens.resolve(registry.service, ROW, "other-model", 4)
    assert caught.value.status == 400 and caught.value.code == "jlens_artifact_unknown"


def test_an_unvalidated_lens_is_refused(registry):
    _lens(registry.root)
    registry.verdict["value"] = None
    with pytest.raises(JLensRefusal) as caught:
        jlens_sweep_lens.resolve(registry.service, ROW, None, 4)
    assert caught.value.code == "jlens_sweep_no_lens" and caught.value.details["validated"] is False


def test_a_lens_whose_verdict_is_not_serviceable_is_refused(registry):
    _lens(registry.root)
    registry.verdict["value"] = {"passed": False, "serviceable": False}
    with pytest.raises(JLensRefusal) as caught:
        jlens_sweep_lens.resolve(registry.service, ROW, None, 4)
    assert caught.value.code == "jlens_sweep_no_lens" and caught.value.details["validated"] is True


def test_the_transport_carries_the_lens_recorded_scales(registry):
    """The stored matrix is J/alpha; the transport must multiply alpha back, or magnitudes are silently wrong."""
    _lens(registry.root, scales={4: 2.5})
    lens = jlens_sweep_lens.resolve(registry.service, ROW, None, 4)
    transport = jlens_sweep_lens.transport_for(registry.service, lens, 4)
    assert transport._scales == {4: 2.5}
    assert torch.allclose(transport.apply(torch.eye(6)[1], 4), 2.5 * torch.eye(6)[1])


def test_a_lens_not_fitted_at_the_sae_layer_is_refused(registry):
    _lens(registry.root, layers=(1, 2), config_layers=[1, 2])
    with pytest.raises(JLensRefusal) as caught:
        jlens_sweep_lens.resolve(registry.service, ROW, None, 4)
    assert caught.value.code == "jlens_sweep_no_lens" and caught.value.details["fitted_layers"] == [1, 2]


# ── 2. the route ───────────────────────────────────────────────────────────────────────────────────────────────


def _fake_sync_db(sae, model):
    from src.models.external_sae import ExternalSAE

    @contextmanager
    def fake_db():
        class _Q:
            def __init__(self, cls):
                self.cls = cls

            def filter(self, *_):
                return self

            def first(self):
                return sae if self.cls is ExternalSAE else model

        yield SimpleNamespace(query=lambda cls, *_: _Q(cls), expunge=lambda _row: None)

    return fake_db


class _Block:
    def ticket(self):
        return {"applies": True, "slug": "x"}

    def to_dict(self):
        return {"applies": True, "state": "go"}


def _post_sweep(monkeypatch, body, *, model=ROW, judged=None):
    from fastapi.testclient import TestClient

    from src.main import app

    sae = SimpleNamespace(id="sae_1", model_id="m_1", layer=4)
    monkeypatch.setattr("src.core.database.get_sync_db", _fake_sync_db(sae, model))
    monkeypatch.setattr("src.services.jlens_gate.evaluate", judged or (lambda *a, **k: _Block()))
    delay = MagicMock(return_value=SimpleNamespace(id="t-sweep"))
    with patch("src.workers.jlens_annotation_tasks.sweep_annotations.delay", delay), \
            patch("src.workers.jlens_progress.open_row"):
        response = TestClient(app).post("/api/v1/jlens/annotation-sweeps", json={"sae_id": "sae_1", **body})
    return response, delay


def test_the_route_sends_the_resolved_lens_to_the_worker(registry, monkeypatch):
    _lens(registry.root)
    _lens(registry.root, variant="merge-20261217", bands={"workspace_start": 1, "motor_start": 5})
    response, delay = _post_sweep(monkeypatch, {"artifact_id": "SWEEP-MODEL@merge-20261217"})
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    assert delay.call_args.kwargs["artifact_id"] == f"{SLUG}@merge-20261217"
    body = response.json()
    assert body["lens_id"] == f"{SLUG}@merge-20261217" and body["lens_type"] == "JACOBIAN_LENS"
    assert body["has_bands"] is True


def test_the_route_refuses_when_no_lens_resolves_and_queues_nothing(registry, monkeypatch):
    response, delay = _post_sweep(monkeypatch, {})
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "jlens_sweep_no_lens"
    assert delay.call_count == 0


def test_the_mcp_tools_send_the_lens_and_the_acknowledgement(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/annotation-sweeps$", status=202,
                  body={"task_id": "t", "sae_id": "sae_1", "status": "queued"})
        router.on("GET", r"/api/v1/jlens/steering-comparisons/proposals$", status=200,
                  body={"sae_id": "sae_1", "layer": None, "items": []})
        router.on("POST", r"/api/v1/jlens/annotate$", status=200,
                  body={"feature_id": "1", "layer": 4, "lens_kurtosis": None, "workspace_class": "unknown",
                        "top_tokens": []})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "start_jlens_annotation_sweep", {
                "sae_id": "sae_1", "artifact_id": "sweep-model@merge-20261217", "acknowledge_ungated": True,
                "override_reason": "operator approved"}),
            drive.call(mcp, "propose_jlens_steering_concepts", {"sae_id": "sae_1", "artifact_id": "sweep-model"}),
            drive.call(mcp, "annotate_jlens_feature", {
                "model_id": "m_1", "sae_id": "sae_1", "feature_id": "1", "layer": 4,
                "artifact_id": "sweep-model@merge-20261217", "acknowledge_ungated": True, "override_reason": "ok"}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    posts = router.calls("POST", r"/jlens/")
    assert len(posts) == 2
    assert router.body(posts[1]) == {"model_id": "m_1", "sae_id": "sae_1", "feature_id": "1", "layer": 4, "top_k": 8,
                                     "surface": "decoder", "artifact_id": "sweep-model@merge-20261217",
                                     "acknowledge_ungated": True, "override_reason": "ok"}
    assert router.body(posts[0]) == {"sae_id": "sae_1", "surface": "decoder", "offset": 0, "max_features": 1024,
                                     "artifact_id": "sweep-model@merge-20261217", "acknowledge_ungated": True,
                                     "override_reason": "operator approved"}
    gets = router.calls("GET", r"/jlens/")
    assert len(gets) == 1
    assert dict(gets[0].url.params) == {"sae_id": "sae_1", "limit": "20", "artifact_id": "sweep-model"}


def test_the_gate_judges_the_lens_the_sweep_names(registry, monkeypatch):
    """The gate dependency resolves the SAME lens the handler queues: a named variant's gate, not the default's."""
    from src.api.v1.endpoints.jlens_gate_deps import resolve_sae

    _lens(registry.root)
    _lens(registry.root, variant="merge-20261217")
    sae = SimpleNamespace(id="sae_1", model_id="m_1", layer=4)
    monkeypatch.setattr("src.core.database.get_sync_db", _fake_sync_db(sae, ROW))
    row, ref = asyncio.run(resolve_sae(None, {"sae_id": "sae_1", "artifact_id": "Sweep-Model@merge-20261217"}))
    assert row is ROW and ref.slug == f"{SLUG}@merge-20261217"
    row, ref = asyncio.run(resolve_sae(None, {"sae_id": "sae_1"}))
    assert ref.slug == SLUG


def test_an_unnameable_lens_id_is_refused_before_the_gate_files_an_override(registry, monkeypatch):
    """A foreign or malformed artifact_id with acknowledge_ungated must not be judged (and an override filed) against
    the DEFAULT lens: the gate dependency refuses it first, and the gate never runs."""
    _lens(registry.root)
    judged = MagicMock(side_effect=AssertionError("the gate judged an unnameable lens id"))
    for body in ({"artifact_id": "other-model", "acknowledge_ungated": True, "override_reason": "r"},
                 {"artifact_id": "bad id!", "acknowledge_ungated": True, "override_reason": "r"}):
        response, delay = _post_sweep(monkeypatch, body, judged=judged)
        assert response.status_code == 400, response.text
        assert response.json()["detail"]["code"] == "jlens_artifact_unknown"
        assert delay.call_count == 0
    response, _ = _post_annotate(monkeypatch, {"artifact_id": "other-model", "acknowledge_ungated": True,
                                               "override_reason": "r"}, judged=judged)
    assert response.status_code == 400 and response.json()["detail"]["code"] == "jlens_artifact_unknown"
    assert judged.call_count == 0


def _post_annotate(monkeypatch, body, *, judged=None):
    from fastapi.testclient import TestClient

    from src.main import app

    class _AsyncDb:
        async def execute(self, _stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: ROW)

    async def fake_get_db():
        yield _AsyncDb()

    from src.core.deps import get_db

    monkeypatch.setattr("src.services.jlens_gate.evaluate", judged or (lambda *a, **k: _Block()))
    monkeypatch.setattr("src.services.jlens_annotation_store.unembedding_and_tokenizer",
                        lambda record: (torch.eye(6), _Pieces()))
    app.dependency_overrides[get_db] = fake_get_db
    try:
        response = TestClient(app).post("/api/v1/jlens/annotate", json={
            "model_id": "m_1", "sae_id": "sae_1", "layer": 4, "feature_id": "1", "top_k": 1,
            "direction": [0.0, 5.0, 0.0, 0.0, 0.0, 0.0], **body})
    finally:
        app.dependency_overrides.pop(get_db, None)
    return response, None


def test_a_single_annotation_reads_through_the_named_j_lens(registry, monkeypatch):
    j = torch.eye(6)
    j[:, [1, 2]] = j[:, [2, 1]]
    _lens(registry.root)
    _lens(registry.root, variant="merge-20261217", matrix=j, bands={"workspace_start": 1, "motor_start": 5})
    response, _ = _post_annotate(monkeypatch, {"artifact_id": "Sweep-Model@Merge-20261217"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["top_tokens"] == [" paris"], "the logit lens would read ' dog'"
    assert body["lens_id"] == f"{SLUG}@merge-20261217" and body["has_bands"] is True
    assert body["workspace_class"] == "workspace"


def test_a_single_annotation_without_a_lens_is_refused(registry, monkeypatch):
    response, _ = _post_annotate(monkeypatch, {})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_sweep_no_lens"


def test_the_gate_judges_the_lens_the_annotation_names(registry):
    from src.api.v1.endpoints.jlens_gate_deps import resolve_feature

    _lens(registry.root)
    _lens(registry.root, variant="merge-20261217")

    class _AsyncDb:
        async def execute(self, _stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: ROW)

    raw = {"model_id": "m_1", "sae_id": "sae_1", "layer": 4, "feature_id": "1"}
    _row, ref = asyncio.run(resolve_feature(_AsyncDb(), {**raw, "artifact_id": "SWEEP-MODEL@merge-20261217"}))
    assert ref.slug == f"{SLUG}@merge-20261217"
    assert asyncio.run(resolve_feature(_AsyncDb(), raw))[1].slug == SLUG


# ── 3. the worker ──────────────────────────────────────────────────────────────────────────────────────────────


class _Pieces:
    def decode(self, ids, **_):
        return "".join(WORDS[int(i)] for i in ids)


@pytest.mark.parametrize("named", [None, "merge-20261217"])
def test_the_worker_reads_through_the_lens_matrices_and_its_bands(registry, monkeypatch, named):
    from src.workers import jlens_annotation_tasks as tasks

    # J sends basis 1 ("dog") to basis 2 ("paris"): the logit lens would read " dog", the J-lens " paris".
    j = torch.eye(6)
    j[:, [1, 2]] = j[:, [2, 1]]
    if named is None:
        _lens(registry.root, matrix=j, bands={"workspace_start": 1, "motor_start": 5})
    else:
        # The named variant beside a DEFAULT lens that would read the logit-lens token and has no bands.
        _lens(registry.root)
        _lens(registry.root, variant=named, matrix=j, bands={"workspace_start": 1, "motor_start": 5})
    lens_id = SLUG if named is None else f"{SLUG}@{named}"
    sae_row = SimpleNamespace(id="sae_1", model_id="m_1", layer=4)
    decoder = torch.zeros(3, 6)
    decoder[1, 1] = 5.0
    sae = SimpleNamespace()
    written, seen = [], {}

    @contextmanager
    def fake_db():
        from src.models.external_sae import ExternalSAE
        from src.models.feature import Feature
        from src.models.model import Model

        class _Q:
            def __init__(self, *cls):
                self.cls = cls

            def filter(self, *_):
                return self

            def first(self):
                return {ExternalSAE: sae_row, Model: ROW}[self.cls[0]]

            def all(self):
                return []

        yield SimpleNamespace(query=lambda *cls: _Q(*cls), commit=lambda: None)

    from src.services.jlens_annotation_store import annotate_rows as real_annotate_rows

    def recording_rows(**kw):
        seen.update(kw)
        return real_annotate_rows(**kw)

    monkeypatch.setattr("src.core.database.get_sync_db", fake_db)
    monkeypatch.setattr("src.services.jlens_gate.worker_recheck", lambda *a, **k: _Block())
    monkeypatch.setattr("src.services.circuit_capture_service._load_sae_sync", lambda r, d: sae)
    monkeypatch.setattr("src.services.jlens_annotation_store.sae_surfaces", lambda s: {"decoder": decoder})
    monkeypatch.setattr("src.services.jlens_annotation_store.unembedding_and_tokenizer",
                        lambda record: (torch.eye(6), _Pieces()))
    monkeypatch.setattr("src.services.jlens_annotation_store.annotate_rows", recording_rows)
    monkeypatch.setattr("src.services.jlens_annotation_store.upsert_annotation", lambda db, row: written.append(row))
    monkeypatch.setattr("src.workers.jlens_progress.update_row", lambda *a, **k: True)
    running = MagicMock(return_value=True)
    monkeypatch.setattr("src.workers.jlens_progress.mark_running", running)
    task = tasks.sweep_annotations
    monkeypatch.setattr(task, "update_state", lambda *a, **k: None)
    task.push_request(id="t-sweep-055")
    try:
        result = task(sae_id="sae_1", offset=1, max_features=1, top_k=1, artifact_id=lens_id)
    finally:
        task.pop_request()
    assert result["lens_type"] == "JACOBIAN_LENS" and result["lens_id"] == lens_id and result["has_bands"] is True
    # The first `running` write retries past the row's insert, so `started_at` is stamped (055).
    assert running.call_count == 1 and running.call_args.args[0] == "t-sweep-055"
    assert seen["transport"].lens_type == "JACOBIAN_LENS"
    assert seen["band_report"] is not None and seen["band_report"].boundaries == {"workspace_start": 1, "motor_start": 5}
    # A.6's kappa gate is computed once per sweep and handed to every chunk (2026-12-25 fix).
    assert result["kappa_null"] is not None and seen["kappa_threshold"] == result["kappa_null"]["threshold"]
    assert [r["top_tokens"] for r in written] == [[" paris"]]
    assert written[0]["lens_type"] == "JACOBIAN_LENS" and written[0]["lens_slug"] == lens_id
    # Layer 4 sits between workspace_start 1 and motor_start 5: classified, not `unknown`. Since the A.6 kappa
    # gate (2026-12-25) a feature below the null threshold is `outside`, above it `workspace`.
    below = written[0]["lens_kurtosis"] < result["kappa_null"]["threshold"]
    assert written[0]["workspace_class"] == ("outside" if below else "workspace")


def test_the_worker_refuses_without_a_lens(registry, monkeypatch):
    from src.workers import jlens_annotation_tasks as tasks

    sae_row = SimpleNamespace(id="sae_1", model_id="m_1", layer=4)

    @contextmanager
    def fake_db():
        from src.models.external_sae import ExternalSAE

        class _Q:
            def __init__(self, cls):
                self.cls = cls

            def filter(self, *_):
                return self

            def first(self):
                return sae_row if self.cls is ExternalSAE else ROW

        yield SimpleNamespace(query=lambda cls: _Q(cls))

    loaded = MagicMock()
    monkeypatch.setattr("src.core.database.get_sync_db", fake_db)
    monkeypatch.setattr("src.services.jlens_gate.worker_recheck", lambda *a, **k: _Block())
    monkeypatch.setattr("src.services.circuit_capture_service._load_sae_sync", loaded)
    monkeypatch.setattr("src.workers.jlens_progress.update_row", lambda *a, **k: True)
    monkeypatch.setattr("src.workers.jlens_progress.mark_running", lambda *a, **k: True)
    task = tasks.sweep_annotations
    monkeypatch.setattr(task, "update_state", lambda *a, **k: None)
    task.push_request(id="t-sweep-055b")
    try:
        with pytest.raises(ValueError, match="jlens_sweep_no_lens"):
            task(sae_id="sae_1")
    finally:
        task.pop_request()
    assert loaded.call_count == 0


# ── 4. the proposer's reason ───────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_an_empty_proposal_says_the_rows_came_from_the_logit_lens(async_session):
    from src.api.v1.endpoints import jlens as routes
    from src.models.external_sae import ExternalSAE
    from src.models.jlens_feature_annotation import JLensFeatureAnnotation as A

    async_session.add(ExternalSAE(id="sae_055p", name="s", source="trained", layer=4))
    for i in range(3):
        async_session.add(A(sae_id="sae_055p", feature_index=i, surface="decoder", lens_type="LOGIT_LENS", layer=4,
                            workspace_class="unknown", top_tokens=["x"]))
    await async_session.commit()
    answer = await routes.steering_comparison_proposals("sae_055p", None, 20, None, async_session)
    assert answer["items"] == []
    assert answer["reason"]["kind"] == "logit_lens_only" and answer["reason"]["counts"] == {"LOGIT_LENS": 3}
    assert answer["reason"]["next"][0]["tool"] == "start_jlens_annotation_sweep"

    async_session.add(A(sae_id="sae_055p", feature_index=7, surface="decoder", lens_type="JACOBIAN_LENS", layer=4,
                        workspace_class="unknown", top_tokens=["y"], lens_slug=SLUG))
    await async_session.commit()
    hit = await routes.steering_comparison_proposals("sae_055p", None, 20, SLUG.upper(), async_session)
    assert [i["feature_index"] for i in hit["items"]] == [7] and hit["reason"] is None
    assert hit["workspace_class_all_unknown"] is True
    other = await routes.steering_comparison_proposals("sae_055p", None, 20, f"{SLUG}@x", async_session)
    assert other["items"] == [] and other["reason"]["kind"] == "no_rows_for_filter"
    none = await routes.steering_comparison_proposals("sae_055p_absent", None, 20, None, async_session)
    assert none["reason"]["kind"] == "sae_unknown"


# ── 5. lens ids elsewhere, started_at ──────────────────────────────────────────────────────────────────────────


class _ModelsDb:
    def __init__(self, rows):
        self.rows = rows

    async def execute(self, stmt):
        if "WHERE" in str(stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: None)
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: list(self.rows)))


def test_a_mixed_case_lens_id_names_its_model(registry):
    from src.api.v1.endpoints import jlens as routes

    _lens(registry.root)
    row, lens_id = asyncio.run(routes._model_and_lens_id(_ModelsDb([ROW]), "Sweep-Model"))
    assert row is ROW and lens_id == SLUG


def test_an_unknown_variant_in_a_lens_id_is_refused(registry):
    from src.api.v1.endpoints import jlens as routes

    _lens(registry.root)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes._model_and_lens_id(_ModelsDb([ROW]), f"{SLUG}@nope"))
    assert caught.value.status_code == 404 and caught.value.detail["code"] == "jlens_artifact_unknown"


def test_the_band_report_takes_a_lens_id(registry, monkeypatch):
    from src.api.v1.endpoints import jlens as routes
    from tests.unit.test_jlens_mcp_gaps_readout_gate import _dispatch

    _lens(registry.root)
    _lens(registry.root, variant="merge-20261217")
    monkeypatch.setattr("src.services.jlens_identity.check", lambda *a, **k: None)
    calls = _dispatch(monkeypatch, routes)
    req = routes.BandReportRequest(model_id="Sweep-Model@merge-20261217", control_seed=1, prompts=["p"])
    answer = asyncio.run(routes.compute_band_report(req, _ModelsDb([ROW])))
    assert len(calls) == 1 and calls[0]["model_id"] == "m_1"
    assert calls[0]["lens_id"] == f"{SLUG}@merge-20261217"
    assert answer.model_id == "m_1" and answer.lens_id == f"{SLUG}@merge-20261217"
    bad = routes.BandReportRequest(model_id="m_1", control_seed=1, prompts=["p"], lens_id=f"{SLUG}@nope")

    class _ById:
        async def execute(self, _stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: ROW)

    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.compute_band_report(bad, _ById()))
    assert caught.value.status_code == 404 and caught.value.detail["code"] == "jlens_artifact_unknown"
    assert len(calls) == 1


def test_a_completed_task_has_started_at_although_running_was_missed():
    from src.core import cancellation as C
    from tests.unit.test_cancellation_core import _Row, _session

    row = _Row("queued")
    assert C.record_progress("jlens_task", "t1", status="completed", progress=100.0, db=_session(row))
    assert row.started_at is not None and row.completed_at is not None
    failed = _Row("queued")
    C.record_progress("jlens_task", "t2", status="failed", db=_session(failed))
    assert failed.started_at is None, "a task that failed before it ran did not start"


def test_a_single_feature_annotation_applies_the_kappa_gate(registry, monkeypatch):
    """The route builds A.6's null from the feature's OWN dictionary, as the sweep does (2026-12-25): a
    feature whose readout is no sharper than random directions of that dictionary is `outside`."""
    from contextlib import contextmanager

    from src.api.v1.endpoints import jlens as endpoint

    _lens(registry.root, bands={"workspace_start": 1, "motor_start": 5})
    g = torch.Generator().manual_seed(3)
    rows = torch.randn(64, 6, generator=g)
    rows[1] = torch.tensor([0.9, -1.1, 1.0, -0.8, 1.2, -1.0])  # flat readout: kappa well below the null's
    calls = []
    real = __import__("src.services.jlens_annotation", fromlist=["x"]).kappa_null_threshold

    def spy(directions, *a, **k):
        calls.append(directions)
        return real(directions, *a, **k)

    @contextmanager
    def fake_sync_db():
        yield SimpleNamespace(commit=lambda: None)

    monkeypatch.setattr("src.services.jlens_annotation.kappa_null_threshold", spy)
    monkeypatch.setattr(endpoint, "_surface_rows", lambda sae_id, surface="decoder": rows)
    monkeypatch.setattr(endpoint, "_feature_label", lambda *a: None)
    monkeypatch.setattr("src.core.database.get_sync_db", fake_sync_db)
    monkeypatch.setattr("src.services.jlens_annotation_store.upsert_annotation", lambda db, row: None)
    response, _ = _post_annotate(monkeypatch, {"direction": None})
    assert response.status_code == 200, response.text
    assert len(calls) == 1 and calls[0] is rows
    assert response.json()["workspace_class"] == "outside"
