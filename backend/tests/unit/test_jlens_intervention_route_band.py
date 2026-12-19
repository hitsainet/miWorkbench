"""ENH-016 train fix c: the intervention route's 400 when layers are omitted and the lens has no usable band.

B1 made `layers` default to the lens's workspace band, refusing at the route (400) when the artifact has no band
report or the band lies outside its fitted layers. Nothing tested that refusal. Through the real app, with the gate
recorded GO so the band check is what decides; asserts the status, the message and that NOTHING was dispatched,
and the positive control (a band inside the fitted layers dispatches once).

Control (train review): removing the `if not band: raise HTTPException(...)` block -> the two refusal cases fail.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.services.jlens_identity import clear_digest_cache
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.core.config import Settings
    from src.services.jlens_artifact_service import JLensArtifactService

    clear_digest_cache()
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    monkeypatch.setattr(JLensArtifactService, "fitted_layers", lambda self, ref: [0, 1, 2, 3])
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


async def _go_lens(registry, async_session):
    from src.models.model import Model, ModelStatus, QuantizationFormat

    repo_id = f"org/band-{uuid.uuid4().hex[:6]}"
    ref = make_artifact(registry, repo_id)
    record_gate(ref, "go")
    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name=repo_id, repo_id=repo_id, architecture="llama", params_count=1,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.commit()
    return ref, model_id


async def _post(client, model_id, slug, band_report):
    queued = MagicMock(return_value=MagicMock(id="t1"))
    body = {"model_id": model_id, "prompt": "p", "primitive": "additive", "direction_token": "x",
            "artifact_id": slug}  # NO layers: the band decides
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"), \
            patch("src.services.jlens_band_service.load_band_report", return_value=band_report):
        response = await client.post("/api/v1/jlens/interventions", json=body)
    return response, queued


@pytest.mark.asyncio
@pytest.mark.parametrize("band_report", [
    None,                                                          # no band report at all
    {"boundaries": None},                                          # a report that derived no boundaries
    {"boundaries": {"workspace_start": 6, "motor_start": 9}},      # a band outside the fitted layers 0..3
], ids=["no-report", "no-boundaries", "band-outside-fit"])
async def test_no_usable_band_is_a_400_and_dispatches_nothing(client, async_session, registry, band_report):
    ref, model_id = await _go_lens(registry, async_session)
    response, queued = await _post(client, model_id, ref.slug, band_report)
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    detail = detail if isinstance(detail, str) else str(detail)
    assert "has no workspace band within its fitted layers" in detail and ref.slug in detail
    assert queued.call_count == 0


@pytest.mark.asyncio
async def test_a_band_inside_the_fit_dispatches_once(client, async_session, registry):
    ref, model_id = await _go_lens(registry, async_session)
    response, queued = await _post(client, model_id, ref.slug,
                                   {"boundaries": {"workspace_start": 1, "motor_start": 3}})
    assert response.status_code == 202, response.text
    assert queued.call_count == 1
    assert queued.call_args.kwargs["artifact_id"] == ref.slug and queued.call_args.kwargs["layers"] is None


@pytest.mark.asyncio
async def test_the_route_forwards_basis_positions_and_clamp_to_the_task(client, async_session, registry):
    """A surviving mutation (train review M14) wrote this: the route could drop `direction_basis` and every test
    stayed green, because the task tests call the task directly. Payload AND count."""
    ref, model_id = await _go_lens(registry, async_session)
    queued = MagicMock(return_value=MagicMock(id="t1"))
    body = {"model_id": model_id, "prompt": "p", "primitive": "additive", "direction_token": "x",
            "artifact_id": ref.slug, "layers": [1, 2], "direction_basis": "unembedding", "positions": "prompt",
            "clamp_tokens": ["y"], "clamp_layers": [2]}
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/interventions", json=body)
    assert response.status_code == 202, response.text
    assert queued.call_count == 1
    kw = queued.call_args.kwargs
    assert (kw["direction_basis"], kw["positions"], kw["layers"]) == ("unembedding", "prompt", [1, 2])
    assert (kw["clamp_tokens"], kw["clamp_layers"]) == (["y"], [2])
