"""050 P3 (3.7, FR-050.12, D19): the rung-0 routes stay open in every gate state and say which.

Readout, probe and template-lens (queued: the accepted answer carries the stamp) and attention-readout (synchronous)
answer 2xx with no gate, NO-GO and GO, each stamped with exactly the block the artifact listing (and, once a gate is
recorded, the gate route) shows for that lens.

Control (050_implementation_controls): M20, the stamp removed from each answer builder, one at a time.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from tests.unit.test_jlens_gate_routes import _lens, _model, registry  # noqa: F401 - the fixture is used by name

STATES = ("none", "no_go", "go")


async def _listed(client, slug):
    return {a["slug"]: a["gate"] for a in (await client.get("/api/v1/jlens/artifacts")).json()}[slug]


def _queue():
    return patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=MagicMock(return_value=MagicMock(id="t1")))


async def _readout(client, model_id):
    with _queue(), patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        return await client.post("/api/v1/jlens/readout", json={"model_id": model_id, "prompt": "p"})


async def _probe(client, model_id):
    with _queue(), patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        return await client.post("/api/v1/jlens/probe", json={"model_id": model_id, "prompt": "p", "tokens": ["x"]})


async def _template(client, model_id):
    with _queue(), patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        return await client.post("/api/v1/jlens/template-lens", json={
            "model_id": model_id, "vocabulary": {"a": ["x"]}, "baseline_contexts": ["c"] * 8, "layers": [0]})


ROUTES = {"readout": _readout, "probe": _probe, "template-lens": _template}


@pytest.mark.asyncio
@pytest.mark.parametrize("state", STATES)
@pytest.mark.parametrize("route", sorted(ROUTES))
async def test_a_rung0_route_answers_in_every_state_stamped(client, async_session, registry, route, state):
    repo_id = f"org/rung0{route.replace('-', '')}{state.replace('_', '')}"
    ref = _lens(registry, repo_id, state)
    model_id = await _model(async_session, repo_id)
    response = await ROUTES[route](client, model_id)
    assert response.status_code in (200, 202), response.text
    stamp = response.json()["gate"]
    assert stamp == await _listed(client, ref.slug)
    assert stamp["state"] == state
    if state != "none":
        assert stamp == (await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/gate")).json()["gate"]


@pytest.mark.asyncio
async def test_a_model_without_a_lens_is_stamped_no_lens(client, async_session, registry):
    model_id = await _model(async_session, "org/nolensatall")
    response = await _readout(client, model_id)
    assert response.json()["gate"] == {"applies": False, "reason": "no_lens"}


@pytest.mark.asyncio
@pytest.mark.parametrize("state", STATES)
async def test_the_attention_readout_is_stamped(client, async_session, registry, state, tmp_path):
    repo_id = f"org/attn{state.replace('_', '')}"
    ref = _lens(registry, repo_id, state)
    model_id = await _model(async_session, repo_id)
    snapshot = tmp_path / "snap"
    snapshot.mkdir()
    with patch("src.services.jlens_annotation_store.unembedding_and_tokenizer",
               return_value=(MagicMock(), MagicMock())), \
            patch("src.services.jlens_model_registry.locate_weights", return_value=(repo_id, snapshot)), \
            patch("src.services.analysis_service.resolve_snapshot_dir", return_value=snapshot), \
            patch("transformers.AutoConfig.from_pretrained", return_value=MagicMock()), \
            patch("src.services.jlens_attention_readout.readout",
                  return_value={"layer": 0, "head_dim": 2, "lens_type": "LOGIT_LENS", "matrices": {},
                                "evidence_rung": 0}):
        response = await client.post("/api/v1/jlens/attention-readout", json={"model_id": model_id, "layer": 0})
    assert response.status_code == 200, response.text
    assert response.json()["gate"] == await _listed(client, ref.slug)
