"""`compute_jlens_band_report` takes a lens id as `model_id` (2026-12-25 live defect).

The tool documents `model_id` as "a miWorkbench model id, or a lens_id from list_jlens_artifacts (<model-slug> or
<model-slug>@<variant>, any case); a variant lens id also names the lens when lens_id is omitted". Live,
`model_id="llama-3.1-8b-instruct@neuronpedia"` was refused 409 `referenced_id_missing` by the GPU-start preflight,
which looked the value up only as a model row; the route behind it already resolved lens ids but never ran.

Part 1 goes through the real app (`POST /api/v1/jlens/band-report`, the approval gate and its preflight registry).
Part 2 calls the route as FastAPI calls it, only the Celery dispatch replaced.

Control (run, went red, restored by cp+cmp): in `_jlens_band_report`, drop the line
`model_id = await model_id_of_lens_id(db, model_id) or model_id` -> the three accept tests red (409
referenced_id_missing).
"""
from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from sqlalchemy import select

from tests.unit.test_jlens_mcp_gaps_readout_gate import REPO, _dispatch, two_lenses  # noqa: F401

#: Part 1 keeps the live preflight registry (conftest empties it for unmarked tests).
PREFLIGHT = pytest.mark.gpu_start_preflight
AGENT = {"X-MiStudio-Agent": "agent:miassist"}


@pytest.fixture
async def lens_model(async_session, monkeypatch):
    """A ready model whose repository has a unique slug; the gate's sessions are the test's session."""
    from src.core import database
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.services import gpu_placement
    from src.services.jlens_artifact_service import slug_for

    @asynccontextmanager
    async def same_session():
        yield async_session

    monkeypatch.setattr(database, "AsyncSessionLocal", same_session)
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: [])
    tag = uuid.uuid4().hex[:8]
    repo = f"org/Lens-Model-{tag}"
    model = Model(id=f"m_li{tag}", name=f"li-{tag}", repo_id=repo, architecture="llama", params_count=1_000_000,
                  quantization=QuantizationFormat.FP16, status=ModelStatus.READY,
                  architecture_config={"num_hidden_layers": 4})
    async_session.add(model)
    await async_session.commit()
    return {"model": model.id, "slug": slug_for(repo), "session": async_session}


async def _filed(session) -> int:
    from src.models.agent_approval import AgentApprovalRequest

    rows = await session.execute(select(AgentApprovalRequest).where(
        AgentApprovalRequest.tool_name == "compute_jlens_band_report"))
    return len(list(rows.scalars()))


def _body(model_id: str) -> dict:
    return {"model_id": model_id, "control_seed": 1, "prompts": ["p"]}


# ── 1. the real route: the preflight resolves a lens id to its model ────────────────────────────────────────────


@PREFLIGHT
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["default", "variant", "VARIANT-UPPER"])
async def test_a_lens_id_as_model_id_passes_the_preflight_and_files(client, lens_model, form):
    lens = {"default": lens_model["slug"], "variant": f"{lens_model['slug']}@neuronpedia",
            "VARIANT-UPPER": f"{lens_model['slug']}@NeuronPedia".upper()}[form]
    r = await client.post("/api/v1/jlens/band-report", headers=AGENT, json=_body(lens))
    assert r.status_code == 202, r.text
    assert await _filed(lens_model["session"]) == 1


@PREFLIGHT
@pytest.mark.asyncio
async def test_an_unknown_lens_id_is_still_refused(client, lens_model):
    r = await client.post("/api/v1/jlens/band-report", headers=AGENT, json=_body("no-such-model@neuronpedia"))
    assert r.status_code == 409, r.text
    detail = r.json()["detail"]
    assert detail["code"] == "referenced_id_missing"
    assert "no-such-model@neuronpedia" in detail["message"]
    assert await _filed(lens_model["session"]) == 0


@PREFLIGHT
@pytest.mark.asyncio
async def test_the_model_id_itself_still_passes(client, lens_model):
    r = await client.post("/api/v1/jlens/band-report", headers=AGENT, json=_body(lens_model["model"]))
    assert r.status_code == 202, r.text


# ── 2. the route behind the gate: a variant lens id also selects that lens ──────────────────────────────────────


class _ModelsDb:
    """`select(Model).where(Model.id == x)` misses; `select(Model)` answers every row."""

    def __init__(self, rows):
        self.rows = rows

    async def execute(self, stmt):
        if "WHERE" in str(stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: None)
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: list(self.rows)))


@pytest.mark.parametrize("case", [str, str.upper])
def test_a_variant_lens_id_selects_that_lens_when_lens_id_is_omitted(two_lenses, monkeypatch, case):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    default, variant = two_lenses
    calls = _dispatch(monkeypatch, routes)
    db = _ModelsDb([SimpleNamespace(id="m_1", repo_id=REPO, name=REPO)])
    req = routes.BandReportRequest(model_id=case(variant.slug), prompts=["p"], control_seed=1)
    answer = asyncio.run(routes.compute_band_report(req, db))
    assert answer.model_id == "m_1" and answer.lens_id == variant.slug
    assert len(calls) == 1 and calls[0]["model_id"] == "m_1" and calls[0]["lens_id"] == variant.slug
    # The default lens id names the default lens.
    answer = asyncio.run(routes.compute_band_report(
        routes.BandReportRequest(model_id=default.slug, prompts=["p"], control_seed=1), db))
    assert answer.lens_id == default.slug and calls[1]["lens_id"] == default.slug

