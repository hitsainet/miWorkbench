"""Part C gap 1 (2026-12-13): a readout or probe of a NON-DEFAULT lens slot (`<model-slug>@<variant>`) was stamped
with the DEFAULT lens's gate block and sha, though the worker read the named lens. The stamp must describe the lens the
answer read.

The routes are called as FastAPI calls them, with only the Celery dispatch and the Active Operations row replaced; the
artifact registry is real (two lens directories with different bytes, so the two digests differ by construction).
Control: drop `request.artifact_id` from the readout route's `rung0_gate` call -> red.
"""
from __future__ import annotations

import shutil
import secrets
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.jlens_artifact_service import JLensArtifactService
from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact

REPO = "org/model"


class _Db:
    def __init__(self, row):
        self.row = row

    async def execute(self, _stmt):
        return SimpleNamespace(scalar_one_or_none=lambda: self.row)


@pytest.fixture
def two_lenses(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as routes

    clear_digest_cache()
    loaded_weights(monkeypatch)
    default = make_artifact(tmp_path, REPO)
    variant_dir = Path(tmp_path) / f"{default.slug}@neuronpedia"
    shutil.copytree(default.directory, variant_dir)
    (variant_dir / "lens_jacobian_lens.pt").write_bytes(secrets.token_bytes(64))
    service = JLensArtifactService(Path(tmp_path))
    monkeypatch.setattr(routes, "_service", lambda: service)
    variant = service.find(f"{REPO}@neuronpedia")
    assert variant is not None and variant.slug == f"{default.slug}@neuronpedia"
    assert file_digest(variant.lens_path) != file_digest(default.lens_path)
    yield default, variant
    clear_digest_cache()


def _dispatch(monkeypatch, routes):
    calls = []

    def gpu_delay(task):
        def send(**kw):
            calls.append(kw)
            return SimpleNamespace(id="t-1")
        return send

    monkeypatch.setattr(routes, "gpu_delay", gpu_delay)
    from src.workers import jlens_progress

    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: None)
    return calls


@pytest.mark.asyncio
async def test_rung0_gate_describes_the_named_slot(two_lenses):
    from src.api.v1.endpoints.jlens import rung0_gate

    default, variant = two_lenses
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    assert (await rung0_gate(db, "m_1"))["slug"] == default.slug
    named = await rung0_gate(db, "m_1", variant.slug)
    assert named["slug"] == variant.slug
    assert named["lens_sha256"] == file_digest(variant.lens_path)
    # The bare model slug still means the default lens.
    assert (await rung0_gate(db, "m_1", default.slug))["slug"] == default.slug


@pytest.mark.asyncio
async def test_the_readout_route_stamps_the_lens_it_queued(two_lenses, monkeypatch):
    from src.api.v1.endpoints import jlens as routes
    from src.schemas.jlens import ReadoutRequest

    default, variant = two_lenses
    calls = _dispatch(monkeypatch, routes)
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    req = ReadoutRequest(model_id="m_1", prompt="x", types=["JACOBIAN_LENS"], artifact_id=variant.slug)
    answer = await routes.readout(req, db)
    assert len(calls) == 1 and calls[0]["artifact_id"] == variant.slug
    assert answer.gate["slug"] == variant.slug
    assert answer.gate["lens_sha256"] == file_digest(variant.lens_path)


@pytest.mark.asyncio
async def test_the_probe_route_stamps_the_lens_it_queued(two_lenses, monkeypatch):
    from src.api.v1.endpoints import jlens as routes
    from src.schemas.jlens import ProbeRequest

    default, variant = two_lenses
    calls = _dispatch(monkeypatch, routes)
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    req = ProbeRequest(model_id="m_1", prompt="x", tokens=["a"], artifact_id=variant.slug)
    answer = await routes.probe(req, db)
    assert len(calls) == 1 and calls[0]["artifact_id"] == variant.slug
    assert answer.gate["slug"] == variant.slug
