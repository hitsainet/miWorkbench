"""Acceptance 2026-12-18: `get_model` reports the Hugging Face revision of the weights on disk (`revision`), read the
way the loader reads it, or why it is unknown (`revision_unrecorded`)."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from src.services import jlens_identity

COMMIT = "c5ebcd40d208330abc697524c919956e692655cf"


def _cache(tmp_path, repo="org/tiny", commit=COMMIT):
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    (repo_dir / "snapshots" / commit).mkdir(parents=True)
    (repo_dir / "refs").mkdir()
    (repo_dir / "refs" / "main").write_text(commit)
    return tmp_path


def test_revision_from_refs_main(tmp_path, monkeypatch):
    from src.services import jlens_model_registry

    cache = _cache(tmp_path)
    monkeypatch.setattr(jlens_model_registry, "locate_weights", lambda row: ("org/tiny", cache))
    assert jlens_identity.model_revision(SimpleNamespace(id="m_1", repo_id="org/tiny")) == (COMMIT, None)


def test_unknown_revision_says_why(tmp_path, monkeypatch):
    from src.services import jlens_model_registry

    assert jlens_identity.model_revision(SimpleNamespace(id="m_1", repo_id=None)) == (None, "no_repo_id")

    def missing(row):
        raise jlens_model_registry.ModelNotAvailable("not on disk")

    monkeypatch.setattr(jlens_model_registry, "locate_weights", missing)
    assert jlens_identity.model_revision(SimpleNamespace(id="m_1", repo_id="org/tiny")) == (None, "not_downloaded")
    monkeypatch.setattr(jlens_model_registry, "locate_weights", lambda row: ("org/tiny", tmp_path))
    assert jlens_identity.model_revision(SimpleNamespace(id="m_1", repo_id="org/tiny")) == (None, "flat_download")


@pytest.mark.asyncio
async def test_get_model_route_carries_the_revision(client, async_session, monkeypatch):
    from src.models.model import Model, ModelStatus

    seen = []

    def fake(row):
        seen.append(row.id)
        return COMMIT, None

    monkeypatch.setattr(jlens_identity, "model_revision", fake)
    model = Model(id=f"m_{uuid.uuid4().hex[:8]}", name="tiny", repo_id="org/tiny", status=ModelStatus.READY,
                  file_path="/nonexistent", architecture="LlamaForCausalLM", params_count=1)
    async_session.add(model)
    await async_session.commit()
    answer = (await client.get(f"/api/v1/models/{model.id}")).json()
    assert answer["revision"] == COMMIT and answer["revision_unrecorded"] is None
    assert seen == [model.id]
