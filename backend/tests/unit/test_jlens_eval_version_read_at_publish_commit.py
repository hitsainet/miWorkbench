"""052 review round 6 (2026-12-14): a `replication_eval` version is read at its PUBLISH commit.

`resolve_eval_set` looks the download up by repository, split AND the manifest's publish commit. Mutation P2
(`revision=commit` -> `revision=None`) survived every 052 test: no fixture held a second download of the same
repository and split at another commit, so "any download" and "the download at the commit" agreed by construction.
Here a stale download sits beside (or instead of) the pinned one.

Control P2 (`0xcc/reviews/052_review_round6_2026-12-14.md`): `revision=None` in `resolve_eval_set` -> both tests red.
"""
from __future__ import annotations

import uuid

import pytest

from src.services import jlens_gate
from src.services.jlens_version_source import resolve_eval_set
from tests.support import jlens_manifest_fixtures as F

STALE = "d" * 40


@pytest.fixture
def eval_manifest(monkeypatch):
    from src.core.config import settings
    from src.services import midataworks_reader

    doc = F.replication_eval_manifest(eval_set="multihop", version_id="dv_eval_r6")
    monkeypatch.setattr(settings, "midataworks_api_url", "http://dw.test")

    async def get_manifest(version_id, *, transport=None):
        return doc

    monkeypatch.setattr(midataworks_reader, "get_manifest", get_manifest)
    return doc


async def _row(async_session, repo, split, commit):
    from src.models.dataset import Dataset, DatasetStatus

    row = Dataset(id=uuid.uuid4(), name=f"eval-{commit[:4]}", source="HuggingFace", hf_repo_id=repo,
                  status=DatasetStatus.READY, revision=commit, raw_path=f"/nonexistent/{commit[:6]}",
                  extra_metadata={"split": split, "config": None}, num_samples=3)
    async_session.add(row)
    await async_session.commit()
    return str(row.id)


def _repo_split(doc):
    split = next(s["name"] for s in doc["content"]["splits"] if s.get("jlens"))
    return doc["publication"]["repo_id"], split


@pytest.mark.asyncio
async def test_a_download_at_another_commit_is_not_the_set(async_session, eval_manifest):
    repo, split = _repo_split(eval_manifest)
    await _row(async_session, repo, split, STALE)
    with pytest.raises(jlens_gate.JLensRefusal) as refused:
        await resolve_eval_set(async_session, "multihop", "dv_eval_r6")
    assert refused.value.code == "jlens_version_not_downloaded"
    assert refused.value.details["revision"] == F.COMMIT


@pytest.mark.asyncio
async def test_the_download_at_the_publish_commit_is_picked_over_a_stale_one(async_session, eval_manifest):
    repo, split = _repo_split(eval_manifest)
    await _row(async_session, repo, split, STALE)
    pinned = await _row(async_session, repo, split, F.COMMIT)
    await _row(async_session, repo, split, STALE)
    resolved = await resolve_eval_set(async_session, "multihop", "dv_eval_r6")
    assert resolved["dataset_id"] == pinned
    assert resolved["commit"] == F.COMMIT
