"""054: a `midataworks` row source reads the version through 052's reader (FR-2, FR-4, FR-5 sources).

Real manifest validator (the vendored schema and miDataworks' own fixtures), a real Arrow download on disk, PostgreSQL.
miDataworks is stubbed at the reader (`midataworks_reader.get_manifest`).

Controls (0xcc/reviews/054_implementation_controls_2026-12-14.md):
 C1 restore the old `jlens_midataworks_reader_pending` refusal -> every test here red;
 C2 drop `set_kinds=LABEL_KINDS` at the import-labels route -> `test_import_labels_reads_a_midataworks_version` red;
 C3 drop `set_kinds=PAIR_KINDS` at the save route -> `test_save_swap_demo_refuses_a_labels_version` red;
 C4 delete the published check -> `test_unpublished_is_refused` red;
 C5 delete the row-count check -> `test_rows_mismatch_is_refused` red.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest

from tests.support import jlens_manifest_fixtures as F

LABEL_ROWS = [{"sae_id": "sae_054", "feature_index": 1, "surface": "decoder", "lens_type": "JACOBIAN_LENS",
               "verdict": "label_wrong", "reviewed_label": "Italian capitals", "lexical_disagreement": 0.7}]
LABELS_REPO = "org/jlens-labels"


def _labels_manifest(*, rows=1, published=True):
    doc = F.manifest("annotation_labels")
    doc["content"]["splits"][0]["rows"] = rows
    return F.published(doc, repo_id=LABELS_REPO) if published else doc


@pytest.fixture
def dw(monkeypatch):
    from src.core.config import settings
    from src.services import midataworks_reader

    state = {"manifest": _labels_manifest(), "calls": 0}
    monkeypatch.setattr(settings, "midataworks_api_url", "http://dw.test")

    async def get_manifest(version_id, *, transport=None):
        state["calls"] += 1
        return state["manifest"]

    monkeypatch.setattr(midataworks_reader, "get_manifest", get_manifest)
    return state


async def _download(async_session, tmp_path, rows, *, repo=LABELS_REPO, split="labels", commit=F.COMMIT):
    from datasets import Dataset as HFDataset, DatasetDict

    from src.models.dataset import Dataset, DatasetStatus

    path = tmp_path / f"dl-{uuid.uuid4().hex[:6]}"
    columns = {k: [r[k] for r in rows] for k in rows[0]}
    DatasetDict({split: HFDataset.from_dict(columns)}).save_to_disk(str(path))
    row = Dataset(id=uuid.uuid4(), name="labels", source="HuggingFace", hf_repo_id=repo, status=DatasetStatus.READY,
                  revision=commit, raw_path=str(path), extra_metadata={"split": split, "config": None},
                  num_samples=len(rows))
    async_session.add(row)
    await async_session.commit()
    return str(row.id)


def _read(source, kinds):
    """In a worker thread, as every route calls it (`run_in_threadpool`): the reader runs on its own loop there."""
    from src.services.jlens_row_sources import read_rows

    return asyncio.to_thread(read_rows, source, set_kinds=kinds)


async def _refusal(source, kinds, code):
    from src.services.jlens_row_sources import SourceRefused

    with pytest.raises(SourceRefused) as caught:
        await _read(source, kinds)
    assert caught.value.code == code, caught.value.detail()
    return caught.value


SOURCE = {"kind": "midataworks", "version_id": "dv_labels_1"}


@pytest.mark.asyncio
async def test_a_published_downloaded_version_is_read(async_session, tmp_path, dw):
    await _download(async_session, tmp_path, LABEL_ROWS)
    rows = await _read(SOURCE, ("annotation_labels",))
    assert [r["verdict"] for r in rows] == ["label_wrong"] and dw["calls"] == 1


@pytest.mark.asyncio
async def test_not_downloaded_names_the_download(async_session, dw):
    refused = await _refusal(SOURCE, ("annotation_labels",), "jlens_version_not_downloaded")
    assert refused.status == 409
    assert refused.facts["next"][0]["tool"] == "download_dataset"
    assert refused.facts["next"][0]["arguments"] == {"repo_id": LABELS_REPO, "split": "labels", "revision": F.COMMIT}


@pytest.mark.asyncio
async def test_unpublished_is_refused(async_session, tmp_path, dw):
    await _download(async_session, tmp_path, LABEL_ROWS)
    dw["manifest"] = _labels_manifest(published=False)
    assert (await _refusal(SOURCE, ("annotation_labels",), "jlens_version_unpublished")).status == 409


@pytest.mark.asyncio
async def test_rows_mismatch_is_refused(async_session, tmp_path, dw):
    await _download(async_session, tmp_path, LABEL_ROWS)
    dw["manifest"] = _labels_manifest(rows=2)
    assert (await _refusal(SOURCE, ("annotation_labels",), "jlens_version_rows_mismatch")).facts["manifest_rows"] == 2


@pytest.mark.asyncio
async def test_a_split_of_another_kind_is_refused(async_session, dw):
    await _refusal(SOURCE, ("minimal_pairs",), "jlens_source_set_kind_wrong")
    await _refusal({**SOURCE, "split": "labels"}, ("watchlist_calibration",), "jlens_source_set_kind_wrong")


@pytest.mark.asyncio
async def test_two_marked_splits_need_a_name(async_session, dw):
    dw["manifest"] = F.published(F.manifest("minimal_pairs"))
    refused = await _refusal(SOURCE, ("minimal_pairs",), "jlens_dataset_ambiguous")
    assert set(refused.facts["set_kinds"]) == {"train", "test"}
    # Named, it gets past the ambiguity to the download check.
    await _refusal({**SOURCE, "split": "test"}, ("minimal_pairs",), "jlens_version_not_downloaded")


@pytest.mark.asyncio
async def test_not_connected_is_503(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "midataworks_api_url", "")
    assert (await _refusal(SOURCE, ("annotation_labels",), "midataworks_not_connected")).status == 503


# ── the routes pass their set kind ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_import_labels_reads_a_midataworks_version(async_session, tmp_path, monkeypatch, dw):
    from fastapi.testclient import TestClient

    from src.main import app
    from tests.unit.test_jlens_annotation_persistence import _world_054

    await _world_054(async_session, tmp_path, monkeypatch)
    await _download(async_session, tmp_path, LABEL_ROWS)
    client = TestClient(app)
    response = client.post("/api/v1/jlens/annotations/import-labels",
                           json={"source": SOURCE, "manifest": {"run_id": "lr_9", "rubric": "jlens-label/1"}})
    assert response.status_code == 200, response.text
    assert response.json()["attached"] == 1 and dw["calls"] == 1
    body = client.get("/api/v1/jlens/annotations", params={"sae_id": "sae_054"}).json()
    row = next(r for r in body["annotations"] if r["lens_type"] == "JACOBIAN_LENS" and r["feature_index"] == 1)
    assert [v["dataset_version"] for v in row["verdicts"]] == ["dv_labels_1"]


@pytest.mark.asyncio
async def test_save_swap_demo_refuses_a_labels_version(async_session, tmp_path, monkeypatch, dw):
    """The save route reads `minimal_pairs`: a labels version is refused by its mark with the route's status."""
    from fastapi.testclient import TestClient

    from src.main import app
    from src.services import jlens_watchlist_store as store

    await _download(async_session, tmp_path, LABEL_ROWS)
    monkeypatch.setattr(store, "current_lens", lambda service, artifact_id: (object(), "d" * 64))
    response = TestClient(app).post("/api/v1/jlens/swap-demos", json={
        "name": "paris-rome", "model_id": "m", "artifact_id": "a", "pair_source": SOURCE, "control_seed": 3})
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "jlens_source_set_kind_wrong"
