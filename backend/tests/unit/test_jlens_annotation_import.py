"""054 FR-5 (BR-120, D34, D49): judge verdicts imported beside annotations; a feature's label is never written."""
from __future__ import annotations

import pytest

from tests.unit.test_jlens_annotation_persistence import _world_054

MANIFEST = {"dataset_version": "dsv_labels_3", "run_id": "lr_9", "rubric": "jlens-label/1",
            "judges": ["judge-a", "judge-b"],
            "warnings": [{"code": "judge_is_labeler", "message": "a judge also wrote the existing label"}]}
ROWS = [{"sae_id": "sae_054", "feature_index": 1, "surface": "decoder", "lens_type": "JACOBIAN_LENS",
         "verdict": "label_wrong", "reviewed_label": "Italian capitals", "lexical_disagreement": 0.7}]


def _import(client):
    return client.post("/api/v1/jlens/annotations/import-labels",
                       json={"source": {"kind": "inline", "rows": ROWS}, "manifest": MANIFEST})


@pytest.mark.asyncio
async def test_verdict_attached_with_version_and_run_id(async_session, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.main import app

    await _world_054(async_session, tmp_path, monkeypatch)
    client = TestClient(app)
    report = _import(client).json()
    assert report["attached"] == 1 and report["labels_written"] == 0
    body = client.get("/api/v1/jlens/annotations", params={"sae_id": "sae_054"}).json()
    row = next(r for r in body["annotations"] if r["lens_type"] == "JACOBIAN_LENS" and r["feature_index"] == 1)
    [verdict] = row["verdicts"]
    assert (verdict["dataset_version"], verdict["run_id"], verdict["rubric"]) == ("dsv_labels_3", "lr_9",
                                                                                   "jlens-label/1")
    assert verdict["judges"] == ["judge-a", "judge-b"] and verdict["verdict"] == "label_wrong"
    other = next(r for r in body["annotations"] if r["lens_type"] == "LOGIT_LENS")
    assert other["verdicts"] == []  # matched on the full unique key, not the feature alone


@pytest.mark.asyncio
async def test_human_label_kept(async_session, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.core.database import get_sync_db
    from src.main import app
    from src.models.feature import Feature

    await _world_054(async_session, tmp_path, monkeypatch)
    _import(TestClient(app))
    with get_sync_db() as s:
        assert s.query(Feature).filter_by(id="feat_sae_054_1").one().name == "paris things"


@pytest.mark.asyncio
async def test_judge_is_labeler_warning_imported_and_shown(async_session, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.main import app

    await _world_054(async_session, tmp_path, monkeypatch)
    client = TestClient(app)
    response = _import(client)
    assert response.status_code == 200
    assert response.json()["warnings"][0]["code"] == "judge_is_labeler"
    body = client.get("/api/v1/jlens/annotations", params={"sae_id": "sae_054"}).json()
    row = next(r for r in body["annotations"] if r["lens_type"] == "JACOBIAN_LENS" and r["feature_index"] == 1)
    assert row["verdicts"][0]["warnings"][0]["code"] == "judge_is_labeler"


def test_shipped_digest_only_when_the_publication_names_this_local_file():
    """R5: `shipped_lens_sha256` comes only from a publication whose LOCAL digest is the row's; a publication of a
    different (refitted) file must not lend its Hub digest. (Control M9: `if publication:` survives without this.)"""
    from types import SimpleNamespace

    from src.services.jlens_annotation_import import lens_ref_for

    row = SimpleNamespace(lens_type="JACOBIAN_LENS", lens_slug="lens", lens_sha256="a" * 64)
    same = {"local_lens_sha256": "a" * 64, "shipped_lens_sha256": "b" * 64}
    other = {"local_lens_sha256": "c" * 64, "shipped_lens_sha256": "d" * 64}
    assert lens_ref_for(row, same) == ({"slug": "lens", "lens_sha256": "a" * 64, "shipped_lens_sha256": "b" * 64}, None)
    assert lens_ref_for(row, other)[0]["shipped_lens_sha256"] is None
    assert lens_ref_for(row, None)[0]["shipped_lens_sha256"] is None
    assert lens_ref_for(SimpleNamespace(lens_type="LOGIT_LENS", lens_slug=None, lens_sha256=None), same) == (None, "logit_lens")


@pytest.mark.asyncio
async def test_two_dataset_versions_keep_two_verdicts(async_session, tmp_path, monkeypatch):
    """Review 054: a verdict is keyed by its dataset version too; a second labelling run sits BESIDE the first, and a
    re-import of the same version replaces only its own. (Control: drop `dataset_version` from the upsert lookup.)"""
    from fastapi.testclient import TestClient

    from src.main import app

    await _world_054(async_session, tmp_path, monkeypatch)
    client = TestClient(app)
    _import(client)
    second = client.post("/api/v1/jlens/annotations/import-labels",
                         json={"source": {"kind": "inline", "rows": [{**ROWS[0], "verdict": "label_right"}]},
                               "manifest": {**MANIFEST, "dataset_version": "dsv_labels_4"}})
    assert second.status_code == 200, second.text
    _import(client)  # the same version again: replaces its own row only
    body = client.get("/api/v1/jlens/annotations", params={"sae_id": "sae_054"}).json()
    row = next(r for r in body["annotations"] if r["lens_type"] == "JACOBIAN_LENS" and r["feature_index"] == 1)
    assert sorted((v["dataset_version"], v["verdict"]) for v in row["verdicts"]) == [
        ("dsv_labels_3", "label_wrong"), ("dsv_labels_4", "label_right")]
