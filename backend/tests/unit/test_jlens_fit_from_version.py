"""052 FR-052.1 to FR-052.5 and FR-052.3a: `POST /jlens/fit` with `dataset_version` (a miDataworks version).

Real route, real manifest validator (the vendored schema), real `DatasetService.get_dataset_by_view`, a real Arrow
download on disk, PostgreSQL. miDataworks is stubbed at the reader (`midataworks_reader.get_manifest`) and the live
sensitivity read (`wsp_sensitivity.read_live`); the fit task's `delay` is a stub whose call count is asserted, and so
is `download_dataset_task.delay` (no refusal ever starts a download).

Each refusal is asserted with the dispatch count 0, in the FPRD's order (a fixture breaking two rules gets the first).

Controls (0xcc/reviews/052_implementation_controls_2026-12-12.md): M1 delete the manifest sensitivity check ->
`test_sensitive_is_refused` red; M2 treat a null sensitivity as fine -> `test_unstated_sensitivity_is_refused` red; M3
delete the one-split check -> `test_two_splits_are_refused` red; M4 delete the published check ->
`test_unpublished_is_refused` red; M5 delete the row-count check -> `test_rows_mismatch_is_refused` red; M16 delete the
usable-row floor -> `test_too_few_usable_rows_is_refused` red; M17 delete the manifest-row floor ->
`test_manifest_below_floor_is_refused_before_any_download` red.
"""
from __future__ import annotations

import json
import uuid
from unittest.mock import MagicMock, patch

import httpx
import pytest
import pytest_asyncio

from src.services import wsp_sensitivity
from tests.support import jlens_manifest_fixtures as F
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)

FIT = "/api/v1/jlens/fit"
PROBE = {"prompt": "The capital of France is", "expected_intermediate": " Paris"}


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


@pytest.fixture
def dw(monkeypatch):
    """miDataworks present: the manifest the test sets, and a live sensitivity read."""
    from src.core.config import settings
    from src.services import midataworks_reader

    state = {"manifest": F.fit_corpus_manifest(), "live": "not_sensitive", "manifest_calls": 0}
    monkeypatch.setattr(settings, "midataworks_api_url", "http://dw.test")

    async def get_manifest(version_id, *, transport=None):
        state["manifest_calls"] += 1
        if isinstance(state["manifest"], Exception):
            raise state["manifest"]
        return state["manifest"]

    monkeypatch.setattr(midataworks_reader, "get_manifest", get_manifest)
    monkeypatch.setattr(wsp_sensitivity, "read_live", lambda version_id, transport=None: state["live"])
    return state


def _texts(n, *, short=0):
    """`n` rows of 40+ characters, the last `short` of them empty (unusable)."""
    rows = [f"fitting row number {i:04d} with enough characters in it" for i in range(n - short)]
    return rows + [""] * short


async def _download(async_session, tmp_path, texts, *, repo=F.REPO, commit=F.COMMIT, split="fit"):
    from datasets import Dataset as HFDataset, DatasetDict

    from src.models.dataset import Dataset, DatasetStatus

    path = tmp_path / f"dl-{uuid.uuid4().hex[:6]}"
    DatasetDict({split: HFDataset.from_dict({"text": texts})}).save_to_disk(str(path))
    row = Dataset(id=uuid.uuid4(), name="llama-fit", source="HuggingFace", hf_repo_id=repo,
                  status=DatasetStatus.READY, revision=commit, raw_path=str(path),
                  extra_metadata={"split": split, "config": None}, num_samples=len(texts))
    async_session.add(row)
    await async_session.commit()
    return str(row.id)


async def _post(body):
    from src.workers import jlens_fit_tasks, jlens_progress
    from src.workers.dataset_tasks import download_dataset_task

    with patch.object(jlens_fit_tasks.fit_jlens_artifact, "delay", return_value=MagicMock(id="t-fit")) as delay, \
            patch.object(jlens_progress, "open_row"), \
            patch.object(download_dataset_task, "delay") as download:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post(FIT, json=body)
    return response, delay, download


@pytest_asyncio.fixture
async def model_id(async_session, registry):  # noqa: F811
    return await _model(async_session, "meta-llama/Llama-3.1-8B-Instruct")


def _body(model_id, **extra):
    return {"model_id": model_id, "dataset_version": {"version_id": "dv_fit_1"}, "semantic_probe": PROBE, **extra}


async def _refused(model_id, code, **extra):
    response, delay, download = await _post(_body(model_id, **extra))
    assert response.status_code in (409, 422, 502, 503), response.text
    detail = response.json()["detail"]
    assert detail["code"] == code, detail
    assert delay.call_count == 0 and download.call_count == 0
    return detail


# ── the accepted path ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_version_is_read_whole_and_the_recipe_records_it(async_session, tmp_path, model_id, dw):
    from src.services.dataset_version_manifest import canonical_sha256

    texts = _texts(120)
    dataset_id = await _download(async_session, tmp_path, texts)
    response, delay, download = await _post(_body(model_id))
    assert response.status_code == 202, response.text
    assert delay.call_count == 1 and download.call_count == 0
    kwargs = delay.call_args.kwargs
    assert kwargs["prompts"] == texts  # every row, once, in order, uncut
    assert kwargs["corpus_source"] is None  # not the default corpus
    record = kwargs["corpus_record"]
    assert record == {
        "kind": "midataworks_version", "version_id": "dv_fit_1", "manifest_sha256": canonical_sha256(dw["manifest"]),
        "repo_id": F.REPO, "commit": F.COMMIT, "dataset_id": dataset_id, "split": "fit", "column": "text",
        "n": 120, "min_chars": 10, "max_chars": 200, "seed": 7, "subsample": False}
    assert kwargs["corpus_name"].startswith("midataworks:dv_fit_1@cccccccccccc:")
    assert response.json()["corpus_source"] == record


@pytest.mark.asyncio
async def test_fewer_prompts_is_a_recorded_subsample(async_session, tmp_path, model_id, dw):
    await _download(async_session, tmp_path, _texts(120))
    response, delay, _ = await _post(_body(model_id, n_prompts=100))
    assert response.status_code == 202, response.text
    record = delay.call_args.kwargs["corpus_record"]
    assert record["subsample"] is True and record["n"] == 100 and len(delay.call_args.kwargs["prompts"]) == 100
    assert delay.call_args.kwargs["corpus_name"].endswith("-subsample")


# ── the ordered refusals, each before any download or dispatch ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_absent_midataworks_is_refused_not_connected(model_id, monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "midataworks_api_url", None)
    await _refused(model_id, "midataworks_not_connected")


@pytest.mark.asyncio
async def test_unreachable_midataworks_is_refused_502(model_id, dw):
    from src.services.midataworks_reader import MidataworksUnavailable

    dw["manifest"] = MidataworksUnavailable("midataworks_unreachable", 502, "down")
    await _refused(model_id, "midataworks_unreachable")


@pytest.mark.asyncio
async def test_an_invalid_manifest_is_refused_with_its_path(model_id, dw):
    del dw["manifest"]["content"]
    detail = await _refused(model_id, "jlens_manifest_invalid")
    assert detail["path"].startswith("$")


@pytest.mark.asyncio
async def test_unpublished_is_refused(model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(is_published=False)
    await _refused(model_id, "jlens_version_unpublished")


@pytest.mark.asyncio
async def test_unpublished_comes_before_sensitive(model_id, dw):
    """Two broken rules: the first in the FPRD's order answers."""
    dw["manifest"] = F.fit_corpus_manifest(is_published=False, sensitivity="sensitive")
    await _refused(model_id, "jlens_version_unpublished")


@pytest.mark.asyncio
async def test_sensitive_is_refused(model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(sensitivity="sensitive")
    detail = await _refused(model_id, "jlens_sensitive_fit_corpus")
    assert detail["which"] == "manifest"


@pytest.mark.asyncio
async def test_unstated_sensitivity_is_refused(model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(sensitivity=None)
    detail = await _refused(model_id, "jlens_sensitive_fit_corpus")
    assert detail["sensitivity"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("live", ["sensitive", None])
async def test_a_live_sensitive_or_unstated_value_is_refused(model_id, dw, live):
    dw["live"] = live
    detail = await _refused(model_id, "jlens_sensitive_fit_corpus")
    assert detail["which"] == "live"


@pytest.mark.asyncio
async def test_a_live_read_that_cannot_answer_is_unreachable_not_sensitive(model_id, dw):
    dw["live"] = wsp_sensitivity.UNREACHABLE
    await _refused(model_id, "midataworks_unreachable")


@pytest.mark.asyncio
async def test_two_splits_are_refused(model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(extra_split="holdout")
    detail = await _refused(model_id, "jlens_fit_corpus_unformable")
    assert detail["splits"] == ["fit", "holdout"]


@pytest.mark.asyncio
async def test_a_version_without_a_text_column_is_refused(model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(text_column=False)
    detail = await _refused(model_id, "jlens_fit_corpus_unformable")
    assert detail["column"] == "text"


@pytest.mark.asyncio
async def test_manifest_below_floor_is_refused_before_any_download(model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(rows=99, n=99)
    detail = await _refused(model_id, "jlens_fit_corpus_too_small")
    assert (detail["manifest_rows"], detail["minimum"]) == (99, 100)


@pytest.mark.asyncio
@pytest.mark.parametrize("extra, field", [({"n_prompts": 121}, "n_prompts"), ({"max_chars": 199}, "max_chars"),
                                          ({"min_chars": 11}, "min_chars")])
async def test_a_request_narrowing_the_version_is_refused(model_id, dw, extra, field):
    detail = await _refused(model_id, "jlens_fit_params_conflict", **extra)
    assert detail["field"] == field


@pytest.mark.asyncio
async def test_not_downloaded_is_refused_with_the_download_as_next(model_id, dw):
    detail = await _refused(model_id, "jlens_version_not_downloaded")
    assert detail["next"] == [{"tool": "download_dataset", "arguments": {"repo_id": F.REPO, "split": "fit",
                                                                         "revision": F.COMMIT},
                               "why": detail["next"][0]["why"]}]


@pytest.mark.asyncio
async def test_a_download_at_another_commit_does_not_count(async_session, tmp_path, model_id, dw):
    await _download(async_session, tmp_path, _texts(120), commit="d" * 40)
    await _refused(model_id, "jlens_version_not_downloaded")


@pytest.mark.asyncio
async def test_rows_mismatch_is_refused(async_session, tmp_path, model_id, dw):
    await _download(async_session, tmp_path, _texts(121))
    detail = await _refused(model_id, "jlens_version_rows_mismatch")
    assert (detail["manifest_rows"], detail["downloaded_rows"]) == (120, 121)


@pytest.mark.asyncio
async def test_too_few_usable_rows_is_refused(async_session, tmp_path, model_id, dw):
    """The manifest states 120 rows and 120 are downloaded, but 21 are empty: 99 usable, below the floor."""
    dw["manifest"] = F.fit_corpus_manifest(rows=120, n=100)
    await _download(async_session, tmp_path, _texts(120, short=21))
    detail = await _refused(model_id, "jlens_fit_corpus_too_small", n_prompts=100)
    assert (detail["usable_rows"], detail["manifest_rows"], detail["minimum"]) == (99, 120, 100)


@pytest.mark.asyncio
async def test_a_100_row_version_passes(async_session, tmp_path, model_id, dw):
    dw["manifest"] = F.fit_corpus_manifest(rows=100, n=100)
    await _download(async_session, tmp_path, _texts(100))
    response, delay, _ = await _post(_body(model_id))
    assert response.status_code == 202, response.text and delay.call_count == 1


# ── the request shape ───────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("extra", [{"prompts": ["a"] * 100}, {"dataset_id": "d1"}])
def test_two_sources_are_refused(extra):
    from pydantic import ValidationError

    from src.api.v1.endpoints.jlens import FitRequest

    with pytest.raises(ValidationError, match="at most one"):
        FitRequest(model_id="m", dataset_version={"version_id": "v"}, **extra)


def test_a_version_source_is_not_the_default_corpus():
    from src.api.v1.endpoints.jlens import FitRequest

    assert FitRequest(model_id="m", dataset_version={"version_id": "v"}).default_corpus_source() is None


def test_the_field_is_in_the_served_openapi():
    from src.main import app

    schema = app.openapi()["components"]["schemas"]
    assert "dataset_version" in schema["FitRequest"]["properties"]
    assert set(schema["DatasetVersionSource"]["properties"]) == {"version_id", "split"}
    assert json.dumps(schema["DatasetVersionSource"]["properties"]["split"]).count("fit") >= 1
