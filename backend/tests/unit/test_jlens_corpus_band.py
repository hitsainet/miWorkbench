"""ENH-016 055 FR-1 (D33; PD-055-4; R6): the fit-corpus character band, measured by the characters-per-token ratio of
two tokenizers on the same texts, stored with both revisions, and read by miDataworks from
`GET /jlens/corpus-bands?target_model=`.

MUTATION CONTROLS (0xcc/reviews/055_implementation_controls_2026-12-12.md):
  * invert the ratio in `measure_band` -> `test_band_scales_by_ratio` red;
  * drop the revision check in `build_row` -> `test_revisions_recorded` red;
  * 8a: remove the GET route's registration, or ignore `target_model` -> `test_get_route_and_tool_are_live` red.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest

from src.services import jlens_corpus_band as cb

#: The answer's fields, fixed by `CorpusBand` and the generated answers contract (FPRD FR-1, R6).
FIELDS = {"id", "target_model", "target_revision", "target_band", "reference_model", "reference_revision",
          "reference_band", "ratio_reference", "ratio_target", "n_texts", "source", "created_at"}


class CharsTok:
    """A tokenizer whose tokens are exactly `per` characters long (rounded up): a known ratio."""

    def __init__(self, per: int, commit: str = "a" * 40):
        self.per = per
        self._commit_hash = commit

    def encode(self, text, add_special_tokens=False):
        return list(range(-(-len(text) // self.per)))


def test_band_scales_by_ratio():
    texts = ["x" * 1200] * 10  # every text cut to the reference band's upper bound, 600 characters
    m = cb.measure_band(CharsTok(4), (300, 600), CharsTok(2), texts)
    assert m.ratio_reference == 4.0 and m.ratio_target == 2.0
    # The target packs half the characters per token, so the same token budget is half the characters.
    assert m.target_band == (150, 300)
    assert m.n_texts == 10


def test_texts_are_cut_to_the_reference_upper_bound():
    m = cb.measure_band(CharsTok(3), (10, 30), CharsTok(3), ["y" * 31, "z" * 10])
    # 31 characters cut to 30: 10 tokens; 10 characters: 4 tokens -> 40 / 14
    assert m.ratio_reference == pytest.approx(40 / 14)


def test_revisions_recorded():
    m = cb.measure_band(CharsTok(4), (300, 600), CharsTok(2), ["x" * 700])
    with pytest.raises(cb.JLensRefusal) as refused:
        cb.build_row(reference_model="org/ref", reference_revision="r" * 40, target_model="org/tgt",
                     target_revision=None, measurement=m, source={})
    assert refused.value.code == "jlens_corpus_band_revision_missing" and refused.value.details["missing"] == ["target"]
    row = cb.build_row(reference_model="org/ref", reference_revision="r" * 40, target_model="org/tgt",
                       target_revision="t" * 40, measurement=m, source={"dataset_id": "d"})
    assert row["reference_revision"] == "r" * 40 and row["target_revision"] == "t" * 40


def test_the_revision_is_read_from_the_snapshot_path_when_the_loader_records_none():
    tok = SimpleNamespace(name_or_path=f"/cache/models--org--m/snapshots/{'b' * 40}", init_kwargs={})
    assert cb.tokenizer_revision(SimpleNamespace(), tok) == "b" * 40


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _rows(async_session):
    from src.models.jlens_corpus_band import JLensCorpusBand

    for target in ("org/gemma-like", "org/other"):
        async_session.add(JLensCorpusBand(
            reference_model="org/ref", reference_revision="r" * 40, reference_band=[600, 2000],
            target_model=target, target_revision="t" * 40, target_band=[500, 1700], source={"dataset_id": "d"},
            n_texts=5, ratio_reference=4.0, ratio_target=3.4))
    await async_session.commit()


@pytest.mark.asyncio
async def test_get_route_and_tool_are_live(async_session, monkeypatch):
    """R6: the GET route is in the live app, filters by `target_model` with exactly the contract's fields, and the
    live tool sends one request carrying the filter."""
    from src.core.approval_gate import iter_routes
    from src.main import app

    assert any(p == "/api/v1/jlens/corpus-bands" and "GET" in r.methods for p, r in iter_routes(app))
    await _rows(async_session)
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        one = await client.get("/api/v1/jlens/corpus-bands", params={"target_model": "org/gemma-like"})
        both = await client.get("/api/v1/jlens/corpus-bands")
    assert one.status_code == 200, one.text
    [item] = one.json()["items"]
    assert set(item) == FIELDS and item["target_model"] == "org/gemma-like"
    assert {i["target_model"] for i in both.json()["items"]} >= {"org/gemma-like", "org/other"}


def test_the_corpus_band_tools_are_live_and_send_the_filter(monkeypatch):
    """R6, the tool half (a sync test: the drive runs its own loop)."""
    from tests.support import result_language_drive as drive
    from tests.support.live_registry import deployed_tools

    assert {"measure_jlens_corpus_band", "list_jlens_corpus_bands"} <= deployed_tools(monkeypatch)
    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/api/v1/jlens/corpus-bands$", status=200, body={"items": []})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "list_jlens_corpus_bands", {"target_model": "org/gemma-like"})
    assert not result.is_error, result.content
    [call] = router.calls("GET", r"/jlens/corpus-bands")
    assert dict(call.url.params) == {"target_model": "org/gemma-like"}


def test_the_measure_tool_sends_the_route_payload(monkeypatch):
    from tests.support import result_language_drive as drive

    band = {"id": "jcb_1", "target_model": "org/t", "target_revision": "b" * 40, "target_band": [10, 20],
            "reference_model": "org/r", "reference_revision": "a" * 40, "reference_band": [8, 16],
            "ratio_reference": 4.0, "ratio_target": 5.0, "n_texts": 3, "source": {"dataset_id": "ds1"},
            "created_at": None}
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/corpus-bands$", status=201, body=band)
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "measure_jlens_corpus_band", {
            "reference_model_id": "m_ref", "target_model_id": "m_tgt", "dataset_id": "ds1",
            "reference_band": [8, 16], "column": "body", "n_texts": 3})
    assert not result.is_error, result.content
    [call] = router.calls("POST", r"/jlens/")
    assert router.body(call) == {"reference_model_id": "m_ref", "target_model_id": "m_tgt", "dataset_id": "ds1",
                                 "n_texts": 3, "sample_seed": 0, "reference_band": [8, 16], "column": "body"}


@pytest.mark.asyncio
async def test_the_measure_route_stores_the_band_with_both_revisions(async_session, monkeypatch):
    import uuid

    from src.api.v1.endpoints import jlens as endpoint
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.services import jlens_model_registry

    ids = {}
    for key, repo, per in (("ref", "org/ref", 4), ("tgt", "org/tgt", 2)):
        ids[key] = f"m_{uuid.uuid4().hex[:12]}"
        async_session.add(Model(id=ids[key], name=repo, repo_id=repo, architecture="llama", params_count=1,
                                quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.commit()
    toks = {"org/ref": CharsTok(4, "r" * 40), "org/tgt": CharsTok(2, "t" * 40)}
    monkeypatch.setattr(jlens_model_registry, "tokenizer_for", lambda row: toks[row.repo_id])

    async def texts(db, dataset_id, column, n, seed):
        return ["x" * 2500] * n, {"dataset_id": dataset_id, "column": "text", "n": n, "sample_seed": seed,
                                  "sha256": "s"}

    monkeypatch.setattr(endpoint, "_dataset_texts", texts)
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        response = await client.post("/api/v1/jlens/corpus-bands", json={
            "reference_model_id": ids["ref"], "target_model_id": ids["tgt"], "dataset_id": "ds1", "n_texts": 3})
    assert response.status_code == 201, response.text
    body = response.json()
    assert set(body) == FIELDS
    # The reference band defaults to the fit's own min_chars/max_chars, read from FitRequest.
    assert body["reference_band"] == endpoint._fit_band_default()
    low, high = body["reference_band"]
    assert body["target_band"] == [round(low / 2), round(high / 2)]
    assert (body["reference_revision"], body["target_revision"]) == ("r" * 40, "t" * 40)
    assert body["target_model"] == "org/tgt" and body["n_texts"] == 3


@pytest.mark.asyncio
async def test_a_malformed_or_absent_dataset_id_is_404_not_500(async_session):
    """Train 2 (found by the covered-route harness): `datasets.id` is a UUID column, so a non-UUID id used to reach
    the query and answer 500. Both a malformed and a well-formed absent id are "no such dataset"."""
    import uuid

    from src.api.v1.endpoints.jlens import _dataset_texts
    from fastapi import HTTPException

    for dataset_id in ("ds_absent", str(uuid.uuid4())):
        with pytest.raises(HTTPException) as caught:
            await _dataset_texts(async_session, dataset_id, None, 3, 0)
        assert caught.value.status_code == 404, dataset_id
