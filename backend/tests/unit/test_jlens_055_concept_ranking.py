"""055 ranking (operator 2026-12-17): `propose_jlens_steering_concepts` ranks by evidence that exists without bands.

The live finding it answers: a band-free lens (has_bands false) left every row `workspace_class` unknown, and the
proposer returned features 0..19 in index order with no score. These tests drive the route over HTTP and the MCP tool
through the live registry, and check the payload AND the order.
"""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

from src.services import jlens_concept_ranking as ranking
from tests.unit.test_jlens_steering_comparison import LAYER, _asgi, _model_and_sae

URL = "/api/v1/jlens/steering-comparisons/proposals"


class _SpaceTok:
    """One token per space-separated word: ' Paris' is one token, ' New York' two."""

    def encode(self, text, add_special_tokens=False):
        return text.split()


async def _rows(session, sae_id, specs):
    from src.models.jlens_feature_annotation import JLensFeatureAnnotation as A

    for spec in specs:
        session.add(A(sae_id=sae_id, surface="decoder", layer=LAYER, **{
            "lens_type": "JACOBIAN_LENS", "workspace_class": "unknown", **spec}))
    await session.commit()


async def _get(**params):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        r = await client.get(URL, params=params)
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture
def space_tok(monkeypatch):
    monkeypatch.setattr("src.services.jlens_model_registry.tokenizer_for", lambda model: _SpaceTok())


# Kurtosis 1, 5, 3, 9, 2 at features 0..4; feature 0's logit-lens row names the same tokens.
BAND_FREE = [
    {"feature_index": 0, "lens_kurtosis": 1.0, "top_tokens": [" a", " b"]},
    {"feature_index": 1, "lens_kurtosis": 5.0, "top_tokens": [" c", " d"]},
    {"feature_index": 2, "lens_kurtosis": 3.0, "top_tokens": [" e", " f"]},
    {"feature_index": 3, "lens_kurtosis": 9.0, "top_tokens": [" g", " h"]},
    {"feature_index": 4, "lens_kurtosis": 2.0, "top_tokens": [" i", " j"]},
    {"feature_index": 0, "lens_kurtosis": 1.0, "top_tokens": [" a", " b"], "lens_type": "LOGIT_LENS"},
]


@pytest.mark.asyncio
async def test_a_band_free_lens_is_ranked_by_evidence_not_index_order(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, BAND_FREE)
    answer = await _get(sae_id=sae_id)
    items = answer["items"]
    # concentration percentiles 0, .75, .5, 1, .25; feature 0 also has lens_agreement 1: (0.5*0 + 0.25*1)/0.75.
    assert [i["feature_index"] for i in items] == [3, 1, 2, 0, 4]
    assert [i["rank"] for i in items] == [1, 2, 3, 4, 5]
    assert [i["score"] for i in items] == [1.0, 0.75, 0.5, pytest.approx(1 / 3, abs=1e-6), 0.25]
    zero = items[3]
    assert zero["evidence"]["lens_agreement"]["value"] == 1.0
    assert zero["evidence"]["lens_agreement"]["logit_lens_top_tokens"] == [" a", " b"]
    assert zero["evidence"]["concentration"] == {"value": 0.0, "lens_kurtosis": 1.0, "weight": 0.5}
    assert zero["evidence"]["label_agreement"]["value"] is None
    assert zero["evidence"]["workspace_class"] == {"value": "unknown", "used": False}
    assert zero["evidence_coverage"] == 2 and items[0]["evidence_coverage"] == 1
    assert items[0]["evidence"]["lens_agreement"]["value"] is None  # no logit-lens row: absent, not zero
    assert all(i["single_token"] is True and i["evidence"]["single_token"] == {"value": True, "factor": 1.0}
               for i in items)
    assert answer["ranking"]["method"] == "jlens_readout_evidence_v1" and answer["ranking"]["uses_bands"] is False
    assert [c["name"] for c in answer["ranking"]["components"]] == [
        "concentration", "lens_agreement", "label_agreement", "single_token"]
    assert answer["candidates"] == 5 and answer["workspace_class_all_unknown"] is True


@pytest.mark.asyncio
async def test_limit_and_min_score_apply_after_ranking(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, BAND_FREE)
    assert [i["feature_index"] for i in (await _get(sae_id=sae_id, limit=2))["items"]] == [3, 1]
    picked = await _get(sae_id=sae_id, min_score=0.5)
    assert [i["feature_index"] for i in picked["items"]] == [3, 1, 2] and picked["min_score"] == 0.5
    assert picked["candidates"] == 5 and picked["reason"] is None


@pytest.mark.asyncio
async def test_nothing_above_min_score_says_so(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [{"feature_index": 7, "lens_kurtosis": None, "top_tokens": [" q"]}])
    answer = await _get(sae_id=sae_id, min_score=0.1)
    assert answer["items"] == [] and answer["reason"]["kind"] == "below_min_score"


@pytest.mark.asyncio
async def test_a_multi_token_concept_is_halved_through_the_models_tokenizer(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [
        {"feature_index": 1, "lens_kurtosis": 9.0, "top_tokens": [" New York"]},
        {"feature_index": 2, "lens_kurtosis": 8.0, "top_tokens": [" Paris"]},
        {"feature_index": 3, "lens_kurtosis": 3.0, "top_tokens": [" Rome"]},
        {"feature_index": 4, "lens_kurtosis": 1.0, "top_tokens": [" Oslo"]},
    ])
    items = (await _get(sae_id=sae_id))["items"]
    # percentiles 1, 2/3, 1/3, 0; the most concentrated concept is two tokens, so it is halved below ' Paris'.
    assert [(i["feature_index"], i["single_token"]) for i in items] == [(2, True), (1, False), (3, True), (4, True)]
    assert [i["score"] for i in items] == pytest.approx([2 / 3, 0.5, 1 / 3, 0.0], abs=1e-6)
    assert items[1]["evidence"]["single_token"] == {"value": False, "factor": 0.5}


@pytest.mark.asyncio
async def test_ties_break_by_feature_index(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [
        {"feature_index": 9, "lens_kurtosis": 4.0, "top_tokens": [" x"]},
        {"feature_index": 2, "lens_kurtosis": 4.0, "top_tokens": [" y"]},
    ])
    items = (await _get(sae_id=sae_id))["items"]
    assert [(i["feature_index"], i["score"]) for i in items] == [(2, 0.5), (9, 0.5)]


@pytest.mark.asyncio
async def test_with_bands_workspace_comes_first_and_scores_are_still_returned(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [
        {"feature_index": 1, "lens_kurtosis": 9.0, "top_tokens": [" m"], "workspace_class": "motor"},
        {"feature_index": 2, "lens_kurtosis": 1.0, "top_tokens": [" w"], "workspace_class": "workspace"},
    ])
    answer = await _get(sae_id=sae_id)
    assert [(i["feature_index"], i["score"]) for i in answer["items"]] == [(2, 0.0), (1, 1.0)]
    assert answer["ranking"]["uses_bands"] is True
    assert answer["items"][0]["evidence"]["workspace_class"] == {"value": "workspace", "used": True}


def test_label_agreement_counts_only_a_label_with_words():
    rows = [SimpleNamespace(feature_index=0, lens_kurtosis=None, top_tokens=[" Paris", " France"],
                            compared_label="Paris", workspace_class="unknown"),
            SimpleNamespace(feature_index=1, lens_kurtosis=None, top_tokens=[" Rome"], compared_label="",
                            workspace_class="unknown")]
    from src.services.jlens_annotation_store import label_words

    out = ranking.rank(rows, logit_tops={}, single_token=lambda t: None, label_words=label_words)
    by = {i["feature_index"]: i for i in out["items"]}
    assert by[0]["evidence"]["label_agreement"]["value"] == 0.5 and by[0]["score"] == 0.5
    assert by[1]["evidence"]["label_agreement"]["value"] is None and by[1]["score"] == 0.0


def test_the_tool_sends_min_score_once(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/api/v1/jlens/steering-comparisons/proposals$", status=200,
                  body={"sae_id": "s1", "layer": None, "items": []})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "propose_jlens_steering_concepts", {"sae_id": "s1", "min_score": 0.4, "limit": 5})
    assert not result.is_error, result.content
    [get] = router.calls("GET", r"/jlens/")
    assert dict(get.url.params) == {"sae_id": "s1", "limit": "5", "min_score": "0.4"}


# ── review of 455da1275 ─────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_non_finite_kurtosis_is_absent_and_the_answer_still_serialises(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [
        {"feature_index": 0, "lens_kurtosis": 1.0, "top_tokens": [" a"]},
        {"feature_index": 1, "lens_kurtosis": float("nan"), "top_tokens": [" b"]},
        {"feature_index": 2, "lens_kurtosis": 3.0, "top_tokens": [" c"]},
        {"feature_index": 3, "lens_kurtosis": float("inf"), "top_tokens": [" d"]},
    ])
    items = (await _get(sae_id=sae_id))["items"]
    assert [(i["feature_index"], i["score"], i["evidence_coverage"]) for i in items] == [
        (2, 1.0, 1), (0, 0.0, 1), (1, 0.0, 0), (3, 0.0, 0)]
    by = {i["feature_index"]: i for i in items}
    assert by[1]["evidence"]["concentration"]["value"] is None and by[1]["evidence"]["concentration"]["lens_kurtosis"] is None
    assert by[3]["evidence"]["concentration"]["lens_kurtosis"] is None
    assert all(0.0 <= i["score"] <= 1.0 for i in items)


@pytest.mark.asyncio
async def test_the_logit_join_reads_only_this_saes_rows(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    _, other = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [{"feature_index": 0, "lens_kurtosis": 1.0, "top_tokens": [" a", " b"]}])
    await _rows(async_session, other, [{"feature_index": 0, "lens_kurtosis": 1.0, "top_tokens": [" a", " b"],
                                        "lens_type": "LOGIT_LENS"}])
    [item] = (await _get(sae_id=sae_id))["items"]
    assert item["evidence"]["lens_agreement"]["value"] is None and item["evidence_coverage"] == 1


@pytest.mark.asyncio
async def test_a_lone_candidate_is_the_most_concentrated(async_session, space_tok):
    _, sae_id = await _model_and_sae(async_session)
    await _rows(async_session, sae_id, [{"feature_index": 4, "lens_kurtosis": 2.0, "top_tokens": [" z"]}])
    [item] = (await _get(sae_id=sae_id))["items"]
    assert item["evidence"]["concentration"]["value"] == 1.0 and item["score"] == 1.0 and item["rank"] == 1


def test_the_tool_refuses_a_min_score_outside_zero_to_one(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("GET", r"/api/v1/jlens/steering-comparisons/proposals$", status=200,
                  body={"sae_id": "s1", "layer": None, "items": []})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "propose_jlens_steering_concepts", {"sae_id": "s1", "min_score": 1.5})
    assert result.is_error
    assert router.calls("GET", r"/jlens/") == []
