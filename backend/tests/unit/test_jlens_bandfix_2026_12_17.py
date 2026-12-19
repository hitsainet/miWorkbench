"""Three J-Lens defects found in live MCP use on 2026-12-17.

1. `compute_jlens_band_report` with a `dataset_id` answered 500: the fit's sampler read `request.corpus_construction`,
   which `BandReportRequest` did not have. The earlier test replaced the sampler with a recorder, so it never ran.
   Here the route runs the REAL sampler over a real dataset on disk; only the GPU dispatch is recorded.
2. `list_jlens_fit_parts` / `merge_jlens_parts` took only the `m_...` model id; the lens id that
   `list_jlens_artifacts` gives answered 404. A lens id now resolves to its model; several models of one repo are
   refused `model_ambiguous` with a `next` per model id.
3. A part's `delta_statistic` never reached the listing (`PartSummary.to_dict` dropped it), and a pre-2026-12-16
   part's `last_delta` (max over layers) read as the corrected figure. `last_delta_kind` now labels it.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from tests.unit.test_jlens_mcp_gaps_readout_gate import REPO, _dispatch, two_lenses  # noqa: F401


class _SeqDb:
    """Answers each `execute` with the next row (the route reads the model, then the dataset)."""

    def __init__(self, *rows):
        self.rows = list(rows)

    async def execute(self, _stmt):
        row = self.rows.pop(0)
        return SimpleNamespace(scalar_one_or_none=lambda: row)


def _dataset_on_disk(tmp_path, n=40):
    from datasets import Dataset as HFDataset

    path = tmp_path / "ds"
    HFDataset.from_dict({"text": [f"row {i} " + "word " * 30 for i in range(n)]}).save_to_disk(str(path))
    return SimpleNamespace(id="ds_1", name="tiny", raw_path=str(path), hf_repo_id="org/tiny", revision="abc")


def test_band_report_from_a_dataset_runs_the_real_sampler(two_lenses, monkeypatch, tmp_path):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    calls = _dispatch(monkeypatch, routes)
    db = _SeqDb(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO), _dataset_on_disk(tmp_path))
    req = routes.BandReportRequest(model_id="m_1", control_seed=1, dataset_id="ds_1", n_prompts=10, sample_seed=3)
    asyncio.run(routes.compute_band_report(req, db))
    assert len(calls) == 1
    assert len(calls[0]["prompts"]) == 10 and all(p.startswith("row ") for p in calls[0]["prompts"])
    # The stride sampler (records), named as such; never the packed-chunk stream.
    assert calls[0]["prompts_source"] == "tiny-10docs-2000chars-seed3"


def test_band_report_unknown_dataset_is_a_404_not_a_500(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    calls = _dispatch(monkeypatch, routes)
    db = _SeqDb(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO), None)
    req = routes.BandReportRequest(model_id="m_1", control_seed=1, dataset_id="nope")
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.compute_band_report(req, db))
    assert caught.value.status_code == 404 and "nope" in str(caught.value.detail)
    assert calls == []


# ── 2. a lens id names the model ──────────────────────────────────────────────────────────────────────────────


class _ModelsDb:
    """`select(Model).where(Model.id == x)` misses; `select(Model)` over every row answers `rows`."""

    def __init__(self, rows, by_id=None):
        self.rows, self.by_id, self.queries = rows, by_id, []

    async def execute(self, stmt):
        self.queries.append(stmt)
        if self.by_id is not None or "WHERE" in str(stmt):
            row = self.by_id
            return SimpleNamespace(scalar_one_or_none=lambda: row)
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: list(self.rows)))


def _lens_id():
    from src.services.jlens_artifact_service import slug_for

    return slug_for(REPO)


def test_list_fit_parts_takes_the_lens_id(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    seen = []
    monkeypatch.setattr("src.services.jlens_merge.list_parts", lambda service, repo: seen.append(repo) or [])
    db = _ModelsDb([SimpleNamespace(id="m_1", repo_id=REPO), SimpleNamespace(id="m_2", repo_id="org/other")])
    answer = asyncio.run(routes.list_fit_parts(_lens_id(), db))
    assert seen == [REPO] and answer.model_id == "m_1"
    db = _ModelsDb([SimpleNamespace(id="m_1", repo_id=REPO)])
    # A variant lens id names the same model (055: only a variant that exists; an unknown one is refused).
    assert asyncio.run(routes.list_fit_parts(f"{_lens_id()}@neuronpedia", db)).model_id == "m_1"


def test_merge_takes_the_lens_id(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    seen = []

    async def writers(db, model_id, labels):
        seen.append(model_id)
        return {"a": "t-9"}

    monkeypatch.setattr(routes, "_part_writers", writers)
    db = _ModelsDb([SimpleNamespace(id="m_1", repo_id=REPO)])
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.merge_fit_parts(routes.MergePartsRequest(model_id=_lens_id(), parts=["a", "b"]), db))
    assert caught.value.status_code == 409 and seen == ["m_1"]


def test_a_lens_id_of_several_models_is_refused_naming_each(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    db = _ModelsDb([SimpleNamespace(id="m_1", repo_id=REPO), SimpleNamespace(id="m_2", repo_id=REPO)])
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.list_fit_parts(_lens_id(), db))
    detail = caught.value.detail
    assert caught.value.status_code == 422 and detail["code"] == "model_ambiguous"
    assert [(n["tool"], n["arguments"]) for n in detail["next"]] == [
        ("list_jlens_fit_parts", {"model_id": "m_1"}), ("list_jlens_fit_parts", {"model_id": "m_2"})]


def test_an_unknown_id_is_still_a_404(two_lenses):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.list_fit_parts("no-such-lens", _ModelsDb([SimpleNamespace(id="m_1", repo_id=REPO)])))
    assert caught.value.status_code == 404 and "list_jlens_artifacts" in str(caught.value.detail)


def test_a_lens_id_matches_a_slug_exactly_never_by_prefix(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    seen = []
    monkeypatch.setattr("src.services.jlens_merge.list_parts", lambda service, repo: seen.append(repo) or [])
    # Only a longer slug that starts with the wanted one exists: the lens id must not resolve to it.
    longer = _ModelsDb([SimpleNamespace(id="m_9", repo_id=f"{REPO}-it")])
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes.list_fit_parts(_lens_id(), longer))
    assert caught.value.status_code == 404 and seen == []
    # With both present, the exact slug wins and is not called ambiguous.
    both = _ModelsDb([SimpleNamespace(id="m_9", repo_id=f"{REPO}-it"), SimpleNamespace(id="m_1", repo_id=REPO)])
    assert asyncio.run(routes.list_fit_parts(_lens_id(), both)).model_id == "m_1"


# ── 3. which statistic a part's delta is ──────────────────────────────────────────────────────────────────────


def _part(**kw):
    from src.services.jlens_merge import PartSummary

    return PartSummary(label="p", layers=[1], lens_sha256="0" * 64, corpus=None, n_prompts=1, converged=False,
                       lens_written_at="2026-12-17T00:00:00Z", **kw)


def test_the_listing_carries_the_statistic_and_labels_a_legacy_delta():
    from src.api.v1.endpoints.jlens import FitPart

    corrected = FitPart(**_part(last_delta=0.0015, delta_statistic="mean_source_layers_rel_new_mean",
                                delta_statistic_since_prompt=4000).to_dict())
    assert corrected.delta_statistic == "mean_source_layers_rel_new_mean"
    assert corrected.delta_statistic_since_prompt == 4000
    assert corrected.last_delta_kind == "corrected"
    legacy = FitPart(**_part(last_delta=0.04).to_dict())
    assert legacy.delta_statistic is None and legacy.last_delta_kind == "legacy_max_over_layers"
    assert FitPart(**_part().to_dict()).last_delta_kind is None


def test_merged_from_carries_each_parts_convergence_figure():
    """The merged config's `merged_from` is built from `to_dict`, so it now names the statistic too."""
    d = _part(last_delta=0.04).to_dict()
    assert {"last_delta", "delta_statistic", "delta_statistic_since_prompt", "last_delta_kind"} <= set(d)
