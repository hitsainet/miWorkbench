"""052 FR-052.10 (acceptance 7.1, 2026-12-15): miDataworks' overlap block reaches the replication report.

Before this file nothing asserted a non-null `midataworks_report`: `midataworks_report_for` returning None, or
`_check_overlap` passing None to the run, both survived the 052 test set. Controls (0xcc/reviews/
052_acceptance_controls_2026-12-15.md):

* M10c `midataworks_report_for` returns None instead of the block.
* M10d `_check_overlap` hands the run `midataworks_report=None`.
* M10e the worker's `recheck_overlap` hands its run `midataworks_report=None`.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.services import jlens_overlap_run
from src.services import midataworks_reader

ANSWER = {"fit_version_id": "dv_fit_1",
          "overlap": {"state": "checked", "against": ["dv_eval_1"], "report_ids": ["ovr_1"],
                      "counts": {"exact": 2, "near": 1, "containment": 0}}}
BLOCK = {"fit_version_id": "dv_fit_1", "state": "checked", "against": ["dv_eval_1"], "report_ids": ["ovr_1"],
         "counts": {"exact": 2, "near": 1, "containment": 0}}


def _lens_fitted_from_a_version(tmp_path):
    from src.workers.jlens_fit_tasks import _config_yaml
    from tests.support.jlens_gate_fixtures import hub_identity
    from tests.unit.test_jlens_fitter import _RecipeLoaded, _RecipeResult

    record = {"kind": "midataworks_version", "version_id": "dv_fit_1", "commit": "c" * 40, "n": 120}
    (tmp_path / "config.yaml").write_text(_config_yaml(_RecipeLoaded(), _RecipeResult(), False, "corpus",
                                                       identity=hub_identity(), corpus_record=record))
    return tmp_path


@pytest.mark.asyncio
async def test_the_block_is_read_for_the_fitting_version_and_its_eval_versions(tmp_path, monkeypatch):
    calls = []

    async def fake(fit_version_id, eval_version_ids=None, **_):
        calls.append((fit_version_id, eval_version_ids))
        return ANSWER

    monkeypatch.setattr(midataworks_reader, "is_present", lambda: True)
    monkeypatch.setattr(midataworks_reader, "get_jlens_overlap", fake)
    block = await jlens_overlap_run.midataworks_report_for(
        _lens_fitted_from_a_version(tmp_path), [{"name": "a", "version_id": "dv_eval_1"}, {"name": "b"}])
    assert block == BLOCK
    assert calls == [("dv_fit_1", ["dv_eval_1"])]


@pytest.mark.asyncio
async def test_the_route_hands_the_block_to_the_recorded_report(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as route

    lens = tmp_path / "lens.pt"
    lens.write_bytes(b"lens")
    ref = SimpleNamespace(slug="s", directory=tmp_path, lens_path=lens)
    seen = {}

    async def fake_block(directory, records):
        seen["block_args"] = (directory, records)
        return BLOCK

    def fake_run(**kwargs):
        seen.setdefault("runs", []).append(kwargs)
        return {"id": "ov_1", "midataworks_report": kwargs["midataworks_report"]}

    monkeypatch.setattr(jlens_overlap_run, "midataworks_report_for", fake_block)
    monkeypatch.setattr(jlens_overlap_run, "run", fake_run)
    report = await route._check_overlap(ref, ["r"], acknowledge=None)
    assert seen["block_args"] == (tmp_path, ["r"])
    assert len(seen["runs"]) == 1 and seen["runs"][0]["midataworks_report"] == BLOCK
    assert report["midataworks_report"] == BLOCK


# ── M10e: the worker's run-time re-check records the same block ─────────────────────────────────────────────────


def test_the_worker_recheck_hands_the_block_to_its_report(tmp_path, monkeypatch):
    from src.workers import jlens_replication_tasks as worker

    seen = {"block_calls": [], "runs": []}
    sets = [{"name": "a", "version_id": "dv_eval_1"}]

    async def fake_block(directory, records):
        seen["block_calls"].append((directory, records))
        return BLOCK

    def fake_run(**kwargs):
        seen["runs"].append(kwargs)
        return {"id": "ov_2"}

    monkeypatch.setattr(jlens_overlap_run, "midataworks_report_for", fake_block)
    monkeypatch.setattr(jlens_overlap_run, "run", fake_run)
    assert worker.recheck_overlap(tmp_path, slug="s", lens_sha256="h", sets=sets,
                                  overlap_acknowledgement=None, queued_check_id="ov_1") == "ov_2"
    assert seen["block_calls"] == [(tmp_path, sets)]
    assert len(seen["runs"]) == 1 and seen["runs"][0]["midataworks_report"] == BLOCK
