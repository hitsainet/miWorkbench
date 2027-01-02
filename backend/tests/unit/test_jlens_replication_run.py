"""050 P5 tasks 5.2 and 5.3: the replication measures on hand-made ranks and logits, and the stored report.

* The six evaluation sets are the reference's (`anthropics/jacobian-lens@581d3986`, `data/evaluations/`), pinned here.
* pass@k is the mean over items of the fraction of intermediates whose min-over-layers rank is <= k; order-ops takes
  the min over synonyms. The AUC is the normalised area under pass@k against log k.
* A stored report carries its id, the lens digest, the identity and the sets with their commits and status; a failed
  set stays with its reason. Reports list newest first; a legacy file is listed last as `legacy-unbound`.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.services import jlens_replication as R
from src.services import jlens_replication_run as M


def test_the_six_sets_are_the_references():
    assert R.EVALUATION_SETS == ("multihop", "multilingual", "order_ops", "poetry", "typo", "association")


# ── 5.3: the measures ───────────────────────────────────────────────────────────────────────────────────────────


def test_an_intermediates_rank_is_its_best_layer_and_synonym():
    assert M.intermediate_rank([[50, 3, 9]]) == 3                 # min over layers
    assert M.intermediate_rank([[50, 30, 9], [7, 80, 2]]) == 2    # order-ops: min over synonyms too
    assert M.intermediate_rank([[], [4]]) == 4                    # a split synonym (no ranks) is left out
    with pytest.raises(ValueError):
        M.intermediate_rank([[]])
    with pytest.raises(ValueError):
        M.intermediate_rank([[0]])


def test_pass_at_k_is_the_mean_of_per_item_fractions():
    items = [[1, 5], [3], [10, 20, 2, 4]]
    # k=1: item0 1/2, item1 0, item2 0 -> 1/6 ; k=4: 1/2, 1, 2/4 -> 2/3 ; k=20: 1, 1, 1 -> 1
    assert M.pass_at_k(items, 1) == pytest.approx(1 / 6)
    assert M.pass_at_k(items, 4) == pytest.approx((0.5 + 1 + 0.5) / 3)
    assert M.pass_at_k(items, 20) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        M.pass_at_k([[1], []], 1)
    with pytest.raises(ValueError):
        M.pass_at_k([], 1)


def test_the_auc_is_the_normalised_area_on_a_log_axis():
    assert M.pass_at_k_auc([[1]], k_max=100) == pytest.approx(1.0)   # always found: the whole area
    assert M.pass_at_k_auc([[1000]], k_max=100) == pytest.approx(0.0)
    assert M.pass_at_k_auc([[1], [1000]], k_max=1) == pytest.approx(0.5)  # k_max 1 is pass@1
    # rank 2 on k = 1..2: pass@1 = 0, pass@2 = 1 -> one trapezoid of height 1/2 over [ln1, ln2], normalised by ln2.
    assert M.pass_at_k_auc([[2]], k_max=2) == pytest.approx(0.5)
    # rank 3 on k = 1..4: 0, 0, 1, 1 -> (ln3-ln2)/2 + (ln4-ln3) over ln4.
    expected = ((math.log(3) - math.log(2)) / 2 + (math.log(4) - math.log(3))) / math.log(4)
    assert M.pass_at_k_auc([[3]], k_max=4) == pytest.approx(expected)
    assert 0.0 <= M.pass_at_k_auc([[1, 7], [40], [3, 3]], k_max=50) <= 1.0


def test_ablation_kl_and_its_excess_over_the_control():
    clean = [2.0, 1.0, 0.0]
    assert M.ablation_kl(clean, clean) == pytest.approx(0.0)
    p = [math.exp(x) for x in clean]
    p = [x / sum(p) for x in p]
    q = [1 / 3] * 3
    expected = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))
    assert M.ablation_kl(clean, [0.0, 0.0, 0.0]) == pytest.approx(expected)
    # the control moved nothing: the excess is the whole KL; the control moved as much: no excess
    assert M.excess_ablation_kl(clean, [0.0, 0.0, 0.0], [clean]) == pytest.approx(expected)
    assert M.excess_ablation_kl(clean, [0.0, 0.0, 0.0], [[0.0, 0.0, 0.0]]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        M.excess_ablation_kl(clean, clean, [])
    with pytest.raises(ValueError):
        M.ablation_kl(clean, [0.0])


def test_swap_success_is_a_share_and_none_when_nothing_was_swapped():
    assert M.swap_success_rate([5, 6, 7, 8], [5, 0, 7, 0]) == pytest.approx(0.5)
    assert M.swap_success_rate([], []) is None
    with pytest.raises(ValueError):
        M.swap_success_rate([1], [])


# ── 5.2: report ids and storage ─────────────────────────────────────────────────────────────────────────────────


def _report(model_id="m1", sets=("multihop",)):
    return R.ReplicationReport(model_id, "581d398613e5602a5af361e1c34d3a92ea82ba8e", [
        R.LensResult(lens="logit", pass_at_k_auc={s: 0.4 for s in sets}),
        R.LensResult(lens="jlens", pass_at_k_auc={s: 0.6 for s in sets}),
    ])


def _sets():
    return [R.EvalSetRecord(name="multihop", source="dataset", dataset_id="ds_1", commit="a" * 40, rows=93),
            R.EvalSetRecord(name="poetry", source="dataset", dataset_id="ds_2", commit="b" * 40, status="failed",
                            reason="RuntimeError: no newline in item 4")]


def test_a_saved_report_is_stored_by_id_with_what_it_is_bound_to(tmp_path: Path):
    path, report_id = R.save_report(tmp_path, _report(), slug="org--m", lens_sha256="c" * 64,
                                    identity={"repo_id": "org/m"}, sets=_sets(), task_id="t-1")
    assert R.REPORT_ID_PATTERN.match(report_id)
    assert path == tmp_path / R.REPLICATION_DIR / f"{report_id}.json"
    stored = json.loads(path.read_text())
    assert stored["report_id"] == report_id and stored["slug"] == "org--m" and stored["lens_sha256"] == "c" * 64
    assert stored["identity"] == {"repo_id": "org/m"} and stored["tuned_lens"] == "not_available"
    assert stored["task_id"] == "t-1" and stored["reference_commit"].startswith("581d3986")
    assert [r["lens"] for r in stored["results"]] == ["logit", "jlens"]
    assert stored["sets"][1] == {"name": "poetry", "source": "dataset", "dataset_id": "ds_2", "version_id": None,
                                 "commit": "b" * 40, "rows": None, "status": "failed",
                                 "reason": "RuntimeError: no newline in item 4", "sha256": None}
    assert stored["complete"] is False and "poetry" in stored["missing"]["jlens"]
    assert R.load_report(tmp_path, report_id) == stored
    assert not list((tmp_path / R.REPLICATION_DIR).glob(".tmp-*"))  # written atomically, nothing left behind


def test_reports_list_newest_first_and_the_legacy_file_last(tmp_path: Path):
    t0 = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)
    _, older = R.save_report(tmp_path, _report(), slug="s", lens_sha256="c" * 64, identity=None, sets=[], now=t0)
    _, newer = R.save_report(tmp_path, _report(), slug="s", lens_sha256="c" * 64, identity=None, sets=[],
                             now=t0 + timedelta(hours=1))
    R.save_replication_report(tmp_path, _report())  # a pre-050 file
    (tmp_path / R.REPLICATION_DIR / "rr_not_an_id.json").write_text("{}")  # never listed
    listed = R.list_reports(tmp_path)
    assert [r["report_id"] for r in listed] == [newer, older, R.LEGACY_REPORT_ID]
    assert R.load_report(tmp_path, R.LEGACY_REPORT_ID) is None  # listed, never citable


def test_no_reports_list_empty(tmp_path: Path):
    assert R.list_reports(tmp_path) == []


# ── 5.1: every set names a pinned dataset (FR-050.27) ───────────────────────────────────────────────────────────


async def _dataset(async_session, revision):
    from src.models.dataset import Dataset, DatasetStatus

    row = Dataset(name="eval", source="HuggingFace", hf_repo_id="org/eval", status=DatasetStatus.READY,
                  revision=revision, num_samples=93)
    async_session.add(row)
    await async_session.commit()
    return str(row.id)


def _pin(sets):
    from src.core.database import get_sync_db

    with get_sync_db() as session:
        return R.pin_sets(session, sets)


@pytest.mark.asyncio
async def test_a_pinned_set_carries_its_dataset_and_commit(async_session):
    dataset_id = await _dataset(async_session, "d" * 40)
    [record] = _pin([{"name": "multihop", "dataset_id": dataset_id}])
    assert record.to_dict() == {"name": "multihop", "source": "dataset", "dataset_id": dataset_id,
                                "version_id": None, "commit": "d" * 40, "rows": 93, "status": "measured",
                                "reason": None, "sha256": None}


@pytest.mark.asyncio
async def test_an_unpinned_set_is_refused_naming_it(async_session):
    pinned = await _dataset(async_session, "d" * 40)
    unpinned = await _dataset(async_session, None)
    with pytest.raises(R.ReplicationRunRefused) as refused:
        _pin([{"name": "multihop", "dataset_id": pinned}, {"name": "poetry", "dataset_id": unpinned}])
    assert (refused.value.status, refused.value.code) == (409, "jlens_replication_set_unpinned")
    assert refused.value.facts == {"set": "poetry", "dataset_id": unpinned} and "'poetry'" in refused.value.message


@pytest.mark.asyncio
@pytest.mark.parametrize("sets,status,code", [
    ([{"name": "arithmetic", "dataset_id": "x"}], 422, "jlens_replication_set_unknown"),
    ([{"name": "typo", "dataset_id": "00000000-0000-0000-0000-000000000000"}], 404, "jlens_replication_set_unpinned"),
    ([{"name": "typo", "dataset_id": "not-a-uuid"}], 404, "jlens_replication_set_unpinned"),
])
async def test_unknown_sets_and_datasets_are_refused(async_session, sets, status, code):
    with pytest.raises(R.ReplicationRunRefused) as refused:
        _pin(sets)
    assert (refused.value.status, refused.value.code) == (status, code)
    assert refused.value.facts["set"] == sets[0]["name"]
