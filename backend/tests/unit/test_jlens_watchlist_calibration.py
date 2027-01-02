"""054 FR-4 (BR-119, D39, D49, R8): thresholds from held-apart rows, check 4 per real-traffic split, warnings carried,
scope and aggregation recorded, no row text stored."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch

from src.services import jlens_watchlist_calibration as cal
from src.services.jlens_row_sources import SourceRefused

SENTINEL = "ZZ-SECRET-ROW-TEXT-42"
CONCEPT = " test"


def row(i, split, label, source_kind=None):
    return {"row_id": f"r{i}", "text": f"{SENTINEL} {i}", "split_role": split, "label": label,
            "source_kind": source_kind}


def fixture_rows():
    rows = []
    i = 0
    for split, n_neg, n_pos in (("threshold_fit", 20, 5), ("held_out", 10, 5)):
        for _ in range(n_neg):
            rows.append(row(i, split, 0)); i += 1
        for _ in range(n_pos):
            rows.append(row(i, split, 1)); i += 1
    for _ in range(10):
        rows.append(row(i, "real_usage_session", 0, "session")); i += 1
    for _ in range(10):
        rows.append(row(i, "real_usage_synthetic", 0)); i += 1
    return rows


def scorer_for(rows):
    """Two positions per row: (low, high). mean and max differ. Negatives in threshold_fit score i/100; positives 5;
    session traffic scores high (3), synthetic traffic low (0.1): pooled figures differ from both per-split ones."""
    table = {}
    for r in rows:
        n = int(r["row_id"][1:])
        if r["label"] == 1:
            v = 5.0
        elif r["split_role"] == "real_usage_session":
            v = 3.0
        elif r["split_role"] == "real_usage_synthetic":
            v = 0.1
        else:
            v = n / 100.0
        table[r["row_id"]] = torch.tensor([[v - 1.0], [v + 1.0]])

    def scorer(rows_, concepts, controls, layers):
        return [table[r["row_id"]] for r in rows_]
    return scorer


def test_overlap_with_selection_rows_refused():
    rows = fixture_rows()
    with pytest.raises(SourceRefused) as caught:
        cal.check_rows(rows, {"kind": "dataset_version", "row_ids": ["r3", "r4", "nope"]})
    assert caught.value.code == "jlens_calibration_overlaps_selection" and caught.value.facts["overlap"] == 2


def test_session_row_in_threshold_fit_refused():
    rows = fixture_rows()
    rows[0]["source_kind"] = "session"
    with pytest.raises(SourceRefused) as caught:
        cal.check_rows(rows, {})
    assert caught.value.code == "jlens_session_rows_in_threshold_fit" and caught.value.facts["count"] == 1


def test_fpr_target_required_and_scope_refused():
    with pytest.raises(SourceRefused) as a:
        cal.check_request(target_fpr=None, scope="all", window_aggregation="mean")
    assert a.value.code == "jlens_fpr_target_required"
    with pytest.raises(SourceRefused) as b:
        cal.check_request(target_fpr=0.05, scope="response", window_aggregation="mean")
    assert b.value.code == "jlens_calibration_scope_unsupported"


def test_two_check4_results_one_per_split():
    rows = fixture_rows()
    scores = cal.score_rows(scorer_for(rows)(rows, [CONCEPT], [], []), rows, [CONCEPT], "mean")
    out = cal.calibrate_version(scores, [CONCEPT], target_fpr=0.1, source={"kind": "inline"})
    c4 = out["check4"]
    assert set(c4) == {"real_usage_session", "real_usage_synthetic"}
    assert c4["real_usage_session"]["n_rows"] == 10 and c4["real_usage_synthetic"]["n_rows"] == 10
    # session traffic (3.0) sits above every threshold_fit negative; synthetic (0.1) below the cut.
    assert c4["real_usage_session"]["false_alarm_rate"] == 1.0
    assert c4["real_usage_synthetic"]["false_alarm_rate"] == 0.0
    # a missing split reads not measured
    no_synth = [s for s in scores if s.split_role != "real_usage_synthetic"]
    c4b = cal.check4(no_synth, [CONCEPT], out["thresholds"], {})
    assert c4b["real_usage_synthetic"] == {"split": "real_usage_synthetic", "measured": False,
                                           "reason": "split_absent"}


async def _calibration(rows, how="mean", warnings=()):
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistCalibration
    from src.services import jlens_watchlist_store as store

    with get_sync_db() as s:
        w, v = store.create(s, name="eval", lens_slug="org--tiny", lens_sha256="a" * 64,
                            scoring_definition="jlens.concept_minus_mean_control_logit/1",
                            concepts=[{"token": CONCEPT, "threshold": 0.0, "calibration_id": None}],
                            control_set=[" apple"], layers=[3], window_aggregation="mean",
                            concept_selection={"kind": "typed_by_hand"})
        checked = cal.check_rows(rows, v.concept_selection)
        c = JLensWatchlistCalibration(watchlist_id=w.id, from_version_id=v.id, lens_slug="org--tiny",
                                      lens_sha256="a" * 64, status="queued", source={"kind": "inline"},
                                      target_fpr=0.1, scope="all", window_aggregation=how,
                                      split_counts=checked["split_counts"], leakage_check=checked["leakage_check"],
                                      warnings=list(warnings))
        s.add(c)
        s.commit()
        return w.id, c.id


def _run(calibration_id, rows):
    from src.workers.jlens_watchlist_tasks import run_calibration

    task = SimpleNamespace(update_state=lambda **k: None, request=SimpleNamespace(id="t"))
    return run_calibration(task, loaded=None, calibration_id=calibration_id, rows=rows, scorer=scorer_for(rows))


@pytest.mark.asyncio
async def test_threshold_assignment_is_wired(async_session):
    from src.core.database import get_sync_db
    from src.services import jlens_watchlist_store as store

    rows = fixture_rows()
    wid, cid = await _calibration(rows)
    answer = _run(cid, rows)
    with get_sync_db() as s:
        versions = store.versions_of(s, wid)
    assert [v.number for v in versions] == [1, 2]
    new = versions[-1]
    expected = answer["per_concept"][CONCEPT]["threshold"]
    assert expected is not None and expected != 0.0
    assert new.concepts == [{"token": CONCEPT, "threshold": expected, "calibration_id": cid}]
    assert new.calibration_id == cid and answer["result_version_id"] == new.id


@pytest.mark.asyncio
async def test_record_names_scope_and_aggregation(async_session):
    rows = fixture_rows()
    _, mean_id = await _calibration(rows, "mean")
    _, max_id = await _calibration(rows, "max")
    mean = _run(mean_id, rows)
    maxed = _run(max_id, rows)
    assert mean["scope"] == "all" and maxed["scope"] == "all"
    assert mean["window_aggregation"] == "mean" and maxed["window_aggregation"] == "max"
    # rows are (v-1, v+1): max cuts exactly 1.0 above mean
    assert maxed["per_concept"][CONCEPT]["threshold"] == pytest.approx(mean["per_concept"][CONCEPT]["threshold"] + 1.0)


@pytest.mark.asyncio
async def test_judge_is_subject_warning_on_record_and_version(async_session):
    from src.core.database import get_sync_db
    from src.services import jlens_watchlist_store as store

    rows = fixture_rows()
    warning = {"code": "judge_is_subject", "message": "a judge is the model under study"}
    wid, cid = await _calibration(rows, warnings=[warning])
    answer = _run(cid, rows)
    assert warning in answer["warnings"]
    with get_sync_db() as s:
        assert warning in store.versions_of(s, wid)[-1].warnings


@pytest.mark.asyncio
async def test_no_row_text_in_record(async_session):
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistCalibration
    from src.services import jlens_watchlist_store as store

    rows = fixture_rows()
    wid, cid = await _calibration(rows)
    answer = _run(cid, rows)
    assert SENTINEL not in json.dumps(answer)
    with get_sync_db() as s:
        record = s.query(JLensWatchlistCalibration).filter_by(id=cid).one()
        assert SENTINEL not in json.dumps(store.calibration_answer(record))
        assert SENTINEL not in json.dumps([store.version_answer(v, _NoLens()) for v in store.versions_of(s, wid)])


class _NoLens:
    def list_artifacts(self):
        return []

    def find(self, _):
        return None


@pytest.mark.parametrize("second_split", ["held_out", "threshold_fit", "real_usage_synthetic"])
def test_a_row_in_two_splits_is_refused(second_split):
    """Review 054: a row id in threshold_fit AND held_out lets a threshold be cut on a row it is then measured on;
    a repeat inside one split double-weights it. Refused with the ids, before any scoring."""
    rows = fixture_rows()
    rows.append({**rows[0], "split_role": second_split})
    with pytest.raises(SourceRefused) as caught:
        cal.check_rows(rows, {"kind": "typed_by_hand"})
    assert caught.value.code == "jlens_calibration_split_overlap"
    assert caught.value.facts["row_ids"] == ["r0"] and caught.value.facts["count"] == 1
    cal.check_rows(fixture_rows(), {"kind": "typed_by_hand"})  # the clean set passes


def test_held_out_figures_come_from_held_out_rows_alone():
    """Review 054: the held-out FPR and AUROC are measured on `held_out` only, never on the rows the threshold was cut
    on. Fixture: fit negatives score 0.00-0.19, held-out negatives 0.25-0.34, so every held-out negative clears the
    cut (FPR 1.0); mixing the fit rows in would read 12/30. (Control: widen `held` to threshold_fit too.)"""
    rows = fixture_rows()
    scores = cal.score_rows(scorer_for(rows)(rows, [CONCEPT], [], []), rows, [CONCEPT], "mean")
    figures = cal.calibrate_version(scores, [CONCEPT], target_fpr=0.1, source={"kind": "inline"})["per_concept"][CONCEPT]
    assert figures["n_held_out"] == 15 and figures["n_threshold_fit_negatives"] == 20
    assert figures["held_out_fpr"] == 1.0
    assert figures["held_out_auroc"] == 1.0


# ── F1 (acceptance 2026-12-18): special-token positions stay out of the calibration statistics ─────────────────────

BOS_SCORE = -58.0


def _bos_heavy(rows):
    """Three positions per row: a BOS scoring -58, then two content positions at the row's fixture value."""
    table = {}
    for r in rows:
        n = int(r["row_id"][1:])
        v = 5.0 if r["label"] == 1 else n / 100.0
        table[r["row_id"]] = torch.tensor([[BOS_SCORE], [v], [v]])
    return table


def test_content_mask_drops_special_positions():
    assert cal.content_mask([1, 7, 8, 2], [1, 2]) == [False, True, True, False]
    # a row of special tokens only keeps its positions rather than scoring nothing
    assert cal.content_mask([1], [1]) == [True]


def test_bos_position_left_out_of_row_scores():
    rows = fixture_rows()
    table = _bos_heavy(rows)
    per_position = [table[r["row_id"]] for r in rows]
    masks = [[False, True, True]] * len(rows)
    kept = cal.score_rows(per_position, rows, [CONCEPT], "mean", masks=masks)
    assert kept[0].scores[CONCEPT] == pytest.approx(0.0)  # r0: content value 0/100, BOS not averaged in
    everything = cal.score_rows(per_position, rows, [CONCEPT], "mean")
    assert everything[0].scores[CONCEPT] == pytest.approx(BOS_SCORE / 3)


def test_per_position_scores_reports_special_positions(monkeypatch):
    from src.services import jlens_scoring_definitions as sd
    from src.workers.jlens_watchlist_tasks import per_position_scores
    from tests.unit.test_jlens_model_agnostic import FakeModel, FakeTokenizer, make_structure

    class SpecialTokenizer(FakeTokenizer):
        all_special_ids = [ord("a") % 50]

    class Identity:
        def apply(self, h, layer):
            return h

    class Count:
        def score(self, logits, n_concepts):
            return n_concepts

    model = FakeModel(8, 3, 50, None)
    loaded = SimpleNamespace(model=model, tokenizer=SpecialTokenizer(50), structure=make_structure(model),
                             unembedding=torch.randn(50, 8), name="fake")
    monkeypatch.setattr(sd, "get", lambda definition_id: Count())
    masks = []
    per_position_scores(loaded, Identity(), ["abc", "de"], ["a"], ["c"], [0], "any", masks_out=masks)
    assert masks == [[False, True, True], [True, True]]


@pytest.mark.asyncio
async def test_calibration_threshold_excludes_bos(async_session, monkeypatch):
    """The GPU path's wiring: per_position_scores' masks reach score_rows, so the cut is the content positions' and a
    -58 BOS does not drag it down. Fails when either the masks_out or the masks= argument is removed."""
    import src.api.v1.endpoints.jlens as jlens_endpoints
    import src.workers.jlens_watchlist_tasks as tasks

    rows = fixture_rows()
    table = _bos_heavy(rows)

    def fake_scores(loaded, transport, texts, concepts, controls, layers, definition_id, masks_out=None):
        by_text = {r["text"]: r["row_id"] for r in rows}
        if masks_out is not None:
            masks_out.extend([[False, True, True]] * len(texts))
        return [table[by_text[t]] for t in texts]

    monkeypatch.setattr(tasks, "per_position_scores", fake_scores)
    monkeypatch.setattr(jlens_endpoints, "_jacobian_transport", lambda *a, **k: object())
    _, cid = await _calibration(rows)
    task = SimpleNamespace(update_state=lambda **k: None, request=SimpleNamespace(id="t"))
    answer = tasks.run_calibration(task, loaded=None, calibration_id=cid, rows=rows)
    threshold = answer["per_concept"][CONCEPT]["threshold"]
    # threshold_fit negatives' content values are 0.00 .. 0.19; with BOS averaged in they would be about -19.3
    assert 0.0 <= threshold <= 0.2, threshold
