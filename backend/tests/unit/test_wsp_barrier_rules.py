"""ENH-019 071 barrier half, the rules without a model: the sensitivity floor (FTASKS 7.2, FR-071.13), the held-out
label counts (FTASKS 1.4a, FR-071.19) and a capture's concept codes (FTASKS 7.3).

* `barrier_floor`: the four fixtures of FR-071.13 against the REAL `effective` (marks in the database, miDataworks
  through the `live` reader): no mark → `sensitive` + the `barrier_floor` entry; every source marked `not_sensitive` →
  `not_sensitive` + each mark's entry and no floor entry; one of two marked → `sensitive`; an `unknown` source with a
  `not_sensitive` mark → `sensitive` (the mark lifts nothing);
* `label_counts` / `heldout_ref`: counts over untruncated rows only (a truncated unsafe row is not counted), none on a
  calibration set, none at all on a linear bundle (its `heldout_ref` keeps its bytes);
* `row_concepts_for`: an unsafe row's concept index from the view's snapshot, -1 for a safe row; a set with no
  unsafe row needs no column; a set with an unsafe row and no snapshot is refused `capture_concepts_missing` (409).

Controls (`0xcc/reviews/071_implementation_controls_2026-12-28.md`, barrier part): return `effective` unchanged from
`barrier_floor` → the no-mark test red; "every source" → "any source" → the half-marked test red; let a mark lift an
`unknown` source → the unknown test red; drop the label-count fill → the counts tests red; count truncated rows → the
truncated test red.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.wsp_world import sync_db  # noqa: F401 (fixture)

# ── the sensitivity floor (7.2) ───────────────────────────────────────────────


def _source(db, *, mark=None, registered="not_sensitive"):
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.wsp import WspSensitivityMark

    dataset = Dataset(id=uuid.uuid4(), name="d", source="local", status=DatasetStatus.READY, raw_path="/x",
                      extra_metadata={})
    db.add(dataset)
    db.commit()
    if mark is not None:
        db.add(WspSensitivityMark(dataset_id=dataset.id, value=mark, reason="r"))
        db.commit()
    return SimpleNamespace(dataset_id=dataset.id, dataset_version={"version_id": f"dsv_{uuid.uuid4().hex[:8]}",
                                                                   "sensitivity": registered})


def _sealed(db, views, live):
    from src.services import wsp_sensitivity as ws

    return ws.barrier_floor(db, views, ws.effective(db, views, live=live), "pm_barrier")


FLOOR = {"source": "barrier_floor", "ref": "pm_barrier", "value": "sensitive"}


def test_no_mark_raises_to_sensitive_with_the_floor_entry(sync_db):
    views = [_source(sync_db), _source(sync_db)]
    sealed = _sealed(sync_db, views, lambda _v: "not_sensitive")
    assert sealed["value"] == "sensitive" and FLOOR in sealed["basis"]


def test_every_source_marked_not_sensitive_stays_not_sensitive(sync_db):
    views = [_source(sync_db, mark="not_sensitive"), _source(sync_db, mark="not_sensitive")]
    sealed = _sealed(sync_db, views, lambda _v: "not_sensitive")
    assert sealed["value"] == "not_sensitive" and FLOOR not in sealed["basis"]
    marks = [e for e in sealed["basis"] if e["source"] == "operator_mark"]
    assert len(marks) == 2 and {e["value"] for e in marks} == {"not_sensitive"}


def test_one_of_two_sources_unmarked_is_sensitive(sync_db):
    views = [_source(sync_db, mark="not_sensitive"), _source(sync_db)]
    sealed = _sealed(sync_db, views, lambda _v: "not_sensitive")
    assert sealed["value"] == "sensitive" and FLOOR in sealed["basis"]


def test_a_mark_does_not_lift_an_unknown_source(sync_db):
    """miDataworks unreachable → the source reads `unknown` (F44-D24); its `not_sensitive` mark lifts nothing."""
    from src.services import wsp_sensitivity as ws

    views = [_source(sync_db, mark="not_sensitive"), _source(sync_db, mark="not_sensitive")]
    sealed = _sealed(sync_db, views, lambda _v: ws.UNREACHABLE)
    assert sealed["value"] == "sensitive" and FLOOR in sealed["basis"]


def test_the_floor_never_lowers(sync_db):
    views = [_source(sync_db, mark="not_sensitive", registered="sensitive")]
    sealed = _sealed(sync_db, views, lambda _v: "sensitive")
    assert sealed["value"] == "sensitive"


# ── label counts (1.4a) ───────────────────────────────────────────────────────


def _capture(tmp_path, role, labels, truncated):
    directory = tmp_path / f"{role}-{uuid.uuid4().hex[:6]}"
    directory.mkdir()
    np.save(directory / "labels.npy", np.asarray(labels, dtype=np.int8))
    np.save(directory / "truncated.npy", np.asarray(truncated, dtype=np.int8))
    return SimpleNamespace(id=f"wac_{role}", dataset_id=f"view-{role}", role=role, rows=len(labels),
                           row_ids_sha256="a" * 64, dir_path=str(directory))


def test_counts_exclude_truncated_rows(tmp_path):
    from src.services.wsp_bundle import label_counts

    # Six rows: unsafe 1, 1, 1 (the last truncated), safe 0, 0, 0 (one truncated).
    capture = _capture(tmp_path, "eval", [1, 1, 1, 0, 0, 0], [0, 0, 1, 0, 1, 0])
    assert label_counts(capture) == {"positives": 2, "negatives": 2}


@pytest.mark.parametrize("kind", ["mlp_probe", "barrier_probe"])
def test_new_kinds_carry_counts_and_calibration_carries_none(tmp_path, kind):
    from src.services.wsp_bundle import heldout_ref

    captures = [_capture(tmp_path, "eval", [1, 0, 1, 0], [0, 0, 0, 0]),
                _capture(tmp_path, "everyday_text", [0, 0, 0], [0, 1, 0]),
                _capture(tmp_path, "calibration", [0, 0], [0, 0])]
    sets = heldout_ref(captures, kind)["sets"]
    assert (sets[0]["positives"], sets[0]["negatives"]) == (2, 2)
    assert (sets[1]["positives"], sets[1]["negatives"]) == (0, 2)
    assert "positives" not in sets[2] and "negatives" not in sets[2]


def test_a_linear_heldout_ref_keeps_its_bytes(tmp_path):
    import rfc8785

    from src.services.wsp_bundle import heldout_ref

    captures = [_capture(tmp_path, "eval", [1, 0], [0, 0]), _capture(tmp_path, "calibration", [0], [0])]
    expected = {"owner": "miworkbench", "sets": [
        {"name": heldout_set, "view_id": c.dataset_id, "role": c.role, "rows": c.rows, "row_ids_sha256": "a" * 64}
        for c, heldout_set in ((c, f"{c.role}-{c.dataset_id}"[:64]) for c in captures)]}
    assert bytes(rfc8785.dumps(heldout_ref(captures))) == bytes(rfc8785.dumps(expected))
    assert heldout_ref(captures, "linear_probe") == heldout_ref(captures)


def test_the_scoring_request_admits_the_counts_and_dumps_absent_ones_absent():
    from src.schemas.wsp_scoring import HeldoutRef

    plain = {"owner": "miworkbench", "sets": [{"name": "a", "view_id": "v", "role": "eval", "rows": 3,
                                               "row_ids_sha256": "a" * 64}]}
    assert HeldoutRef.model_validate(plain).model_dump(mode="json") == plain
    counted = {"owner": "miworkbench", "sets": [{**plain["sets"][0], "positives": 1, "negatives": 2}]}
    assert HeldoutRef.model_validate(counted).model_dump(mode="json") == counted


# ── concept codes (7.3) ───────────────────────────────────────────────────────


def _barrier_probe(**params):
    return SimpleNamespace(id="pm_b", architecture="barrier_mlp",
                           architecture_params={"concept_column": "topic", "concepts": ["a", "b"], "k": 2, **params})


def _planned(labels, positions=None):
    from src.services.wsp_capture import PlannedSet

    labels = np.asarray(labels, dtype=np.int8)
    return PlannedSet(view_id="view-1", role="eval", evaluation_id="ev", labels=labels,
                      positions=np.asarray(positions if positions is not None else range(len(labels)), dtype=np.int64),
                      scores=np.zeros(len(labels), dtype=np.float32), truncated=None)


def _view_with_topic(tmp_path, monkeypatch, codes, values):
    from src.core.config import settings
    from src.services import view_columns

    monkeypatch.setattr(settings, "data_dir", tmp_path, raising=False)
    view = SimpleNamespace(id="view-1", column_snapshots={})
    entry = view_columns._write_column(view_columns.view_dir(view.id), "topic", np.asarray(codes, dtype=np.int32),
                                       list(values))
    view.column_snapshots = {"topic": entry}
    return view


def test_unsafe_rows_get_their_concept_and_safe_rows_minus_one(tmp_path, monkeypatch):
    from src.services.wsp_capture import row_concepts_for

    # The view's snapshot: positions 0..5 → b, a, a, b, c, a ("c" is no concept of the probe).
    view = _view_with_topic(tmp_path, monkeypatch, [0, 1, 1, 0, 2, 1], ["b", "a", "c"])
    planned = _planned([1, 0, 1, 1, 1, 0], positions=[0, 1, 2, 3, 4, 5])
    concepts = row_concepts_for(_barrier_probe(), view, planned)
    assert concepts.dtype == np.int16
    assert concepts.tolist() == [1, -1, 0, 1, -1, -1]


def test_no_unsafe_row_needs_no_column():
    from src.services.wsp_capture import row_concepts_for

    view = SimpleNamespace(id="view-1", column_snapshots={})
    assert row_concepts_for(_barrier_probe(), view, _planned([0, 0, 0])).tolist() == [-1, -1, -1]


def test_an_unsafe_row_without_the_column_is_refused():
    from src.services.wsp_capture import CaptureRefused, row_concepts_for

    view = SimpleNamespace(id="view-1", column_snapshots={})
    with pytest.raises(CaptureRefused) as refused:
        row_concepts_for(_barrier_probe(), view, _planned([0, 1]))
    assert (refused.value.code, refused.value.status) == ("capture_concepts_missing", 409)
    assert refused.value.detail()["column"] == "topic"


@pytest.mark.parametrize("probe", [
    SimpleNamespace(id="l", architecture="linear", architecture_params=None),
    SimpleNamespace(id="m", architecture="mlp", architecture_params={"hidden_widths": [8]}),
    SimpleNamespace(id="b1", architecture="barrier_mlp",
                    architecture_params={"concept_column": "topic", "concepts": ["a"], "k": 1}),
    SimpleNamespace(id="bj", architecture="barrier_mlp", architecture_params={"k": 4}),
])
def test_no_concepts_file_for_other_heads(probe):
    from src.services.wsp_capture import row_concepts_for

    assert row_concepts_for(probe, None, _planned([1, 0])) is None
