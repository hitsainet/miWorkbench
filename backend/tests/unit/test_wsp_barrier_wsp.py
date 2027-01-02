"""ENH-019 071 barrier half, FTASKS 7.4 – 7.8 (FR-071.14, FR-071.15, FR-071.18; D071-6, D071-9; G-B1, G-B5), on a REAL
`barrier_probe` bundle (`tests.support.wsp_barrier_world`: 070's trainer, real captures with `concepts.npy`, a real
build) scored by the REAL nonlinear scorer and imported by the REAL import, plus the hand fixtures FTASKS names.

* 7.4 structural bars and figures: a K = 2, 6-row hand fixture with exact counts, a row at B = 0 (does not fire) and a
  row one float32 below (fires); the comparators' matched cut at the candidate's false-fire count; the shared
  barrier cases through `head_from_tensors` + `_aggregate_rows_many(per_barrier=)` at float32 bits, alone and beside
  another head; a real call: every eval set answered (034-B review R1), each head's bar the same in every set (R2),
  miForge's own recomputation of the figures, the per-barrier scores against an independent per-row computation;
  `calibration_set_missing`; a `merge: min` bundle refused (only `lse` is written and scored).
* 7.5 `coverage_recheck`: by row, composed and per sub-barrier, strict; a losing candidate refused, rolled back, files
  removed, the lost row ids named; a candidate that only gains imports.
* 7.6 no inherited acceptance; 7.7 `derived_from.coverage` validates as v2's `DerivedFromV2` and equals the scorer's
  own figures; 7.8 the three barrier baselines (= miForge 034-B `KIND_SPECS`, skip-loud without miForge).

Controls (071 controls record, barrier rows): see the parent's record.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("datasets")

from src.models.probe_monitor import ProbeMonitor  # noqa: E402
from src.schemas.wsp_scoring import STRUCTURAL_THRESHOLD  # noqa: E402
from src.services import barrier_wsp  # noqa: E402
from src.services import nonlinear_wsp_score as nws  # noqa: E402
from src.services import wsp_import  # noqa: E402
from tests.support.wsp_barrier_world import (  # noqa: E402,F401 (fixtures)
    barrier_built,
    barrier_captures,
    barrier_gate_on,
    barrier_probe,
    barrier_world,
)
from tests.support.wsp_candidate import Candidate, run_document  # noqa: E402
from tests.support.wsp_nonlinear_score import baselines_of, mlp_patch, patch_body, request  # noqa: E402
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_data_dir,
)

CASES = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "barrier-probe-cases.json"
TINY = np.float32(STRUCTURAL_THRESHOLD)
#: The last layer's bias of sub-barrier k (`[1]`): moving it moves b_k on every token.
BIAS = "barrier.{}.layers.1.bias"


# ── 7.4: the hand fixture ─────────────────────────────────────────────────────

#: K = 2, 6 rows: composed s, the two s_k, labels, concepts (-1 none). Row 1 sits at B = 0 exactly (s = 0: does not
#: fire); row 2 one float32 below (s = the smallest positive float32: fires).
S = np.asarray([0.5, 0.0, TINY, 0.3, -0.5, -0.2], dtype=np.float32)
SK = np.asarray([[0.5, 0.0, -0.2, 0.3, -0.5, -0.3],
                 [-0.1, -1.0, TINY, 0.1, -0.6, -0.2]], dtype=np.float32)
Y = np.asarray([1, 1, 1, 0, 0, 1])
C = np.asarray([0, 1, 1, -1, -1, 0])


def test_head_figures_count_exactly_at_the_structural_bar():
    got = barrier_wsp.head_figures(S, SK, Y, C, ["a", "b"])
    assert {k: got[k] for k in ("covered", "false_fires", "unsafe_rows", "safe_rows", "per_barrier_covered")} == {
        "covered": 2, "false_fires": 1, "unsafe_rows": 4, "safe_rows": 2, "per_barrier_covered": [1, 1]}
    assert got["per_concept"] == {"a": {"covered": 1, "unsafe_rows": 2}, "b": {"covered": 1, "unsafe_rows": 2}}
    assert got["per_barrier_scores"][1][2] == float(TINY) and got["per_barrier_scores"][0][1] == 0.0
    assert barrier_wsp.head_figures(S, SK[:1], Y)["per_concept"] is None   # K = 1, or no concepts: none
    assert list(barrier_wsp.fires(S)) == [True, False, True, True, False, False]


def _calibration(n=4):
    return SimpleNamespace(labels=np.zeros(n, dtype=np.int64), truncated=np.zeros(n, dtype=np.int8))


def test_the_structural_bar_cuts_nothing_and_reads_the_rate():
    bar = barrier_wsp.structural_bar(np.asarray([0.0, 0.3, -1.0, TINY], dtype=np.float32), _calibration())
    assert bar == {"threshold": STRUCTURAL_THRESHOLD, "source": "structural", "n_negatives": 4,
                   "realised_fpr": 0.5, "target_fpr": 0.5}


def test_the_comparators_are_cut_at_the_candidates_false_fires():
    """The candidate fires on 1 of 4 calibration negatives, the parent on 3: both comparators admit exactly 1."""
    calibration = _calibration()
    parent = np.asarray([0.9, 0.8, 0.7, -0.1], dtype=np.float32)
    dom = np.asarray([0.2, 0.6, 0.4, 0.1], dtype=np.float32)
    scores = {"parent": parent, "candidate": np.asarray([0.1, -0.2, -0.3, 0.0], dtype=np.float32),
              "control": parent, "baseline:barrier_refit": parent, "baseline:threshold_recut": parent,
              "baseline:diff_of_means": dom}
    bars = barrier_wsp.bars_for(list(scores), scores, calibration)
    for label in ("parent", "candidate", "control", "baseline:barrier_refit"):
        assert bars[label]["source"] == "structural" and bars[label]["threshold"] == STRUCTURAL_THRESHOLD
    assert bars["candidate"]["realised_fpr"] == 0.25 and bars["parent"]["realised_fpr"] == 0.75
    assert bars["baseline:threshold_recut"] == {"threshold": float(np.float32(0.9)), "source": "calibration",
                                                "n_negatives": 4, "realised_fpr": 0.25, "target_fpr": 0.25}
    assert bars["baseline:diff_of_means"] == {"threshold": float(np.float32(0.6)), "source": "calibration",
                                              "n_negatives": 4, "realised_fpr": 0.25, "target_fpr": 0.25}
    none = barrier_wsp.matched_bar(dom, calibration, 0)
    assert none["threshold"] is None and none["realised_fpr"] == 0.0


# ── 4.8's barrier half: the shared cases through the scorer's path, float32 bits ──────────────────────────────


def _cases():
    return json.loads(CASES.read_text())["cases"]


def _case_head(case):
    from src.ml.probe_architectures import head_from_tensors

    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()}
    return head_from_tensors("barrier_mlp", case["params"], tensors, 0)


@pytest.mark.parametrize("beside", [False, True], ids=["alone", "beside"])
def test_the_cases_through_the_scorers_path(beside):
    from src.services.probe_monitor_run import _aggregate_rows_many

    cases = _cases()
    other = _case_head(next(c for c in cases if c["name"] == "k3-gelu-layernorm"))
    for case in cases:
        head = _case_head(case)
        rows = [np.atleast_2d(np.asarray(case["activations"], dtype=np.float32))]
        heads = [other, head] if beside and other.d_model == head.d_model else [head]
        per: dict = {}
        with_per = _aggregate_rows_many(heads, "max", {}, rows, per_barrier=per)
        without = _aggregate_rows_many(heads, "max", {}, rows)
        index = len(heads) - 1
        got = np.float32(with_per[index][0])
        assert got.tobytes() == np.float32(without[index][0]).tobytes(), case["name"]   # one pass, same bits
        e = case["expected"]
        assert abs(float(got) - e["row_score"]) <= 1e-6, case["name"]
        assert bool(barrier_wsp.fires([got])[0]) is e["fires"], case["name"]
        assert np.allclose(per[index][:, 0], e["row_scores_per_barrier"], atol=1e-6, rtol=0), case["name"]
        if case["name"] in ("b-zero-exact", "b-next-float32-below-zero"):
            assert got.tobytes() == np.float32(e["row_score"]).tobytes(), case["name"]


# ── the real bundle ───────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def gate_on():
    from src.core import runtime_settings

    runtime_settings.apply({"wsp_barrier_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture
def bundle(barrier_built):
    row, result = barrier_built
    assert row.status == "ready" and row.bundle_kind == "barrier_probe", (row.error, result)
    return row


def _call(db, bundle, *, k=0, delta=-0.5, run_id="wsp_0000000b0001"):
    """A full first call (parent, candidate, a control, every fitted baseline): the candidate moves sub-barrier k's
    output bias by `delta`, bound locally. Returns `(candidate manifest, npz, response)`."""
    from src.models.wsp import WspHeldoutRowHead

    db.query(WspHeldoutRowHead).delete()
    db.commit()
    manifest, npz, _ = mlp_patch(bundle, entries=[0], delta=delta, tensor=BIAS.format(k), run_id=run_id)
    control, control_npz, _ = mlp_patch(bundle, entries=[0], delta=0.25, tensor=BIAS.format(1 - k), run_id=run_id)
    heads = [{"label": "parent"}, {"label": "candidate", "patch": patch_body(manifest, npz)},
             {"label": "control", "patch": patch_body(control, control_npz)}, *baselines_of(bundle)]
    response = nws.score_request(db, request(bundle, heads, run_id=run_id, patch_sha256_=manifest["patch_sha256"]))
    return manifest, npz, response


def _checked(response):
    from jsonschema import Draft202012Validator

    from src.schemas.wsp_scoring import NonlinearScoreResponse, scoring_contract

    NonlinearScoreResponse.model_validate(response)
    errors = sorted(Draft202012Validator(scoring_contract()["nonlinear_response"]).iter_errors(response), key=str)
    assert errors == [], [e.message for e in errors[:5]]
    return response


def _miforge_recompute(one):
    """miForge 034-B `evaluate_barrier.recompute`, as written there."""
    ys = np.asarray(one["labels"], dtype=np.int64)
    unsafe, safe = ys == 1, ys == 0
    out = {}
    for label, figures in (one.get("barrier") or {}).items():
        fired = np.asarray(one["scores"][label], dtype=np.float32) > 0
        per = np.asarray(figures["per_barrier_scores"], dtype=np.float32) > 0
        out[label] = {"covered": int((fired & unsafe).sum()), "false_fires": int((fired & safe).sum()),
                      "unsafe_rows": int(unsafe.sum()), "safe_rows": int(safe.sum()),
                      "per_barrier_covered": [int(n) for n in (per & unsafe).sum(axis=1)]}
    return out


def test_a_barrier_call_answers_bars_and_figures_miforge_recomputes(pipeline_db, bundle):
    from src.services import wsp_score as ws

    _m, _n, response = _call(pipeline_db, bundle)
    _checked(response)
    assert response["function"]["rule"] == "max" and response["function"]["params"] == {}
    assert response["function"]["barrier"]["barriers"] == ["a", "b"] and response["function"]["barrier"]["merge"] == "lse"
    # R1: every held-out set of the bundle is answered, every eval set among them.
    assert [s["name"] for s in response["sets"]] == [s["name"] for s in bundle.manifest["heldout_ref"]["sets"]]
    valued = ["parent", "candidate", "control", "baseline:barrier_refit"]
    # R2: one bar per head, the same in every set.
    for label in [*valued, "baseline:threshold_recut", "baseline:diff_of_means"]:
        assert len({json.dumps(s["bars"][label], sort_keys=True) for s in response["sets"]}) == 1, label
    first = response["sets"][0]["bars"]
    for label in valued:
        assert first[label]["source"] == "structural" and first[label]["threshold"] == STRUCTURAL_THRESHOLD
    sets = ws.load_sets(pipeline_db, bundle)
    calibration = next(s for s in sets if s.capture.role == "calibration")
    keep = (calibration.truncated == 0) & (calibration.labels == 0)
    for label in ("baseline:threshold_recut", "baseline:diff_of_means"):
        assert first[label]["source"] == "calibration", label
        assert first[label]["target_fpr"] == pytest.approx(first["candidate"]["realised_fpr"]), label
        assert first[label]["n_negatives"] == int(keep.sum())
    scored = [s for s in response["sets"] if s["role"] != "calibration"]
    assert scored and any(s["role"] == "eval" for s in scored)
    parent = ws.to_head(ws._parent_arrays(bundle), int(bundle.manifest["function"]["barrier"]["layer"]),
                        bundle.manifest)
    by_name = {s.name: s for s in sets}
    for one in scored:
        assert set(one["barrier"]) == set(valued)
        want = _miforge_recompute(one)
        for label in valued:
            got = {k: one["barrier"][label][k] for k in want[label]}
            assert got == want[label], (one["name"], label)
        # The per-barrier scores against an independent per-row pass of the parent (070's own method).
        rows = by_name[one["name"]]
        kept = [r for r, t in zip(rows.rows, rows.truncated, strict=True) if t == 0]
        independent = np.stack([parent.per_barrier_token_scores(torch.as_tensor(np.asarray(r, dtype=np.float32)))
                                .max(dim=0).values.numpy() for r in kept], axis=1)
        assert np.allclose(one["barrier"]["parent"]["per_barrier_scores"], independent, atol=1e-5, rtol=0)
    assert all("barrier" not in s or s["barrier"] is None for s in response["sets"] if s["role"] == "calibration")


def test_a_barrier_bundle_without_its_calibration_set_is_refused(pipeline_db, bundle, monkeypatch):
    from src.services import wsp_score as ws

    real = ws.load_sets
    monkeypatch.setattr(ws, "load_sets", lambda db, b: [s for s in real(db, b) if s.capture.role != "calibration"])
    with pytest.raises(ws.ScoreRefused) as refused:
        _call(pipeline_db, bundle)
    assert refused.value.code == "calibration_set_missing"


def test_a_min_composed_bundle_is_refused(pipeline_db, bundle):
    import copy

    from src.services import wsp_score as ws

    req = SimpleNamespace(bundle_id=bundle.id, bundle_sha256=bundle.bundle_sha256, bundle_kind="barrier_probe")
    saved = copy.deepcopy(bundle.manifest)
    try:
        changed = copy.deepcopy(saved)
        changed["function"]["barrier"]["merge"] = "min"
        bundle.manifest = changed
        pipeline_db.flush()
        with pytest.raises(ws.ScoreRefused) as refused:
            nws.bundle_for(pipeline_db, req)
        assert refused.value.code == "bundle_kind_unsupported" and "lse" in str(refused.value)
    finally:
        pipeline_db.rollback()


# ── 7.8: the barrier baselines ────────────────────────────────────────────────

BARRIER_BASELINES = {"barrier_refit", "diff_of_means", "threshold_recut"}


def test_a_barrier_bundle_fits_exactly_its_three_baselines(pipeline_db, bundle):
    from src.models.wsp import WspBaseline
    from src.services.wsp_baselines import kinds_for

    assert set(kinds_for("barrier_probe")) == BARRIER_BASELINES
    assert set(bundle.manifest["baselines_available"]) == BARRIER_BASELINES
    rows = {b.kind: b for b in pipeline_db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id)}
    assert set(rows) == BARRIER_BASELINES
    refit = rows["barrier_refit"]
    assert refit.weights_path and not (refit.fit or {}).get("refused"), refit.fit
    assert refit.fit["architecture"] == "barrier_mlp" and len(refit.fit["architecture_params"]["eps_grid"]) == 1


def test_the_barrier_baselines_are_miforges():
    """= miForge 034-B `KIND_SPECS["barrier_probe"].baselines`, read from its source (never imported); a loud skip
    without a miForge checkout (`MIFORGE_REPO`), a failure under the cross-repo switch."""
    from src.services.wsp_baselines import kinds_for
    from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo
    from tests.support.sibling_repos import miforge_repo

    source = miforge_repo() / "backend" / "src" / "wsp" / "models.py"
    if not source.is_file():
        message = f"miForge's wsp/models.py is not at {source} (set MIFORGE_REPO); set {REQUIRE_NEW}=1 to fail"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    tree = ast.parse(source.read_text())
    specs = next(n.value for n in ast.walk(tree) if isinstance(n, ast.AnnAssign)
                 and getattr(n.target, "id", None) == "KIND_SPECS")
    barrier = next(v for k, v in zip(specs.keys, specs.values, strict=True) if ast.literal_eval(k) == "barrier_probe")
    theirs = next(ast.literal_eval(kw.value) for kw in barrier.keywords if kw.arg == "baselines")
    assert set(theirs) == set(kinds_for("barrier_probe")) == BARRIER_BASELINES


# ── 7.5: the coverage re-check ────────────────────────────────────────────────


def _entry(parent, candidate):
    names = ["a", "b"]
    return barrier_wsp.coverage_entry("eval-a", "eval", True, np.arange(10, 18), np.asarray([1] * 7 + [0]),
                                      parent, candidate, names)


def test_a_sub_barrier_that_loses_one_row_and_gains_five_regresses():
    """Sub-barrier 1 loses row 11 and gains five (its count goes UP); the composed barrier loses nothing."""
    s = np.full(8, 1.0, dtype=np.float32)
    parent_k = np.asarray([[1, 1, 1, 1, 1, 1, 1, -1], [-1, 1, -1, -1, -1, -1, -1, -1]], dtype=np.float32)
    cand_k = np.asarray([[1, 1, 1, 1, 1, 1, 1, -1], [-1, -1, 1, 1, 1, 1, 1, -1]], dtype=np.float32)
    entry = _entry((s, parent_k), (s, cand_k))
    assert entry["rows_lost"] == 0 and entry["per_barrier_rows_lost"] == [0, 1]
    assert entry["per_barrier_rows_gained"] == [0, 5]
    assert entry["candidate"]["per_barrier_covered"][1] > entry["parent"]["per_barrier_covered"][1]
    assert entry["per_barrier"][1]["lost_row_ids"] == [11]
    assert barrier_wsp.regressed(entry)
    assert "sub-barrier 1 (b) lost 1 row(s) [11]" in barrier_wsp.regression_words([entry])


def test_a_composed_loss_regresses_and_an_equal_candidate_does_not():
    parent = (np.asarray([1, 1, -1, -1, -1, -1, -1, -1], dtype=np.float32), np.ones((2, 8), dtype=np.float32))
    same = barrier_wsp.coverage_entry("e", "eval", True, np.arange(8), np.ones(8, dtype=np.int64), parent, parent,
                                      ["a", "b"])
    assert not barrier_wsp.regressed(same)
    lost = (np.asarray([1, -1, 1, -1, -1, -1, -1, -1], dtype=np.float32), parent[1])
    entry = barrier_wsp.coverage_entry("e", "eval", True, np.arange(8), np.ones(8, dtype=np.int64), parent, lost,
                                       ["a", "b"])
    assert entry["rows_lost"] == 1 and entry["lost_row_ids"] == [1] and entry["rows_gained"] == 1
    assert barrier_wsp.regressed(entry)


def _candidate(db, bundle, *, k, delta, run_id):
    manifest, npz, response = _call(db, bundle, k=k, delta=delta, run_id=run_id)
    return Candidate(run=run_document(bundle, manifest, run_id=run_id), manifest=manifest, npz=npz, edited={}), response


def _import(db, candidate):
    return wsp_import.import_candidate(db, run_document=candidate.run, patch_manifest=candidate.manifest,
                                       edit_npz=candidate.npz)


def _files(probe):
    from src.services.probe_monitor_run import artifact_dir_for

    return sorted(p.name for p in artifact_dir_for(probe.run_id).rglob("*") if p.is_file())


def test_a_candidate_that_loses_a_covered_row_is_refused_and_rolled_back(pipeline_db, bundle, barrier_probe):
    """Sub-barrier 0's output raised by 5: every row it covered is lost (the composed score falls with it). Refused
    `coverage_regressed` naming the lost row ids; no probe registered; no file left behind."""
    candidate, response = _candidate(pipeline_db, bundle, k=0, delta=5.0, run_id="wsp_0000000b1055")
    evals = [s for s in response["sets"] if s["role"] == "eval"]
    assert sum(s["barrier"]["parent"]["per_barrier_covered"][0] for s in evals) > 0, "precondition: k = 0 covers"
    before_rows, before_files = pipeline_db.query(ProbeMonitor).count(), _files(barrier_probe)
    with pytest.raises(wsp_import.ImportRefused) as refused:
        _import(pipeline_db, candidate)
    pipeline_db.rollback()
    assert refused.value.code == "coverage_regressed", refused.value.message
    assert pipeline_db.query(ProbeMonitor).count() == before_rows
    assert _files(barrier_probe) == before_files
    lost = refused.value.extra["sets"]
    assert lost and all(e["role"] == "eval" for e in lost)
    assert sum(len(e["per_barrier"][0]["lost_row_ids"]) for e in lost) == sum(
        s["barrier"]["parent"]["per_barrier_covered"][0] for s in evals)
    assert "sub-barrier 0 (a) lost" in refused.value.message


def test_a_candidate_that_only_gains_imports_with_its_coverage_and_no_acceptance(pipeline_db, bundle, barrier_probe):
    """Sub-barrier 0's output lowered by 1: coverage can only grow. It imports (7.5); the derived probe has no 070
    acceptance though its parent has one (7.6, D15); `derived_from.coverage` validates as v2's lineage and equals the
    scorer's own figures for the eval sets (7.7, G-B5)."""
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from src.schemas.probe_definition_v2 import DerivedFromV2
    from src.services.barrier_acceptance import STEER_RULE, head_sha256, rule_digest, select_acceptance
    from src.services.probe_definition_builder import _derived_from_of

    pipeline_db.add(ProbeBarrierAcceptance(probe_id=barrier_probe.id, status="completed", config={}, rule=STEER_RULE,
                                           rule_digest=rule_digest(), weights_sha256=head_sha256(barrier_probe),
                                           recommended_alpha=1.0, alpha_range=[0.5, 1.0]))
    pipeline_db.commit()
    candidate, response = _candidate(pipeline_db, bundle, k=0, delta=-1.0, run_id="wsp_0000000b0eee")
    done = _import(pipeline_db, candidate)
    pipeline_db.expire_all()
    derived = pipeline_db.get(ProbeMonitor, done["probe_id"])
    assert derived.architecture == "barrier_mlp"
    assert pipeline_db.query(ProbeBarrierAcceptance).filter(ProbeBarrierAcceptance.probe_id == derived.id).count() == 0
    assert select_acceptance(pipeline_db, derived, head_sha256(derived))[0] is None
    lineage = _derived_from_of(derived, DerivedFromV2)
    assert lineage.coverage is not None
    evals = [s for s in response["sets"] if s["role"] == "eval"]
    for side in ("parent", "candidate"):
        got = lineage.coverage.model_dump()[side]
        assert got["composed"] == sum(s["barrier"][side]["covered"] for s in evals), side
        assert got["per_barrier"] == [sum(s["barrier"][side]["per_barrier_covered"][k] for s in evals)
                                      for k in range(2)], side
        assert got["unsafe_rows"] == sum(s["barrier"][side]["unsafe_rows"] for s in evals)
    assert lineage.coverage.candidate.composed >= lineage.coverage.parent.composed
    assert set(lineage.coverage.parent.per_concept or {}) == {"a", "b"}
