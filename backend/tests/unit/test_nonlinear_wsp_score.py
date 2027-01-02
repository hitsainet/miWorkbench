"""ENH-019 071 FTASKS 4.3 – 4.9, 3.4 (the scorer's half), 1.4 (the scorer's gate): the nonlinear scoring kind on a REAL
`mlp_probe` bundle (`tests.support.wsp_nonlinear_world`), with miForge-shaped patches
(`tests.support.wsp_nonlinear_score`).

* every answer is the published shape (`NonlinearScoreResponse`, and the contract part `nonlinear_response` as the
  code generates it; the committed file is pinned to the generator by `test_wsp_scoring_contract_generated.py`);
* each check's code (FTDD §5.2), the split run's later call (suite decision 2026-12-28), the run binding (locally, or
  through miForge: the requests on a recording transport, and their count), the clamp, the budget;
* scores are each head's own (`_aggregate_rows_many` on the set's rows, float32 bit for bit), and bars and metrics are
  the probe kind's helpers on those scores;
* placement (FR-071.7a): the most-free card that fits, by UUID, else the CPU; on the call row and in the answer;
* the shared MLP cases (FR-071.20) through `head_from_tensors` + `_aggregate_rows_many`.

The route's dispatch (4.2) is pinned in `test_wsp_score_route.py` (no bundle needed there).
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("datasets")

from src.services import nonlinear_wsp_score as nws  # noqa: E402
from src.services import wsp_score as ws  # noqa: E402
from tests.support.wsp_nonlinear_score import (  # noqa: E402
    baselines_of,
    candidate_call,
    mlp_patch,
    patch_body,
    redated,
    request,
)
from tests.support.wsp_nonlinear_world import (  # noqa: E402,F401 (fixtures)
    mlp_built,
    mlp_captures,
    mlp_gate_on,
    mlp_probe,
    mlp_world,
)
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_data_dir,
)

GATE = {"wsp_mlp_enabled": True}


@pytest.fixture(autouse=True)
def gate_on():
    """`wsp_mlp_enabled` on for each test through the runtime overlay (`apply` REPLACES the overlay, so a test that sets
    another key passes `GATE` with it); every override cleared after."""
    from src.core import runtime_settings

    runtime_settings.apply(dict(GATE))
    yield
    runtime_settings.reset()


@pytest.fixture
def bundle(mlp_built):
    row, result = mlp_built
    assert row.status == "ready", (row.error, result)
    assert row.bundle_kind == "mlp_probe"
    return row


@pytest.fixture
def empty_budget(pipeline_db):
    from src.models.wsp import WspHeldoutRowHead

    pipeline_db.query(WspHeldoutRowHead).delete()
    pipeline_db.commit()
    yield


def _contract_checked(response):
    from jsonschema import Draft202012Validator

    from src.schemas.wsp_scoring import NonlinearScoreResponse, scoring_contract

    NonlinearScoreResponse.model_validate(response)
    errors = sorted(Draft202012Validator(scoring_contract()["nonlinear_response"]).iter_errors(response), key=str)
    assert errors == [], [e.message for e in errors[:5]]
    return response


def _score(db, req, **kwargs):
    return _contract_checked(nws.score_request(db, req, **kwargs))


def _refused(db, req, code):
    with pytest.raises(ws.ScoreRefused) as refused:
        nws.score_request(db, req)
    db.rollback()
    assert refused.value.code == code, refused.value.message
    return refused.value


def _count_calls(db, bundle):
    from src.models.wsp import WspScoreCall

    db.expire_all()
    return db.query(WspScoreCall).filter(WspScoreCall.bundle_id == bundle.id).count()


def _call(db, call_id):
    from src.models.wsp import WspScoreCall

    db.expire_all()
    return db.query(WspScoreCall).filter(WspScoreCall.id == call_id).one()


def _function(bundle):
    from src.services.wsp_bundle import function_block

    _, function = function_block(bundle.manifest)
    return function, {k: v for k, v in function["params"].items() if v is not None}


def _head(bundle, arrays):
    function, _ = _function(bundle)
    return ws.to_head(arrays, int(function["layer"]), bundle.manifest)


def _direct(db, bundle, head):
    """The head's own float32 scores on every set's rows (`_aggregate_rows_many` with the head alone)."""
    from src.services.probe_monitor_run import _aggregate_rows_many

    function, params = _function(bundle)
    return {one.name: (one, ws._f32(_aggregate_rows_many([head], function["rule"], params, one.rows)[0]))
            for one in ws.load_sets(db, bundle)}


def _expected_bar(db, bundle, head):
    """The probe kind's bar for `head`, cut by its own helpers on the manifest's basis (calibration or practice)."""
    from src.services.probe_monitor_run import _aggregate_rows_many
    from src.services.wsp_bundle import bar_target_fpr

    function, params = _function(bundle)
    target = bar_target_fpr(db, bundle)
    calibration = ws.bar_rows(db, bundle, ws.load_sets(db, bundle))
    if calibration is not None:
        scores = ws._f32(_aggregate_rows_many([head], function["rule"], params, calibration.rows)[0])
        return ws.cut_calibration_bar(scores, calibration, target)
    return ws.cut_practice_bar(head, ws.practice_validation_negatives(bundle), function["rule"], params, target)


def _dumped(req):
    return [h.model_dump(mode="json", exclude_none=True) for h in req.heads]


# ── the full first call (4.3, 4.7) ────────────────────────────────────────────


def test_a_full_call_scores_every_head_as_the_head_scores_itself(pipeline_db, bundle, empty_budget):
    req, manifest, edited = candidate_call(bundle)
    before = _count_calls(pipeline_db, bundle)
    response = _score(pipeline_db, req)
    labels = [h.label for h in req.heads]
    assert response["kind"] == "miworkbench.nonlinear-wsp-score-result/v1" and response["bundle_kind"] == "mlp_probe"
    assert response["bundle_sha256"] == bundle.bundle_sha256 and response["device"] == "cpu"
    assert response["function"]["architecture"] == "mlp"
    assert response["function"]["widths"] == [int(w) for w in _function(bundle)[0]["widths"]]
    heads = {"parent": _head(bundle, ws._parent_arrays(bundle)), "candidate": _head(bundle, nws._arrays(edited))}
    direct = {label: _direct(pipeline_db, bundle, head) for label, head in heads.items()}
    bars = {label: _expected_bar(pipeline_db, bundle, head) for label, head in heads.items()}
    # 4.7: the parent's bar is the one the bundle states the scorer cuts (`scorer_parent_bar`, via `function_block`).
    assert bars["parent"] == ws.scorer_parent_bar(pipeline_db, bundle)["scorer"]
    scored_sets = 0
    for entry in response["sets"]:
        assert list(entry["bars"]) == labels
        for label in heads:
            assert entry["bars"][label] == bars[label], (entry["name"], label)
        if entry["role"] == "calibration":
            continue
        scored_sets += 1
        truth = np.asarray(entry["labels"], dtype=np.int8)
        for label in heads:
            one, scores = direct[label][entry["name"]]
            keep = one.truncated == 0
            assert ws._f32(entry["scores"][label]).tobytes() == scores[keep].tobytes(), (entry["name"], label)
            assert entry["metrics"][label] == ws.metrics_of(scores[keep], truth, bars[label]["threshold"])
    assert scored_sets >= 1
    assert _count_calls(pipeline_db, bundle) == before + 1
    call = _call(pipeline_db, response["call_id"])
    assert call.labels == labels and call.arithmetic["device"] == "cpu" and call.status == "scored"
    assert call.patch_sha256 == manifest["patch_sha256"] and call.miforge_run_id == "wsr_test"
    from src.services.wsp_digests import head_tensors_sha256

    assert call.candidate_tensors_sha256 == head_tensors_sha256(nws._arrays(edited))
    assert [h["label"] for h in call.heads] == ["candidate", "control"]
    assert call.candidate_scores_sha256 == ws.candidate_scores_sha256(response["sets"])


def test_the_answer_carries_no_activation_and_no_text(pipeline_db, bundle, empty_budget):
    """4.6: every key set of the answer is pinned (a new field fails here first)."""
    response = _score(pipeline_db, candidate_call(bundle)[0])
    assert set(response) == {"kind", "bundle_kind", "bundle_sha256", "heldout_ref_sha256", "function", "device", "sets",
                             "scored_at", "call_id"}
    assert set(response["function"]) == {"rule", "params", "layer", "scope", "skip_template_prefix", "architecture",
                                          "activation", "widths", "norm", "norm_eps"}
    scored = {"name", "view_id", "role", "row_ids_sha256", "scored_row_ids_sha256", "rows", "excluded", "bars",
              "labels", "scores", "metrics"}
    for entry in response["sets"]:
        assert set(entry) - {"groups"} == (scored - {"labels", "scores", "metrics"}
                                           if entry["role"] == "calibration" else scored)
        assert set(entry["excluded"]) == {"truncated", "truncated_fired"}
        for bar in entry["bars"].values():
            assert set(bar) == {"threshold", "source", "n_negatives", "realised_fpr", "target_fpr"}
        for metric in entry.get("metrics", {}).values():
            assert set(metric) == {"auroc", "recall_at_bar", "false_alarms_at_bar", "negatives", "positives"}
        for scores in entry.get("scores", {}).values():
            assert all(isinstance(v, float) for v in scores)


# ── the split run's later call, and what each head must carry (4.3) ───────────


def test_a_continuation_call_of_parent_and_controls_is_scored(pipeline_db, bundle, empty_budget):
    a, a_npz, _ = mlp_patch(bundle, entries=[2])
    b, b_npz, _ = mlp_patch(bundle, entries=[3])
    req = request(bundle, [{"label": "parent"}, {"label": "control:1", "patch": patch_body(a, a_npz)},
                           {"label": "control:2", "patch": patch_body(b, b_npz)}], patch_sha256_="1" * 64)
    response = _score(pipeline_db, req)
    assert list(response["sets"][0]["bars"]) == ["parent", "control:1", "control:2"]


def test_a_candidate_call_names_every_fitted_baseline(pipeline_db, bundle):
    req, _, _ = candidate_call(bundle)
    dropped = f"baseline:{bundle.manifest['baselines_available'][0]}"
    refusal = _refused(pipeline_db, request(bundle, [h for h in _dumped(req) if h["label"] != dropped],
                                            patch_sha256_=req.run_ref.patch_sha256), "baseline_not_available")
    assert dropped in refusal.message


def test_miforges_split_at_a_cap_of_eight_is_scored(pipeline_db, bundle, empty_budget):
    """miForge 034-B review R3: at a per-call cap of 8, `split_request` sends parent, candidate, control and five of an
    MLP's six baselines first (a FULL call), and the sixth in a continuation call (parent plus that baseline, no
    candidate). Both are scored; a candidate call short of a baseline that is NOT full is still refused."""
    from src.core import runtime_settings

    runtime_settings.apply({**GATE, "wsp_score_max_heads": 8})
    req, _, _ = candidate_call(bundle)
    heads = _dumped(req)
    assert len(heads) == 9 and heads[-1]["label"].startswith("baseline:"), [h["label"] for h in heads]
    first = _score(pipeline_db, request(bundle, heads[:8], patch_sha256_=req.run_ref.patch_sha256))
    assert list(first["sets"][0]["bars"]) == [h["label"] for h in heads[:8]]
    later = _score(pipeline_db, request(bundle, [{"label": "parent"}, heads[-1]], patch_sha256_=req.run_ref.patch_sha256))
    assert list(later["sets"][0]["bars"]) == ["parent", heads[-1]["label"]]
    runtime_settings.apply({**GATE, "wsp_score_max_heads": 9})
    _refused(pipeline_db, request(bundle, heads[:8], patch_sha256_=req.run_ref.patch_sha256), "baseline_not_available")


def test_heads_carry_what_they_must(pipeline_db, bundle):
    manifest, npz, _ = mlp_patch(bundle, entries=[0])
    _refused(pipeline_db, request(bundle, [{"label": "parent", "patch": patch_body(manifest, npz)}]),
             "parent_tensors_not_accepted")
    _refused(pipeline_db, request(bundle, [{"label": "parent"}, {"label": "control:3"}]), "head_tensors_required")


def test_the_heads_cap_is_the_smaller_of_sixteen_and_the_setting(pipeline_db, bundle):
    from src.core import runtime_settings

    runtime_settings.apply({**GATE, "wsp_score_max_heads": 2})
    a, a_npz, _ = mlp_patch(bundle, entries=[2])
    b, b_npz, _ = mlp_patch(bundle, entries=[3])
    _refused(pipeline_db, request(bundle, [{"label": "parent"}, {"label": "control:1", "patch": patch_body(a, a_npz)},
                                           {"label": "control:2", "patch": patch_body(b, b_npz)}]), "too_many_heads")


# ── the run binding (4.3; FTDD §5.2) ──────────────────────────────────────────


def _rebuilt_call(bundle):
    """A candidate as miForge rebuilds it against the bundle (another `created_at`): the stored patch's tensors under
    another digest. Returns `(stored manifest, edit.npz, request)`; the run registers the STORED patch."""
    stored, npz, _ = mlp_patch(bundle, entries=[0])
    sent = redated(stored, "2026-12-28T05:00:00Z")
    assert sent["patch_sha256"] != stored["patch_sha256"]
    control, control_npz, _ = mlp_patch(bundle, entries=[5], delta=-0.25)
    heads = [{"label": "parent"}, {"label": "candidate", "patch": patch_body(sent, npz)},
             {"label": "control", "patch": patch_body(control, control_npz)}, *baselines_of(bundle)]
    return stored, npz, request(bundle, heads, run_id="wsr_bound", patch_sha256_=stored["patch_sha256"])


def _forge(monkeypatch, stored, *, candidate_id="wspc_0000000000aa", run_patch=None):
    from tests.support.wsp_forge import FakeForge

    forge = FakeForge().install(monkeypatch)
    forge.runs["wsr_bound"] = {"row": {}, "document": {"run_id": "wsr_bound", "candidate_id": candidate_id,
                                                       "patch_sha256": run_patch or stored["patch_sha256"]}}
    forge.patch_json = json.dumps(stored).encode()
    return forge


def test_a_locally_bound_candidate_asks_miforge_nothing(pipeline_db, bundle, empty_budget, monkeypatch):
    from tests.support.wsp_forge import FakeForge

    forge = FakeForge().install(monkeypatch)
    _score(pipeline_db, candidate_call(bundle)[0])
    assert forge.requests == []


def test_a_rebuilt_candidate_is_bound_through_miforge(pipeline_db, bundle, empty_budget, monkeypatch):
    stored, _, req = _rebuilt_call(bundle)
    forge = _forge(monkeypatch, stored)
    response = _score(pipeline_db, req)
    assert [(r.method, r.url.path) for r in forge.requests] == [
        ("GET", "/api/v1/wsp/runs/wsr_bound"), ("GET", "/api/v1/wsp/candidates/wspc_0000000000aa/patch/patch.json")]
    assert _call(pipeline_db, response["call_id"]).patch_sha256 == stored["patch_sha256"]


@pytest.mark.parametrize("case", ["stored_patch_edits_another_value", "run_registers_another_patch", "miforge_unset",
                                  "null_registered_patch", "patch_ref_names_another_candidate",
                                  "miforge_holds_no_such_run"])
def test_an_unbound_candidate_is_refused_and_records_nothing(pipeline_db, bundle, empty_budget, monkeypatch, case):
    stored, npz, req = _rebuilt_call(bundle)
    heads = _dumped(req)
    patch_sha = stored["patch_sha256"]
    if case == "stored_patch_edits_another_value":
        stored = mlp_patch(bundle, entries=[0], delta=0.5)[0]   # the run's patch moves the entry by 0.5, not 0.25
        patch_sha = stored["patch_sha256"]
        _forge(monkeypatch, stored)
    elif case == "run_registers_another_patch":
        _forge(monkeypatch, stored, run_patch="e" * 64)
    elif case == "miforge_unset":
        from src.services import miforge_wsp_client as mc

        monkeypatch.setattr(mc, "base_url", lambda: "")
    elif case == "null_registered_patch":
        _forge(monkeypatch, stored)
        patch_sha = None
    elif case == "patch_ref_names_another_candidate":
        forge = _forge(monkeypatch, stored)
        forge.edit_npz = npz
        candidate = next(h for h in heads if h["label"] == "candidate")
        candidate["patch"] = {"manifest": candidate["patch"]["manifest"],
                              "patch_ref": {"candidate_id": "wspc_0000000000bb",
                                            "patch_sha256": hashlib.sha256(npz).hexdigest()}}
    else:
        from tests.support.wsp_forge import FakeForge

        FakeForge().install(monkeypatch)
    before = _count_calls(pipeline_db, bundle)
    _refused(pipeline_db, request(bundle, heads, run_id="wsr_bound", patch_sha256_=patch_sha),
             "candidate_not_the_registered_patch")
    assert _count_calls(pipeline_db, bundle) == before


# ── the clamp (4.4) and the budget (4.5) ──────────────────────────────────────


def test_a_patch_touching_normalisation_is_refused(pipeline_db, bundle):
    for tensor in ("mean", "std"):
        manifest, npz, _ = mlp_patch(bundle, entries=[0], tensor=tensor)
        heads = [{"label": "parent"}, {"label": "control", "patch": patch_body(manifest, npz)}]
        refusal = _refused(pipeline_db, request(bundle, heads), "candidate_outside_patch_limits")
        assert tensor in refusal.message


def test_a_patch_over_the_entry_limit_is_refused(pipeline_db, bundle, empty_budget):
    wide, wide_npz, _ = mlp_patch(bundle, entries=[0, 1, 2])
    heads = [{"label": "parent"}, {"label": "control", "patch": patch_body(wide, wide_npz)}]
    _refused(pipeline_db, request(bundle, heads, max_changed_entries=2), "candidate_outside_patch_limits")
    _score(pipeline_db, request(bundle, heads, max_changed_entries=3))   # at the limit: scored


def test_nonlinear_heads_count_against_the_budget(pipeline_db, bundle, empty_budget):
    from src.core import runtime_settings

    runtime_settings.apply({**GATE, "wsp_score_max_heads_per_set": 2})
    a, a_npz, _ = mlp_patch(bundle, entries=[10])
    b, b_npz, _ = mlp_patch(bundle, entries=[11])
    c, c_npz, _ = mlp_patch(bundle, entries=[12])
    two = [{"label": "parent"}, {"label": "control:1", "patch": patch_body(a, a_npz)},
           {"label": "control:2", "patch": patch_body(b, b_npz)}]
    _score(pipeline_db, request(bundle, two))
    _score(pipeline_db, request(bundle, two))   # the same two heads again cost nothing
    refusal = _refused(pipeline_db, request(bundle, [{"label": "parent"},
                                                     {"label": "control:3", "patch": patch_body(c, c_npz)}]),
                       "heldout_set_head_budget_exhausted")
    assert refusal.status == 409


def test_a_nonlinear_call_reads_its_own_lower_budget(pipeline_db, bundle, empty_budget):
    """071 D071-3: with the general budget wide open, the nonlinear budget alone refuses the third head."""
    from src.core import runtime_settings

    runtime_settings.apply({**GATE, "wsp_score_max_heads_per_set": 4096, "wsp_score_max_heads_per_set_nonlinear": 2})
    a, a_npz, _ = mlp_patch(bundle, entries=[20])
    b, b_npz, _ = mlp_patch(bundle, entries=[21])
    c, c_npz, _ = mlp_patch(bundle, entries=[22])
    _score(pipeline_db, request(bundle, [{"label": "parent"}, {"label": "control:1", "patch": patch_body(a, a_npz)},
                                         {"label": "control:2", "patch": patch_body(b, b_npz)}]))
    refusal = _refused(pipeline_db, request(bundle, [{"label": "parent"},
                                                     {"label": "control:3", "patch": patch_body(c, c_npz)}]),
                       "heldout_set_head_budget_exhausted")
    assert refusal.status == 409
    assert "wsp_score_max_heads_per_set_nonlinear" in refusal.message


def test_the_nonlinear_budget_defaults_to_128_and_never_exceeds_the_general_one():
    from src.core import runtime_settings
    from src.core.config import Settings
    from src.services import nonlinear_wsp_score as nws

    assert Settings.model_fields["wsp_score_max_heads_per_set_nonlinear"].default == 128
    runtime_settings.apply({})
    assert nws.nonlinear_heads_per_set() == 128
    runtime_settings.apply({"wsp_score_max_heads_per_set": 64, "wsp_score_max_heads_per_set_nonlinear": 4096})
    assert nws.nonlinear_heads_per_set() == 64


# ── the bundle, its kind and its gate (1.4) ───────────────────────────────────


def test_the_gate_off_refuses_naming_the_setting(pipeline_db, bundle):
    from src.core import runtime_settings

    runtime_settings.apply({"wsp_mlp_enabled": False})
    refusal = _refused(pipeline_db, candidate_call(bundle)[0], "wsp_phase_not_enabled")
    assert refusal.status == 409 and refusal.extra == {"setting": "wsp_mlp_enabled"}
    assert refusal.detail()["setting"] == "wsp_mlp_enabled"


def test_kind_mismatches_are_unsupported(pipeline_db, bundle):
    from src.schemas.wsp_scoring import NonlinearScoreRequest, WspScoreRequest

    req, _, _ = candidate_call(bundle)
    wrong = req.model_dump(mode="json", exclude_none=True)
    wrong["bundle_kind"] = "barrier_probe"
    wrong["heads"] = [h for h in wrong["heads"] if not h["label"].startswith("baseline:")]
    _refused(pipeline_db, NonlinearScoreRequest.model_validate(wrong), "bundle_kind_unsupported")
    linear = WspScoreRequest.model_validate({
        "kind": "miworkbench.wsp-score-request/v1", "bundle_id": bundle.id, "bundle_sha256": bundle.bundle_sha256,
        "run_ref": wrong["run_ref"], "heldout_ref": wrong["heldout_ref"], "heads": [{"label": "parent"}]})
    with pytest.raises(ws.ScoreRefused) as refused:
        ws.score(pipeline_db, linear)
    pipeline_db.rollback()
    assert refused.value.code == "bundle_kind_unsupported" and "nonlinear" in refused.value.message


@pytest.mark.parametrize("change", ["subset", "another_digest"])
def test_a_heldout_ref_that_is_not_the_bundles_is_refused_and_records_nothing(pipeline_db, bundle, change):
    """071 review R1 (mutation R3 survived: the equality check could be deleted with every test green). A call scores
    exactly the bundle's held-out sets: a subset, or a set under another row digest, is `heldout_ref_mismatch`
    before anything is scored or recorded (the answer's `heldout_ref_sha256` would otherwise name sets it never
    read)."""
    from src.schemas.wsp_scoring import NonlinearScoreRequest

    req, _, _ = candidate_call(bundle)
    body = req.model_dump(mode="json", exclude_none=True)
    sets = body["heldout_ref"]["sets"]
    assert len(sets) >= 2, "the fixture bundle holds several held-out sets"
    if change == "subset":
        body["heldout_ref"]["sets"] = sets[:-1]
        body["primary_sets"] = [s for s in body["primary_sets"] if s in {x["name"] for x in sets[:-1]}]
    else:
        sets[-1]["row_ids_sha256"] = "0" * 64
    before = _count_calls(pipeline_db, bundle)
    _refused(pipeline_db, NonlinearScoreRequest.model_validate(body), "heldout_ref_mismatch")
    assert _count_calls(pipeline_db, bundle) == before


# ── identical_to_parent (3.4, the scorer's half) ──────────────────────────────


def test_identical_to_parent_reads_a_baseline_equal_to_the_parent(pipeline_db, bundle, empty_budget, monkeypatch):
    """A stored baseline whose head IS the parent (a refit that reproduced it) reads true; one that is not reads
    false; the opt-in flag off leaves the field out."""
    from src.models.wsp import WspBaseline

    rows = {b.kind: b for b in pipeline_db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id).all()}
    weighted = [k for k in bundle.manifest["baselines_available"] if rows[k].weights_path]
    assert len(weighted) >= 2, weighted
    as_parent, other = weighted[0], weighted[1]
    real = nws.baseline_head

    def stored(row, layer, manifest):
        if row.kind == as_parent:
            return ws.to_head(ws._parent_arrays(bundle), layer, manifest)
        return real(row, layer, manifest)

    monkeypatch.setattr(nws, "baseline_head", stored)
    response = _score(pipeline_db, candidate_call(bundle, report_identical_to_parent=True)[0])
    for entry in response["sets"]:
        if entry["role"] == "calibration":
            continue
        same = entry["identical_to_parent"]
        assert set(same) == {f"baseline:{k}" for k in bundle.manifest["baselines_available"]}
        assert same[f"baseline:{as_parent}"] is True and same[f"baseline:{other}"] is False
    plain = _score(pipeline_db, candidate_call(bundle)[0])
    assert all("identical_to_parent" not in entry for entry in plain["sets"])


# ── placement (4.9, FR-071.7a) and the patch transport ────────────────────────


def _cards(*free):
    from src.services.gpu_placement import GpuCard

    return [GpuCard(index=i, uuid=f"GPU-{i:08d}-aaaa-bbbb-cccc-000000000000", name="card", total_mb=24576, free_mb=f)
            for i, f in enumerate(free)]


@pytest.fixture
def inventory(monkeypatch):
    """A fake 1+n inventory; the chosen card's torch device is this CPU (no CUDA here), its UUID recorded."""
    import secrets

    import torch

    from src.services import gpu_placement

    # Its own miForge run per test: a call of the same run within the hour keeps its placement (`prior_device`), so
    # an earlier test's CPU call would otherwise hold this test's (D31).
    state = SimpleNamespace(cards=[], chosen=[], run=f"wsr_{secrets.token_hex(6)}")
    monkeypatch.setattr(gpu_placement, "list_cards", lambda: list(state.cards))
    monkeypatch.setattr(gpu_placement, "torch_device",
                        lambda card: state.chosen.append(card.uuid) or torch.device("cpu"))
    return state


def test_the_call_scores_on_the_most_free_card_that_fits(pipeline_db, bundle, empty_budget, inventory):
    inventory.cards = _cards(9000, 3000, 20000)
    response = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    want = inventory.cards[2].uuid
    assert response["device"] == want and inventory.chosen == [want]
    assert _call(pipeline_db, response["call_id"]).arithmetic["device"] == want


def test_no_card_that_fits_scores_on_the_cpu(pipeline_db, bundle, empty_budget, inventory):
    inventory.cards = _cards(10, 20, 5)
    response = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert response["device"] == "cpu" and inventory.chosen == []
    assert _call(pipeline_db, response["call_id"]).arithmetic["device"] == "cpu"


# ── one evaluation, one device (D31, 2026-12-29) ──────────────────────────────


def test_an_evaluations_later_call_goes_to_the_card_its_first_call_used(pipeline_db, bundle, empty_budget, inventory):
    """D31: miForge's split calls of one evaluation landed on a card and then the CPU, and the parent's float32 scores
    differed. A later call of the same run, patch and heldout_ref goes where the first went while that card holds it,
    even when another card now has more room."""
    inventory.cards = _cards(20000, 9000)
    first = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert first["device"] == inventory.cards[0].uuid
    inventory.cards = _cards(12000, 23000)
    later = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert later["device"] == inventory.cards[0].uuid
    assert inventory.chosen == [inventory.cards[0].uuid] * 2
    assert _call(pipeline_db, later["call_id"]).arithmetic["device"] == inventory.cards[0].uuid


def test_an_evaluation_that_began_on_the_cpu_stays_on_the_cpu(pipeline_db, bundle, empty_budget, inventory):
    inventory.cards = _cards(10, 20)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == "cpu"
    inventory.cards = _cards(20000, 20000)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == "cpu"
    assert inventory.chosen == []


def test_another_runs_call_is_placed_afresh(pipeline_db, bundle, empty_budget, inventory):
    inventory.cards = _cards(10, 20)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == "cpu"
    inventory.cards = _cards(9000, 20000)
    other = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run + "_other")[0])
    assert other["device"] == inventory.cards[1].uuid


def test_another_patch_of_the_same_run_is_placed_afresh(pipeline_db, bundle, empty_budget, inventory):
    inventory.cards = _cards(10, 20)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == "cpu"
    inventory.cards = _cards(9000, 20000)
    other = _score(pipeline_db, candidate_call(bundle, entries=(2,), run_id=inventory.run)[0])
    assert other["device"] == inventory.cards[1].uuid


def test_a_card_that_no_longer_holds_the_call_is_left_for_the_placement(pipeline_db, bundle, empty_budget, inventory):
    """A full card never stalls the evaluation: the call is placed as any other (miForge's merge tolerates the drift)."""
    inventory.cards = _cards(20000, 9000)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == inventory.cards[0].uuid
    inventory.cards = _cards(5, 9000)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == inventory.cards[1].uuid


def test_an_old_call_does_not_hold_the_placement(pipeline_db, bundle, empty_budget, inventory, monkeypatch):
    inventory.cards = _cards(10, 20)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == "cpu"
    monkeypatch.setattr(nws, "STICKY_PLACEMENT_S", 0.0)
    inventory.cards = _cards(9000, 20000)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == inventory.cards[1].uuid


# ── the CUDA cache is released after every call (D31 rescore, 2026-12-29) ────


@pytest.fixture
def released(monkeypatch):
    """CUDA counted as initialised here, and every `empty_cache_on_cards` call recorded."""
    import torch

    from src.services import gpu_placement

    calls = []
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(gpu_placement, "empty_cache_on_cards", lambda uuids: calls.append(list(uuids)))
    return calls


def test_a_scored_call_releases_the_cache_on_every_card(pipeline_db, bundle, empty_budget, inventory, released):
    """The D31 rescore's first call scored on the 3090 and the API kept ~3.5 GB cached; the card then read as full and
    the next four calls went to the CPU. Each call now hands its cache back, on every card the process sees."""
    inventory.cards = _cards(20000, 9000)
    assert _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])["device"] == inventory.cards[0].uuid
    assert released == [[c.uuid for c in inventory.cards]]


def test_a_refused_call_releases_the_cache_too(pipeline_db, bundle, empty_budget, inventory, released, monkeypatch):
    inventory.cards = _cards(20000)

    def refuse(*_a, **_k):
        raise ws.ScoreRefused("bundle_not_found", "test")

    monkeypatch.setattr(nws, "_score_request", refuse)
    with pytest.raises(ws.ScoreRefused):
        nws.score_request(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert released == [[inventory.cards[0].uuid]]


def test_a_process_without_cuda_releases_nothing(pipeline_db, bundle, empty_budget, inventory, released, monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    inventory.cards = _cards(20000)
    _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert released == []


def test_a_failed_release_does_not_fail_the_recorded_call(pipeline_db, bundle, empty_budget, inventory, monkeypatch):
    import torch

    from src.services import gpu_placement

    def broken(_uuids):
        raise RuntimeError("driver said no")

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(gpu_placement, "empty_cache_on_cards", broken)
    inventory.cards = _cards(20000)
    response = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert _call(pipeline_db, response["call_id"]).status == "scored"


# ── a call that outgrows its card (2026-12-31, live `wspc_89026def39f6`) ─────


def _out_of_memory():
    import torch

    return torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 504.00 MiB.")


def test_a_card_that_runs_out_starts_the_call_again_on_the_cpu(pipeline_db, bundle, empty_budget, inventory, released,
                                                               monkeypatch):
    """Live: the scorer ran out of memory on the 3090, answered a bare 500 and kept 6 GB of the card, because the
    release ran while the exception still held the call's frames. Now the failed attempt's tensors are gone before the
    cache is released, the call is scored on the CPU and recorded once."""
    import gc
    import weakref

    import torch

    from src.services import gpu_placement, probe_monitor_run

    inventory.cards = _cards(20000)
    held, free_at_release = [], []
    real = probe_monitor_run._aggregate_rows_many

    def runs_out(heads, *args, **kwargs):
        if kwargs.get("device") is None:
            return real(heads, *args, **kwargs)
        workspace = torch.zeros(8)
        held.append(weakref.ref(workspace))
        raise _out_of_memory()

    monkeypatch.setattr(probe_monitor_run, "_aggregate_rows_many", runs_out)
    gc.disable()   # a reference cycle must not be what frees it
    try:
        monkeypatch.setattr(gpu_placement, "empty_cache_on_cards",
                            lambda uuids: free_at_release.append(all(r() is None for r in held)))
        before = _count_calls(pipeline_db, bundle)
        response = _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    finally:
        gc.enable()
    assert len(held) == 1 and response["device"] == "cpu"
    assert free_at_release == [True, True]   # before the second attempt, and after it
    assert _count_calls(pipeline_db, bundle) == before + 1


def test_any_other_failure_drops_its_tensors_and_is_raised(pipeline_db, bundle, empty_budget, inventory, released,
                                                           monkeypatch):
    import weakref

    import torch

    from src.services import gpu_placement, probe_monitor_run

    inventory.cards = _cards(20000)
    held, free_at_release = [], []

    def breaks(*_a, **_k):
        workspace = torch.zeros(8)
        held.append(weakref.ref(workspace))
        raise RuntimeError("not the card's memory")

    monkeypatch.setattr(probe_monitor_run, "_aggregate_rows_many", breaks)
    monkeypatch.setattr(gpu_placement, "empty_cache_on_cards",
                        lambda uuids: free_at_release.append(all(r() is None for r in held)))
    with pytest.raises(RuntimeError, match="not the card's memory"):
        nws.score_request(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert len(held) == 1 and free_at_release == [True]


def test_the_plan_counts_every_head_the_call_scores(pipeline_db, bundle, empty_budget, inventory, monkeypatch):
    """The fitted baselines' heads sit on the card too (a `barrier_refit` is as large as the candidate)."""
    from src.services import probe_monitor_run

    inventory.cards = _cards(20000)
    planned, scored = [], []
    real_need, real_many = nws.required_mb, probe_monitor_run._aggregate_rows_many
    monkeypatch.setattr(nws, "required_mb", lambda heads, *a: planned.append(len(heads)) or real_need(heads, *a))
    monkeypatch.setattr(probe_monitor_run, "_aggregate_rows_many",
                        lambda heads, *a, **k: scored.append(len(heads)) or real_many(heads, *a, **k))
    _score(pipeline_db, candidate_call(bundle, run_id=inventory.run)[0])
    assert planned == [max(scored)]


@pytest.mark.parametrize("width_of", [0.5, 2.0], ids=["narrow", "wide"])
def test_the_plan_covers_what_a_pass_holds(width_of, monkeypatch):
    """`slot_words` against the real pass: the live bytes of every tensor it makes, at their peak, for a barrier scored
    beside a linear baseline. The host's own float16 copy is counted by the tracker and not by the plan."""
    import weakref

    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves

    from src.ml.barrier import BarrierHead
    from src.ml.mlp_head import MlpHead
    from src.ml.probe_monitor_model import ProbeHead
    from src.services import probe_monitor_trainer
    from src.services.probe_monitor_run import _aggregate_rows_many

    class Live(TorchDispatchMode):
        live = peak = 0

        def __init__(self):
            super().__init__()
            self.seen = set()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for leaf in tree_leaves(out):
                if isinstance(leaf, torch.Tensor) and leaf.untyped_storage()._cdata not in self.seen:
                    storage = leaf.untyped_storage()
                    self.seen.add(storage._cdata)
                    self.live += storage.nbytes()
                    self.peak = max(self.peak, self.live)
                    weakref.finalize(storage, self._gone, storage._cdata, storage.nbytes())
            return out

        def _gone(self, key, size):
            self.seen.discard(key)
            self.live -= size

    class Card(str):   # torch reads it as "cpu"; the pass reads `.type` and takes the card path
        type = "cuda"

    d, width, tokens = 256, int(256 * width_of), 64 * 64
    monkeypatch.setattr(probe_monitor_trainer, "slots_for", lambda *_a, **_k: tokens)

    def sub():
        dims = [d, width, 1]
        layers = tuple((torch.randn(b, a), torch.randn(b)) for a, b in zip(dims, dims[1:]))
        return MlpHead(layers, "gelu", ((torch.ones(width), torch.zeros(width)),))

    barrier = BarrierHead((sub(), sub()), mean=torch.zeros(d), std=torch.ones(d))
    linear = ProbeHead(weight=torch.randn(d), bias=torch.tensor(0.0), mean=torch.zeros(d), std=torch.ones(d))
    rows = [np.random.default_rng(i).standard_normal((64, d)).astype(np.float16) for i in range(64)]
    with Live() as seen:
        _aggregate_rows_many([barrier, linear], "max", {}, rows, device=Card("cpu"), per_barrier={})
    on_card = seen.peak - 2 * tokens * d
    plan = tokens * nws.slot_words(d, [width]) * 4
    assert on_card <= plan <= 1.5 * on_card, (on_card / (tokens * d * 4), plan / (tokens * d * 4))


def test_a_patch_ref_head_scores_as_the_same_patch_inline(pipeline_db, bundle, empty_budget, monkeypatch):
    from tests.support.wsp_forge import FakeForge

    req, manifest, _ = candidate_call(bundle)
    inline = _score(pipeline_db, req)
    heads = _dumped(req)
    candidate = next(h for h in heads if h["label"] == "candidate")
    npz = base64.b64decode(candidate["patch"]["edit_npz_b64"])
    forge = FakeForge().install(monkeypatch)
    forge.edit_npz = npz
    candidate["patch"] = {"manifest": manifest, "patch_ref": {"candidate_id": "wspc_0000000000aa",
                                                             "patch_sha256": hashlib.sha256(npz).hexdigest()}}
    by_ref = _score(pipeline_db, request(bundle, heads, patch_sha256_=manifest["patch_sha256"]))
    for a, b in zip(inline["sets"], by_ref["sets"], strict=True):
        assert a.get("scores") == b.get("scores") and a["bars"] == b["bars"]
    assert [r.url.path for r in forge.requests] == ["/api/v1/wsp/candidates/wspc_0000000000aa/patch/edit.npz"]


def test_the_device_path_moves_every_tensor(bundle):
    """`on_device` reaches every tensor of an MLP head (nested tuples), so a card path never mixes devices."""
    import torch

    moved = nws.on_device(_head(bundle, ws._parent_arrays(bundle)), torch.device("meta"))
    tensors = [moved.mean, moved.std, *[t for pair in moved.layers for t in pair]]
    assert len(tensors) >= 4 and all(t.device.type == "meta" for t in tensors)


def test_the_device_path_reaches_the_scoring_call(pipeline_db, bundle, empty_budget, inventory, monkeypatch):
    """FR-071.7a's wiring, on a host without CUDA: with a card chosen, every head the call scores has been through
    `on_device`, and every `_aggregate_rows_many` call (the sets and any practice bar) is handed the chosen device. The
    card arithmetic itself runs only where a GPU is visible (the CUDA test below; the live acceptance, 9.5). Controls:
    drop the `on_device` line, or the `device=` argument → red."""
    import torch

    from src.services import probe_monitor_run

    inventory.cards = _cards(20000)
    moved, calls = set(), []
    real_on, real_many = nws.on_device, probe_monitor_run._aggregate_rows_many

    def spy_on(value, device):
        out = real_on(value, device)
        if device is not None:
            moved.add(id(out))
        return out

    def spy_many(heads, *args, **kwargs):
        calls.append(([id(h) for h in heads], kwargs.get("device")))
        return real_many(heads, *args, **kwargs)

    monkeypatch.setattr(nws, "on_device", spy_on)
    monkeypatch.setattr(probe_monitor_run, "_aggregate_rows_many", spy_many)
    req = candidate_call(bundle, run_id=inventory.run)[0]
    response = _score(pipeline_db, req)
    assert response["device"] == inventory.cards[0].uuid
    assert len(calls) >= len(response["sets"])
    for ids, device in calls:
        assert device == torch.device("cpu") and set(ids) <= moved


@pytest.mark.skipif(not __import__("torch").cuda.is_available(), reason="no CUDA device on this host: the card "
                    "arithmetic path runs only where a GPU is visible (the live acceptance, FTASKS 9.5)")
def test_scores_on_a_card_match_the_cpu_within_float32(bundle, pipeline_db):
    import torch

    from src.services.probe_monitor_run import _aggregate_rows_many

    function, params = _function(bundle)
    head = _head(bundle, ws._parent_arrays(bundle))
    one = next(s for s in ws.load_sets(pipeline_db, bundle) if s.capture.role != "calibration")
    cpu = ws._f32(_aggregate_rows_many([head], function["rule"], params, one.rows)[0])
    device = torch.device("cuda", 0)
    card = ws._f32(_aggregate_rows_many([nws.on_device(head, device)], function["rule"], params, one.rows,
                                        device=device)[0])
    assert np.allclose(cpu, card, rtol=1e-5, atol=1e-6)


# ── the shared MLP cases (4.8, FR-071.20) ─────────────────────────────────────

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "mlp-probe-cases.json").read_text())


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["name"] for c in CASES["cases"]])
def test_scorer_reproduces_shared_cases(case):
    """Each case through the scorer's path (`head_from_tensors` + `_aggregate_rows_many`, float32): the case's float64
    reference within float32 tolerance, and the head's float32 score the same bits whether it is scored alone or
    beside another head (the scorer scores parent, candidate, controls and baselines in one pass; P23 re-scores one)."""
    import torch

    from src.ml.probe_architectures import head_from_tensors
    from src.services.probe_monitor_run import _aggregate_rows_many

    tensors = {k: torch.tensor(v, dtype=torch.float32) for k, v in case["tensors"].items()}
    head = head_from_tensors("mlp", case["params"], tensors, None)
    other = head_from_tensors("mlp", case["params"], {**tensors, "layers.0.weight": tensors["layers.0.weight"] * 0.5},
                              None)
    rows = [np.asarray(case["activations"], dtype=np.float32)]
    alone = ws._f32(_aggregate_rows_many([head], case["rule"], case["rule_params"], rows)[0])
    beside = ws._f32(_aggregate_rows_many([other, head], case["rule"], case["rule_params"], rows)[1])
    assert alone.tobytes() == beside.tobytes(), case["name"]
    assert np.isclose(float(alone[0]), case["expected_row_score"], rtol=1e-5, atol=1e-5), (case["name"], alone)
