"""051-B task 3.1 (FR-051.8 to FR-051.10; FTID 3.6): the handoff builder, on CPU with a small fake model.

The fake differs where it matters: concept and control tokens have distinct rows, the per-layer lens matrices differ,
the residual depends on the token AND the layer, and the calibration says `max` (so a builder that chose `mean` itself
is caught). Expected test-vector values are recomputed here in float64 from the definition's TEXT, not through the
registry kernel the builder uses.

Controls (`0xcc/reviews/051_implementation_controls_2026-12-12.md`): M9 `::test_control_set`, M10
`::test_rung_filter`, M11 `::test_gate_equal`, M19 `::test_basis_per_direction`, M21 `::test_scope` and
`::test_aggregation_from_calibration`, M22 `::test_tolerance`.
"""
from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pytest
import torch

from src.services import jlens_handoff_builder as hb
from src.services.jlens_gate import JLensRefusal
from src.services.jlens_handoff_validator import validate

REPO = Path(__file__).resolve().parents[3]
CASES = json.loads((REPO / "docs" / "schemas" / "jlens-handoff-cases.json").read_text())
VALID = next(c["document"] for c in CASES["handoff_cases"] if c["name"] == "valid_go")

V, D, LAYERS = 40, 8, 4
TOKENS = {" test": [3], " exam": [4, 5], " the": [6], " a": [7], " of": [8], " dog": [9], " cat": [10, 11]}


class Tok:
    def encode(self, text, add_special_tokens=True):
        if text in TOKENS:
            return list(TOKENS[text])
        body = [12 + (ord(ch) % (V - 12)) for ch in text[:7]]
        return ([1] + body) if add_special_tokens else body


class Transport:
    def __init__(self, J):
        self.J = J

    def apply(self, h, layer):
        return self.J[layer] @ h.to(torch.float32)

    def pullback(self, v, layer):
        return self.J[layer].T @ v.to(torch.float32)


class Engine:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.W_U = torch.randn(V, D, generator=g)
        self.E = torch.randn(V, D, generator=g)
        self.transport = Transport({l: torch.randn(D, D, generator=g) for l in range(LAYERS)})
        self.tokenizer = Tok()
        self.captures = []

    def capture(self, input_ids, layers):
        self.captures.append((list(input_ids), list(layers)))
        ids = torch.tensor(input_ids)
        return {l: self.E[ids] * (1.0 + 0.5 * l) + torch.cumsum(self.E[ids], 0) * 0.1 for l in layers}


SHA = {"local": "1" * 64, "shipped": "2" * 64}


def facts() -> hb.LensFacts:
    pub = copy.deepcopy(VALID["lens"]["publication"])
    return hb.LensFacts(slug=VALID["lens"]["slug"], lens_sha256=SHA["local"], band_report_sha256="3" * 64,
                        artifact=copy.deepcopy(VALID["lens"]["artifact"]),
                        weights_identity=copy.deepcopy(VALID["weights_identity"]), publication=pub)


GATE = copy.deepcopy(VALID["gate"])


def record(primitive="additive", basis="jacobian_pullback", rung=2, separated=True, token=" test", target=None,
           layers=(1, 2), clamp=None, trials="p1"):
    return {"lens_sha256": SHA["local"], "evidence_rung": rung, "n_trials": 12,
            "evidence": {"separated_from_control": separated, "excess_top1_over_control": 0.3,
                         "excess_top5_over_control": 0.4},
            "control": {"k": 1, "seed": 7, "construction": "gaussian_unit_norm"},
            "steering_recipe": {"primitive": primitive, "direction_token": token, "target_token": target,
                                "layers": list(layers), "positions": "all",
                                "strength": 4.0 if primitive == "additive" else None, "direction_basis": basis,
                                "clamp": clamp, "prompts_sha256": trials}}


def watchlist(how="max", scope="all", **over) -> hb.WatchlistInput:
    fields = dict(watchlist_id="wl_1", document=copy.deepcopy(VALID["watchlists"][0]["document"]), layers=[1, 3],
                  concepts=[{"token": " test", "threshold": 1.5}, {"token": " exam", "threshold": 0.5}],
                  control_tokens=[" the", " a", " of"], control_source={"kind": "inline"},
                  definition_id="jlens.concept_minus_mean_control_logit/1",
                  calibration={"scope": scope, "window_aggregation": how, "independence_warnings": []})
    fields.update(over)
    return hb.WatchlistInput(**fields)


PROMPTS = ["The library opens at nine.", "Rain fell."]


def build(records=(), keys=(), ack=None, watchlists=(), floor=None, positions=None, engine=None, gate=None):
    request = hb.ExportRequest(profile_record_keys=list(keys), acknowledge_unvalidated=dict(ack or {}),
                               positions_scope=dict(positions or {}), test_vector_tolerance=floor)
    return hb.build(facts(), gate or GATE, request, engine=engine or Engine(), records=list(records),
                    watchlists=list(watchlists), prompts=PROMPTS, served_dtype="bfloat16")


def _vec(v):
    return torch.frombuffer(bytearray(base64.b64decode(v["data_b64"])), dtype=torch.float32)


# ── the document ───────────────────────────────────────────────────────────────────────────────────────────────


def test_a_full_document_is_valid_and_names_the_lens_by_its_id():
    r = record()
    doc = build([r], [hb.record_key(r)], watchlists=[watchlist()])
    assert validate(doc) == []
    assert doc["lens"]["slug"] == VALID["lens"]["slug"]
    assert doc["profiles"][0]["lens"] == {"slug": VALID["lens"]["slug"], "lens_sha256": SHA["local"],
                                          "shipped_lens_sha256": SHA["shipped"]}
    assert doc["watchlists"][0]["scoring"]["lens"] == doc["profiles"][0]["lens"]
    assert doc["handoff_id"].startswith("ho_") and hb.HANDOFF_ID_RE.match(doc["handoff_id"])


def test_gate_equal():
    """M11: the document's gate IS the route's re-checked block; lens_gate is its state mapped."""
    r = record()
    gate = dict(GATE, state="go_at_larger_scale", decision="go_at_larger_scale", note="n")
    doc = build([r], [hb.record_key(r)], gate=gate)
    assert doc["gate"] == gate
    assert doc["lens_gate"] == "go_at_larger_scale"
    assert doc["profiles"][0]["gate"] == gate


def test_an_override_without_a_decision_travels_as_the_override_with_no_gate():
    override = copy.deepcopy(next(c["document"] for c in CASES["handoff_cases"]
                                  if c["name"] == "valid_ungated_with_override")["override"])
    gate = dict(GATE, decision=None, state="none", override=override)
    doc = build(gate=gate)
    assert doc["gate"] is None and doc["lens_gate"] == "ungated" and doc["override"] == override
    assert validate(doc) == []


# ── profiles ───────────────────────────────────────────────────────────────────────────────────────────────────


def test_rung_filter():
    """M10: a weak record refuses without an acknowledgement; an eligible one needs none; a weak one with a reason
    exports and carries it."""
    good, weak = record(trials="a"), record(separated=False, trials="b")
    doc = build([good], [hb.record_key(good)])
    assert doc["profiles"][0]["acknowledged_unvalidated"] is None
    with pytest.raises(JLensRefusal) as exc:
        build([good, weak], [hb.record_key(weak)])
    assert exc.value.code == "jlens_profile_unvalidated"
    low = record(rung=1, trials="c")
    with pytest.raises(JLensRefusal) as exc:
        build([low], [hb.record_key(low)])
    assert exc.value.code == "jlens_profile_unvalidated"
    doc = build([weak], [hb.record_key(weak)], ack={hb.record_key(weak): "demo only"})
    assert doc["profiles"][0]["acknowledged_unvalidated"]["reason"] == "demo only"
    assert doc["profiles"][0]["evidence"]["separated_from_control"] is False


def test_unknown_key_and_unexportable_records_refuse():
    r = record()
    with pytest.raises(JLensRefusal) as exc:
        build([r], ["ir_0000000000000000"])
    assert exc.value.code == "jlens_profile_unknown" and exc.value.status == 404
    clamped = record(clamp={"tokens": [" a"], "layers": [1]})
    with pytest.raises(JLensRefusal) as exc:
        build([clamped], [hb.record_key(clamped)])
    assert exc.value.code == "jlens_handoff_invalid" and exc.value.details["rule"] == "R5"


def test_basis_per_direction():
    """M19: a pull-back record gives jacobian_pullback with one vector per layer, the worker's own directions; an
    unembedding record gives ONE shared unit vector."""
    from src.services.jlens_intervention import token_direction

    engine = Engine()
    pull, unemb = record(trials="a", layers=(1, 3)), record(basis="unembedding", trials="b", layers=(1, 3))
    legacy = record(basis=None, trials="c", layers=(2,))
    doc = build([pull, unemb, legacy], [hb.record_key(r) for r in (pull, unemb, legacy)], engine=engine)
    d_pull, d_unemb, d_legacy = (p["directions"][0] for p in doc["profiles"])
    assert d_pull["direction_basis"] == "jacobian_pullback" and len(d_pull["vectors"]) == 2
    for L, v in zip((1, 3), d_pull["vectors"]):
        assert torch.equal(_vec(v), token_direction(engine.W_U, [3], "jacobian_pullback", L, engine.transport))
    assert not torch.allclose(_vec(d_pull["vectors"][0]), _vec(d_pull["vectors"][1]))
    assert d_unemb["direction_basis"] == "unembedding_row_mean_unit" and len(d_unemb["vectors"]) == 1
    expected = engine.W_U[3] / engine.W_U[3].norm()
    assert torch.allclose(_vec(d_unemb["vectors"][0]), expected)
    assert d_legacy["direction_basis"] == "unembedding_row_mean_unit"


def test_a_swap_carries_direction_and_partner_and_positions_scope():
    swap = record(primitive="coordinate_swap", token=" dog", target=" cat")
    key = hb.record_key(swap)
    doc = build([swap], [key], positions={key: "generated"})
    roles = [(d["role"], d["token"], d["token_ids"], d["positions"]) for d in doc["profiles"][0]["directions"]]
    assert roles == [("direction", " dog", [9], "generated"), ("partner", " cat", [10, 11], "generated")]
    assert doc["profiles"][0]["strength"] is None
    assert doc["profiles"][0]["evidence"]["measured_positions"] == "last-per-prompt"


# ── watchlists ─────────────────────────────────────────────────────────────────────────────────────────────────


def _reference(engine, ids, layers, concepts, controls, how):
    """The definition's text in float64: per position, the mean over layers of (concept logit - mean control logit),
    logit = W_U[first piece] . (J_L h_L[t]); then mean or max over positions."""
    h = engine.capture(ids, layers)
    per_layer = []
    for L in layers:
        t = (engine.transport.J[L].double() @ h[L].double().T).T
        logit = lambda i: t @ engine.W_U[i].double()  # noqa: E731
        ctrl = torch.stack([logit(c[0]) for c in controls]).mean(0)
        per_layer.append(torch.stack([logit(c[0]) - ctrl for c in concepts], dim=1))
    p = torch.stack(per_layer).mean(0)
    return p, (p.mean(0) if how == "mean" else p.amax(0))


def test_control_set():
    """M9: the control set is the watchlist's tokens and their pieces, with its source."""
    doc = build(watchlists=[watchlist()])
    cs = doc["watchlists"][0]["scoring"]["control_set"]
    assert cs == {"tokens": [" the", " a", " of"], "token_ids": [[6], [7], [8]], "source": {"kind": "inline"}}


def test_scope():
    """M21 (a): calibration.scope travels as the calibration recorded it."""
    doc = build(watchlists=[watchlist(scope="response")])
    assert doc["watchlists"][0]["scoring"]["calibration"]["scope"] == "response"


def test_aggregation_from_calibration():
    """M21 (b): window_aggregation is copied from the calibration (here `max`), and the expected aggregated values
    follow it: recomputed in float64 from the definition's text."""
    engine = Engine()
    doc = build(watchlists=[watchlist(how="max")], engine=engine)
    s = doc["watchlists"][0]["scoring"]
    assert s["window_aggregation"] == "max" == s["calibration"]["window_aggregation"]
    for vector, prompt in zip(s["test_vectors"]["vectors"], PROMPTS):
        ids = Tok().encode(prompt)
        assert vector["prompt_token_ids"] == ids
        p, agg = _reference(engine, ids, [1, 3], [[3], [4, 5]], [[6], [7], [8]], "max")
        assert not torch.allclose(p.mean(0), p.amax(0)), "fixture must separate mean from max"
        for e in vector["expected"]:
            c = e["concept_index"]
            assert e["aggregated"] == pytest.approx(float(agg[c]), rel=1e-5, abs=1e-5)
            assert e["per_position"] == pytest.approx([float(x) for x in p[:, c]], rel=1e-5, abs=1e-5)


def test_tolerance():
    """M22: the absolute tolerance is max(2 x measured float32-vs-bfloat16 difference, 1e-4, floor)."""
    s = build(watchlists=[watchlist()])["watchlists"][0]["scoring"]["test_vectors"]
    measured = s["tolerance_measured_difference"]
    assert measured > 0, "bfloat16 arithmetic must differ from float32 on this fixture"
    assert s["tolerance"] == pytest.approx(max(2 * measured, 1e-4))
    assert s["served_dtype"] == "bfloat16" and s["tolerance_rule"] == hb.TOLERANCE_RULE
    floored = build(watchlists=[watchlist()], floor=50.0)["watchlists"][0]["scoring"]["test_vectors"]
    assert floored["tolerance"] == 50.0


@pytest.mark.parametrize("floor", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_a_non_finite_tolerance_floor_is_refused(floor):
    """051-B debt: an infinite floor made every served score pass the arm-time parity check. Refused by the builder
    (and by the request schema, below). (Control: drop the builder's isfinite check and this goes red.)"""
    with pytest.raises(ValueError, match="finite"):
        build(watchlists=[watchlist()], floor=floor)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")], ids=["nan", "inf"])
def test_a_non_finite_served_difference_is_refused(monkeypatch, bad):
    """Review 051 r6: a served-dtype score that is NaN must refuse the export, not leave the tolerance at its 1e-4
    minimum (`max(0.0, nan)` returned 0.0, so the measured-difference check never saw a NaN)."""
    real = hb.score_prompt

    def served_poisoned(*args, dtype=None, **kwargs):
        out = real(*args, **kwargs) if dtype is None else real(*args, dtype=dtype, **kwargs)
        if dtype is not None:
            out = out.clone()
            out[0, 0] = bad
        return out

    monkeypatch.setattr(hb, "score_prompt", served_poisoned)
    with pytest.raises(ValueError, match="difference is not finite"):
        build(watchlists=[watchlist()])


@pytest.mark.parametrize("floor", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_the_request_schema_refuses_a_non_finite_tolerance(floor):
    from pydantic import ValidationError

    from src.schemas.jlens import HandoffExportRequest

    assert HandoffExportRequest.model_validate({"model_id": "m", "test_vector_tolerance": 0.5}).test_vector_tolerance == 0.5
    with pytest.raises(ValidationError) as raised:
        HandoffExportRequest.model_validate({"model_id": "m", "test_vector_tolerance": floor})
    assert [e["loc"] for e in raised.value.errors()] == [("test_vector_tolerance",)]


@pytest.mark.parametrize("over, field", [
    (dict(calibration={"window_aggregation": "mean"}), "calibration.scope"),
    (dict(calibration={"scope": "all"}), "calibration.window_aggregation"),
    (dict(calibration=None), "calibration"),
    (dict(definition_id=None), "scoring_definition"),
    (dict(control_tokens=[]), "control_set"),
    (dict(concepts=[{"token": " test", "threshold": None}]), "concepts[0].threshold"),
    (dict(stale=True), "lens_sha256"),
])
def test_an_incomplete_watchlist_refuses_by_field(over, field):
    with pytest.raises(JLensRefusal) as exc:
        build(watchlists=[watchlist(**over)])
    assert exc.value.code == "jlens_watchlist_incomplete" and exc.value.details["field"] == field


def test_an_unknown_definition_refuses():
    with pytest.raises(JLensRefusal) as exc:
        build(watchlists=[watchlist(definition_id="jlens.made_up/9")])
    assert exc.value.code == "jlens_scoring_definition_unknown"


def test_without_the_store_a_named_watchlist_refuses_and_none_needs_nothing():
    assert hb.load_watchlists([], None) == []
    try:
        import src.services.jlens_watchlist_store  # noqa: F401
        pytest.skip("054's store is on this build")
    except ImportError:
        pass
    with pytest.raises(JLensRefusal) as exc:
        hb.load_watchlists(["wl_1"], None)
    assert exc.value.details["field"] == "watchlist_store"


# ── publication, write, read back ──────────────────────────────────────────────────────────────────────────────


def _publish(directory, local, revision="a" * 40):
    from src.services import jlens_publications

    jlens_publications.record(directory, {"repo": "o/r", "revision": revision, "path_in_repo": "p", "files": ["f"],
                                          "local_lens_sha256": local, "shipped_lens_sha256": SHA["shipped"]},
                              "operator")


def test_publication_refusals(tmp_path):
    with pytest.raises(JLensRefusal) as exc:
        hb.current_publication(tmp_path, SHA["local"], model_id="m1")
    assert exc.value.code == "jlens_not_published" and exc.value.next[0]["tool"] == "publish_jlens_artifact"
    _publish(tmp_path, "9" * 64)
    with pytest.raises(JLensRefusal) as exc:
        hb.current_publication(tmp_path, SHA["local"])
    assert exc.value.code == "jlens_publication_stale"
    _publish(tmp_path, SHA["local"], revision=None)
    with pytest.raises(JLensRefusal) as exc:
        hb.current_publication(tmp_path, SHA["local"])
    assert exc.value.code == "jlens_publication_stale"
    _publish(tmp_path, SHA["local"])
    assert hb.current_publication(tmp_path, SHA["local"])["revision"] == "a" * 40


def test_write_list_read_and_stale(tmp_path):
    _publish(tmp_path, SHA["local"])
    doc = build(watchlists=[watchlist()])
    hb.write(tmp_path, doc)
    [summary] = hb.list_handoffs(tmp_path, lens_sha256=SHA["local"])
    assert summary["handoff_id"] == doc["handoff_id"] and summary["watchlists"] == 1 and summary["valid"]
    assert summary["stale"] is False
    read = hb.read_handoff(tmp_path, doc["handoff_id"], lens_sha256=SHA["local"])
    assert read["document"] == doc and read["stale"] is False and read["violations"] == []
    moved = hb.read_handoff(tmp_path, doc["handoff_id"], lens_sha256="8" * 64)
    assert moved["stale"] and moved["stale_reasons"] == ["lens_changed"] and moved["warning"]
    assert hb.read_handoff(tmp_path, "../etc", lens_sha256=None) is None


def test_an_invalid_document_is_refused_with_its_rule():
    gate = dict(GATE, lens_sha256="7" * 64)
    with pytest.raises(JLensRefusal) as exc:
        build(gate=gate)
    assert exc.value.code == "jlens_handoff_invalid" and exc.value.details["rule"] == "R3"


def test_prompt_copy_is_byte_equal():
    vendored = REPO / "backend" / "src" / "schemas" / "vendored" / "jlens-test-vector-prompts.json"
    assert vendored.read_bytes() == (REPO / "docs" / "schemas" / "jlens-test-vector-prompts.json").read_bytes(), (
        "re-copy docs/schemas/jlens-test-vector-prompts.json to backend/src/schemas/vendored/")
    assert hb.public_prompts() == json.loads(vendored.read_text())["prompts"]


def test_candidates_say_what_each_record_needs():
    good, weak, clamped = record(trials="a"), record(rung=1, trials="b"), record(clamp={"t": 1}, trials="c")
    rows = {c["record_key"]: c for c in hb.profile_candidates([good, weak, clamped])}
    assert rows[hb.record_key(good)]["eligible"] and not rows[hb.record_key(good)]["needs_acknowledgement"]
    assert rows[hb.record_key(weak)]["needs_acknowledgement"] and not rows[hb.record_key(weak)]["eligible"]
    assert not rows[hb.record_key(clamped)]["exportable"]


# ── review 051-B (2026-12-12): lines no test caught ───────────────────────────────────────────────────────────────


def test_a_validated_record_never_carries_an_acknowledgement():
    """Review O10: a reason given for an ELIGIBLE record is dropped; the profile must not read as unvalidated."""
    good = record(trials="a")
    doc = build([good], [hb.record_key(good)], ack={hb.record_key(good): "not needed"})
    assert doc["profiles"][0]["acknowledged_unvalidated"] is None


def test_a_later_publication_marks_a_stored_handoff_stale(tmp_path):
    """Review O3: republishing (other shipped bytes) makes a stored handoff stale; miServer would fetch other bytes."""
    _publish(tmp_path, SHA["local"])
    doc = build()
    hb.write(tmp_path, doc)
    from src.services import jlens_publications

    jlens_publications.record(tmp_path, {"repo": "o/r", "revision": "b" * 40, "path_in_repo": "p", "files": ["f"],
                                         "local_lens_sha256": SHA["local"], "shipped_lens_sha256": "4" * 64},
                              "operator")
    read = hb.read_handoff(tmp_path, doc["handoff_id"], lens_sha256=SHA["local"])
    assert read["stale"] and read["stale_reasons"] == ["publication_changed"] and read["warning"]
    [summary] = hb.list_handoffs(tmp_path, lens_sha256=SHA["local"])
    assert summary["stale"] and summary["stale_reasons"] == ["publication_changed"]


def test_a_stored_document_is_revalidated_on_read(tmp_path):
    """Review O2: a stored handoff edited to break a rule is served with its violations and a warning, never clean."""
    _publish(tmp_path, SHA["local"])
    doc = build()
    path = hb.write(tmp_path, doc)
    broken = json.loads(path.read_text())
    broken["gate"]["lens_sha256"] = "7" * 64          # R3
    path.write_text(json.dumps(broken))
    read = hb.read_handoff(tmp_path, doc["handoff_id"], lens_sha256=SHA["local"])
    assert read["violations"] and read["violations"][0]["rule"] == "R3"
    assert read["stale"] is False and read["warning"]
    [summary] = hb.list_handoffs(tmp_path, lens_sha256=SHA["local"])
    assert summary["valid"] is False


def test_when_the_store_is_on_the_build_it_has_the_handoff_reader():
    """Review F1: 054's `jlens_watchlist_store` (branch enh016/054-rest) ships without `handoff_input`, which
    `load_watchlists` reads. On a merged build without the reader EVERY named watchlist refuses
    `jlens_watchlist_incomplete` and the card's readiness still says `watchlist_store: true`. This goes red on the
    integration train until the reader exists."""
    import importlib
    import importlib.util

    if importlib.util.find_spec("src.services.jlens_watchlist_store") is None:
        pytest.skip("054's store is not on this build")
    store = importlib.import_module("src.services.jlens_watchlist_store")  # an import error is a failure here
    assert callable(getattr(store, "handoff_input", None)), (
        "jlens_watchlist_store.handoff_input(watchlist_id, artifact_service) -> WatchlistInput fields is missing: "
        "no watchlist can be exported")
