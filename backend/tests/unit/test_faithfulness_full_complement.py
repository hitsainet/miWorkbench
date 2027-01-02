"""057 FR-057.10 and FR-057.11 (M8a, N4) on the findings' three-layer toy (`tests/support/faithfulness_toy.py`).

M8a: with the low-mass driver outside the top-256 non-members, a truncated complement reads sufficiency 1.0; the full
complement (the default) reads 0.0. N4: the upstream member with no path to the output scored necessity 1.0 because
the output layer was suppressed; read with no hook there it scores 0.0, and the driver scores 1.0.
"""
import pytest

torch = pytest.importorskip("torch")

from tests.support import faithfulness_toy as toy

CIRCUIT = {0: [toy.UPSTREAM], 2: [toy.OUTPUT]}


def test_default_is_the_full_complement_and_sufficiency_is_zero():
    scores, behaviors = toy.measure(CIRCUIT)
    assert behaviors["b_clean"] == pytest.approx(0.5)
    assert scores["sufficiency"] == pytest.approx(0.0)


def test_truncated_complement_reads_one_and_is_recorded_as_top_n():
    from src.services.circuit_faithfulness_service import CircuitFaithfulnessService, complement_record

    cfg = {"k_nonmembers": 256, "ablate_all_n": 1024}
    scores, _ = toy.measure(CIRCUIT, cfg)
    assert scores["sufficiency"] == pytest.approx(1.0)
    rec = complement_record(CircuitFaithfulnessService.create_config(cfg))
    assert rec == {"kind": "top_n", "n": 1024, "k_nonmembers": 256}
    assert complement_record(CircuitFaithfulnessService.create_config({})) == {"kind": "full"}


def test_member_without_a_path_has_necessity_zero():
    scores, _ = toy.measure(CIRCUIT)
    assert scores["necessity"] == pytest.approx(0.0)
    assert scores["necessity_members"] == [{"layer": 0, "feature_idx": toy.UPSTREAM, "necessity": 0.0}]


def test_the_driver_has_necessity_one():
    scores, _ = toy.measure({0: [toy.UPSTREAM, toy.DRIVER], 2: [toy.OUTPUT]})
    by_f = {m["feature_idx"]: m["necessity"] for m in scores["necessity_members"]}
    assert by_f[toy.DRIVER] == pytest.approx(1.0)
    assert by_f[toy.UPSTREAM] == pytest.approx(0.0)
    assert scores["necessity"] == pytest.approx(1.0)


def test_single_layer_circuit_is_not_measurable():
    scores, behaviors = toy.measure({2: [toy.OUTPUT]})
    assert scores["necessity"] is None
    assert scores["necessity_status"] == "not_measurable: single_layer"
    assert set(behaviors) == {"b_clean"}


def test_no_hook_is_ever_registered_on_the_output_layer(monkeypatch):
    """T3: only the read hook touches L_out, once per prompt per measurement."""
    from src.services.circuit_faithfulness_service import CircuitFaithfulnessService, measure_faithfulness

    bk = toy.behavior_kwargs()
    out_layer = bk["model"].layers_module[2]
    registered = []
    real = out_layer.register_forward_hook

    def spy(fn, *a, **k):
        registered.append(getattr(fn, "__qualname__", ""))
        return real(fn, *a, **k)
    monkeypatch.setattr(out_layer, "register_forward_hook", spy)
    cfg = CircuitFaithfulnessService.create_config({})
    measure_faithfulness(
        lambda spec, a_bases=None: CircuitFaithfulnessService._behavior(suppress=spec, a_bases=a_bases, **bk),
        CIRCUIT, bk["readers"], cfg)
    assert registered and all(q.endswith("_downstream_sum.<locals>.cap") for q in registered), registered


def test_behavior_refuses_a_suppression_on_the_output_layer():
    from src.services.circuit_faithfulness_service import CircuitFaithfulnessService

    with pytest.raises(ValueError, match="output layer"):
        CircuitFaithfulnessService._behavior(suppress={2: [toy.OUTPUT]}, **toy.behavior_kwargs())


def test_scale_keeps_the_scores_under_a_normalising_sae():
    """FR-057.13 inside faithfulness: with constant_norm_rescale SAEs and a residual far from sqrt(d), the full
    ablation still removes everything (without the scale it removes sqrt(d)/||h|| of it)."""
    scores, behaviors = toy.measure(CIRCUIT, model=toy.ToyModel(scale=3.0), normalize="constant_norm_rescale")
    assert behaviors["b_ablate_all"] == pytest.approx(0.0, abs=1e-5)
    assert scores["sufficiency"] == pytest.approx(0.0, abs=1e-4)
    # f3 is gone from the residual, so the output SAE's normalisation shifts slightly: not a path.
    assert scores["necessity"] == pytest.approx(0.0, abs=0.01)


def _members(by_layer):
    return [{"layer": L, "feature": {"feature_idx": f}} for L, fs in by_layer.items() for f in fs]


def test_the_service_run_measures_faithfulness_2(monkeypatch):
    """Wiring: `run` measures through `measure_faithfulness` and records method, complement, ablation."""
    result, payload, write = toy.run_through_service(monkeypatch, _members(CIRCUIT))
    assert result["necessity"] == pytest.approx(0.0) and result["sufficiency"] == pytest.approx(0.0)
    assert result["method"] == "faithfulness/2"
    assert payload["complement"] == {"kind": "full"}
    assert payload["ablation"] == {"kind": "zero", "baseline_scope": "all_positions"}
    assert payload["scores"]["necessity_members"][0]["feature_idx"] == toy.UPSTREAM
    scores, cfg, kw = write
    assert len(kw["saes"]) == 2  # the circuit's layers 0 and 2


def test_the_service_run_uses_the_corpus_mean_over_all_positions(monkeypatch):
    """`baseline=corpus_mean`: each upstream latent is set to captured mass / N_positions (here 100/24 for the
    heavy features), recorded in the ablation."""
    result, payload, _ = toy.run_through_service(monkeypatch, _members(CIRCUIT), {"baseline": "corpus_mean"})
    assert payload["ablation"]["kind"] == "corpus_mean"
    # f3 at its corpus mean (100/24 > its 1.0) adds, but has no path: the output does not move.
    assert result["necessity"] == pytest.approx(0.0, abs=1e-6)


def test_the_complement_leaves_the_members_alone():
    """A circuit whose upstream member IS the driver: ablating every non-member leaves the output standing."""
    scores, behaviors = toy.measure({0: [toy.DRIVER], 2: [toy.OUTPUT]})
    assert behaviors["b_ablate_nonmembers"] == pytest.approx(0.5)
    assert scores["sufficiency"] == pytest.approx(1.0)


def test_the_service_run_sets_ablated_latents_to_their_corpus_mean(monkeypatch):
    """With every latent at layer 0 set to its mean over the 24 positions, the driver keeps 5/24 and so does f5."""
    _, payload, _ = toy.run_through_service(monkeypatch, _members(CIRCUIT), {"baseline": "corpus_mean"})
    assert payload["behaviors"]["b_ablate_all"] == pytest.approx(5.0 / 24, abs=1e-5)
