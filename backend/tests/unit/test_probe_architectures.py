"""The architecture registry (069 FR-069.1, FR-069.2): read from the LIVE registry, never a copy of it."""
import pytest

from src.ml import probe_architectures as arch


def test_live_registry_capabilities():
    assert {name: arch.capabilities_of(name).as_dict() for name in arch.PROBE_ARCHITECTURES} == {
        "linear": {"streamable": True, "differentiable": True, "steerable": False},
        "mlp": {"streamable": True, "differentiable": True, "steerable": False},
        "barrier_mlp": {"streamable": True, "differentiable": True, "steerable": True},
    }
    assert arch.PROBE_ARCHITECTURES["barrier_mlp"].allowed_rules == frozenset({"max"})
    assert arch.PROBE_ARCHITECTURES["barrier_mlp"].allowed_bases == frozenset({"residual"})
    assert arch.PROBE_ARCHITECTURES["barrier_mlp"].trainer == "src.services.probe_monitor_trainer.train_barrier"
    assert arch.PROBE_ARCHITECTURES["mlp"].allowed_rules == frozenset(
        {"mean", "max", "last", "softmax", "rolling_mean_max"})
    assert arch.PROBE_ARCHITECTURES["mlp"].allowed_bases == frozenset({"residual"})


def test_reserved_names_are_not_registered():
    assert set(arch.RESERVED_ARCHITECTURES) == {"attention_pooled", "sequence", "kernel", "tree_ensemble", "ensemble"}
    assert not set(arch.RESERVED_ARCHITECTURES) & set(arch.PROBE_ARCHITECTURES)
    with pytest.raises(ValueError):
        arch.register(arch.ArchitectureSpec("kernel", arch.Capabilities(True, True, False), arch.LinearParams,
                                            frozenset(), frozenset(), "x", "x"))


@pytest.mark.parametrize("name", ["attention_pooled", "sequence", "kernel", "tree_ensemble", "ensemble", "nope"])
def test_capabilities_of_refuses_reserved(name):
    with pytest.raises(arch.ArchitectureNotAvailable) as info:
        arch.capabilities_of(name)
    assert info.value.detail()["code"] == "architecture_not_available"
    assert info.value.detail()["type"] == name


def test_resolve_fills_defaults():
    type_, params = arch.resolve({"type": "mlp"})
    assert type_ == "mlp"
    assert params.model_dump() == {"hidden_widths": [256, 256], "activation": "relu", "norm": "none",
                                   "norm_eps": 1e-5, "dropout": 0.1, "lr": 1e-3, "weight_decay": 1e-2,
                                   "epochs": 400, "patience": 40}
    assert arch.resolve({})[0] == "linear"


def test_parameter_count_and_manifest():
    layout = arch.weights_layout("mlp", {"hidden_widths": [3], "norm": "layernorm"}, 4)
    assert [t.name for t in layout.tensors] == ["mean", "std", "layers.0.weight", "layers.0.bias",
                                                "layers.0.norm.weight", "layers.0.norm.bias",
                                                "layers.1.weight", "layers.1.bias"]
    assert [t.shape for t in layout.tensors][2] == (3, 4)
    assert layout.parameter_count == 4 * 3 + 3 + 2 * 3 + 3 + 1
    assert layout.data_bytes == (layout.parameter_count + 8) * 4
    assert layout.header_bound == 4096 + 512 * 8


def test_capabilities_follow_the_activation():
    # `steerable` needs a C¹ activation (070); the registered mlp is not steerable at all yet, so the activation can
    # only remove it — and a ReLU head must never read steerable whatever the type says.
    for activation in arch.ACTIVATIONS:
        caps = arch.capabilities_of("mlp", {"activation": activation})
        assert caps.streamable and caps.differentiable and not caps.steerable


def test_head_from_tensors_builds_each_type():
    import torch

    from src.ml.mlp_head import MlpHead
    from src.ml.probe_monitor_model import ProbeHead

    d = 4
    linear = arch.head_from_tensors("linear", None, {"weight": torch.ones(d), "mean": torch.zeros(d),
                                                     "std": torch.ones(d)}, 3, bias=0.25)
    assert isinstance(linear, ProbeHead) and linear.bias == 0.25 and linear.layer == 3
    params = {"hidden_widths": [3], "activation": "gelu"}
    tensors = {t.name: torch.zeros(t.shape) for t in arch.tensor_manifest("mlp", params, d)}
    tensors["std"] = torch.ones(d)
    mlp = arch.head_from_tensors("mlp", params, tensors, 5)
    assert isinstance(mlp, MlpHead) and mlp.layer == 5 and mlp.hidden_widths == (3,)
    with pytest.raises(arch.ArchitectureNotAvailable):
        arch.head_from_tensors("kernel", None, tensors, 0)


def test_resolve_trainer_is_the_registered_dotted_name():
    from src.services import probe_monitor_trainer as trainer

    assert arch.resolve_trainer("linear") is trainer.train_rule
    assert arch.resolve_trainer("mlp") is trainer.train_mlp
    with pytest.raises(arch.ArchitectureNotAvailable):
        arch.resolve_trainer("sequence")


def test_head_term_and_definition_estimate():
    assert arch.training_activation_bytes("linear", None, 1000) == 0
    assert arch.training_activation_bytes("mlp", {"hidden_widths": [8, 4]}, 10) == 10 * 12 * 4 * 3
    assert arch.training_activation_bytes("mlp", {"hidden_widths": [8], "norm": "layernorm"}, 10) == 10 * 8 * 4 * 5
    layout = arch.weights_layout("mlp", {"hidden_widths": [8]}, 16)
    assert arch.definition_bytes_estimate("mlp", {"hidden_widths": [8]}, 16) == (
        layout.max_bytes + arch.DEFINITION_JSON_BOUND)
    assert arch.definition_bytes_estimate("linear", None, 16) == arch.DEFINITION_JSON_BOUND


# ── 070 (FTASKS 5.1/5.2, the registry half): barrier_mlp ──────────────────────────────────────────────────────────

def test_barrier_steerable_follows_the_per_barrier_activation():
    """D25: a ReLU barrier is not C¹, so it is monitor-only; the nested `per_barrier.activation` decides."""
    for activation in arch.ACTIVATIONS:
        caps = arch.capabilities_of("barrier_mlp", {"per_barrier": {"activation": activation}})
        assert caps.steerable == (activation in arch.C1_ACTIVATIONS), activation
        assert caps.streamable and caps.differentiable


def test_barrier_defaults_are_the_papers():
    _type, params = arch.resolve({"type": "barrier_mlp"})
    dumped = params.model_dump()
    assert dumped["per_barrier"]["hidden_widths"] == [2048, 1024, 512, 256]
    assert dumped["per_barrier"]["norm"] == "layernorm" and dumped["per_barrier"]["activation"] == "gelu"
    assert dumped["per_barrier"]["dropout"] == 0.1 and dumped["per_barrier"]["norm_eps"] == 1e-5
    assert {k: dumped[k] for k in ("concept_column", "k", "concepts", "training_mode", "kappa", "delta", "eps_grid",
                                   "lambda_grid", "safe_violation_cap", "lr", "batch_tokens", "max_passes",
                                   "patience", "merge_rule_default", "eps_margin", "lambda_unsafe")} == {
        "concept_column": None, "k": 4, "concepts": None, "training_mode": "joint", "kappa": 100.0, "delta": 0.0,
        "eps_grid": [0.05, 0.1, 0.5], "lambda_grid": [1.0, 5.0], "safe_violation_cap": 0.05, "lr": 1e-2,
        "batch_tokens": 512, "max_passes": 50, "patience": 5, "merge_rule_default": "lse", "eps_margin": None,
        "lambda_unsafe": None,
    }


def test_barrier_has_no_fixed_k_ceiling():
    """D22/D070-18: K is bounded by the model's ceiling (`head_too_large`), never by a constant here."""
    _type, params = arch.resolve({"type": "barrier_mlp", "params": {"k": 500}})
    assert params.k == 500


@pytest.mark.parametrize("params", [
    {"training_mode": "independent"},              # independent only with a concept column
    {"k": 0},
    {"k": 2, "concepts": ["a"]},
    {"kappa": 0},
    {"merge_rule_default": "mean"},
])
def test_barrier_params_refused(params):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        arch.resolve({"type": "barrier_mlp", "params": params})


def test_barrier_independent_with_a_column_is_admitted():
    _t, params = arch.resolve({"type": "barrier_mlp", "params": {"training_mode": "independent",
                                                                  "concept_column": "category"}})
    assert params.training_mode == "independent"


def test_a_barrier_estimate_counts_its_steer_parity_sidecar(tmp_path, monkeypatch):
    """070 debt (D48): the build checks the sidecar against the same ceiling, so the forecast's estimate counts it.
    Its bound holds the sidecar the builder really writes (same case count), and the MLP estimate has no sidecar."""
    import dataclasses

    import torch

    from scripts.generate_barrier_cases import build_barrier_head
    from src.services import probe_definition_builder as builder

    d = 1024                              # wide enough that the data, not the header's slack, decides the bound
    layout = arch.weights_layout("barrier_mlp", {"k": 2}, d)
    assert arch.definition_bytes_estimate("barrier_mlp", {"k": 2}, d) == (
        layout.max_bytes + arch.DEFINITION_JSON_BOUND + arch.steer_parity_bytes_bound(d))
    assert builder.PARITY_CASES == arch.STEER_PARITY_CASES
    head = dataclasses.replace(build_barrier_head(d=d, k=2, widths=(8,), seed=3, offset=-3.0, kappa=20.0), layer=0)
    monkeypatch.setattr(builder, "definition_dir", lambda: tmp_path)
    states = [(torch.randn(d), torch.randn(d)) for _ in range(builder.PARITY_CASES)]
    written = builder.write_parity_sidecar("pm_sz", head, states, 0.5, "lse")
    data = 3 * arch.STEER_PARITY_CASES * d * arch.F32_BYTES
    assert 8 + data < written.bytes <= arch.steer_parity_bytes_bound(d)
    assert arch.steer_parity_bytes_bound(d) - written.bytes < arch.header_bound(3 * arch.STEER_PARITY_CASES)


def test_barrier_sizes_carry_the_k_factor():
    one = arch.head_bytes("barrier_mlp", {"k": 1}, 4096)
    assert arch.head_bytes("barrier_mlp", {"k": 14}, 4096) == 14 * (one - 2 * 4 * 4096) + 2 * 4 * 4096
    assert arch.definition_bytes_estimate("barrier_mlp", {"k": 14}, 4096) > 14 * (one - 2 * 4 * 4096)
    slots = 100
    assert arch.training_activation_bytes("barrier_mlp", {"k": 3}, slots) == 3 * arch.training_activation_bytes(
        "mlp", arch.resolve({"type": "barrier_mlp"})[1].per_barrier, slots)
