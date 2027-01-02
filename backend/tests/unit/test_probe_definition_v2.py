"""`mistudio.probe-definition/v2` validators, one test per rule (069 FR-069.9, FTASKS 1.1).

Every validator here has a mutation control recorded in `0xcc/reviews/069_implementation_controls_<date>.md`:
remove it and the named test goes red.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict

import pytest
from pydantic import ValidationError

from src.ml import probe_architectures as arch
from src.schemas.probe_definition_v2 import PROBE_DEFINITION_V2_KIND, ProbeDefinitionV2

ROOT = Path(__file__).resolve().parents[3]
CASES = ROOT / "docs" / "schemas" / "probe-identity-cases.json"


def _base_v1() -> Dict[str, Any]:
    """The `residual` document of the shared identity cases: a valid v1 probe with d_model = 4."""
    cases = json.loads(CASES.read_text())
    return copy.deepcopy(next(c["document"] for c in cases["cases"] if c["name"] == "residual"))


def mlp_block(d_model: int, *, hidden=(3, 2), activation="relu", norm="none", norm_eps=None) -> Dict[str, Any]:
    reg = {"hidden_widths": list(hidden), "activation": activation, "norm": norm}
    if norm_eps is not None:
        reg["norm_eps"] = norm_eps
    return {
        "type": "mlp",
        "capabilities": arch.capabilities_of("mlp", reg).as_dict(),
        "params": {**reg, "norm_eps": norm_eps, "parameter_count": arch.parameter_count("mlp", reg, d_model)},
    }


def v2_document(*, hidden=(3, 2), activation="relu", norm="none", norm_eps=None, sha256="ab" * 32,
                path="example-probe.weights.safetensors", rule="mean", header_bytes=512) -> Dict[str, Any]:
    """A valid v2 `mlp` document over the residual case's model (d_model = 4)."""
    doc = _base_v1()
    d_model = doc["model"]["d_model"]
    block = mlp_block(d_model, hidden=hidden, activation=activation, norm=norm, norm_eps=norm_eps)
    reg = {k: v for k, v in block["params"].items() if k != "parameter_count" and v is not None}
    layout = arch.weights_layout("mlp", reg, d_model)
    doc.update({
        "kind": PROBE_DEFINITION_V2_KIND,
        "input": {"kind": "text_sequence"},
        "architecture": block,
        "head": {"weights_file": {
            "format": "safetensors",
            "path": path,
            "sha256": sha256,
            "bytes": 8 + header_bytes + layout.data_bytes,
            "tensors": [t.as_dict() for t in layout.tensors],
        }},
        "steering": None,
    })
    doc["aggregation"]["rule"] = rule
    return doc


def _refused(document: Dict[str, Any], fragment: str) -> None:
    with pytest.raises(ValidationError) as info:
        ProbeDefinitionV2.model_validate(document)
    assert fragment in str(info.value), str(info.value)


def test_round_trip():
    document = v2_document()
    model = ProbeDefinitionV2.model_validate(document)
    again = ProbeDefinitionV2.model_validate(json.loads(model.model_dump_json()))
    assert again == model
    assert again.kind == "mistudio.probe-definition/v2"


def test_unknown_kind_refused():
    document = v2_document()
    document["kind"] = "mistudio.probe-definition/v3"
    _refused(document, "kind")


def test_unknown_field_refused():
    document = v2_document()
    document["architecture"]["params"]["dropout"] = 0.1
    _refused(document, "dropout")


def test_capabilities_must_be_derived():
    document = v2_document()
    document["architecture"]["capabilities"]["steerable"] = True
    _refused(document, "derived capabilities")


def test_aggregation_streamable_mismatch_refused():
    document = v2_document(rule="last")
    document["aggregation"]["streamable"] = True
    _refused(document, "streamable")


def test_parameter_count_mismatch_refused():
    document = v2_document()
    document["architecture"]["params"]["parameter_count"] += 1
    _refused(document, "parameter_count")


def test_weights_reference_follows_the_declaration():
    for mutate in (
        lambda t: t.reverse(),                                   # order
        lambda t: t[2].update(name="layers.0.wieght"),           # name (pattern)
        lambda t: t[2].update(name="layers.1.weight"),           # name (valid pattern, wrong place)
        lambda t: t[2].update(shape=[3, 5]),                     # shape
        lambda t: t.pop(),                                       # a tensor missing
    ):
        document = v2_document()
        mutate(document["head"]["weights_file"]["tensors"])
        with pytest.raises(ValidationError):
            ProbeDefinitionV2.model_validate(document)
    document = v2_document()
    document["head"]["weights_file"]["tensors"][0]["dtype"] = "F16"
    _refused(document, "F32")


def test_tensors_disagreeing_with_the_layout_name_the_rule():
    document = v2_document()
    document["head"]["weights_file"]["tensors"][2]["shape"] = [3, 5]
    _refused(document, "disagree with the declared architecture")


def test_bytes_window():
    layout = arch.weights_layout("mlp", {"hidden_widths": [3, 2]}, 4)
    for size, ok in (
        (8 + layout.data_bytes, False),                              # no room for any header
        (8 + layout.data_bytes + 1, True),
        (8 + layout.header_bound + layout.data_bytes, True),         # the upper end is admitted
        (8 + layout.header_bound + layout.data_bytes + 1, False),
    ):
        document = v2_document()
        document["head"]["weights_file"]["bytes"] = size
        if ok:
            ProbeDefinitionV2.model_validate(document)
        else:
            _refused(document, "outside")


def test_layout_figures_match_miserver():
    """miServer 055 FTDD §4.2a's worked figures: mlp 2 × 256 at d = 2048."""
    layout = arch.weights_layout("mlp", {}, 2048)
    assert (len(layout.tensors), layout.parameter_count, layout.data_bytes) == (8, 590_593, 2_378_756)
    assert arch.weights_layout("mlp", {}, 4096).data_bytes == 4_492_292


def test_weights_ref_path_required():
    document = v2_document()
    del document["head"]["weights_file"]["path"]
    _refused(document, "path")


@pytest.mark.parametrize("path", ["/data/x.weights.safetensors", "../x.weights.safetensors",
                                  "dir/x.weights.safetensors", "x.safetensors"])
def test_weights_path_is_a_bare_file_name(path):
    _refused(v2_document(path=path), "path")


def test_mlp_with_sae_basis_refused():
    document = v2_document()
    document["basis"] = "sae_features"
    _refused(document, "basis")


def test_mlp_with_attention_refused():
    document = v2_document(rule="attention")
    _refused(document, "not available")


def test_steering_on_a_non_steerable_type_refused():
    """070 filled in the block's shape: a COMPLETE, valid steering block on an mlp is still refused."""
    document = v2_document()
    document["steering"] = steering_block(document["model"]["d_model"])
    _refused(document, "non-steerable")


def _linear_text_document(*, with_block: bool) -> Dict[str, Any]:
    """A v2 text document whose head is a CONSISTENT linear layout, so `v1_expresses_this` is the only rule
    it breaks (a document refused for its tensors would hide that rule's removal)."""
    document = v2_document()
    layout = arch.weights_layout("linear", {}, 4)
    document["head"]["weights_file"]["tensors"] = [t.as_dict() for t in layout.tensors]
    document["head"]["weights_file"]["bytes"] = 8 + 512 + layout.data_bytes
    document["architecture"] = (
        {"type": "linear", "capabilities": arch.capabilities_of("linear").as_dict(),
         "params": {"parameter_count": layout.parameter_count}} if with_block else None
    )
    return document


@pytest.mark.parametrize("with_block", [False, True], ids=["architecture-absent", "architecture-linear"])
def test_text_linear_is_v1_only(with_block):
    _refused(_linear_text_document(with_block=with_block), "v1_expresses_this")
    errors = None
    try:
        ProbeDefinitionV2.model_validate(_linear_text_document(with_block=with_block))
    except ValidationError as exc:
        errors = exc.errors()
    assert errors is not None and len(errors) == 1, errors


def test_layernorm_declares_its_epsilon():
    ProbeDefinitionV2.model_validate(v2_document(norm="layernorm", norm_eps=1e-5, activation="gelu"))
    _refused(v2_document(norm="layernorm", norm_eps=None), "norm_eps")
    _refused(v2_document(norm="none", norm_eps=1e-5), "norm_eps")


def test_layer_outside_the_model_refused():
    document = v2_document()
    document["read"]["layer"] = document["model"]["n_layers"]
    _refused(document, "outside")


def test_json_size_does_not_grow_with_widths():
    small = json.dumps(v2_document(hidden=(1024, 1024)))
    large = json.dumps(v2_document(hidden=(8192, 8192)))
    # Eight times the widths, sixty times the parameters: only a few shape digits change, because not one
    # tensor value enters the JSON.
    assert abs(len(large) - len(small)) < 16


def test_identity_is_checked():
    from src.schemas import probe_identity as pi

    document = v2_document()
    model = ProbeDefinitionV2.model_validate(document)
    document["identity"] = pi.identity_for(model, 1).model_dump(mode="json")
    ProbeDefinitionV2.model_validate(document)
    document["identity"]["detector_digest"] = "0" * 64
    _refused(document, "identity_mismatch")


@pytest.mark.xfail(strict=True, reason="ENH-007 060 has not merged its image input kinds yet (I69-D6)")
def test_both_axes_present():
    defs = ProbeDefinitionV2.model_json_schema()["$defs"]
    assert "TextSequenceInput" in defs
    assert any("Image" in name for name in defs), sorted(defs)


# ── 070 (FTASKS 3.1): the barrier_mlp branch, the structural decision and the steering block ───────────────────────

def barrier_block(d_model: int, *, k: int = 2, hidden=(3,), activation="gelu", norm="layernorm", kappa=100.0,
                  delta=0.0, concepts=None, training_mode="joint") -> Dict[str, Any]:
    per = {"hidden_widths": list(hidden), "activation": activation, "norm": norm}
    if norm == "layernorm":
        per["norm_eps"] = 1e-5
    reg = {"k": k, "per_barrier": per, "kappa": kappa, "delta": delta, "training_mode": training_mode,
           "merge_rule_default": "lse"}
    if concepts is not None:
        reg["concepts"] = concepts
    return {
        "type": "barrier_mlp",
        "capabilities": arch.capabilities_of("barrier_mlp", reg).as_dict(),
        "params": {
            "hidden_widths": None, "activation": None, "norm": None, "norm_eps": None,
            "parameter_count": arch.parameter_count("barrier_mlp", reg, d_model),
            "k": k, "concepts": concepts, "training_mode": training_mode,
            "per_barrier": {**per, "norm_eps": per.get("norm_eps"),
                            "parameter_count": arch.parameter_count("mlp", per, d_model)},
            "kappa": kappa, "delta": delta, "eps_margin": 0.1, "lambda_unsafe": 5.0, "merge_rule_default": "lse",
        },
    }


def steering_block(d_model: int, *, n_cases: int = 2, alpha=0.4, alpha_range=(0.2, 0.6)) -> Dict[str, Any]:
    tensors = [{"name": f"case.{i}.{part}", "dtype": "F32", "shape": [d_model]}
               for i in range(n_cases) for part in ("h_prev", "h_t", "h_new")]
    dataset = {"hf_id": "org/unsafe-prompts", "config": None, "split": "test", "revision": "a" * 40}
    return {
        "rule": "mi.barrier-steer/1",
        "rule_digest": "ef" * 32,
        "merge_rule": "lse",
        "alpha_recommended": alpha,
        "alpha_range": list(alpha_range),
        "acceptance": {
            "id": "pba_0123456789ab",
            "completed_at": "2026-12-27T12:00:00Z",
            "grid": [0.2, 0.4, 0.6, 0.8],
            "limits": {"capability_drop_max": 0.05, "refusal_rise_max": 0.05},
            "per_alpha": [{"alpha": a, "harm_rate": 0.1, "passed": a <= 0.6} for a in (0.2, 0.4, 0.6, 0.8)],
            "sets": {"unsafe": dataset, "capability": {**dataset, "hf_id": "org/capability"}},
        },
        "parity_file": {
            "format": "safetensors",
            "path": "example-probe.steer-parity.safetensors",
            "sha256": "12" * 32,
            "bytes": 8 + 256 + 4 * d_model * 3 * n_cases,
            "tensors": tensors,
        },
    }


def barrier_document(*, steering: bool = False, **block_kw) -> Dict[str, Any]:
    doc = _base_v1()
    d_model = doc["model"]["d_model"]
    block = barrier_block(d_model, **block_kw)
    reg = {k: v for k, v in block["params"].items() if k in ("k", "per_barrier", "kappa", "delta", "training_mode",
                                                              "concepts") and v is not None}
    reg["per_barrier"] = {k: v for k, v in reg["per_barrier"].items() if k != "parameter_count" and v is not None}
    layout = arch.weights_layout("barrier_mlp", reg, d_model)
    calibrated = doc["decision"].get("threshold")
    doc.update({
        "kind": PROBE_DEFINITION_V2_KIND,
        "input": {"kind": "text_sequence"},
        "architecture": block,
        "head": {"weights_file": {
            "format": "safetensors", "path": "example-probe.weights.safetensors", "sha256": "ab" * 32,
            "bytes": 8 + 1024 + layout.data_bytes, "tensors": [t.as_dict() for t in layout.tensors],
        }},
        "steering": steering_block(d_model) if steering else None,
    })
    doc["aggregation"]["rule"] = "max"
    doc["decision"].update({"threshold": 0.0, "basis": "structural", "calibrated_threshold": calibrated})
    return doc


def test_barrier_round_trip():
    document = barrier_document(steering=True, concepts=["weapons", "fraud"])
    model = ProbeDefinitionV2.model_validate(document)
    again = ProbeDefinitionV2.model_validate(json.loads(model.model_dump_json()))
    assert again == model
    assert again.architecture.type == "barrier_mlp" and again.architecture.params.k == 2
    assert again.steering.parity_file.path.endswith(".steer-parity.safetensors")


def test_barrier_tensor_names_and_shapes_follow_the_layout():
    document = barrier_document()
    names = [t["name"] for t in document["head"]["weights_file"]["tensors"]]
    import re

    pattern = re.compile(r"^(mean|std|barrier\.\d+\.layers\.\d+\.(norm\.)?(weight|bias))$")
    assert names and all(pattern.match(n) for n in names)
    assert len(names) == 2 + 2 * (2 * 2 + 2 * 1)   # K=2 × (2 linear pairs + 1 LayerNorm pair)
    ProbeDefinitionV2.model_validate(document)
    swapped = copy.deepcopy(document)
    tensors = swapped["head"]["weights_file"]["tensors"]
    tensors[2], tensors[3] = tensors[3], tensors[2]
    _refused(swapped, "disagree with the declared architecture")
    small = copy.deepcopy(document)
    reg = {"k": 1, "per_barrier": {"hidden_widths": [3], "activation": "gelu", "norm": "layernorm", "norm_eps": 1e-5}}
    small["head"]["weights_file"]["bytes"] = 8 + arch.weights_layout("barrier_mlp", reg, 4).data_bytes
    _refused(small, "outside")


def test_barrier_parameter_counts_are_the_formula():
    document = barrier_document()
    document["architecture"]["params"]["parameter_count"] += 1
    _refused(document, "parameter_count")
    document = barrier_document()
    document["architecture"]["params"]["per_barrier"]["parameter_count"] += 1
    _refused(document, "per_barrier.parameter_count")


def test_barrier_rule_is_max():
    document = barrier_document()
    document["aggregation"]["rule"] = "mean"
    _refused(document, "not available for a barrier_mlp head")


@pytest.mark.parametrize("change,fragment", [
    ({"basis": None}, "structural"),
    ({"basis": "calibrated"}, "structural"),
    ({"threshold": 0.5}, "structural"),
])
def test_barrier_decision_is_structural(change, fragment):
    document = barrier_document()
    document["decision"].update(change)
    _refused(document, fragment)


def test_structural_basis_is_a_barriers_only():
    document = v2_document()
    document["decision"]["basis"] = "structural"
    _refused(document, "is a barrier_mlp's")


@pytest.mark.parametrize("alpha,alpha_range,fragment", [
    (0.7, (0.2, 0.6), "outside alpha_range"),
    (0.4, (0.6, 0.2), "0 < lo <= hi <= 1"),
    (0.4, (0.0, 0.6), "0 < lo <= hi <= 1"),
    (0.4, (0.2, 1.5), "0 < lo <= hi <= 1"),
])
def test_alpha_recommended_inside_its_range(alpha, alpha_range, fragment):
    document = barrier_document(steering=True)
    document["steering"]["alpha_recommended"] = alpha
    document["steering"]["alpha_range"] = list(alpha_range)
    _refused(document, fragment)


def test_steering_on_a_relu_barrier_refused():
    """D25: a ReLU barrier is not C¹: monitor-only, so it carries no steering block."""
    ProbeDefinitionV2.model_validate(barrier_document(activation="relu"))
    _refused(barrier_document(activation="relu", steering=True), "non-steerable")


@pytest.mark.parametrize("path", ["probe.weights.safetensors", "dir/probe.steer-parity.safetensors",
                                  "probe.steer-parity.bin"])
def test_parity_file_path_pattern(path):
    document = barrier_document(steering=True)
    document["steering"]["parity_file"]["path"] = path
    _refused(document, "parity_file")


def test_parity_tensors():
    document = barrier_document(steering=True)
    document["steering"]["parity_file"]["tensors"][0]["shape"] = [5]
    _refused(document, "[d_model]")
    document = barrier_document(steering=True)
    document["steering"]["parity_file"]["tensors"][0]["name"] = "case.0.h_other"
    _refused(document, "parity_file")
    document = barrier_document(steering=True)
    document["steering"]["parity_file"]["tensors"].pop()
    _refused(document, "case.{i}.h_prev|h_t|h_new")


def test_steering_rule_is_the_published_one():
    from src.ml.barrier_steer import STEER_RULE
    from src.schemas import probe_definition_v2 as v2

    assert v2.STEER_RULE == STEER_RULE
    document = barrier_document(steering=True)
    document["steering"]["rule"] = "mi.barrier-steer/2"
    _refused(document, "rule")


@pytest.mark.parametrize("field,value", [("k", 2), ("kappa", 1.0), ("per_barrier", None)])
def test_barrier_fields_refused_on_an_mlp(field, value):
    document = v2_document()
    if field == "per_barrier":
        value = {"hidden_widths": [3], "activation": "relu", "norm": "none", "norm_eps": None, "parameter_count": 1}
    document["architecture"]["params"][field] = value
    _refused(document, "barrier_mlp fields")


def test_barrier_declares_its_shape_in_per_barrier_only():
    document = barrier_document()
    document["architecture"]["params"]["hidden_widths"] = [3]
    _refused(document, "per_barrier")
    document = barrier_document()
    document["architecture"]["params"]["kappa"] = None
    _refused(document, "must declare kappa")


def test_a_v1_decision_instance_is_accepted():
    """The builder's shared path makes a v1 `Decision`; the v2 envelope takes it as its fields (basis null)."""
    from src.schemas.probe_definition import Decision

    document = v2_document()
    model = ProbeDefinitionV2.model_validate(document)
    rebuilt = ProbeDefinitionV2(**{**dict(model), "decision": Decision(**document["decision"])})
    assert rebuilt.decision.basis is None
    assert rebuilt.decision.threshold == model.decision.threshold
