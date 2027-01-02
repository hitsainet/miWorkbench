"""Regression tests from the independent 069-A review (0xcc/reviews/069A_review_2026-12-27.md). No database.

Each test pins a load-bearing line that a mutation removed WITHOUT any test going red (see the review's mutation
table). Every one was proved red against its mutation before it was committed.
"""
from __future__ import annotations

import dataclasses
import json
import struct

import pytest
from pydantic import ValidationError

from src.ml import probe_architectures as arch
from src.ml.safetensors_stream import read_header
from src.schemas.probe_definition_v2 import ArchitectureBlock, ProbeDefinitionV2
from src.services import probe_size

from test_probe_definition_v2 import _base_v1, _refused, mlp_block, v2_document

CASES = _base_v1.__globals__["CASES"]


def _sae_block():
    cases = json.loads(CASES.read_text())
    return next(c["document"] for c in cases["cases"] if c["name"] == "sae")["sae"]


@pytest.fixture
def mlp_spec_as(monkeypatch):
    """Swap the live `mlp` registration's capabilities for the duration of a test (070-shaped types)."""
    def _swap(**caps):
        spec = arch.PROBE_ARCHITECTURES["mlp"]
        new = dataclasses.replace(spec, capabilities=dataclasses.replace(spec.capabilities, **caps))
        monkeypatch.setitem(arch.PROBE_ARCHITECTURES, "mlp", new)
    return _swap


# ── v2 validators ──────────────────────────────────────────────────────────────────────────────────────────────
def test_an_architecture_that_cannot_stream_makes_a_streamable_rule_unstreamable(mlp_spec_as):
    """`_rule_and_basis_are_allowed`'s streamable comparison: v1's Aggregation check sees only the rule."""
    mlp_spec_as(streamable=False)
    document = v2_document(rule="mean")
    document["architecture"]["capabilities"]["streamable"] = False
    document["aggregation"]["streamable"] = True  # true for the rule, false for the head
    _refused(document, "the rule and the architecture make it False")


def test_the_consistent_document_for_a_type_that_cannot_stream_validates(mlp_spec_as):
    """m-1 (069-A review, fixed): exactly rule ∧ architecture validates. Before the fix v1's `Aggregation` tied
    `streamable` to the rule alone, so for this head the consistent `False` was refused too and no document existed."""
    mlp_spec_as(streamable=False)
    document = v2_document(rule="mean")
    document["architecture"]["capabilities"]["streamable"] = False
    document["aggregation"]["streamable"] = False
    model = ProbeDefinitionV2.model_validate(document)
    assert model.aggregation.streamable is False
    again = ProbeDefinitionV2.model_validate(json.loads(model.model_dump_json()))
    assert again == model


def test_a_rule_that_cannot_stream_never_streams_in_a_v2_block():
    """The half v2's block keeps on its own: `last` needs the final token, whatever the head."""
    from src.schemas.probe_definition_v2 import Aggregation

    with pytest.raises(ValidationError, match="cannot be computed incrementally"):
        Aggregation(rule="last", streamable=True)
    assert Aggregation(rule="last", streamable=False).streamable is False
    # A streamable rule under a head that cannot stream: the block alone accepts False (the document decides).
    assert Aggregation(rule="mean", streamable=False).streamable is False


def test_a_v1_aggregation_is_taken_as_its_fields_by_a_v2_document():
    """The builder's v1 path hands v2 a v1 block for a streaming head; it is re-checked as v2's, not refused."""
    from src.schemas.probe_definition import Aggregation as AggregationV1
    from src.schemas.probe_definition_v2 import Aggregation

    document = v2_document(rule="mean")
    document["aggregation"] = AggregationV1(rule="mean", streamable=True)
    model = ProbeDefinitionV2.model_validate(document)
    assert type(model.aggregation) is Aggregation and model.aggregation.streamable is True


def test_the_builder_makes_v2_blocks_for_every_type_but_linear():
    """The builder's caller line: a v1 block for a non-streamable mlp head would refuse the build (m-1)."""
    from src.schemas.probe_definition import Aggregation as AggregationV1
    from src.schemas.probe_definition_v2 import Aggregation
    from src.services.probe_definition_builder import _aggregation_class

    assert _aggregation_class("linear") is AggregationV1
    for name in ("mlp", "barrier_mlp"):
        assert _aggregation_class(name) is Aggregation


def test_the_v2_schema_keeps_v1s_aggregation_block():
    """Byte-identity of the published v2 schema depends on the subclass adding no field and keeping the docstring."""
    from src.schemas.probe_definition import Aggregation as AggregationV1
    from src.schemas.probe_definition_v2 import Aggregation

    assert Aggregation.model_json_schema() == AggregationV1.model_json_schema()


def test_an_sae_basis_with_its_sae_block_is_still_refused_for_mlp():
    """`basis not in spec.allowed_bases`: with the `sae` block present, nothing else refuses it."""
    document = v2_document()
    document["basis"] = "sae_features"
    document["sae"] = _sae_block()
    _refused(document, "basis 'sae_features' is not available for a mlp head")


def test_an_sae_block_on_a_residual_probe_is_refused():
    document = v2_document()
    document["sae"] = _sae_block()
    _refused(document, "the `sae` block is present exactly when")


def test_a_linear_block_declares_no_mlp_params():
    with pytest.raises(ValidationError, match="a linear head declares no"):
        ArchitectureBlock.model_validate({
            "type": "linear",
            "capabilities": arch.capabilities_of("linear").as_dict(),
            "params": {"hidden_widths": [3], "parameter_count": 5},
        })


def test_an_mlp_block_must_declare_its_shape():
    block = mlp_block(4)
    block["params"]["activation"] = None
    with pytest.raises(ValidationError, match="an mlp head must declare activation"):
        ArchitectureBlock.model_validate(block)


def test_a_non_hex_weights_digest_is_refused():
    """The HEX64 pattern on `head.weights_file.sha256`, behaviourally (not only through the published schema)."""
    _refused(v2_document(sha256="zz" * 32), "sha256")
    _refused(v2_document(sha256="AB" * 32), "sha256")


# ── registry ───────────────────────────────────────────────────────────────────────────────────────────────────
def test_steerable_needs_a_c1_activation(mlp_spec_as):
    mlp_spec_as(steerable=True)
    assert arch.capabilities_of("mlp", {"activation": "relu"}).steerable is False
    assert arch.capabilities_of("mlp", {"activation": "gelu"}).steerable is True


def test_a_reserved_name_says_it_is_reserved():
    with pytest.raises(arch.ArchitectureNotAvailable) as info:
        arch.capabilities_of("kernel")
    assert info.value.reason.startswith("reserved:")


# ── header reader and ceiling ──────────────────────────────────────────────────────────────────────────────────
def _raw_safetensors(path, header, data=b""):
    text = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(text)) + text + data)


def test_a_header_that_is_not_an_object_is_refused(tmp_path):
    path = tmp_path / "x.safetensors"
    _raw_safetensors(path, [1, 2])
    with pytest.raises(ValueError, match="not a JSON object"):
        read_header(path)


@pytest.fixture
def _no_memo():
    probe_size._MEMO.clear()
    yield
    probe_size._MEMO.clear()


@pytest.mark.parametrize("offsets", [[8, 4], [-4, 4], [0, 4.0]])
def test_bad_data_offsets_fall_back_to_file_sizes(tmp_path, _no_memo, offsets):
    path = tmp_path / "model.safetensors"
    _raw_safetensors(path, {"a": {"dtype": "F32", "shape": [1], "data_offsets": offsets}}, b"\0" * 8)
    header, files = probe_size.checkpoint_bytes(tmp_path)
    assert header is None
    assert files == path.stat().st_size


def test_a_mixed_checkpoint_is_measured_by_its_safetensors_headers(tmp_path, _no_memo):
    """D20: file sizes are the fallback only when there are NO safetensors files."""
    _raw_safetensors(tmp_path / "model.safetensors",
                     {"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}, b"\0" * 16)
    (tmp_path / "pytorch_model.bin").write_bytes(b"\0" * 1000)
    (tmp_path / "training_args.bin").write_bytes(b"\0" * 10)
    header, _ = probe_size.checkpoint_bytes(tmp_path)
    assert header == 16
    assert probe_size.resolve_ceiling(None, *probe_size.checkpoint_bytes(tmp_path)).basis == "checkpoint_headers"


def test_a_symlinked_blob_is_counted_once(tmp_path, _no_memo):
    """HF caches symlink snapshot names into blobs: one real file, two names."""
    blob = tmp_path / "blobs" / "abc"
    blob.parent.mkdir()
    _raw_safetensors(blob, {"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}, b"\0" * 8)
    snap = tmp_path / "snapshots" / "r1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "copy.safetensors").symlink_to(blob)
    assert probe_size.checkpoint_bytes(tmp_path)[0] == 8


# ── head ───────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("norm,norm_eps", [("none", None), ("layernorm", 1e-5)])
def test_a_head_builds_from_the_contracts_own_params_block(norm, norm_eps):
    """`MlpHead.from_tensors(document.architecture.params, …)` — the block a consumer holds — must build."""
    import torch

    from src.ml.mlp_head import MlpHead

    document = ProbeDefinitionV2.model_validate(v2_document(norm=norm, norm_eps=norm_eps))
    tensors = {s.name: torch.ones(s.shape) for s in arch.tensor_manifest(
        "mlp", document.architecture.registry_params(), document.model.d_model)}
    from_contract = MlpHead.from_tensors(document.architecture.params, tensors)
    from_registry = MlpHead.from_tensors(document.architecture.registry_params(), tensors)
    x = torch.randn(2, 3, document.model.d_model)
    assert torch.equal(from_contract.token_scores(x), from_registry.token_scores(x))
    assert from_contract.norm == norm
