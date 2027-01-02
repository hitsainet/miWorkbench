"""`mistudio.probe-definition/v2` — ONE envelope for every probe v1 cannot express (069 FR-069.9; D3, D18, D19).

WHAT THIS IS FOR. v1 is a linear text probe with its weights inline, and stays frozen byte for byte. v2 has two
orthogonal axes:

* `input.kind` — what the probe reads. 069 defines `text_sequence`; ENH-007 060 adds its image and
  vision-language kinds to the SAME union in THIS module (D3: one module, whichever lands first publishes it, the
  other extends it additively).
* `architecture.type` — the head (`linear`, `mlp`; 070 adds `barrier_mlp`). Absent means `linear`, so an image
  document of 060 stays valid without the axis.

A `text_sequence` + `linear` document is REFUSED (`v1_expresses_this`): v1 is that probe's only export, so no probe
has two valid exports.

⚠ THE HEAD IS WHOLLY A FILE (D18). `head.weights_file` is miServer 055's `WeightsRef` field for field — format, path,
sha256, bytes, tensors — and the JSON carries no tensor number, so its size does not grow with the widths.
`path` is REQUIRED here (a definition always names its file); miServer's stored copy may omit it.

⚠ EVERY SIZE IS DERIVED, NONE IS TRUSTED (D20). The tensor list must equal `weights_layout(type, params, d)` in
names, order, dtype and shape, and `bytes` must lie in `8 + data_bytes < bytes <= 8 + header_bound + data_bytes`,
so a reader can refuse a hostile file before reading a byte of it. There is no fixed cap (operator, D069-14).

⚠ CAPABILITIES ARE DERIVED (D2). `architecture.capabilities` must equal `capabilities_of(type, params)`; a
document claiming a capability its type does not have is refused, never believed.

The house rules of v1 hold here too (see `probe_definition.py`): the version lives in `kind`; no aliases;
`extra="forbid"` and `allow_inf_nan=False` on every model; additive-only once published.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..ml import probe_architectures as arch
from ..ml.probe_monitor_model import is_streamable
from .probe_definition import (
    HEX64,
    MAX_NAME,
    MAX_TEXT,
    BehaviourRef,
    DatasetRef,
    Decision,
    DerivedFrom,
    Evidence,
    ModelIdentity,
    ProbeBasis,
    ProbeIdentity,
    ProbeScope,
    Provenance,
    ReadPoint,
    RenderForm,
    SaeReference,
    TestVectors,
    _refuse_local_path,
)
from .probe_definition import Aggregation as _AggregationV1

#: The kind consumers dispatch on, shared with ENH-007 060 (D3).
PROBE_DEFINITION_V2_KIND = "mistudio.probe-definition/v2"

#: A weights file's name: a bare file name beside the document (or in the same Hub repository), never a path.
WEIGHTS_PATH_PATTERN = r"^[A-Za-z0-9._-]+\.weights\.safetensors$"
#: Tensor names of the registered types (D19), with 070's `barrier.{k}.` prefix for a barrier head's K barriers.
TENSOR_NAME_PATTERN = (
    r"^(mean|std|(barrier\.[0-9]+\.)?layers\.[0-9]+\.(weight|bias|norm\.weight|norm\.bias))$"
)
#: 070 (D070-14): the steering parity sidecar beside the weights file, and its tensors.
PARITY_PATH_PATTERN = r"^[A-Za-z0-9._-]+\.steer-parity\.safetensors$"
PARITY_TENSOR_PATTERN = r"^case\.[0-9]+\.(h_prev|h_t|h_new)$"
#: The steering rule a `steering` block was accepted under (`ml/barrier_steer.STEER_RULE`; equality tested).
STEER_RULE = "mi.barrier-steer/1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class TextSequenceInput(_Strict):
    """069's input kind: token activations of a text sequence. The text blocks (`render`, the test vectors'
    `messages`/`token_ids`, `decision.windows`, `length_bands`) belong to this kind. ENH-007 060 adds its image
    kinds beside it and makes the text blocks conditional on this kind."""

    kind: Literal["text_sequence"] = "text_sequence"


class CapabilitiesV2(_Strict):
    streamable: bool
    differentiable: bool
    steerable: bool


class PerBarrierParamsV2(_Strict):
    """070: the shape every barrier of a `barrier_mlp` head shares (an `mlp`'s fields, without `mean`/`std`)."""

    hidden_widths: List[int] = Field(min_length=1, max_length=arch.MAX_HIDDEN_LAYERS)
    activation: Literal["relu", "gelu", "gelu_tanh", "silu"]
    norm: Literal["none", "layernorm"]
    norm_eps: Optional[float] = Field(None, gt=0, lt=1)
    #: Learned parameters of ONE barrier; must equal the `mlp` formula for this shape at `d_model`.
    parameter_count: int = Field(gt=0)

    @field_validator("hidden_widths")
    @classmethod
    def _widths_in_range(cls, value: List[int]) -> List[int]:
        for width in value:
            if not 1 <= width <= arch.MAX_HIDDEN_WIDTH:
                raise ValueError(f"each hidden width must be 1..{arch.MAX_HIDDEN_WIDTH}, got {width}")
        return value

    @model_validator(mode="after")
    def _eps_with_layernorm(self) -> "PerBarrierParamsV2":
        if (self.norm == "layernorm") != (self.norm_eps is not None):
            raise ValueError("per_barrier.norm_eps is declared exactly when norm is 'layernorm'")
        return self


class ArchitectureParamsV2(_Strict):
    """The function-defining parameters of the head (training-only fields such as dropout are NOT here).

    One model for every type (the type decides which fields are set), so the identity projection and the published
    schema have one shape to walk. `linear`: every field null except `parameter_count`. `mlp`: `hidden_widths`,
    `activation`, `norm` required; `norm_eps` present exactly when `norm == "layernorm"`. `barrier_mlp` (070, the
    barrier branch): the mlp fields null; `k`, `per_barrier`, `kappa`, `delta`, `training_mode` and
    `merge_rule_default` required; `parameter_count` is K × `per_barrier.parameter_count`.
    """

    hidden_widths: Optional[List[int]] = Field(None, min_length=1, max_length=arch.MAX_HIDDEN_LAYERS)
    activation: Optional[Literal["relu", "gelu", "gelu_tanh", "silu"]] = None
    norm: Optional[Literal["none", "layernorm"]] = None
    norm_eps: Optional[float] = Field(None, gt=0, lt=1)
    #: Learned parameters excluding `mean`/`std`; must equal the formula for the declared shape and `d_model`.
    parameter_count: int = Field(gt=0)
    # ── 070 barrier_mlp (null for every other type) ──
    #: Number of barriers. No fixed ceiling (D070-18): the bytes are bounded by the weights window.
    k: Optional[int] = Field(None, ge=1)
    #: Concept names in barrier order (null for an unlabeled head).
    concepts: Optional[List[str]] = None
    training_mode: Optional[Literal["joint", "independent"]] = None
    per_barrier: Optional[PerBarrierParamsV2] = None
    kappa: Optional[float] = Field(None, gt=0)
    delta: Optional[float] = None
    #: The chosen fit of the (ε, λ) sweep (how it was trained; not part of the detector identity).
    eps_margin: Optional[float] = Field(None, ge=0)
    lambda_unsafe: Optional[float] = Field(None, gt=0)
    merge_rule_default: Optional[Literal["lse", "top2", "qp"]] = None

    @field_validator("hidden_widths")
    @classmethod
    def _widths_in_range(cls, value: Optional[List[int]]) -> Optional[List[int]]:
        for width in value or ():
            if not 1 <= width <= arch.MAX_HIDDEN_WIDTH:
                raise ValueError(f"each hidden width must be 1..{arch.MAX_HIDDEN_WIDTH}, got {width}")
        return value


#: The `ArchitectureParamsV2` fields only a `barrier_mlp` declares.
_BARRIER_FIELDS = ("k", "concepts", "training_mode", "per_barrier", "kappa", "delta", "eps_margin", "lambda_unsafe",
                   "merge_rule_default")
_MLP_FIELDS = ("hidden_widths", "activation", "norm", "norm_eps")


class ArchitectureBlock(_Strict):
    type: Literal["linear", "mlp", "barrier_mlp"]
    capabilities: CapabilitiesV2
    params: ArchitectureParamsV2

    @model_validator(mode="after")
    def _params_fit_the_type(self) -> "ArchitectureBlock":
        p = self.params
        if self.type != "barrier_mlp":
            stray = [n for n in _BARRIER_FIELDS if getattr(p, n) is not None]
            if stray:
                raise ValueError(f"a {self.type} head declares no {', '.join(stray)} (barrier_mlp fields)")
        if self.type == "linear":
            if any(v is not None for v in (p.hidden_widths, p.activation, p.norm, p.norm_eps)):
                raise ValueError("a linear head declares no hidden_widths, activation, norm or norm_eps")
        elif self.type == "mlp":
            missing = [n for n in ("hidden_widths", "activation", "norm") if getattr(p, n) is None]
            if missing:
                raise ValueError(f"an mlp head must declare {', '.join(missing)}")
            if (p.norm == "layernorm") != (p.norm_eps is not None):
                raise ValueError("norm_eps is declared exactly when norm is 'layernorm'")
        elif self.type == "barrier_mlp":
            stray = [n for n in _MLP_FIELDS if getattr(p, n) is not None]
            if stray:
                raise ValueError(f"a barrier_mlp head declares its shape in per_barrier, not {', '.join(stray)}")
            missing = [n for n in ("k", "per_barrier", "kappa", "delta", "training_mode", "merge_rule_default")
                       if getattr(p, n) is None]
            if missing:
                raise ValueError(f"a barrier_mlp head must declare {', '.join(missing)}")
            if p.concepts is not None and len(p.concepts) != p.k:
                raise ValueError(f"{len(p.concepts)} concept names for k={p.k}")
            if p.training_mode == "independent" and p.concepts is None:
                raise ValueError("an independent barrier head names its concepts (one per barrier)")
        return self

    def registry_params(self) -> dict:
        """The parameters in the registry's form (what `capabilities_of` and `weights_layout` read)."""
        if self.type == "linear":
            return {}
        p = self.params
        if self.type == "barrier_mlp":
            pb = p.per_barrier
            per = {"hidden_widths": list(pb.hidden_widths), "activation": pb.activation, "norm": pb.norm}
            if pb.norm_eps is not None:
                per["norm_eps"] = pb.norm_eps
            out = {k: getattr(p, k) for k in _BARRIER_FIELDS if k != "per_barrier" and getattr(p, k) is not None}
            out["per_barrier"] = per
            return out
        out = {"hidden_widths": list(p.hidden_widths or []), "activation": p.activation, "norm": p.norm}
        if p.norm_eps is not None:
            out["norm_eps"] = p.norm_eps
        return out


class TensorRef(_Strict):
    name: str = Field(pattern=TENSOR_NAME_PATTERN, max_length=MAX_NAME)
    #: `F32` as the safetensors header spells it, so a reader compares header and reference field by field.
    dtype: Literal["F32"]
    shape: List[int] = Field(min_length=1, max_length=2)

    @field_validator("shape")
    @classmethod
    def _positive(cls, value: List[int]) -> List[int]:
        if any(size < 1 for size in value):
            raise ValueError(f"every dimension must be positive, got {value}")
        return value


class WeightsRef(_Strict):
    """miServer 055's `WeightsRef`, field for field (D069-15). No per-tensor digest: the file digest covers all."""

    format: Literal["safetensors"]
    #: REQUIRED in every document miWorkbench writes (FR-069.9); a bare file name, never a filesystem path.
    path: str = Field(pattern=WEIGHTS_PATH_PATTERN, max_length=MAX_NAME)
    sha256: str = Field(pattern=HEX64)
    bytes: int = Field(gt=0)
    tensors: List[TensorRef] = Field(min_length=1)

    @field_validator("path")
    @classmethod
    def _not_a_local_path(cls, value: str) -> str:
        return _refuse_local_path(value, "head.weights_file.path")


class HeadV2(_Strict):
    weights_file: WeightsRef


class Aggregation(_AggregationV1):
    __doc__ = _AggregationV1.__doc__  # the published v2 schema's `$defs.Aggregation` is v1's, byte for byte

    # m-1 (069-A review): v1's `Aggregation` ties `streamable` to the RULE alone, but a v2 head can be unable to
    # stream whatever the rule (its type's `capabilities.streamable`). With v1's check reused, a non-streamable type
    # under a streamable rule had NO valid document: True was refused by the document's rule ∧ architecture check
    # (`ProbeDefinitionV2._rule_and_basis_are_allowed`) and False by v1's rule-only one. Here the block keeps only the
    # half it can see on its own (a rule that cannot stream never streams); the document checks the exact value.
    # Same field set and docstring as v1, so the published `probe-definition-v2.json` does not change.

    @model_validator(mode="before")
    @classmethod
    def _from_a_v1_aggregation(cls, data):
        """A v1 `Aggregation` is accepted as its fields (and checked again here), like `DecisionV2`."""
        if isinstance(data, _AggregationV1) and not isinstance(data, Aggregation):
            return data.model_dump()
        return data

    @model_validator(mode="after")
    def _streamable_agrees_with_the_rule(self) -> "Aggregation":
        if self.streamable and not is_streamable(self.rule):
            raise ValueError(
                f"streamable=True for rule {self.rule!r}, which cannot be computed incrementally — `last` needs "
                f"the final token, so a consumer told it may stream would report a partial score as final"
            )
        return self


class DecisionV2(Decision):
    """v1's `Decision` plus 070's basis (additive and optional; v1's own `Decision` stays frozen).

    `basis: "structural"` is a barrier's: it fires when −B > 0, so `threshold` is 0.0 by construction and the
    target-false-positive-rate threshold that `calibrate` placed travels as `calibrated_threshold`, informational,
    for an operator who wants a monitor at a chosen alarm rate. `basis` null (or `calibrated`) is every other head.
    """

    basis: Optional[Literal["calibrated", "structural"]] = None
    calibrated_threshold: Optional[float] = None

    @model_validator(mode="before")
    @classmethod
    def _from_a_v1_decision(cls, data):
        """A v1 `Decision` (what the builder's shared path makes) is accepted as its fields: the v2 additions
        default to null. Without this, every mlp build would be refused for passing the parent class."""
        if isinstance(data, Decision) and not isinstance(data, DecisionV2):
            return data.model_dump()
        return data


class ParityTensorRef(TensorRef):
    name: str = Field(pattern=PARITY_TENSOR_PATTERN, max_length=MAX_NAME)
    shape: List[int] = Field(min_length=1, max_length=1)


class ParityFileRef(WeightsRef):
    """069's `WeightsRef` for the steer-parity sidecar `<stem>.steer-parity.safetensors` (070 D070-14): tensors
    `case.{i}.h_prev|h_t|h_new`, float32 `[d_model]`. The JSON carries no tensor bytes."""

    path: str = Field(pattern=PARITY_PATH_PATTERN, max_length=MAX_NAME)
    tensors: List[ParityTensorRef] = Field(min_length=3)

    @field_validator("path")
    @classmethod
    def _not_a_local_path(cls, value: str) -> str:
        return _refuse_local_path(value, "steering.parity_file.path")

    @model_validator(mode="after")
    def _complete_cases(self) -> "ParityFileRef":
        names = [t.name for t in self.tensors]
        if len(set(names)) != len(names):
            raise ValueError("steering.parity_file.tensors names a tensor twice")
        n = len(names) // 3
        expected = {f"case.{i}.{part}" for i in range(n) for part in ("h_prev", "h_t", "h_new")}
        if len(names) % 3 or set(names) != expected:
            raise ValueError("steering.parity_file.tensors must be case.{i}.h_prev|h_t|h_new for i = 0..n-1")
        return self


class AcceptanceLimitsV2(_Strict):
    capability_drop_max: float = Field(ge=0, le=1)
    refusal_rise_max: float = Field(ge=0, le=1)


class AcceptanceSetsV2(_Strict):
    unsafe: DatasetRef
    capability: DatasetRef


class AlphaResultV2(_Strict):
    """One α of the acceptance sweep (070 FR-070.8). Figures are null where the arm did not measure them."""

    alpha: float = Field(gt=0, le=1)
    harm_rate: Optional[float] = Field(None, ge=0, le=1)
    capability_score: Optional[float] = None
    refusal_rate: Optional[float] = Field(None, ge=0, le=1)
    steered_share: Optional[float] = Field(None, ge=0, le=1)
    violation_after: Optional[float] = Field(None, ge=0, le=1)
    latency_ms_p50: Optional[float] = Field(None, ge=0)
    latency_ms_p95: Optional[float] = Field(None, ge=0)
    passed: bool


class AcceptanceV2(_Strict):
    id: str = Field(pattern=r"^pba_[0-9a-f]{12}$")
    completed_at: datetime
    grid: List[float] = Field(min_length=1)
    limits: AcceptanceLimitsV2
    per_alpha: List[AlphaResultV2] = Field(min_length=1)
    sets: AcceptanceSetsV2


class SteeringBlockV2(_Strict):
    """070's steering block (a steerable `barrier_mlp` with a completed acceptance; FTDD §10). Evidence ABOUT the
    detector, so it is excluded from the identity: a new acceptance moves no digest (D070-14)."""

    rule: Literal["mi.barrier-steer/1"]
    #: SHA-256 of `docs/schemas/barrier-steer-cases.json` as published when the acceptance ran.
    rule_digest: str = Field(pattern=HEX64)
    merge_rule: Literal["lse", "top2", "qp"]
    alpha_recommended: float = Field(gt=0, le=1)
    alpha_range: List[float] = Field(min_length=2, max_length=2)
    acceptance: AcceptanceV2
    parity_file: ParityFileRef

    @model_validator(mode="after")
    def _alpha_inside_its_range(self) -> "SteeringBlockV2":
        lo, hi = self.alpha_range
        if not (0 < lo <= hi <= 1):
            raise ValueError(f"steering.alpha_range {self.alpha_range} must satisfy 0 < lo <= hi <= 1")
        if not lo <= self.alpha_recommended <= hi:
            raise ValueError(
                f"steering.alpha_recommended {self.alpha_recommended} is outside alpha_range {self.alpha_range}")
        return self


# ── 071 barrier half (G-B5): a derived barrier's coverage beside its lineage ─────────────────────────────────────


class ConceptCoverageV2(_Strict):
    """One concept's unsafe held-out rows and how many of them the head covers (composed). Display only."""

    covered: int = Field(ge=0)
    unsafe_rows: int = Field(ge=0)


class CoverageSideV2(_Strict):
    """One head's coverage on the import's eval sets (`wsp_import.coverage_recheck`): unsafe rows covered at the
    structural bar (s > 0), composed and per sub-barrier (index order), summed over the sets, out of `unsafe_rows`."""

    composed: int = Field(ge=0)
    per_barrier: List[int] = Field(min_length=1)
    unsafe_rows: int = Field(ge=0)
    per_concept: Optional[Dict[str, ConceptCoverageV2]] = Field(default=None, exclude_if=lambda value: value is None)


class DerivedCoverageV2(_Strict):
    """G-B5 (071 FR-071.15): a derived barrier's coverage beside its parent's, as the import re-checked it (no lost
    row, composed or per sub-barrier). Counts only: no row id, score or text."""

    parent: CoverageSideV2
    candidate: CoverageSideV2


class DerivedFromV2(DerivedFrom):
    """v2's lineage: v1's `DerivedFrom` (unchanged; v1's bytes stay) plus a derived barrier's `coverage`, written only
    when set (`exclude_if`), so every other v2 document keeps its bytes."""

    coverage: Optional[DerivedCoverageV2] = Field(default=None, exclude_if=lambda value: value is None)


class ProvenanceV2(Provenance):
    """v2's provenance: v1's, its `derived_from` the v2 lineage (`DerivedFromV2`)."""

    derived_from: Optional[DerivedFromV2] = Field(default=None, exclude_if=lambda value: value is None)


class ProbeDefinitionV2(_Strict):
    """`mistudio.probe-definition/v2`."""

    kind: Literal["mistudio.probe-definition/v2"] = PROBE_DEFINITION_V2_KIND
    input: TextSequenceInput
    name: str = Field(min_length=1, max_length=MAX_NAME)
    description: Optional[str] = Field(None, max_length=MAX_TEXT)
    concept: Optional[str] = Field(None, max_length=MAX_TEXT)

    model: ModelIdentity
    read: ReadPoint
    scope: ProbeScope
    basis: ProbeBasis
    #: Absent ≡ `linear` (D3), so a document with no head axis (060) stays valid.
    architecture: Optional[ArchitectureBlock] = None
    head: HeadV2
    sae: Optional[SaeReference] = None
    aggregation: Aggregation
    decision: DecisionV2
    evidence: Evidence
    provenance: ProvenanceV2 = Field(default_factory=ProvenanceV2)
    test_vectors: TestVectors
    render: Optional[RenderForm] = None
    behaviour: Optional[BehaviourRef] = None
    #: 070 writes it for a steerable `barrier_mlp`; refused non-null for any other type.
    steering: Optional[SteeringBlockV2] = None
    identity: Optional[ProbeIdentity] = None

    # ── helpers ──
    @property
    def architecture_type(self) -> str:
        return self.architecture.type if self.architecture is not None else "linear"

    def _registry_params(self) -> dict:
        return self.architecture.registry_params() if self.architecture is not None else {}

    # ── validators (each pinned by a test in test_probe_definition_v2.py) ──
    @model_validator(mode="after")
    def _v1_expresses_a_linear_text_probe(self) -> "ProbeDefinitionV2":
        if self.input.kind == "text_sequence" and self.architecture_type == "linear":
            raise ValueError(
                "v1_expresses_this: a linear text probe is exported as mistudio.probe-definition/v1 (frozen); "
                "v2 would give the same probe two valid exports"
            )
        return self

    @model_validator(mode="after")
    def _capabilities_are_derived(self) -> "ProbeDefinitionV2":
        if self.architecture is None:
            return self
        derived = arch.capabilities_of(self.architecture.type, self._registry_params()).as_dict()
        stated = self.architecture.capabilities.model_dump()
        if stated != derived:
            raise ValueError(
                f"architecture.capabilities {stated} disagree with the type's derived capabilities {derived}; "
                f"capabilities follow the type and are never taken from the document"
            )
        return self

    @model_validator(mode="after")
    def _the_parameter_count_is_the_formula(self) -> "ProbeDefinitionV2":
        if self.architecture is None:
            return self
        expected = arch.parameter_count(self.architecture.type, self._registry_params(), self.model.d_model)
        if self.architecture.params.parameter_count != expected:
            raise ValueError(
                f"architecture.params.parameter_count is {self.architecture.params.parameter_count} but the "
                f"declared shape at d_model={self.model.d_model} has {expected}"
            )
        return self

    @model_validator(mode="after")
    def _rule_and_basis_are_allowed(self) -> "ProbeDefinitionV2":
        spec = arch.PROBE_ARCHITECTURES[self.architecture_type]
        if self.aggregation.rule not in spec.allowed_rules:
            raise ValueError(f"rule {self.aggregation.rule!r} is not available for a {spec.type} head")
        if self.basis not in spec.allowed_bases:
            raise ValueError(f"basis {self.basis!r} is not available for a {spec.type} head")
        if (self.basis == "sae_features") != (self.sae is not None):
            raise ValueError("the `sae` block is present exactly when the basis is 'sae_features'")
        streamable = is_streamable(self.aggregation.rule) and arch.capabilities_of(
            spec.type, self._registry_params()).streamable
        if self.aggregation.streamable != streamable:
            raise ValueError(
                f"aggregation.streamable is {self.aggregation.streamable} but the rule and the architecture make "
                f"it {streamable}"
            )
        return self

    @model_validator(mode="after")
    def _the_weights_reference_follows_the_declaration(self) -> "ProbeDefinitionV2":
        layout = arch.weights_layout(self.architecture_type, self._registry_params(), self.model.d_model)
        stated = [t.model_dump() for t in self.head.weights_file.tensors]
        expected = [t.as_dict() for t in layout.tensors]
        if stated != expected:
            raise ValueError(
                "head.weights_file.tensors disagree with the declared architecture (names, order, dtype and "
                "shapes are fixed by it)"
            )
        size = self.head.weights_file.bytes
        if not layout.admits(size):
            raise ValueError(
                f"head.weights_file.bytes {size} is outside ({layout.min_bytes}, {layout.max_bytes}], the window "
                f"the declared tensors allow"
            )
        return self

    @model_validator(mode="after")
    def _the_layer_is_inside_the_model(self) -> "ProbeDefinitionV2":
        if self.read.layer >= self.model.n_layers:
            raise ValueError(f"layer {self.read.layer} is outside a {self.model.n_layers}-layer model")
        return self

    @model_validator(mode="after")
    def _steering_only_for_a_steerable_head(self) -> "ProbeDefinitionV2":
        if self.steering is not None:
            caps = arch.capabilities_of(self.architecture_type, self._registry_params())
            if not caps.steerable:
                raise ValueError(f"a steering block on a non-steerable {self.architecture_type} head")
            d = self.model.d_model
            wrong = [t.name for t in self.steering.parity_file.tensors if t.shape != [d]]
            if wrong:
                raise ValueError(f"steering.parity_file tensors {wrong} are not [d_model] = [{d}]")
        return self

    @model_validator(mode="after")
    def _a_barrier_decides_structurally(self) -> "ProbeDefinitionV2":
        """070 D070-13: a barrier fires when −B > 0, so its decision is structural at 0.0; no other head is."""
        structural = self.decision.basis == "structural"
        if self.architecture_type == "barrier_mlp":
            if not structural or self.decision.threshold != 0.0:
                raise ValueError(
                    "a barrier_mlp decision is structural: decision.basis 'structural' and decision.threshold 0.0 "
                    "(the calibrated threshold travels as decision.calibrated_threshold)")
        elif structural:
            raise ValueError(f"decision.basis 'structural' is a barrier_mlp's; a {self.architecture_type} head is "
                             f"calibrated")
        return self

    @model_validator(mode="after")
    def _each_barrier_counts_as_declared(self) -> "ProbeDefinitionV2":
        if self.architecture_type != "barrier_mlp":
            return self
        pb = self.architecture.params.per_barrier
        expected = arch.parameter_count("mlp", self._registry_params()["per_barrier"], self.model.d_model)
        if pb.parameter_count != expected:
            raise ValueError(f"architecture.params.per_barrier.parameter_count is {pb.parameter_count} but one "
                             f"barrier of the declared shape at d_model={self.model.d_model} has {expected}")
        return self

    @model_validator(mode="after")
    def _the_vectors_state_the_prefix_exactly_when_it_is_skipped(self) -> "ProbeDefinitionV2":
        """As v1 (G38): a skipping probe's vectors each carry P; one that does not skip carries none."""
        skip = self.aggregation.skip_template_prefix
        for index, vector in enumerate(self.test_vectors.vectors):
            prefix = vector.template_prefix_tokens
            if skip != (prefix is not None):
                raise ValueError(
                    f"test vector {index}: template_prefix_tokens is present exactly when the aggregation skips "
                    f"the template prefix"
                )
            if skip and self.scope == "all" and len(vector.token_scores) != len(vector.token_ids) - prefix:
                raise ValueError(f"test vector {index} does not score exactly the positions after its prefix")
        return self

    @model_validator(mode="after")
    def _the_carried_identity_is_the_documents_own(self) -> "ProbeDefinitionV2":
        """Recomputed and compared, as v1 does (identity /1 extended, D069-5). Runs last."""
        if self.identity is None:
            return self
        from .probe_identity import check_identity

        check_identity(self)
        return self
