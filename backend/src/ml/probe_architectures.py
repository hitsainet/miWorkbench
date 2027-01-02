"""Probe architectures: the registry, their derived capabilities and the exact weights layout (069 FR-069.1).

WHAT THIS IS FOR. A probe is "a layer, an architecture, a head, a rule and a decision". The architecture is a TYPED
block (`linear`, `mlp`; 070 adds `barrier_mlp`) whose capabilities (`streamable`, `differentiable`, `steerable`) are
DERIVED here and nowhere else (D2): the producer writes them through `capabilities_of`, and the v2 contract refuses a
document whose stated capabilities disagree with it. A capability copied from a document would be a claim nobody
checked.

⚠ THE LAYOUT IS THE SIZE GUARD (D18–D20). `weights_layout(type, params, d)` fixes the exact tensor names, shapes and
data bytes a declaration implies; miServer 055 (`ml/probe_weights_layout.expected`) computes the same figures from
the same declaration, so a reader can refuse a hostile size before reading a byte. The tensor names are the
producer's (D19): `mean`, `std`, then `layers.{i}.weight [out, in]`, `layers.{i}.bias [out]`, and with LayerNorm
`layers.{i}.norm.weight|bias [out]` after every HIDDEN linear layer (never after the last). Pinned for consumers by
`docs/schemas/probe-architecture-cases.json` and `probe-weights-header-cases.json`.

⚠ NO SIZE CONSTANT (D069-14, operator: no small fixed cap). The ceiling is the model's own weight bytes
(`services/probe_size.py`), never a number in this module.

`ml/` imports nothing from `services/`: a trainer is named by a dotted path and resolved lazily (I69-D2).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .probe_monitor_model import RULES

__all__ = [
    "ACTIVATIONS",
    "C1_ACTIVATIONS",
    "ARCHITECTURE_FILTER_GROUPS",
    "ArchitectureFilterUnknown",
    "ArchitectureNotAvailable",
    "ArchitectureSpec",
    "BarrierParams",
    "Capabilities",
    "LinearParams",
    "MlpParams",
    "PROBE_ARCHITECTURES",
    "RESERVED_ARCHITECTURES",
    "TensorSpec",
    "WeightsLayout",
    "activation_of",
    "architecture_filter_types",
    "architecture_filter_values",
    "capabilities_of",
    "contract_params",
    "definition_bytes_estimate",
    "head_bytes",
    "head_from_tensors",
    "nonlinear_types",
    "header_bound",
    "parameter_count",
    "register",
    "resolve",
    "resolve_trainer",
    "run_architecture",
    "tensor_manifest",
    "training_activation_bytes",
    "weights_layout",
    "LINEAR_WSP_EDITABLE",
    "LINEAR_WSP_ORDER",
    "WspTensorSpec",
    "permuted_input_control",
    "wsp_editable",
    "wsp_tensor_layout",
]

#: The hidden activations an `mlp` (and 070's barrier) may use. `gelu` is the EXACT (erf) form; `gelu_tanh` the
#: approximation. Two names for two functions: a consumer computing the other one disagrees at the 1e-3 level.
ACTIVATIONS: Tuple[str, ...] = ("relu", "gelu", "gelu_tanh", "silu")
#: Continuously differentiable activations. `steerable` needs one (070, review m5): the barrier paper's
#: forward-invariance argument fails at ReLU's kink.
C1_ACTIVATIONS = frozenset({"gelu", "gelu_tanh", "silu"})

#: Most hidden blocks and widest block an `mlp` declares. Structural sanity, not a size cap: the bytes are bounded by
#: the model's ceiling (D20). 8 × 8192 covers the barrier paper's 2048-1024-512-256 head with room.
MAX_HIDDEN_LAYERS = 8
MAX_HIDDEN_WIDTH = 8_192
#: Bytes per stored number: every tensor is little-endian float32 (`F32`), D18.
F32_BYTES = 4


@dataclass(frozen=True)
class Capabilities:
    """What a consumer may do with a head of this type. Derived, never trusted (D2)."""

    streamable: bool
    differentiable: bool
    steerable: bool

    def as_dict(self) -> Dict[str, bool]:
        return {
            "streamable": self.streamable,
            "differentiable": self.differentiable,
            "steerable": self.steerable,
        }


class LinearParams(BaseModel):
    """A linear head has no parameters of its own: its shape is the model's width."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MlpParams(BaseModel):
    """An `mlp` head's declaration plus its training-only fields.

    The contract carries `hidden_widths`, `activation`, `norm` and `norm_eps` (they define the function); `dropout`,
    `lr`, `weight_decay`, `epochs` and `patience` are how it was trained, stored on the run row so the run is
    reproducible, and never in the v2 document.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    hidden_widths: List[int] = Field(default_factory=lambda: [256, 256], min_length=1, max_length=MAX_HIDDEN_LAYERS)
    activation: Literal["relu", "gelu", "gelu_tanh", "silu"] = "relu"
    norm: Literal["none", "layernorm"] = "none"
    norm_eps: float = Field(1e-5, gt=0, lt=1)
    dropout: float = Field(0.1, ge=0, lt=0.9)
    lr: float = Field(1e-3, gt=0, le=1)
    weight_decay: float = Field(1e-2, ge=0, le=1)
    epochs: int = Field(400, ge=1, le=100_000)
    patience: int = Field(40, ge=1, le=100_000)

    @field_validator("hidden_widths")
    @classmethod
    def _widths_in_range(cls, value: List[int]) -> List[int]:
        for width in value:
            if not 1 <= width <= MAX_HIDDEN_WIDTH:
                raise ValueError(f"each hidden width must be 1..{MAX_HIDDEN_WIDTH}, got {width}")
        return value


#: The fields of `MlpParams` that define the function (and so enter the contract and the identity).
MLP_CONTRACT_FIELDS: Tuple[str, ...] = ("hidden_widths", "activation", "norm", "norm_eps")


def _paper_barrier() -> "MlpParams":
    """One barrier of the paper's Appendix C shape (D070-1): d → 2048 → 1024 → 512 → 256 → 1, LayerNorm after every
    hidden linear layer, exact GELU. Dropout 0.1 ⚠ (the rate is read from the paper's Appendix C at build)."""
    return MlpParams(hidden_widths=[2048, 1024, 512, 256], activation="gelu", norm="layernorm", norm_eps=1e-5,
                     dropout=0.1)


class BarrierParams(BaseModel):
    """A `barrier_mlp` head's declaration plus its training-only fields (070 FTDD §4.1).

    K barriers of one shape (`per_barrier`), composed with κ and δ. NO fixed K ceiling (D22, D070-18): the size is
    bounded by 069's ceiling (`head_too_large`), never by a constant here. `eps_margin` and `lambda_unsafe` are the
    chosen fit of the (ε, λ) sweep, null until training resolves them.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    concept_column: Optional[str] = Field(None, min_length=1, max_length=255)
    k: int = Field(4, ge=1)
    concepts: Optional[List[str]] = None
    training_mode: Literal["joint", "independent"] = "joint"
    per_barrier: MlpParams = Field(default_factory=_paper_barrier)
    kappa: float = Field(100.0, gt=0)
    delta: float = 0.0
    eps_grid: List[float] = Field(default_factory=lambda: [0.05, 0.1, 0.5], min_length=1)
    lambda_grid: List[float] = Field(default_factory=lambda: [1.0, 5.0], min_length=1)
    safe_violation_cap: float = Field(0.05, ge=0, le=1)
    lr: float = Field(1e-2, gt=0, le=1)
    batch_tokens: int = Field(512, ge=1)
    max_passes: int = Field(50, ge=1, le=100_000)
    patience: int = Field(5, ge=1, le=100_000)
    merge_rule_default: Literal["lse", "top2", "qp"] = "lse"
    eps_margin: Optional[float] = Field(None, ge=0)
    lambda_unsafe: Optional[float] = Field(None, gt=0)

    @field_validator("eps_grid")
    @classmethod
    def _eps_non_negative(cls, value: List[float]) -> List[float]:
        if any(v < 0 for v in value):
            raise ValueError(f"every eps must be >= 0, got {value}")
        return value

    @field_validator("lambda_grid")
    @classmethod
    def _lambda_positive(cls, value: List[float]) -> List[float]:
        if any(v <= 0 for v in value):
            raise ValueError(f"every lambda must be > 0, got {value}")
        return value

    @model_validator(mode="after")
    def _concepts_fit(self) -> "BarrierParams":
        if self.concepts is not None and len(self.concepts) != self.k:
            raise ValueError(f"{len(self.concepts)} concept names for k={self.k}")
        if self.training_mode == "independent" and self.concept_column is None and self.concepts is None:
            raise ValueError("training_mode 'independent' needs a concept column (each barrier learns one concept)")
        return self


#: The fields of `BarrierParams` that enter the contract (`BarrierArchitectureParamsV2`); `per_barrier` is projected
#: with `MLP_CONTRACT_FIELDS`.
BARRIER_CONTRACT_FIELDS: Tuple[str, ...] = (
    "k", "concepts", "training_mode", "per_barrier", "kappa", "delta", "eps_margin", "lambda_unsafe",
    "merge_rule_default",
)


def contract_params(type_: str, params: Any) -> Dict[str, Any]:
    """The function-defining subset of a type's resolved parameters (what case files and the contract publish)."""
    parsed = _params(type_, params)
    dumped = parsed.model_dump()
    if type_ == "barrier_mlp":
        out = {k: dumped[k] for k in BARRIER_CONTRACT_FIELDS}
        out["per_barrier"] = {k: v for k, v in dumped["per_barrier"].items() if k in MLP_CONTRACT_FIELDS}
        return out
    return {k: v for k, v in dumped.items() if k in MLP_CONTRACT_FIELDS}


@dataclass(frozen=True)
class ArchitectureSpec:
    """One registered architecture."""

    type: str
    capabilities: Capabilities
    params_model: Type[BaseModel]
    allowed_rules: frozenset
    allowed_bases: frozenset
    #: Dotted name of the trainer, resolved inside the training stage (069-B), so `ml/` never imports `services/`.
    trainer: str
    description: str


class ArchitectureNotAvailable(ValueError):
    """A reserved or unknown type (FR-069.2). Carries the registered code, the type and a one-line reason."""

    code = "architecture_not_available"

    def __init__(self, type_: str, reason: str) -> None:
        super().__init__(f"{self.code}: {type_!r}: {reason}")
        self.type = type_
        self.reason = reason

    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "type": self.type, "reason": self.reason}


@dataclass(frozen=True)
class TensorSpec:
    """One tensor of a weights file: its name, safetensors dtype and shape."""

    name: str
    dtype: str
    shape: Tuple[int, ...]

    @property
    def numel(self) -> int:
        count = 1
        for size in self.shape:
            count *= size
        return count

    def as_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "shape": list(self.shape)}


@dataclass(frozen=True)
class WeightsLayout:
    """What a declaration implies about its weights file (miServer 055's `Layout`, same figures)."""

    tensors: Tuple[TensorSpec, ...]
    data_bytes: int
    header_bound: int
    parameter_count: int

    @property
    def min_bytes(self) -> int:
        """Exclusive lower end of the file-size window: an 8-byte length, an empty header, the data."""
        return 8 + self.data_bytes

    @property
    def max_bytes(self) -> int:
        """Inclusive upper end: the length, a header at its bound, the data."""
        return 8 + self.header_bound + self.data_bytes

    def admits(self, size: int) -> bool:
        return self.min_bytes < size <= self.max_bytes


PROBE_ARCHITECTURES: Dict[str, ArchitectureSpec] = {}

#: Names held for later specification (D4). Refused everywhere until specified; never registered.
RESERVED_ARCHITECTURES: Dict[str, str] = {
    "attention_pooled": "reserved: a learned attention-pooling head is not specified yet",
    "sequence": "reserved: a sequence model over token activations is not specified yet",
    "kernel": "reserved: kernel probes are not specified yet",
    "tree_ensemble": "reserved: tree ensembles are not differentiable and are not specified yet",
    "ensemble": "reserved: ensembles of heads are not specified yet",
}


def register(spec: ArchitectureSpec) -> ArchitectureSpec:
    if spec.type in RESERVED_ARCHITECTURES:
        raise ValueError(f"{spec.type!r} is a reserved architecture name and cannot be registered")
    if spec.type in PROBE_ARCHITECTURES:
        raise ValueError(f"architecture {spec.type!r} is already registered")
    PROBE_ARCHITECTURES[spec.type] = spec
    return spec


def _spec(type_: str) -> ArchitectureSpec:
    if type_ in RESERVED_ARCHITECTURES:
        raise ArchitectureNotAvailable(type_, RESERVED_ARCHITECTURES[type_])
    spec = PROBE_ARCHITECTURES.get(type_)
    if spec is None:
        known = ", ".join(sorted(PROBE_ARCHITECTURES))
        raise ArchitectureNotAvailable(type_, f"unknown architecture; registered: {known}")
    return spec


def _params(type_: str, params: Any) -> BaseModel:
    spec = _spec(type_)
    if isinstance(params, spec.params_model):
        return params
    if isinstance(params, BaseModel):
        params = params.model_dump()
    return spec.params_model.model_validate(dict(params or {}))


def resolve(spec_dict: Mapping[str, Any]) -> Tuple[str, BaseModel]:
    """`{"type", "params"}` → `(type, params with every default written out)`. Raises for reserved/unknown types and
    `pydantic.ValidationError` for bad parameters."""
    type_ = str(spec_dict.get("type", "linear"))
    return type_, _params(type_, spec_dict.get("params"))


def activation_of(type_: str, params: Any = None) -> Optional[str]:
    """The hidden activation a declaration uses (a barrier's is its `per_barrier.activation`), or None."""
    parsed = _params(type_, params)
    nested = getattr(parsed, "per_barrier", None)
    if nested is not None:
        return getattr(nested, "activation", None)
    return getattr(parsed, "activation", None)


def capabilities_of(type_: str, params: Any = None) -> Capabilities:
    """THE source of capabilities (D2). Follows the type, except that `steerable` also needs a C¹ activation
    (a barrier's activation is its `per_barrier.activation`: a ReLU barrier is monitor-only, D25)."""
    spec = _spec(type_)
    caps = spec.capabilities
    if caps.steerable:
        activation = activation_of(type_, params)
        if activation not in C1_ACTIVATIONS:
            caps = Capabilities(caps.streamable, caps.differentiable, False)
    return caps


def _widths(type_: str, params: BaseModel, d_model: int) -> Tuple[List[int], bool]:
    if type_ == "linear":
        return [d_model, 1], False
    if type_ == "mlp":
        p = params  # MlpParams or the contract's params block
        return [d_model, *list(p.hidden_widths), 1], p.norm == "layernorm"
    raise ArchitectureNotAvailable(type_, "no weights layout is defined for this type")


def tensor_manifest(type_: str, params: Any, d_model: int) -> List[TensorSpec]:
    """Names, dtype and shapes in FILE ORDER: `mean`, `std`, then each linear layer (`weight`, `bias`, and its
    LayerNorm `norm.weight`, `norm.bias` when declared and the layer is hidden)."""
    if d_model < 1:
        raise ValueError(f"d_model must be positive, got {d_model}")
    tensors = [TensorSpec("mean", "F32", (d_model,)), TensorSpec("std", "F32", (d_model,))]
    if type_ == "barrier_mlp":
        # K barriers of one shape, sharing ONE `mean`/`std` (FTDD §4.2): each barrier's own manifest without its
        # standardisation, prefixed `barrier.{k}.`, in barrier order.
        parsed = _params(type_, params)
        one = [t for t in tensor_manifest("mlp", parsed.per_barrier, d_model) if t.name not in ("mean", "std")]
        for k in range(parsed.k):
            tensors.extend(TensorSpec(f"barrier.{k}.{t.name}", t.dtype, t.shape) for t in one)
        return tensors
    parsed = _params(type_, params) if not hasattr(params, "hidden_widths") else params
    widths, layernorm = _widths(type_, parsed, d_model)
    last = len(widths) - 2
    for i in range(len(widths) - 1):
        fan_in, fan_out = widths[i], widths[i + 1]
        tensors.append(TensorSpec(f"layers.{i}.weight", "F32", (fan_out, fan_in)))
        tensors.append(TensorSpec(f"layers.{i}.bias", "F32", (fan_out,)))
        if layernorm and i < last:
            tensors.append(TensorSpec(f"layers.{i}.norm.weight", "F32", (fan_out,)))
            tensors.append(TensorSpec(f"layers.{i}.norm.bias", "F32", (fan_out,)))
    return tensors


def header_bound(tensor_count: int) -> int:
    """The most bytes a weights file's JSON header may take: 4,096 + 512 per tensor (miServer 055 §4.2a), checked
    against the writer's real headers by `probe-weights-header-cases.json`."""
    return 4_096 + 512 * tensor_count


def parameter_count(type_: str, params: Any, d_model: int) -> int:
    """Learned parameters, EXCLUDING the standardisation (`mean`, `std`), which is measured, not learned."""
    return sum(t.numel for t in tensor_manifest(type_, params, d_model) if t.name not in ("mean", "std"))


def weights_layout(type_: str, params: Any, d_model: int) -> WeightsLayout:
    tensors = tuple(tensor_manifest(type_, params, d_model))
    data = sum(t.numel for t in tensors) * F32_BYTES
    return WeightsLayout(
        tensors=tensors,
        data_bytes=data,
        header_bound=header_bound(len(tensors)),
        parameter_count=sum(t.numel for t in tensors if t.name not in ("mean", "std")),
    )


def head_bytes(type_: str, params: Any, d_model: int) -> int:
    """Exact data-region bytes of the weights file (parameters plus the shared `mean`/`std`, float32)."""
    return weights_layout(type_, params, d_model).data_bytes


#: The most bytes the definition's JSON may take besides its weights file: v1's frozen JSON ceiling (033's 2 MiB),
#: which a v2 document (no tensors inline, D069-15) stays far under. An UPPER estimate for the forecast only; the
#: build checks the bytes it actually wrote (`probe_size.check_written`).
DEFINITION_JSON_BOUND = 2 * 1024 ** 2


#: The seeded steering states a barrier definition's steer-parity sidecar carries (070 FTID §3, D070-14): three
#: float32 `[d]` tensors each (`case.{i}.h_prev|h_t|h_new`). The builder writes exactly this many.
STEER_PARITY_CASES = 8


def steer_parity_bytes_bound(d_model: int) -> int:
    """Upper bound of a barrier definition's steer-parity sidecar: the length, a header at its bound, the data."""
    tensors = 3 * STEER_PARITY_CASES
    return 8 + header_bound(tensors) + tensors * int(d_model) * F32_BYTES


def definition_bytes_estimate(type_: str, params: Any, d_model: int) -> int:
    """Upper estimate of a built definition's bytes (JSON + weights file, and a barrier's steer-parity sidecar, which
    the build checks against the same ceiling), what forecast and submit check against the model's ceiling before
    any GPU work (D069-14). A linear head builds v1 (one JSON, no weights file)."""
    if type_ == "linear":
        _spec(type_)
        return DEFINITION_JSON_BOUND
    sidecar = steer_parity_bytes_bound(d_model) if type_ == "barrier_mlp" else 0
    return weights_layout(type_, params, d_model).max_bytes + DEFINITION_JSON_BOUND + sidecar


def training_activation_bytes(type_: str, params: Any, slots: int) -> int:
    """Bytes the head's own activations take while training over `slots` token slots (I69-D5): every hidden block's
    output kept for the backward, its pre-activation and its gradient (3 float32 copies; LayerNorm adds 2 more).
    Zero for `linear`, whose score is a dot product over the batch already counted."""
    spec = _spec(type_)
    if type_ == "linear":
        return 0
    parsed = _params(spec.type, params)
    factor = 1
    if type_ == "barrier_mlp":
        factor, parsed = parsed.k, parsed.per_barrier   # K barriers, each holding its own activations
    copies = 3 + (2 if getattr(parsed, "norm", "none") == "layernorm" else 0)
    return factor * int(slots) * sum(int(w) for w in parsed.hidden_widths) * F32_BYTES * copies


def head_from_tensors(type_: str, params: Any, tensors: Mapping[str, Any], layer: Optional[int],
                      *, bias: Optional[float] = None) -> Any:
    """THE one constructor of a scoring head from stored tensors, for every type (FTID §3): S5, `load_probe` and the
    builder go through it, so a training path and a serving path cannot disagree about what a head is."""
    _spec(type_)
    if type_ == "linear":
        from .probe_monitor_model import ProbeHead

        return ProbeHead(
            weight=tensors["weight"],
            bias=float(bias if bias is not None else 0.0),
            mean=tensors.get("mean"),
            std=tensors.get("std"),
            attention_query=tensors.get("attention_query"),
            layer=layer,
        )
    if type_ == "mlp":
        from .mlp_head import MlpHead

        return MlpHead.from_tensors(params, tensors, layer)
    if type_ == "barrier_mlp":
        from .barrier import BarrierHead

        return BarrierHead.from_tensors(params, tensors, layer)
    raise ArchitectureNotAvailable(type_, "no head is defined for this type")


def resolve_trainer(type_: str) -> Any:
    """The registered trainer, imported by its dotted name here (I69-D2): `ml/` never imports `services/` at load."""
    import importlib

    module, _, name = _spec(type_).trainer.rpartition(".")
    return getattr(importlib.import_module(module), name)


_ALL_RULES = frozenset(RULES)

register(ArchitectureSpec(
    type="linear",
    capabilities=Capabilities(streamable=True, differentiable=True, steerable=False),
    params_model=LinearParams,
    allowed_rules=_ALL_RULES,
    allowed_bases=frozenset({"residual", "sae_features"}),
    trainer="src.services.probe_monitor_trainer.train_rule",
    description="A linear readout w·standardise(h) + b over one layer's residual stream (032).",
))
register(ArchitectureSpec(
    type="mlp",
    capabilities=Capabilities(streamable=True, differentiable=True, steerable=False),
    params_model=MlpParams,
    # `attention` needs a learned query over a linear score; an MLP has no such query (D069-2).
    allowed_rules=_ALL_RULES - {"attention"},
    allowed_bases=frozenset({"residual"}),
    trainer="src.services.probe_monitor_trainer.train_mlp",
    description="A multi-layer perceptron per token over one layer's standardised residual stream (069).",
))
#: 070: K barrier MLPs composed into one barrier B = −(1/κ)·logsumexp(−κ(b − δ)). Steerable when C¹ (a ReLU barrier
#: derives steerable = false). Row score = max over tokens of −B, so the only rule is `max` (structural decision at 0).
BARRIER_SPEC = register(ArchitectureSpec(
    type="barrier_mlp",
    capabilities=Capabilities(streamable=True, differentiable=True, steerable=True),
    params_model=BarrierParams,
    allowed_rules=frozenset({"max"}),
    allowed_bases=frozenset({"residual"}),
    trainer="src.services.probe_monitor_trainer.train_barrier",
    description=(
        "K learned barrier MLPs over one layer's standardised residual stream, composed by log-sum-exp into one "
        "barrier B; a token is unsafe when B < 0 (070)."
    ),
))


# ── list filters (operator request 2026-12-29) ───────────────────────────────────────────────────────────────────
#
# Every list mixing probe heads takes one `architecture` filter: `all` (the default), `linear`, `nonlinear`, or one
# registered type. "Non-linear" is every REGISTERED type other than `linear`, read from the live registry at call
# time, so a type registered later lands in it with no edit here. Reserved names are not accepted: nothing can be
# trained with one, so a filter naming one could only ever match nothing.

ARCHITECTURE_FILTER_GROUPS: Tuple[str, ...] = ("all", "linear", "nonlinear")


class ArchitectureFilterUnknown(ValueError):
    """A list filter value outside `architecture_filter_values()`."""

    code = "architecture_filter_unknown"

    def __init__(self, value: str) -> None:
        self.value = value
        self.accepted = architecture_filter_values()
        super().__init__(f"{self.code}: {value!r}: accepted values are {', '.join(self.accepted)}")


def nonlinear_types() -> List[str]:
    """Every registered architecture other than `linear`, sorted."""
    return sorted(t for t in PROBE_ARCHITECTURES if t != "linear")


def architecture_filter_values() -> List[str]:
    """The accepted values of a list's `architecture` filter: the three groups, then each non-linear type."""
    return [*ARCHITECTURE_FILTER_GROUPS, *nonlinear_types()]


def architecture_filter_types(value: Optional[str]) -> Optional[List[str]]:
    """The architecture names a filter value admits, or None for no filter (`all` or absent). Raises
    `ArchitectureFilterUnknown` for any other value."""
    if value is None or value == "all":
        return None
    if value == "nonlinear":
        return nonlinear_types()
    if value == "linear" or value in PROBE_ARCHITECTURES:
        return [value]
    raise ArchitectureFilterUnknown(value)


def run_architecture(config: Any) -> str:
    """The head a run trains, from its stored config: `config.architecture.type`, or `linear` for a run stored before
    069 (no `architecture` key: every head then was linear, and `ProbeRunConfig`'s default is linear)."""
    arch = (config or {}).get("architecture") if isinstance(config, Mapping) else None
    if isinstance(arch, Mapping) and arch.get("type"):
        return str(arch["type"])
    if isinstance(arch, str) and arch:
        return arch
    return "linear"



# ── weight-space programming (ENH-019 071 FR-071.3, FR-071.4; FTDD §5.1, §5.4; FTID §3) ────────────────────────
#
# One rule for what a WSP editor may change, used by the bundle build, the nonlinear scorer and the import. A LINEAR
# bundle keeps its historical tuples (moved here from `services/wsp_bundle.TENSOR_ORDER` / `EDITABLE`), so its manifest
# is byte-identical (`tests/fixtures/wsp_linear_goldens_*.json`). ⚠ `mean` and `std` are the standardisation the head
# was trained with: part of the function, NEVER editable, for every architecture (P40); the vendored miForge schema
# says the same for every kind.

#: The linear bundle's tensor order and editability (044; unchanged by 071).
LINEAR_WSP_ORDER: Tuple[str, ...] = ("weight", "bias", "mean", "std", "attention_query")
LINEAR_WSP_EDITABLE: Dict[str, bool] = {"weight": True, "bias": True, "attention_query": True, "mean": False,
                                        "std": False}
#: Never editable, whatever the architecture.
NEVER_EDITABLE = frozenset({"mean", "std"})


@dataclass(frozen=True)
class WspTensorSpec:
    """One tensor of a WSP bundle's `heads.safetensors`: its name and whether an editor may change it."""

    name: str
    editable: bool


def wsp_editable(name: str) -> bool:
    """The editability RULE (not a table): a weight, a bias (a LayerNorm's included) or the attention query; never
    `mean` or `std`."""
    return name not in NEVER_EDITABLE and name.endswith(("weight", "bias", "attention_query"))


def wsp_tensor_layout(type_: str, params: Any, d_model: int,
                      present: Optional[List[str]] = None) -> List[WspTensorSpec]:
    """The bundle's tensors in order. Linear: `LINEAR_WSP_ORDER`, restricted to `present` (a linear head stores
    `attention_query` only when its rule learned one). Non-linear: the stored file's own order (`tensor_manifest`:
    `mean`, `std`, then every layer's `weight`, `bias` and, with LayerNorm, `norm.weight`, `norm.bias`; a barrier's
    prefixed `barrier.{k}.`)."""
    if type_ == "linear":
        names = [n for n in LINEAR_WSP_ORDER if present is None or n in present]
        return [WspTensorSpec(n, LINEAR_WSP_EDITABLE[n]) for n in names]
    return [WspTensorSpec(t.name, wsp_editable(t.name)) for t in tensor_manifest(type_, params, d_model)]


def permuted_input_control(head: Any, seed: int) -> Any:
    """The capture parity's permuted control (FR-071.4): the same head reading its input channels in a seeded
    permuted order, which must FAIL parity. Linear: the weight vector permuted (exactly the bits 044 used); MLP: the
    columns of `layers.0.weight`; barrier: the columns of every barrier's first layer (one permutation, shared)."""
    import dataclasses

    import numpy as np

    if getattr(head, "type", None) == "barrier_mlp":
        perm = np.random.default_rng(seed).permutation(int(head.d_model))
        barriers = tuple(dataclasses.replace(b, layers=((b.layers[0][0][:, perm], b.layers[0][1]),
                                                        *b.layers[1:])) for b in head.barriers)
        return dataclasses.replace(head, barriers=barriers)
    if getattr(head, "type", None) == "mlp":
        perm = np.random.default_rng(seed).permutation(int(head.d_model))
        first_weight, first_bias = head.layers[0]
        return dataclasses.replace(head, layers=((first_weight[:, perm], first_bias), *head.layers[1:]))
    perm = np.random.default_rng(seed).permutation(int(head.weight.shape[0]))
    return dataclasses.replace(head, weight=head.weight[perm])
