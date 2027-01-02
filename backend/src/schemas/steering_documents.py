"""Steering documents version 2 (057, ENH-018; FTDD section 4.2, FTID trap T14).

Three documents, each with the shared `SteeringBlock`:

* `cluster-definition-v2` and `circuit-definition-v2`: v1's fields (`schemas/cluster_profile.py`,
  `schemas/circuit_definition.py`) plus `steering` and `computed_with`; a member's `sign` must equal the sign of its
  `strength` (0 counts as +1); the dial is refused outside its range instead of clamped; every model here is
  `extra="forbid"` (MemberMeta keeps its bounded `extra="allow"`, as v1).
* `steering-definition-v1`: an envelope with exactly two top-level keys, `schema` and `definition`, so miServer's
  flat profile import at `9077b6d2` (which needs a top-level `name`) refuses it instead of importing an empty
  profile (coordinator D4; the `old_reader_profile` case).

`read_steering_document` reads any of them, and v1 cluster and circuit documents, and returns the effective signed
strengths, or refuses with a `math fixes` code (`services/steering_scope.SteeringRefusal`). Push 057-A publishes the
schemas and the case file with no writer: `steering_v2_export_enabled` stays off until push 057-D.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..services.steering_scope import (
    BOUND_SOURCE,
    EFFECTIVE_BOUND,
    SIGN_RULE,
    SteeringRefusal,
    check_range,
    check_scope,
    check_unit,
    effective_signed_strength,
)
from .circuit_definition import (
    CIRCUIT_KIND,
    MAX_EDGES,
    MAX_LAYERS,
    CircuitCalibration,
    CircuitDefinitionV1,
    CircuitDiscoveryProvenance,
    CircuitEdge,
)
from .cluster_profile import (
    DEFINITION_KIND,
    MAX_MEMBERS,
    MAX_NAME,
    MAX_NARRATIVE,
    ClusterDefinitionV1,
    DefinitionModelRef,
    DefinitionProvenance,
    DefinitionSAERef,
    MemberMeta,
)

V2 = "2"
STEERING_DEFINITION_KIND = "mi" + "studio.steering-definition"
STEERING_DEFINITION_VERSION = "1"
#: Fix ids a document says it was computed under (`core/math_fixes.py`).
FIX_ID_PATTERN = r"^057\.[a-z0-9_]+$"
#: Control arms a steering definition may name (058's control kinds).
CONTROL_ARMS = ("random_direction_same_norm", "reversed_direction", "random_subspace_same_norm")

_FORBID = ConfigDict(extra="forbid")


class SteeringBlock(BaseModel):
    """What a v2 document says about how it steers. Required in all three documents."""

    model_config = _FORBID

    scope: Literal["all", "generated", "image_token"] = Field(
        ..., description="Positions steered: all, the generated tokens only, or image tokens (reserved for 065; "
                         "refused until then)")
    strength_unit: Literal["raw_decoder_absolute", "residual_norm_relative"] = Field(
        ..., description="raw_decoder_absolute: the strength multiplies the decoder row as stored. "
                         "residual_norm_relative is reserved for 065 and refused")
    sign_rule: Literal[SIGN_RULE] = Field(  # type: ignore[valid-type]
        ..., description="The sign rule: the strength carries its sign and each member's sign must agree with it")
    effective_bound: Literal[EFFECTIVE_BOUND] = Field(  # type: ignore[valid-type]
        ..., description="A member's |strength| x intensity_range[1] may not exceed this (exactly 300 passes)")
    bound_source: Dict[str, str] = Field(..., description="Where the bound comes from: " + repr(BOUND_SOURCE))
    activation_basis: Literal["sae_training_normalised"] = Field(
        ..., description="What max_activation means: the SAE's training-normalised basis")


class MemberV2(BaseModel):
    """A member with its signed strength. `sign` must equal the sign of `strength` (0 counts as +1)."""

    model_config = _FORBID

    feature_idx: int = Field(..., ge=0)
    label: Optional[str] = None
    similarity: Optional[float] = Field(None, ge=0.0, le=1.0)
    activation_frequency: Optional[float] = None
    max_activation: Optional[float] = None
    strength: float
    sign: Literal[1, -1]
    pinned: bool = False
    meta: Optional[MemberMeta] = None


class BudgetV2(BaseModel):
    model_config = _FORBID

    B: Optional[float] = None
    B_dir: Optional[float] = None
    G: Optional[float] = None
    f_eff: Optional[float] = None
    formula_id: Optional[str] = None
    constants: Optional[Dict[str, float]] = None
    intensity: float = Field(1.0, ge=0.0)
    intensity_range: List[float] = Field(default_factory=lambda: [0.0, 2.0], min_length=2, max_length=2)

    @model_validator(mode="after")
    def _dial_inside_range(self) -> "BudgetV2":
        lo, hi = self.intensity_range
        if lo > hi:
            raise ValueError(f"intensity_range must be ordered [lo, hi]; got [{lo}, {hi}]")
        if not lo <= self.intensity <= hi:  # v1 clamps; v2 refuses
            raise ValueError(f"intensity {self.intensity} is outside intensity_range [{lo}, {hi}]")
        return self


class SAERefV2(DefinitionSAERef):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class ModelRefV2(DefinitionModelRef):
    model_config = _FORBID


class ProvenanceV2(DefinitionProvenance):
    model_config = _FORBID


class ClusterDefinitionV2(BaseModel):
    """`mistudio.cluster-definition` version 2."""

    model_config = _FORBID

    kind: Literal[DEFINITION_KIND] = DEFINITION_KIND  # type: ignore[valid-type]
    schema_version: Literal["2"] = V2
    name: str = Field(..., min_length=1, max_length=MAX_NAME)
    narrative: Optional[str] = Field(None, max_length=MAX_NARRATIVE)
    display_token: Optional[str] = None
    model: ModelRefV2 = Field(default_factory=ModelRefV2)
    sae: SAERefV2 = Field(default_factory=SAERefV2)
    members: List[MemberV2] = Field(..., min_length=1, max_length=MAX_MEMBERS)
    budget: Optional[BudgetV2] = None
    steering: SteeringBlock
    computed_with: List[str] = Field(default_factory=list, description="057 fix ids, e.g. 057.steering_sign")
    provenance: ProvenanceV2 = Field(default_factory=ProvenanceV2)


class CircuitMemberV2(BaseModel):
    model_config = _FORBID

    layer: int = Field(..., ge=0)
    member_kind: Literal["feature_ref", "cluster_ref"] = "feature_ref"
    feature: Optional[MemberV2] = None
    cluster_profile_id: Optional[str] = None
    cluster_name: Optional[str] = None
    expanded_members: Optional[List[MemberV2]] = Field(None, max_length=MAX_MEMBERS)

    @model_validator(mode="after")
    def _member_shape(self) -> "CircuitMemberV2":
        if self.member_kind == "feature_ref" and self.feature is None:
            raise ValueError("feature_ref member requires feature")
        if self.member_kind == "cluster_ref" and (not self.cluster_profile_id or not self.expanded_members):
            raise ValueError("cluster_ref member requires cluster_profile_id and expanded_members")
        return self

    def strengths(self) -> List[MemberV2]:
        return [self.feature] if self.member_kind == "feature_ref" else list(self.expanded_members or [])


class CircuitBudgetV2(BaseModel):
    model_config = _FORBID

    formula_id: Optional[str] = "freq-budget/sim-alloc/per-layer@1"
    layers: Dict[str, BudgetV2] = Field(default_factory=dict)
    intensity: float = Field(1.0, ge=0.0)
    intensity_range: List[float] = Field(default_factory=lambda: [0.0, 2.0], min_length=2, max_length=2)

    @model_validator(mode="after")
    def _dial_inside_range(self) -> "CircuitBudgetV2":
        lo, hi = self.intensity_range
        if lo > hi:
            raise ValueError(f"intensity_range must be ordered [lo, hi]; got [{lo}, {hi}]")
        if not lo <= self.intensity <= hi:
            raise ValueError(f"intensity {self.intensity} is outside intensity_range [{lo}, {hi}]")
        return self


class CircuitFaithfulnessV2(BaseModel):
    model_config = _FORBID

    necessity: Optional[float] = None
    sufficiency: Optional[float] = None
    sufficiency_k: Optional[int] = None
    metric_id: Optional[str] = None
    manifest_ref: Optional[str] = None
    necessity_members: Optional[List[Dict[str, Any]]] = Field(
        None, description="Per-member necessity: [{layer, feature_idx, necessity}] (FR-057.11)")
    complement: Optional[Literal["full", "top_n"]] = Field(
        None, description="The complement ablated for sufficiency: every non-member latent, or the top n")
    ablation: Optional[Dict[str, Any]] = Field(
        None, description="How members were ablated: {baseline: zero | corpus_mean, n}")
    method: Optional[str] = Field(None, description="e.g. faithfulness/2")


class CircuitDefinitionV2(BaseModel):
    """`mistudio.circuit-definition` version 2."""

    model_config = _FORBID

    kind: Literal[CIRCUIT_KIND] = CIRCUIT_KIND  # type: ignore[valid-type]
    schema_version: Literal["2"] = V2
    name: str = Field(..., min_length=1, max_length=MAX_NAME)
    narrative: Optional[str] = Field(None, max_length=MAX_NARRATIVE)
    model: ModelRefV2 = Field(default_factory=ModelRefV2)
    saes: List[SAERefV2] = Field(..., min_length=1, max_length=MAX_LAYERS)
    members: List[CircuitMemberV2] = Field(..., min_length=1)
    edges: List[CircuitEdge] = Field(default_factory=list, max_length=MAX_EDGES)
    budget: Optional[CircuitBudgetV2] = None
    faithfulness: Optional[CircuitFaithfulnessV2] = None
    calibration: Optional[CircuitCalibration] = None
    steering: SteeringBlock
    computed_with: List[str] = Field(default_factory=list)
    provenance: ProvenanceV2 = Field(default_factory=ProvenanceV2)
    discovery: Optional[CircuitDiscoveryProvenance] = None

    @model_validator(mode="after")
    def _structure(self) -> "CircuitDefinitionV2":
        layers = [r.layer for r in self.saes]
        if any(layer is None for layer in layers):
            raise ValueError("every circuit SAE ref must carry its layer")
        if len(set(layers)) != len(layers):
            raise ValueError("duplicate SAE ref for a layer")
        for m in self.members:
            if m.layer not in layers:
                raise ValueError(f"member at layer {m.layer} has no SAE ref")
        return self


class SteeringFeature(BaseModel):
    model_config = _FORBID

    layer: int = Field(..., ge=0)
    feature_idx: int = Field(..., ge=0)
    sae_ref: Optional[str] = None
    strength: float
    sign: Literal[1, -1]


class RelativePush(BaseModel):
    """‖dial·v‖ / h_norm_mean, measured by miWorkbench on the unsteered arm (FTDD 4.5). miServer shows it unchanged."""

    model_config = _FORBID

    h_norm_mean: float = Field(..., gt=0)
    n_positions: int = Field(..., ge=1)
    scope: Literal["all", "generated"]
    layer: int = Field(..., ge=0)


class SteeringDefinitionBody(BaseModel):
    model_config = _FORBID

    name: str = Field(..., min_length=1, max_length=MAX_NAME)
    model: ModelRefV2 = Field(default_factory=ModelRefV2)
    sae: SAERefV2 = Field(default_factory=SAERefV2)
    features: List[SteeringFeature] = Field(..., min_length=1)
    steering: SteeringBlock
    controls: List[Literal[CONTROL_ARMS]] = Field(  # type: ignore[valid-type]
        default_factory=list, description="The control arms run, or []")
    relative_push: Optional[RelativePush] = None
    provenance: ProvenanceV2 = Field(default_factory=ProvenanceV2)
    computed_with: List[str] = Field(default_factory=list)


class SteeringSchemaRef(BaseModel):
    model_config = _FORBID

    kind: Literal[STEERING_DEFINITION_KIND]  # type: ignore[valid-type]
    schema_version: Literal["1"]


class SteeringDefinitionV1(BaseModel):
    """The steering-definition kind (STEERING_DEFINITION_KIND), version 1: exactly `schema` and `definition` (no top-level name)."""

    schema_: SteeringSchemaRef = Field(..., alias="schema")
    definition: SteeringDefinitionBody

    model_config = ConfigDict(extra="forbid", populate_by_name=True, serialize_by_alias=True)

    def to_document(self) -> dict:
        """The envelope built from an explicit two-key dict (trap T14): nothing else reaches the top level."""
        return {"schema": self.schema_.model_dump(mode="json"),
                "definition": self.definition.model_dump(mode="json", exclude_none=True)}


def export_version(settings) -> str:
    """The schema_version a cluster or circuit export writes: "2" only when `steering_v2_export_enabled` is on.

    Every writer of a steering document asks this (wired with the export routes in 057 FTASKS 8.3); while the
    setting is off no writer emits v2 and no steering definition is written."""
    return V2 if bool(getattr(settings, "steering_v2_export_enabled", False)) else "1"


@dataclass
class ReadResult:
    kind: str
    version: str
    scope: str
    effective_strengths: List[float]


def _schema_kind(doc: dict) -> tuple[str, str]:
    if isinstance(doc.get("schema"), dict) and "definition" in doc:
        return str(doc["schema"].get("kind")), str(doc["schema"].get("schema_version"))
    return str(doc.get("kind")), str(doc.get("schema_version"))


def _check_block(block: Any) -> str:
    """The raw steering block's scope and unit, refused with their codes before structural validation."""
    if not isinstance(block, dict):
        raise ValueError("a v2 document needs its steering block")
    check_unit(block.get("strength_unit"))
    return check_scope(block.get("scope"))


def read_steering_document(doc: dict) -> ReadResult:
    """Read a steering document as miWorkbench does, or refuse.

    Raises `SteeringRefusal` (a `math fixes` code) for scope, unit, sign and range; `ValueError` (a
    pydantic `ValidationError` among them) for a document that is not the shape it names.
    """
    kind, version = _schema_kind(doc)
    if kind == STEERING_DEFINITION_KIND and version == STEERING_DEFINITION_VERSION:
        scope = _check_block((doc.get("definition") or {}).get("steering"))
        model = SteeringDefinitionV1.model_validate(doc)
        eff = [effective_signed_strength(f.strength, f.sign, version=2) for f in model.definition.features]
        check_range(eff, None)
        return ReadResult(kind, version, scope, eff)
    if kind == DEFINITION_KIND and version == "1":
        v1 = ClusterDefinitionV1.model_validate(doc)
        eff = [effective_signed_strength(m.strength, m.sign, version=1) for m in v1.members]
        check_range(eff, v1.budget.intensity_range if v1.budget else None)
        return ReadResult(kind, version, "all", eff)
    if kind == CIRCUIT_KIND and version == "1":
        c1 = CircuitDefinitionV1.model_validate(doc)
        members = [m for cm in c1.members for m in ([cm.feature] if cm.member_kind == "feature_ref"
                                                     else cm.expanded_members or [])]
        eff = [effective_signed_strength(m.strength, m.sign, version=1) for m in members]
        check_range(eff, c1.budget.intensity_range if c1.budget else None)
        return ReadResult(kind, version, "all", eff)
    if kind == DEFINITION_KIND and version == V2:
        scope = _check_block(doc.get("steering"))
        c2 = ClusterDefinitionV2.model_validate(doc)
        eff = [effective_signed_strength(m.strength, m.sign, version=2) for m in c2.members]
        check_range(eff, c2.budget.intensity_range if c2.budget else None)
        return ReadResult(kind, version, scope, eff)
    if kind == CIRCUIT_KIND and version == V2:
        scope = _check_block(doc.get("steering"))
        k2 = CircuitDefinitionV2.model_validate(doc)
        eff = [effective_signed_strength(m.strength, m.sign, version=2)
               for cm in k2.members for m in cm.strengths()]
        check_range(eff, k2.budget.intensity_range if k2.budget else None)
        return ReadResult(kind, version, scope, eff)
    raise ValueError(f"unknown document kind {kind!r} version {version!r}; accepted: "
                     f"{DEFINITION_KIND} 1 and 2, {CIRCUIT_KIND} 1 and 2, {STEERING_DEFINITION_KIND} 1")



# ── Writers and v2 import (057 FTASKS 8.3; FTDD sections 4.2 and 5) ───────────────────────────────────────────────


def steering_block(scope: str) -> Dict[str, Any]:
    return {"scope": scope, "strength_unit": "raw_decoder_absolute", "sign_rule": SIGN_RULE,
            "effective_bound": EFFECTIVE_BOUND, "bound_source": dict(BOUND_SOURCE),
            "activation_basis": "sae_training_normalised"}


def _member_v2(m: Dict[str, Any]) -> Dict[str, Any]:
    """A stored (v1-read) member as v2: the effective signed strength, and a sign equal to its sign."""
    eff = effective_signed_strength(float(m.get("strength") or 0.0), int(m.get("sign", 1) or 1), version=1)
    out = {k: v for k, v in m.items() if k in MemberV2.model_fields and v is not None}
    out["strength"] = eff
    out["sign"] = 1 if eff >= 0 else -1
    return out


def _budget_v2(b: Optional[Dict[str, Any]], model) -> Optional[Dict[str, Any]]:
    if not b:
        return None
    return {k: v for k, v in b.items() if k in model.model_fields and v is not None}


def cluster_v2_from_v1(v1: ClusterDefinitionV1, *, scope: str, computed_with: List[str]) -> dict:
    """A v1 cluster definition as `cluster-definition-v2` (validated; extra keys refused)."""
    d = v1.model_dump(mode="json", exclude_none=True)
    d["schema_version"] = V2
    d["members"] = [_member_v2(m) for m in d["members"]]
    d["budget"] = _budget_v2(d.get("budget"), BudgetV2)
    if d["budget"] is None:
        d.pop("budget")
    d["steering"] = steering_block(scope)
    d["computed_with"] = list(computed_with)
    return ClusterDefinitionV2.model_validate(d).model_dump(mode="json", exclude_none=True)


def circuit_v2_from_v1(v1: CircuitDefinitionV1, *, scope: str, computed_with: List[str]) -> dict:
    d = v1.model_dump(mode="json", exclude_none=True)
    d["schema_version"] = V2
    for cm in d["members"]:
        if cm.get("feature"):
            cm["feature"] = _member_v2(cm["feature"])
        if cm.get("expanded_members"):
            cm["expanded_members"] = [_member_v2(m) for m in cm["expanded_members"]]
    if d.get("budget"):
        b = d["budget"]
        layers = {k: _budget_v2(v, BudgetV2) for k, v in (b.get("layers") or {}).items()}
        d["budget"] = {**_budget_v2(b, CircuitBudgetV2), "layers": layers}
    d["steering"] = steering_block(scope)
    d["computed_with"] = list(computed_with)
    return CircuitDefinitionV2.model_validate(d).model_dump(mode="json", exclude_none=True)


def v1_dict_from_v2(doc: dict) -> tuple[dict, str]:
    """A v2 cluster or circuit document as the v1 dict the import path stores, and its scope.

    The scope and unit are refused first (their codes); signs must agree with strengths (v2 rule). Stored members
    keep the signed strength with `sign: 1` (the front end's convention, FR-057.18)."""
    scope = _check_block(doc.get("steering"))
    kind = doc.get("kind")
    model = ClusterDefinitionV2 if kind == DEFINITION_KIND else CircuitDefinitionV2
    parsed = model.model_validate(doc)
    d = parsed.model_dump(mode="json", exclude_none=True)
    d.pop("steering", None)
    d.pop("computed_with", None)
    d["schema_version"] = "1"

    def _one(m):
        effective_signed_strength(m["strength"], m["sign"], version=2)
        return {**m, "sign": 1}

    if kind == DEFINITION_KIND:
        d["members"] = [_one(m) for m in d["members"]]
    else:
        if isinstance(d.get("faithfulness"), dict):
            d["faithfulness"] = {k: v for k, v in d["faithfulness"].items()
                                 if k in ("necessity", "sufficiency", "sufficiency_k", "metric_id", "manifest_ref")}
        for cm in d["members"]:
            if cm.get("feature"):
                cm["feature"] = _one(cm["feature"])
            if cm.get("expanded_members"):
                cm["expanded_members"] = [_one(m) for m in cm["expanded_members"]]
    return d, scope

__all__ = [
    "BudgetV2", "CircuitDefinitionV2", "ClusterDefinitionV2", "MemberV2", "ReadResult", "SteeringBlock",
    "SteeringDefinitionV1", "STEERING_DEFINITION_KIND", "read_steering_document", "SteeringRefusal",
    "ValidationError",
]
