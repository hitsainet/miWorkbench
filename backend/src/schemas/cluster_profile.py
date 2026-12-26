"""
Cluster profile schemas + the portable cluster-definition contract
(Feature 014, IDL-30).

Two families:
- Profile CRUD (`ClusterProfileCreate/Update/Out`) — the durable in-app entity.
- Interchange (`ClusterDefinitionV1` / `ClusterBundleV1`) — the versioned,
  consumer-neutral JSON that travels (export/import; future miServer / unified-MCP
  / Open WebUI consumers). Strict validators; no secrets; no local paths.
"""

from datetime import datetime, timezone
import json
from typing import ClassVar, Any, Dict, List, Literal, Optional

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from src.api.answers_code_sets import code_set

SCHEMA_VERSION = "1"
DEFINITION_KIND = "mistudio.cluster-definition"
BUNDLE_KIND = "mistudio.cluster-bundle"

MAX_MEMBERS = 20
MAX_BUNDLE = 50
MAX_NAME = 120
MAX_NARRATIVE = 10_000


# ── Shared member shape ─────────────────────────────────────────────────────

class MemberExample(BaseModel):
    """One representative activating snippet (span = the prime token)."""

    model_config = ConfigDict(extra="allow")

    text: Optional[str] = Field(None, max_length=500)
    span: Optional[str] = Field(None, max_length=100)


class MemberMeta(BaseModel):
    """Optional display/interpretability metadata for a member — additive
    contract revision 2026-07-17 (standardized so importing apps can render
    feature tiles without a miWorkbench round-trip).

    EVERY field is optional and unknown keys are preserved (extra="allow"):
    consumers render what they understand and pass the rest through. Nothing
    here may be load-bearing for steering math — it is display/reference
    data only."""

    model_config = ConfigDict(extra="allow")

    description: Optional[str] = Field(None, max_length=1000)
    category: Optional[str] = Field(None, max_length=50)
    label_source: Optional[str] = Field(None, max_length=50)
    interpretability: Optional[float] = Field(None, ge=0.0, le=1.0)
    mean_activation: Optional[float] = None
    top_tokens: Optional[List[str]] = Field(None, max_length=10)
    signature: Optional[str] = Field(None, max_length=200)
    example: Optional[MemberExample] = None
    neuronpedia: Optional[str] = Field(None, max_length=500)

    #: Ceiling on everything NOT declared above, serialized. MIS-E2E-042.
    #:
    #: Every declared field here is bounded — `max_length` on the strings, a
    #: range on the float, 10 entries on `top_tokens`. The extras were not
    #: bounded at all, and `extra="allow"` means they are persisted AND
    #: re-exported: a circuit definition is the artifact this product exists to
    #: exchange, including through a HuggingFace marketplace. Anything imported
    #: travels onward under miWorkbench's name.
    #:
    #: 8 KB is far more than display metadata needs (the declared fields cap out
    #: near 2 KB) and far less than a useful smuggling channel.
    MAX_EXTRA_BYTES: ClassVar[int] = 8192

    @model_validator(mode="after")
    def _bound_the_extras(self) -> "MemberMeta":
        extras = self.__pydantic_extra__ or {}
        if not extras:
            return self
        size = len(json.dumps(extras, default=str, separators=(",", ":")))
        if size > self.MAX_EXTRA_BYTES:
            raise ValueError(
                f"member meta carries {size} bytes of undeclared keys "
                f"({sorted(extras)[:5]}…), over the {self.MAX_EXTRA_BYTES}-byte "
                f"limit. `meta` is deliberately extensible so consumers can pass "
                f"through what they do not understand — it is not a payload "
                f"channel."
            )
        return self

    @field_validator("neuronpedia")
    @classmethod
    def http_only(cls, v: Optional[str]) -> Optional[str]:
        """Portable references only — never filesystem paths."""
        if v and not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("neuronpedia must be an http(s) URL")
        return v


class ProfileMember(BaseModel):
    """A cluster member snapshot with its tuned strength."""

    feature_idx: int = Field(..., ge=0)
    label: Optional[str] = None
    similarity: Optional[float] = Field(None, ge=0.0, le=1.0)
    activation_frequency: Optional[float] = None
    max_activation: Optional[float] = None
    strength: float = Field(..., ge=-300.0, le=300.0)
    sign: Literal[1, -1] = 1
    pinned: bool = False
    meta: Optional[MemberMeta] = None


class ProfileBudget(BaseModel):
    """Allocation snapshot from Feature 013 (self-describing: formula + constants travel)."""

    B: Optional[float] = None
    B_dir: Optional[float] = None
    G: Optional[float] = None
    f_eff: Optional[float] = None
    formula_id: Optional[str] = None
    constants: Optional[Dict[str, float]] = None
    intensity: float = Field(1.0, ge=0.0, le=2.0)
    intensity_range: List[float] = Field(default_factory=lambda: [0.0, 2.0])


# ── Profile CRUD ────────────────────────────────────────────────────────────

class ClusterProfileCreate(BaseModel):
    sae_id: Optional[str] = None
    model_id: Optional[str] = None
    extraction_id: Optional[str] = None
    source_group_id: Optional[str] = None
    name: str = Field(..., min_length=1, max_length=MAX_NAME)
    narrative: Optional[str] = Field(None, max_length=MAX_NARRATIVE)
    display_token: Optional[str] = None
    members: List[ProfileMember] = Field(..., min_length=1, max_length=MAX_MEMBERS)
    budget: Optional[ProfileBudget] = None
    # 057 FR-057.16: the positions the profile steers. image_token is reserved and refused.
    steering_scope: Literal["all", "generated", "image_token"] = Field(
        "all", description="Positions steered: all, or generated (only positions after the prompt)")


class ClusterProfileUpdate(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=MAX_NAME)
    narrative: Optional[str] = Field(None, max_length=MAX_NARRATIVE)
    members: Optional[List[ProfileMember]] = Field(None, min_length=1, max_length=MAX_MEMBERS)
    budget: Optional[ProfileBudget] = None
    # ENH-014 PW3b (FR-3b.6, BRD §4.2): re-bind a stored profile. The SAE must exist and every member index must fit
    # it; an explicit null unbinds (a profile is then bound only for the moment it is loaded).
    sae_id: Optional[str] = Field(None, min_length=1, max_length=255)
    steering_scope: Optional[Literal["all", "generated", "image_token"]] = Field(
        None, description="057 FR-057.16: positions steered (all or generated)")


class ClusterProfileOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    sae_id: Optional[str]
    model_id: Optional[str]
    extraction_id: Optional[str]
    source_group_id: Optional[str]
    name: str
    narrative: Optional[str]
    display_token: Optional[str]
    members: List[ProfileMember]
    budget: Optional[ProfileBudget]
    steering_scope: str = "all"
    schema_version: str
    imported_from: Optional[Dict[str, Any]]
    created_at: datetime
    updated_at: datetime


class ClusterProfileListResponse(BaseModel):
    data: List[ClusterProfileOut]
    total: int


# ── Interchange format (versioned, consumer-neutral) ───────────────────────

class DefinitionModelRef(BaseModel):
    hf_id: Optional[str] = None
    mistudio_model_id: Optional[str] = None
    #: ⚠ ADDITIVE AND OPTIONAL (2026-10-03). The precision the model ran at when the members'
    #: activations were measured (`ml/native_dtype.py`). None = NOT RECORDED — never "float16",
    #: although every definition built before that date was in fact float16. A consumer serving
    #: at another precision is applying the features to a different distribution.
    load_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None


class DefinitionSAERef(BaseModel):
    """One SAE the definition references.

    `mistudio_sae_id` is the wire name, and `sae_id` is accepted as an input
    alias because that is what every other tool in this codebase calls the same
    value (`start_circuit_capture` takes `[{layer, sae_id}]`). Pydantic's
    default `extra="ignore"` used to turn a caller's `sae_id` into a SILENTLY
    NULL `mistudio_sae_id`: the definition validated, persisted and exported
    clean, then failed much later at miServer as an unbound SAE, with nothing
    pointing back here.

    An entry that names no SAE id at all is rejected by `CircuitService`, not
    by this model — see the implementation comment below for why the check
    cannot live in the schema without publishing a contract that lies.
    """

    # THE POINT: `sae_id` must not become a silent null.
    #
    # `validation_alias` (NOT `alias`) — a plain `alias` also renames the field
    # on SERIALISATION, which republished the schema with `sae_id` and NO
    # `mistudio_sae_id`. With extra="forbid" that made every previously
    # exported document INVALID. The schema-sync guard caught it before it
    # shipped; without that guard this "fix" would have broken every consumer.
    #
    # `extra="ignore"` is KEPT deliberately, not restored by accident. The
    # published JSON Schema cannot express "accepts either name" — pydantic
    # omits validation aliases in BOTH schema modes — so extra="forbid" would
    # publish a contract that rejects the very alias the model accepts. A
    # schema that lies about what it takes is worse than a permissive one.
    #
    # Typo protection therefore lives in the SERVICE layer instead, where it
    # can see the whole request: see CircuitService._validate. That is the
    # right place anyway — it can name the offending key AND the layer.
    model_config = ConfigDict(populate_by_name=True)

    mistudio_sae_id: Optional[str] = Field(
        None, validation_alias=AliasChoices("mistudio_sae_id", "sae_id")
    )
    layer: Optional[int] = None
    hook_type: Optional[str] = None
    n_features: Optional[int] = None
    d_model: Optional[int] = None
    source_hint: Optional[str] = Field(
        None, description="e.g. 'hf:repo/path' — NEVER an absolute local path"
    )
    #: ⚠ ADDITIVE AND OPTIONAL (ENH-011 X-2, #12, 2026-11-27). Without it a definition binds on its consumer to ANY
    #: SAE of the same shape. Written at export from the local weights file by the probe builder's own
    #: `_sae_weights_sha256` (`services/sae_weights_hash.py`); None = not recorded, never a guess.
    weights_sha256: Optional[str] = Field(
        None,
        pattern=r"^[0-9a-f]{64}$",
        description=(
            "sha256 (lowercase hex) of the SAE weights file the definition was built on, as the probe "
            "definition's `sae.weights_sha256`. Absent = not recorded (an older export, or an SAE with no "
            "local copy to hash). A consumer binding an SAE whose weights hash differs is binding a "
            "different SAE of the same shape."
        ),
    )

    @field_validator("source_hint")
    @classmethod
    def no_local_paths(cls, v: Optional[str]) -> Optional[str]:
        """Reject absolute/relative filesystem paths — the format must stay portable."""
        if v and (v.startswith("/") or v.startswith("~") or v.startswith("..") or ":\\" in v):
            raise ValueError("source_hint must not be a filesystem path")
        return v


class DefinitionProvenance(BaseModel):
    created_at: Optional[datetime] = None
    exported_at: Optional[datetime] = None
    mistudio_version: Optional[str] = None
    source_note: Optional[str] = Field(None, max_length=500)

    @field_validator("created_at", "exported_at", mode="after")
    @classmethod
    def _utc_with_offset(cls, value: Optional[datetime]) -> Optional[datetime]:
        """A naive datetime is UTC (every column behind these, e.g. `ClusterProfile.created_at`, defaults to
        `datetime.utcnow`), and is written with its offset (`...Z`): the published `cluster-definition-v1.json` and
        `circuit-definition-v1.json` declare both fields `format: date-time`, which an RFC 3339 checker refuses
        without one (operator decision (a), 2026-11-26). An aware value is kept as it is; an older document's naive
        value still imports."""
        if value is not None and value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value


class ClusterDefinitionV1(BaseModel):
    """One portable cluster definition (the mobile artifact — IDL-30)."""

    kind: Literal["mistudio.cluster-definition"] = DEFINITION_KIND
    schema_version: Literal["1"] = SCHEMA_VERSION
    name: str = Field(..., min_length=1, max_length=MAX_NAME)
    narrative: Optional[str] = Field(None, max_length=MAX_NARRATIVE)
    display_token: Optional[str] = None
    model: DefinitionModelRef = Field(default_factory=DefinitionModelRef)
    sae: DefinitionSAERef = Field(default_factory=DefinitionSAERef)
    members: List[ProfileMember] = Field(..., min_length=1, max_length=MAX_MEMBERS)
    budget: Optional[ProfileBudget] = None
    provenance: DefinitionProvenance = Field(default_factory=DefinitionProvenance)


class ClusterBundleV1(BaseModel):
    """A multi-cluster export: an array of definitions in one file."""

    kind: Literal["mistudio.cluster-bundle"] = BUNDLE_KIND
    schema_version: Literal["1"] = SCHEMA_VERSION
    definitions: List[ClusterDefinitionV1] = Field(..., min_length=1, max_length=MAX_BUNDLE)


# ── Import ──────────────────────────────────────────────────────────────────

class ImportRequest(BaseModel):
    """Import a definition or bundle (frontend reads the file client-side)."""

    payload: Dict[str, Any] = Field(..., description="Parsed JSON of a definition or bundle")
    bind_sae_id: Optional[str] = Field(
        None, description="Explicit SAE to bind to (overrides auto-binding)"
    )


class ImportItemResult(BaseModel):
    name: str
    # ENH-014 PW3b: published as a code set (the route is covered since `manage_cluster_profile` imports).
    status: Literal["imported", "imported_unbound", "blocked", "error"] = code_set("cluster_profile_import_status")
    profile_id: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)
    error: Optional[str] = None


class ImportResponse(BaseModel):
    results: List[ImportItemResult]
    imported: int
    blocked: int
    errors: int
