"""The J-Lens handoff contract (ENH-016 051 FR-051.1 to FR-051.3; FTDD §4; FTID 3.1).

Two NEW kinds, generated into `docs/schemas/miworkbench-jlens-handoff-v1.json` by `src/api/jlens_handoff_contract.py`:

* `miworkbench.jlens-handoff/v1` — everything miServer needs to mount a lens, arm its watchlists and activate its
  intervention profiles: the unchanged lens artifact document, the publication (both digests), the weights identity
  (050), the gate block or override record (050), the watchlists with complete scoring blocks, the profiles.
* `miworkbench.jlens-intervention-profile/v1` — one intervention, with its directions as bytes.

The four shipped J-space kinds are EMBEDDED from the same pydantic classes as `schemas/jspace_contracts.py` (PD-051-10);
`test_jlens_handoff_identity_defs.py` holds each embedded `$def` byte-equal to the published one. Those classes are
left exactly as shipped (D26); `extra="forbid"` is set only on the classes this module adds.

THE TWO DIGESTS (settled 2026-12-09, answer to miServer Q1). A field named `lens_sha256` is miWorkbench's LOCAL file
digest; the bytes miServer mounts are always `shipped_lens_sha256` (`lens.publication.shipped_lens_sha256`, and the
`shipped_lens_sha256` of scoring and profile lens refs). The handoff's `gate` is the 050 `GateBlock` exactly as stamped
on results: its bound digest is TOP-LEVEL `gate.lens_sha256` (there is no `gate.bound` in a handoff).
"""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field

from ..services.jlens_gate import GateBlock
from ..services.jlens_identity import WeightsIdentity
from .jspace_contracts import JLensArtifactDocument, WatchlistDocument

KIND_HANDOFF = "miworkbench.jlens-handoff/v1"
KIND_PROFILE = "miworkbench.jlens-intervention-profile/v1"
HANDOFF_KINDS = (KIND_HANDOFF, KIND_PROFILE)

SHA256 = r"^[0-9a-f]{64}$"

#: The only two direction bases, suite-wide (R1). Formulas in the schema's `x-direction-bases`.
DirectionBasis = Literal["unembedding_row_mean_unit", "jacobian_pullback"]
DIRECTION_BASES = ("unembedding_row_mean_unit", "jacobian_pullback")
#: Where an intervention applies when SERVED (miServer PD-048-1). One value across a profile's directions.
PositionsScope = Literal["all", "prompt", "generated"]
#: How per-position scores aggregate over a window (R8 as corrected). Equal to the calibration's.
WindowAggregation = Literal["mean", "max"]
WINDOW_AGGREGATIONS = ("mean", "max")
#: The window a calibration was fitted on (settled 2026-12-10, answer to miServer 047: ONE value set, a WINDOW name,
#: never a dataset split; the probe-result window names, miServer `api/schemas/probe_result.py` WINDOW_NAMES).
CalibrationScope = Literal["all", "prompt", "response", "last_user"]
CALIBRATION_SCOPES = ("all", "prompt", "response", "last_user")
#: miServer's gate vocabulary (miServer J-space BRD, BR-004); 050's `state` maps to it (`none`/`stale` → `ungated`).
LensGate = Literal["go", "go_at_larger_scale", "no_go", "ungated"]
LENS_GATE_OF_STATE = {"none": "ungated", "stale": "ungated", "go": "go", "go_at_larger_scale": "go_at_larger_scale",
                      "no_go": "no_go"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Vector(_Strict):
    """A float32 vector as bytes: little-endian, row-major, base64; `sha256` over the raw bytes (PD-051-11)."""

    dtype: Literal["float32"]
    byteorder: Literal["little"]
    shape: List[int] = Field(..., min_length=1, max_length=1)
    data_b64: str
    sha256: str = Field(..., pattern=SHA256)


class LensRef(_Strict):
    """The lens a scoring block or profile was computed through: the LOCAL digest and the SHIPPED one."""

    slug: str = Field(..., min_length=1)
    lens_sha256: str = Field(..., pattern=SHA256, description="miWorkbench's local file digest")
    shipped_lens_sha256: str = Field(..., pattern=SHA256, description="the digest of the bytes miServer mounts")


class Publication(_Strict):
    """Where the lens was published and the two digests recorded at publish time (FR-051.6)."""

    repo: str
    revision: str = Field(..., description="the Hub commit the upload produced")
    path_in_repo: str
    files: List[str] = Field(..., description="the files as actually uploaded (the outbox)")
    local_lens_sha256: str = Field(..., pattern=SHA256)
    shipped_lens_sha256: str = Field(..., pattern=SHA256)
    published_at: str
    published_by: Optional[str] = None


class PublicationRecord(_Strict):
    """One entry of an artifact's `publications.json` as `GET /jlens/artifacts/{slug}/publications` answers it. The
    Hub may not have reported a commit (`revision` null); a handoff refuses such a publication."""

    repo: str
    revision: Optional[str]
    path_in_repo: str
    files: List[str]
    local_lens_sha256: str = Field(..., pattern=SHA256)
    shipped_lens_sha256: str = Field(..., pattern=SHA256)
    published_at: str
    published_by: Optional[str]


class HandoffLens(_Strict):
    slug: str = Field(..., min_length=1)
    lens_sha256: str = Field(..., pattern=SHA256, description="local digest; equals gate.lens_sha256 (rule R3)")
    band_report_sha256: Optional[str] = Field(None, pattern=SHA256)
    artifact: JLensArtifactDocument
    publication: Publication


class OverrideRecord(_Strict):
    """050's override record (`services/jlens_overrides.record_of`). Carried for display: it authorizes nothing in
    miServer (miServer BR-004)."""

    approval_id: str
    approved_at: Optional[str]
    reason: str
    lens_sha256: str = Field(..., pattern=SHA256)
    path_class: str
    slug: Optional[str]
    requested_by: Optional[str]
    decided_in: str


class Producer(_Strict):
    app: Literal["miworkbench"]
    commit: Optional[str]


class ControlSource(_Strict):
    kind: Literal["midataworks_version", "inline"]
    version_id: Optional[str] = None
    manifest_sha256: Optional[str] = Field(None, pattern=SHA256)


class ControlSet(_Strict):
    tokens: List[str] = Field(..., min_length=1)
    #: One list of piece ids per control token; the definition reads the FIRST piece of each.
    token_ids: List[List[int]] = Field(..., min_length=1)
    source: ControlSource


class Concept(_Strict):
    """A concept is addressed by `concept_index` in every metric field (rule R7, D14); `token` is here only."""

    concept_index: int = Field(..., ge=0)
    token: str
    token_ids: List[int] = Field(..., min_length=1)
    threshold: float


class Calibration(BaseModel):
    """054's calibration record as the handoff carries it. `scope` and `window_aggregation` are required (R8); other
    fields 054 records travel as received (extra allowed: the record is 054's, not this contract's)."""

    model_config = ConfigDict(extra="allow")

    #: Required by rule R6 (named there, so a missing scope is refused as R6, not as a generic structure error).
    scope: Optional[CalibrationScope] = None
    window_aggregation: WindowAggregation
    independence_warnings: List[str] = Field(default_factory=list)


class TestVectorExpected(_Strict):
    concept_index: int = Field(..., ge=0)
    per_position: List[float]
    aggregated: float


class TestVector(_Strict):
    prompt_index: int = Field(..., ge=0, description="index into docs/schemas/jlens-test-vector-prompts.json")
    prompt_token_ids: List[int] = Field(..., min_length=1)
    window: Literal["all"]
    expected: List[TestVectorExpected]


class TestVectors(_Strict):
    """Arm-time parity (TQ10, PD-051-19): `tolerance` is ABSOLUTE, on the aggregated score."""

    tolerance: float = Field(..., description="absolute, on the aggregated score; > 0 (rule R6)")
    tolerance_rule: str
    tolerance_measured_difference: float
    served_dtype: str
    vectors: List[TestVector]


class ScoringBlock(_Strict):
    definition_id: str
    window_aggregation: WindowAggregation
    lens: LensRef
    layers: List[int] = Field(..., min_length=1, description="0-based block indices")
    control_set: ControlSet
    concepts: List[Concept] = Field(..., min_length=1)
    calibration: Calibration
    test_vectors: TestVectors


class WatchlistEntry(_Strict):
    document: WatchlistDocument
    scoring: ScoringBlock


class Direction(_Strict):
    role: Literal["direction", "partner", "target"]
    token: str
    token_ids: List[int] = Field(..., min_length=1)
    direction_basis: DirectionBasis
    positions: PositionsScope = "all"
    layers: List[int] = Field(..., min_length=1)
    vectors: List[Vector] = Field(..., min_length=1)


class DirectionTolerance(_Strict):
    """How close a consumer's recomputed direction must be to the carried one (miServer PD-048-4)."""

    metric: Literal["cosine"] = "cosine"
    min: float = Field(0.9999, gt=0, le=1)
    dtype: Literal["float32"] = "float32"


class ClampValue(_Strict):
    token: str
    layer: int
    value: float


class Clamp(_Strict):
    clamp_basis: Literal["authored_value"]
    values: List[ClampValue] = Field(..., min_length=1)


class EvidenceControl(_Strict):
    k: Optional[int] = None
    seed: Optional[int] = None
    construction: Optional[str] = None


class Evidence(_Strict):
    record_key: str
    evidence_rung: int = Field(..., ge=0)
    separated_from_control: Optional[bool]
    n_trials: Optional[int] = None
    #: What the OFFLINE evidence measured (the serving scope is each direction's `positions`).
    measured_positions: Union[Literal["last-per-prompt"], List[int]]
    excess_top1_over_control: Optional[float] = None
    excess_top5_over_control: Optional[float] = None
    control: Optional[EvidenceControl] = None


class Acknowledgement(_Strict):
    reason: str = Field(..., min_length=1)
    at: str
    by: str


class InterventionProfile(_Strict):
    kind: Literal["miworkbench.jlens-intervention-profile/v1"]
    profile_id: str
    lens: LensRef
    primitive: Literal["additive", "projective_ablation", "coordinate_swap", "clamp"]
    layers: List[int] = Field(..., min_length=1)
    strength: Optional[float]
    clamp: Optional[Clamp]
    direction_tolerance: Optional[DirectionTolerance] = Field(..., description="required (rule R5)")
    directions: List[Direction] = Field(..., min_length=1)
    evidence: Evidence
    acknowledged_unvalidated: Optional[Acknowledgement]
    gate: GateBlock


class JLensHandoff(_Strict):
    kind: Literal["miworkbench.jlens-handoff/v1"]
    handoff_id: str
    created_at: str
    producer: Producer
    lens: HandoffLens
    weights_identity: WeightsIdentity
    #: Never `stale` in a valid handoff (the export refuses); `not_checked` kept for documents read back after a rule
    #: change (FTDD 4.1).
    identity_check: Literal["match", "not_checked"]
    gate: Optional[GateBlock]
    lens_gate: LensGate
    override: Optional[OverrideRecord]
    watchlists: List[WatchlistEntry]
    profiles: List[InterventionProfile]


MODELS: Dict[str, type[BaseModel]] = {KIND_HANDOFF: JLensHandoff, KIND_PROFILE: InterventionProfile}


def parse(doc: Dict[str, Any]) -> BaseModel:
    """Structural parse by `kind`; rules R1 to R7 are `services/jlens_handoff_validator.validate`'s."""
    kind = doc.get("kind")
    if kind not in MODELS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {sorted(MODELS)}")
    return MODELS[kind].model_validate(doc)
