"""
Pydantic schemas for J-space lens readouts.

WIRE FORMAT IS NOT OURS TO DESIGN (BR-029, PADR IDL-45). These shapes mirror
Neuronpedia's lens stream exactly, so a miWorkbench stream and a Neuronpedia stream
are interchangeable at the client and the readout panel is driven by either with
no adaptation layer. Adopting the upstream shape also removes a whole class of
contract invention and satisfies part of the projection obligation structurally.

    meta  = { model, types, layers_by_type, top_n, prompt_len }
    token = { position, token, id, is_generated, results: slice[] }
    slice = { type, top_tokens[layer][k], top_probs[layer][k] }

Two details are load-bearing and are enforced here rather than by convention:

  * `top_tokens` entries are DECODED STRINGS, not token ids. Emitting ids
    type-checks fine against a looser schema and renders as unreadable cells in
    a client expecting text.
  * `layers_by_type` is per lens type and drives the client's layer axis. The
    reference panel hardcodes 21 layers at 0,5,...,100; the reference model has
    16. Nothing may assume a layer count or spacing.
"""

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .gpu import AUTO, GPU_REQUEST_DESCRIPTION, GpuRequestStr

# The lens types the stream can carry. DIFF is a client-side rendering mode over
# two slices, never a transported type — the server does not emit it.
LensType = Literal["JACOBIAN_LENS", "LOGIT_LENS"]



class LayerApplicability(BaseModel):
    """Which computations are meaningful at one layer.

    Layer kind is PER-LAYER state, not a model property. The reference model
    interleaves 10 convolutional layers with 6 attention layers, so
    "freeze Q/K" is undefined on 10 of 16 and attention-broadcast metrics are
    computable on 6.

    Inapplicable is expressed as None (absent), never False/0. A False would be
    averaged by downstream consumers and would silently understate; an absent
    value forces the consumer to decide what to do about it (BR-032).
    """

    model_config = ConfigDict(from_attributes=True)

    layer: int = Field(..., ge=0, description="Layer index within the model")
    has_attention: bool = Field(
        ..., description="Whether this layer performs attention at all"
    )
    frozen_qk_applicable: Optional[bool] = Field(
        None,
        description=(
            "Whether the frozen-Q/K recipe variant is meaningful here. None "
            "means INAPPLICABLE (e.g. a convolutional layer), which is not the "
            "same as False"
        ),
    )
    broadcast_metrics_applicable: Optional[bool] = Field(
        None,
        description=(
            "Whether attention-broadcast metrics can be computed here. None "
            "means inapplicable, not zero"
        ),
    )


class LensTypeSlice(BaseModel):
    """One lens type's readout for one token position, across layers.

    `top_tokens[layer_idx][k]` and `top_probs[layer_idx][k]` are parallel: the
    outer index is position in `meta.layers_by_type[type]`, NOT the model's
    absolute layer number.
    """

    model_config = ConfigDict(from_attributes=True)

    type: LensType
    top_tokens: List[List[str]] = Field(
        ...,
        description="Decoded token strings, [layer][k]. NOT token ids.",
    )
    top_probs: List[List[float]] = Field(
        ..., description="Probabilities parallel to top_tokens, [layer][k]"
    )

    @field_validator("top_tokens", mode="before")
    @classmethod
    def _tokens_must_be_strings(cls, v: Any) -> Any:
        """Reject token ids with an explanation, before pydantic's type error.

        mode="before" is deliberate. Pydantic already refuses int -> str, so an
        "after" validator here could NEVER FIRE — dead code that reads as
        protection. Running before type coercion means this fires first and
        says why the value is wrong, instead of "Input should be a valid
        string" against a bare integer.
        """
        if not isinstance(v, list):
            return v
        for layer_idx, row in enumerate(v):
            if not isinstance(row, list):
                continue
            for k, tok in enumerate(row):
                if not isinstance(tok, str):
                    raise ValueError(
                        f"top_tokens[{layer_idx}][{k}] is {type(tok).__name__} "
                        f"({tok!r}), expected a DECODED STRING. Emitting token "
                        "ids here type-checks against a looser schema and "
                        "renders as unreadable cells in the client."
                    )
        return v

    @model_validator(mode="after")
    def _shapes_must_agree(self) -> "LensTypeSlice":
        if len(self.top_tokens) != len(self.top_probs):
            raise ValueError(
                f"top_tokens has {len(self.top_tokens)} layers but top_probs has "
                f"{len(self.top_probs)}"
            )
        for i, (toks, probs) in enumerate(zip(self.top_tokens, self.top_probs)):
            if len(toks) != len(probs):
                raise ValueError(
                    f"layer index {i}: {len(toks)} tokens vs {len(probs)} probs"
                )
        return self


class LensMetaMessage(BaseModel):
    """Opening message of a readout stream."""

    model_config = ConfigDict(from_attributes=True)

    kind: Literal["meta"] = "meta"
    model: str = Field(..., description="Model identity the readout was taken from")
    types: List[LensType] = Field(..., min_length=1)
    layers_by_type: Dict[str, List[int]] = Field(
        ...,
        description=(
            "Absolute layer indices carried per lens type. Drives the client's "
            "layer axis; never assume a count or spacing"
        ),
    )
    top_n: int = Field(..., gt=0)
    prompt_len: int = Field(..., ge=0)

    # Per-layer applicability travels with the stream so a consumer never has to
    # infer homogeneity from the layer count (BR-032).
    layer_applicability: Optional[List[LayerApplicability]] = None

    @model_validator(mode="after")
    def _types_have_layers(self) -> "LensMetaMessage":
        missing = [t for t in self.types if t not in self.layers_by_type]
        if missing:
            raise ValueError(f"layers_by_type missing entries for {missing}")
        return self


class LensTokenMessage(BaseModel):
    """One token position, carrying one slice per lens type."""

    model_config = ConfigDict(from_attributes=True)

    kind: Literal["token"] = "token"
    position: int = Field(..., ge=0)
    token: str
    id: int
    is_generated: bool = False
    results: List[LensTypeSlice] = Field(..., min_length=1)


class LensDoneMessage(BaseModel):
    kind: Literal["done"] = "done"


class LensErrorMessage(BaseModel):
    """Terminal error. `reason` is required — a bare error message is unusable."""

    kind: Literal["error"] = "error"
    reason: str = Field(..., min_length=1)


class ReadoutRequest(BaseModel):
    """Request for a position x layer readout."""

    model_config = ConfigDict(from_attributes=True)

    model_id: str
    # Bounded deliberately. Readout cost is O(positions x layers x top_n) and
    # every position holds a d_model residual, so an unbounded prompt is a
    # memory-and-compute amplification from a single request.
    prompt: str = Field(..., min_length=1, max_length=8000)
    types: List[LensType] = Field(
        default_factory=lambda: ["LOGIT_LENS"], min_length=1, max_length=2
    )
    layers: Optional[List[int]] = Field(
        None,
        max_length=512,
        description="Absolute layer indices; None means every layer of the model",
    )
    top_n: int = Field(8, gt=0, le=100)

    # Identity of the J-lens artifact to use when types include JACOBIAN_LENS.
    # Absent is valid and means logit-only, which needs no artifact (BR-005).
    artifact_id: Optional[str] = None

    # Which GPU captures the residuals. The readout maths stays on the CPU.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)

    # Whether the readout frees its card when it ends. READOUTS ONLY: the probe,
    # band-report and intervention tasks share the model cache and always release.
    unload_after: bool = Field(
        False,
        description=(
            "Off (the default) keeps the model loaded on its card, so the next "
            "readout of that model skips the load. On frees the card when the "
            "readout finishes, e.g. for miServer or another job. A failed readout "
            "frees the card either way. Readouts only: probe, band-report and "
            "intervention jobs always free the card when they end."
        ),
    )

    @model_validator(mode="after")
    def _jacobian_needs_an_artifact(self) -> "ReadoutRequest":
        if "JACOBIAN_LENS" in self.types and not self.artifact_id:
            raise ValueError(
                "JACOBIAN_LENS requested without artifact_id. The logit lens "
                "needs no artifact; the Jacobian lens does, and silently "
                "serving logit data under a Jacobian label is prohibited "
                "(BR-019 rung discipline)."
            )
        return self


class DecompositionProvenance(BaseModel):
    """Mandatory provenance for a sparse decomposition (BR-009).

    The decomposition is non-unique by construction: reproducibility is a
    provenance property, not a mathematical one. A figure without
    `control_seed` is INVALID rather than merely undocumented, because
    occupancy and excess-FVE are defined against a random-direction control.
    """

    model_config = ConfigDict(from_attributes=True)

    k: int = Field(..., gt=0, description="Sparsity level")
    solver: str = Field(..., min_length=1)
    solver_params: Dict[str, Any] = Field(default_factory=dict)
    iterations: int = Field(..., ge=0)
    convergence_criterion: str = Field(..., min_length=1)
    control_seed: int = Field(
        ...,
        description=(
            "Seed for the size-matched random-direction control. REQUIRED — "
            "occupancy and excess-FVE are defined as an excess over this "
            "control, so a figure without it cannot be reproduced or believed"
        ),
    )
    control_construction: str = Field(..., min_length=1)


class DecompositionResult(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    layer: int = Field(..., ge=0)
    position: int = Field(..., ge=0)
    active_tokens: List[str]
    coefficients: List[float]
    residual_norm: float
    provenance: DecompositionProvenance

    @model_validator(mode="after")
    def _active_set_is_parallel(self) -> "DecompositionResult":
        if len(self.active_tokens) != len(self.coefficients):
            raise ValueError(
                f"{len(self.active_tokens)} active tokens vs "
                f"{len(self.coefficients)} coefficients"
            )
        if len(self.active_tokens) > self.provenance.k:
            raise ValueError(
                f"active set of {len(self.active_tokens)} exceeds sparsity "
                f"level k={self.provenance.k}"
            )
        return self


class ProbeRequest(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    model_id: str
    prompt: str = Field(..., min_length=1, max_length=8000)
    tokens: List[str] = Field(
        ...,
        min_length=1,
        max_length=256,
        description="Named directions to score",
    )
    layers: Optional[List[int]] = Field(None, max_length=512)
    artifact_id: Optional[str] = None
    # Which GPU captures the residuals the probe scores.
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)


class GateOverrideFields(BaseModel):
    """The two fields every BR-104 request carries (050 FR-050.13): asking to run on a lens whose gate blocks, and
    why. Read by the gate dependency (`require_jlens_gate`) before the handler; a request without them runs only on
    an open gate or under a standing override."""

    acknowledge_ungated: bool = Field(
        False, description="Run although the lens's gate blocks this use (no gate, stale, NO-GO): asks for an override")
    override_reason: Optional[str] = Field(
        None, max_length=2000, description="Why the lens is used ungated; required with acknowledge_ungated")


class DecomposeRequest(GateOverrideFields):
    """Sparse decomposition by gradient pursuit (BR-008 mode c, 022 task 6.3).

    Bounded on the WORK, not only the fields: every (layer, position) cell runs two
    pursuits (the residual and its size-matched control), each up to `max_iterations`
    passes over the vocabulary. `positions` defaults to the LAST position only — the one
    that predicts the next token — because decomposing every position of a long prompt
    at every layer is the cost an agent should ask for explicitly.
    """

    model_config = ConfigDict(from_attributes=True)

    model_id: str
    prompt: str = Field(..., min_length=1, max_length=8000)
    layers: List[int] = Field(..., min_length=1, max_length=64)
    positions: Optional[List[int]] = Field(
        None, max_length=64,
        description="Token positions to decompose; omitted = the last position only. "
                    "Negative values count from the end.",
    )
    k: int = Field(8, ge=1, le=64, description="Sparsity: at most k lens directions")
    max_iterations: Optional[int] = Field(None, ge=1, le=512)
    control_seed: Optional[int] = Field(
        None,
        description="Seed for the size-matched random-direction control. Omitted = one is "
                    "drawn AND RECORDED; a result never exists without its seed (BR-009).",
    )
    artifact_id: Optional[str] = None
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)

    @model_validator(mode="after")
    def _bounded_cells(self) -> "DecomposeRequest":
        cells = len(self.layers) * len(self.positions or [-1])
        if cells > MAX_DECOMPOSE_CELLS:
            raise ValueError(
                f"{cells} (layer, position) cells requested; the cap is {MAX_DECOMPOSE_CELLS}. "
                "Each cell is two full pursuits over the vocabulary — split the request."
            )
        return self


#: Cells per decomposition request. A cell is two pursuits (residual + control) of up to
#: 4k vocabulary passes each; 256 cells at k=8 on a 256k vocabulary is already minutes.
MAX_DECOMPOSE_CELLS = 256


class ProbeScore(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    layer: int
    position: int
    token: str
    score: float


class JLensArtifactRecipe(BaseModel):
    """Construction recipe, sufficient to rebuild the artifact (BR-007)."""

    model_config = ConfigDict(from_attributes=True)

    # DEFAULTS MATCH THE PAPER, and the fitter now implements it. An earlier
    # revision "fixed" these the wrong way round: the fitter took one source
    # position on a length-1 sub-network, so the schema was edited to say
    # `self_only_isolated` and `final` to match the CODE. That made schema and
    # implementation agree while both disagreed with the source. Alignment is
    # against the paper; the code moved to meet it.
    #: 057 FR-057.26 (N9): no default; the recipe states the block it targeted or it is not a recipe.
    target_layer: Literal["final", "penultimate"]
    attention_gradients: Literal["full", "frozen_qk"] = "full"
    target_position_scope: Literal[
        "self_only", "self_only_isolated", "future_only", "all_subsequent"
    ] = "all_subsequent"
    aggregation: Literal["mean", "median"] = "mean"
    corpus: str
    n_prompts: int = Field(..., ge=100, description="Floor of 100 (Appendix A.2)")
    seq_len: int = Field(..., gt=0)
    convergence_delta: Optional[float] = None
    dtype: Literal["fp16"] = "fp16"
    library_versions: Dict[str, str] = Field(default_factory=dict)

    # Recorded per layer, because a recipe choice can be inapplicable to a layer
    # rather than merely unset (BR-032). An artifact must not be described as
    # "frozen-Q/K" wholesale when the treatment reached only a subset.
    per_layer_applicability: List[LayerApplicability] = Field(default_factory=list)


class JLensArtifact(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    artifact_id: str
    model_id: str
    d_model: int = Field(..., gt=0)
    n_layers: int = Field(..., gt=0)
    n_vocab: int = Field(..., gt=0)
    layers: List[int]
    size_bytes: int = Field(..., gt=0)
    recipe: JLensArtifactRecipe

    def expected_size_bytes(self, dtype_bytes: int = 2) -> int:
        """Envelope bound derived from THIS model's dimensions.

        Never a constant: the required-vs-materialised ratio scales with
        vocabulary, so a bound hardcoded for one model passes on another while
        missing a real materialisation. Reference model ~32x, a 256k-vocab
        model ~111x (PADR IDL-42).
        """
        return self.d_model * self.d_model * dtype_bytes * self.n_layers

    def materialized_size_bytes(self, dtype_bytes: int = 2) -> int:
        """What the PROHIBITED materialised dictionary would cost."""
        return self.n_vocab * self.d_model * dtype_bytes * self.n_layers


class HubDocumentsPublishRequest(BaseModel):
    """`POST /jlens/handoffs/{handoff_id}/hub-documents`: publish the handoff's profiles (and, if asked, its
    watchlists) to the Hub beside the lens. The token is used for the upload only: never logged, stored or returned."""

    model_config = ConfigDict(extra="forbid")

    access_token: Optional[str] = Field(None, description="A Hugging Face token with WRITE access to the lens's "
                                                          "repository; omit to use the configured one")
    include_profiles: bool = Field(True, description="Upload the handoff's intervention profiles")
    include_watchlists: bool = Field(False, description="Upload the handoff's watchlist entries too")


class HandoffExportRequest(GateOverrideFields):
    """Export one lens as a `miworkbench.jlens-handoff/v1` document for miServer (ENH-016 051-B, FTDD §5).

    The lens is named by its LENS ID: `lens_id` omitted (or the model's slug) means the model's DEFAULT lens. The
    gate dependency (`export_miserver`) runs first, then the approval gate; the export itself is a GPU task."""

    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(..., min_length=1, description="The model whose lens is exported")
    lens_id: Optional[str] = Field(
        None, min_length=1, max_length=200,
        description="Lens id (`<model-slug>` or `<model-slug>@<variant>`); omit for the model's default lens")
    watchlist_ids: List[str] = Field(default_factory=list, max_length=64,
                                     description="Saved watchlists (054) to carry with complete scoring blocks")
    profile_record_keys: List[str] = Field(
        default_factory=list, max_length=64,
        description="Intervention records (`record_key` from list_jlens_handoffs) to carry as profiles")
    acknowledge_unvalidated: Dict[str, str] = Field(
        default_factory=dict,
        description="record_key -> reason, for a record below rung 2 or not separated from control")
    positions_scope: Dict[str, Literal["all", "prompt", "generated"]] = Field(
        default_factory=dict, description="record_key -> where miServer applies the profile; absent means all")
    profile_names: Dict[str, str] = Field(
        default_factory=dict,
        description="record_key -> the name miServer gives the imported profile (1 to 128 characters, trimmed); absent "
                    "means miServer's own (`pr_…`). Kept beside the stored handoff, not in its document, and applied "
                    "by send-to-miserver with miServer's rename")
    test_vector_tolerance: Optional[float] = Field(
        None, gt=0, allow_inf_nan=False,
        description="A floor for the test vectors' absolute tolerance, above the measured value (finite)")
    gpu: GpuRequestStr = Field(AUTO, description=GPU_REQUEST_DESCRIPTION)

    @model_validator(mode="after")
    def _keys_named(self) -> "HandoffExportRequest":
        named = set(self.profile_record_keys)
        stray = sorted((set(self.acknowledge_unvalidated) | set(self.positions_scope) | set(self.profile_names))
                       - named)
        if stray:
            raise ValueError(f"acknowledge_unvalidated, positions_scope and profile_names name records not in "
                             f"profile_record_keys: {stray}")
        from ..services.jlens_handoff_builder import clean_profile_names

        self.profile_names = clean_profile_names(self.profile_names)
        if len(named) != len(self.profile_record_keys) or len(set(self.watchlist_ids)) != len(self.watchlist_ids):
            raise ValueError("profile_record_keys and watchlist_ids must not repeat an entry")
        return self


class HandoffSendRequest(BaseModel):
    """`POST /jlens/handoffs/{handoff_id}/send-to-miserver`: what to import besides the lens."""

    model_config = ConfigDict(extra="forbid")

    include_watchlists: bool = Field(False, description="Also import each of the handoff's watchlist entries")
    include_profiles: bool = Field(False, description="Also import each of the handoff's intervention profiles")
    on_conflict: Literal["rename", "fail"] = Field("rename", description="A watchlist whose name miServer already "
                                                                          "holds: add a suffix (rename) or refuse it")
    profile_scope: Optional[Literal["block_output", "write"]] = Field(
        None, description="Where each imported profile acts in miServer (its contract v1.51): block_output (miServer's "
                          "default, the block's output) or write (the block's attention and MLP write matrices, which a "
                          "weight edit reproduces exactly; projective_ablation and coordinate_swap only). Omitted: "
                          "miServer's default")


class MiServerProfileRenameRequest(BaseModel):
    """`PATCH /jlens/miserver-profiles/{profile_id}`: a new name for a miServer intervention profile (demo gap G1)."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=128, description="The new name, 1 to 128 characters after trimming")

    @field_validator("name")
    @classmethod
    def _trimmed(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("name must not be blank")
        return trimmed


class MiServerProfileScopeRequest(BaseModel):
    """`POST /jlens/miserver-profiles/{profile_id}/scope`: where an inactive miServer profile acts (miServer v1.51)."""

    model_config = ConfigDict(extra="forbid")

    scope: Literal["block_output", "write"] = Field(..., description="block_output (the block's output) or write (the "
                                                                     "block's attention and MLP write matrices)")
