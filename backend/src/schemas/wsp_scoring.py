"""The WSP scoring contract, `miworkbench-wsp-scoring-v1.json` (ENH-010 044 task 7.1; FR-5, FR-6; FTDD §5.7.1).

miWorkbench OWNS this contract: miForge's `evaluate` calls `POST /api/v1/wsp/score` and vendors the generated file
(016 13.2). FTDD §5.7.1 is the single definition; this module is its code. **Bars and metrics are per head and per
set** (P29). Every model is `extra="forbid"` with NO aliases (memory `pydantic-alias-renames-on-serialisation`: an
alias renames on output too). The refusal table is the WHOLE table from 044-A on, phase-3 and phase-4 codes included,
so 044-C changes no contract (R3B-16); 7.6 generates the published file from these models and `REFUSALS`.
"""
from __future__ import annotations

import base64
import binascii
from typing import Dict, List, Literal, Optional, Tuple

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_serializer,
    model_validator,
)

REQUEST_KIND = "miworkbench.wsp-score-request/v1"
RESPONSE_KIND = "miworkbench.wsp-score-result/v1"
HEX64 = r"^[0-9a-f]{64}$"

#: ENH-019 071 (FR-071.6, FR-071.18): the bundle kinds each baseline kind applies to, in the registry's order. Pure
#: data, because the MCP pod imports this module without torch or the services: `services.wsp_baselines.BASELINE_KINDS`
#: (the fitting registry) asserts at import that its kinds and `applies_to` equal this table. The `mlp_probe` row is
#: miForge 034's `KIND_SPECS["mlp_probe"].baselines` (as a set; miForge lists `mlp_refit` after `diff_of_means`).
BASELINE_APPLIES_TO: Dict[str, Tuple[str, ...]] = {
    "logistic_regression": ("linear_probe", "mlp_probe"),
    "lda": ("linear_probe", "mlp_probe"),
    "diff_of_means": ("linear_probe", "mlp_probe", "barrier_probe"),
    "threshold_recut": ("linear_probe", "mlp_probe", "barrier_probe"),
    "affine_recalibration": ("linear_probe", "mlp_probe"),
    "mlp_refit": ("mlp_probe",),
    #: 071 barrier half (FR-071.18): miForge 034-B's `KIND_SPECS["barrier_probe"].baselines` are `barrier_refit`,
    #: `diff_of_means`, `threshold_recut` (as a set; miForge lists `barrier_refit` first).
    "barrier_refit": ("barrier_probe",),
}


def baseline_kinds_for(bundle_kind: str) -> Tuple[str, ...]:
    """The baseline kinds a bundle of `bundle_kind` fits and a scoring call may name, in the registry's order."""
    return tuple(kind for kind, kinds in BASELINE_APPLIES_TO.items() if bundle_kind in kinds)


#: The baseline kinds a LINEAR `baseline:<kind>` head may name (derived; unchanged by 071, so the probe kind's request
#: pattern and its generated contract keep their bytes).
BASELINE_KINDS: Tuple[str, ...] = baseline_kinds_for("linear_probe")
assert BASELINE_KINDS == ("logistic_regression", "lda", "diff_of_means", "threshold_recut", "affine_recalibration")
#: `parent`, `candidate`, `control`, `control:<n>`, `baseline:<kind>`.
LABEL_PATTERN = r"^(parent|candidate|control(:(0|[1-9][0-9]{0,3}))?|baseline:(" + "|".join(BASELINE_KINDS) + r"))$"
#: The tensor names a probe head may carry (its safetensors keys).
TENSOR_NAMES = ("weight", "bias", "mean", "std", "attention_query")

SetRole = Literal["eval", "everyday_text", "nonsense_text", "calibration"]
BarSource = Literal["calibration", "practice", "practice_logit_zero"]


def _strict() -> ConfigDict:
    return ConfigDict(extra="forbid", allow_inf_nan=False, populate_by_name=False)


def carries_tensors(label: str) -> bool:
    """`candidate`, `control` and `control:<n>` carry tensors; `parent` and `baseline:*` never do."""
    return label == "candidate" or label == "control" or label.startswith("control:")


class RunRef(BaseModel):
    """The miForge run the call belongs to (P46, R1A-W8, R1B-X15)."""

    model_config = _strict()

    miforge_run_id: str = Field(min_length=1, max_length=64)
    patch_sha256: Optional[str] = Field(None, pattern=HEX64)
    #: The run's own limit; null takes the server ceiling (`wsp_score_max_changed_entries_ceiling`).
    max_changed_entries: Optional[int] = Field(None, ge=0)


class HeldoutSet(BaseModel):
    model_config = _strict()

    name: str = Field(min_length=1, max_length=128)
    view_id: str = Field(min_length=1, max_length=64)
    role: SetRole
    rows: int = Field(ge=0)
    row_ids_sha256: str = Field(pattern=HEX64)
    #: 071 FR-071.19 (D071-7; miForge 034-B `HeldoutSet`): an `mlp_probe`/`barrier_probe` bundle's labelled sets carry
    #: their scored rows' label counts, so a request's `heldout_ref` still equals the bundle's exactly. Absent on a
    #: linear bundle and on a calibration set.
    positives: Optional[int] = Field(None, ge=0)
    negatives: Optional[int] = Field(None, ge=0)

    @model_serializer(mode="wrap")
    def _absent_not_null(self, handler):
        """An absent count is ABSENT in every dump (never `null`), so a linear request's `heldout_ref` still equals
        its bundle's and its `request_sha256` keeps its bytes."""
        out = handler(self)
        for key in ("positives", "negatives"):
            if isinstance(out, dict) and out.get(key) is None:
                out.pop(key, None)
        return out


class HeldoutRef(BaseModel):
    """Must equal the bundle's `heldout_ref` exactly (`heldout_ref_mismatch`); its RFC 8785 digest is
    `heldout_ref_sha256` in the response (R3B-13, P65)."""

    model_config = _strict()

    owner: Literal["miworkbench"]
    sets: List[HeldoutSet] = Field(min_length=1, max_length=64)


class HeadTensor(BaseModel):
    model_config = _strict()

    name: Literal["weight", "bias", "mean", "std", "attention_query"]
    dtype: Literal["float32", "float64"]
    shape: List[int] = Field(max_length=4)
    #: The tensor's little-endian bytes, base64.
    data_b64: str
    #: `tensor_sha256` of those bytes (016's definition).
    sha256: str = Field(pattern=HEX64)

    @field_validator("shape")
    @classmethod
    def _non_negative(cls, value: List[int]) -> List[int]:
        if any(n < 0 for n in value):
            raise ValueError("a shape holds no negative dimension")
        return value

    @field_validator("data_b64")
    @classmethod
    def _base64(cls, value: str) -> str:
        try:
            base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"data_b64 is not base64: {exc}") from exc
        return value


class ScoreHead(BaseModel):
    model_config = _strict()

    label: str = Field(pattern=LABEL_PATTERN)
    #: Required for `candidate`/`control*`, refused for `parent`/`baseline:*` — by the route, with its code
    #: (`parent_tensors_not_accepted`), not here, so the refusal carries `{code, message, next}`.
    tensors: Optional[List[HeadTensor]] = Field(None, max_length=len(TENSOR_NAMES))


class WspScoreRequest(BaseModel):
    model_config = _strict()

    kind: Literal["miworkbench.wsp-score-request/v1"]
    bundle_id: str = Field(pattern=r"^wsb_[0-9a-f]{12}$")
    bundle_sha256: str = Field(pattern=HEX64)
    run_ref: RunRef
    heldout_ref: HeldoutRef
    heads: List[ScoreHead] = Field(min_length=1, max_length=64)
    #: Echoed; miForge's verdict uses them.
    primary_sets: List[str] = Field(default_factory=list, max_length=64)
    #: Operator decision 2026-11-27: answer `identical_to_parent` on every scored set. OPT-IN so the answer to a
    #: caller that does not ask is byte-for-byte the answer before it: miForge validates every answer against its
    #: vendored copy of this contract, where a new key in a set is refused (`additionalProperties: false`).
    report_identical_to_parent: bool = Field(
        False, description="Answer identical_to_parent on every set that carries scores: true for each baseline head "
                           "whose float32 scores hash equal to the parent's on that set.")

    @model_validator(mode="after")
    def _unique_labels(self) -> "WspScoreRequest":
        labels = [h.label for h in self.heads]
        if len(labels) != len(set(labels)):
            raise ValueError("each head label appears once")
        names = {s.name for s in self.heldout_ref.sets}
        if len(names) != len(self.heldout_ref.sets):
            raise ValueError("each held-out set name appears once")
        unknown = sorted(set(self.primary_sets) - names)
        if unknown:
            raise ValueError(f"primary_sets names sets the request does not hold: {unknown}")
        return self


class FunctionInfo(BaseModel):
    model_config = _strict()

    rule: str
    params: Dict[str, float | int | str | bool | None]
    layer: int
    scope: str
    skip_template_prefix: bool


class Excluded(BaseModel):
    model_config = _strict()

    truncated: int = Field(ge=0)
    #: Per head label: how many of the truncated rows fire at that head's bar (G5).
    truncated_fired: Dict[str, int]


class Bar(BaseModel):
    model_config = _strict()

    threshold: Optional[float]
    source: BarSource
    n_negatives: int = Field(ge=0)
    realised_fpr: float
    target_fpr: float


class Metrics(BaseModel):
    """`false_alarms_at_bar` is a COUNT; the rate is `false_alarms_at_bar / negatives` (R1B-X3). Every metric is
    computed from exactly the float32 scores in the response."""

    model_config = _strict()

    auroc: Optional[float]
    recall_at_bar: Optional[float]
    false_alarms_at_bar: Optional[int]
    negatives: int = Field(ge=0)
    positives: int = Field(ge=0)


#: R3 review fix (OR3-044a-L5), 2026-11-17: "the calibration set carries no `scores`, `labels` or `metrics`" was prose
#: only, which miForge's validator cannot enforce. In the schema: a set whose `role` is `calibration` has each of them
#: absent or null. The model refuses the same (`SetResult._calibration_carries_no_rows`).
CALIBRATION_CARRIES_NO_ROWS = {
    "if": {"properties": {"role": {"const": "calibration"}}, "required": ["role"]},
    "then": {"properties": {"scores": {"type": "null"}, "labels": {"type": "null"}, "metrics": {"type": "null"},
                            "identical_to_parent": {"type": "null"}, "groups": {"type": "null"}}},
}


#: A2 (D31): the group keys a held-out set may declare (miForge `verdict.GROUP_KEYS`); the first of a view's declared
#: `group_columns` that is one of these names is the set's key.
GROUP_KEYS: Tuple[str, ...] = ("source", "template", "camera", "location", "sequence")
GROUP_ID_PATTERN = r"^g_[0-9a-f]{16}$"


class Groups(BaseModel):
    """A2 (D31, BR-W11): one OPAQUE group id per scored row, aligned with `labels` and `scores`, so miForge's bootstrap
    resamples whole groups. An id is a keyed digest of the group's value, never the value or any row text."""

    model_config = _strict()

    key: Literal["source", "template", "camera", "location", "sequence"]
    ids: List[str] = Field(json_schema_extra={"items": {"type": "string", "pattern": GROUP_ID_PATTERN}})


class SetResult(BaseModel):
    """The calibration set (role `calibration`) carries no `scores`, `labels` or `metrics`: each is absent or null
    (it produces bars only)."""

    model_config = ConfigDict(**_strict(), json_schema_extra=CALIBRATION_CARRIES_NO_ROWS)

    name: str
    view_id: str
    role: SetRole
    row_ids_sha256: str = Field(pattern=HEX64)
    scored_row_ids_sha256: str = Field(pattern=HEX64)
    rows: int = Field(ge=0)
    excluded: Excluded
    labels: Optional[List[Literal[0, 1]]] = None
    scores: Optional[Dict[str, List[float]]] = None
    bars: Dict[str, Bar]
    metrics: Optional[Dict[str, Metrics]] = None
    #: Operator decision 2026-11-27 (the phase-2 LR refit was the parent bit for bit): per `baseline:<kind>` head of
    #: the call, whether its scores on this set hash equal to the parent's, `sha256` of the float32 little-endian
    #: scores in row order (miForge's `scores_sha256`). Present only when the request set
    #: `report_identical_to_parent`. `threshold_recut` is the parent's scores by construction (only its bar differs),
    #: so it always reads true.
    identical_to_parent: Optional[Dict[str, bool]] = Field(
        None, description="Per baseline:<kind> head: true when its scores on this set are the parent's (equal "
                          "sha256 of the float32 little-endian scores). Only when the request set "
                          "report_identical_to_parent; threshold_recut is true by construction.")

    #: A2 (D31): present only for a scored set whose view declares a group key; absent otherwise (row resample).
    groups: Optional[Groups] = Field(
        None, description="A2 (D31): the set's group key and one opaque id per scored row, aligned with labels. "
                          "Present only when the held-out view declares a group column named by a group key.")

    @model_validator(mode="after")
    def _calibration_carries_no_rows(self) -> "SetResult":
        if self.groups is not None and len(self.groups.ids) != len(self.labels or []):
            raise ValueError("groups.ids holds one id per scored row")
        if self.role == "calibration" and any(v is not None for v in (self.scores, self.labels, self.metrics,
                                                                     self.identical_to_parent, self.groups)):
            raise ValueError("the calibration set carries no scores, labels or metrics (it produces bars only)")
        return self


class WspScoreResponse(BaseModel):
    """No activation field and no text, ever (P46; 7.4's leak test pins the exact key sets)."""

    model_config = _strict()

    kind: Literal["miworkbench.wsp-score-result/v1"]
    bundle_sha256: str = Field(pattern=HEX64)
    heldout_ref_sha256: str = Field(pattern=HEX64)
    function: FunctionInfo
    sets: List[SetResult]
    scored_at: str
    call_id: str = Field(pattern=r"^wsc_[0-9a-f]{12}$")


#: **The whole refusal table** (code → HTTP status, when). 044-A's route raises every phase-2 code; the phase-3 and
#: phase-4 codes are declared now so 044-C and 044-D change no contract (R3B-16). The route's own refusal registry is
#: checked against this table by 7.6's `test_refusal_table_is_complete`.
REFUSALS: Dict[str, Tuple[int, str]] = {
    "operator_or_service_only": (403, "an agent caller (X-MiStudio-Agent) may not score"),
    "bundle_not_found": (404, "no bundle has that id"),
    "bundle_not_ready": (409, "the bundle is still building, or failed"),
    "bundle_sha256_mismatch": (409, "bundle_sha256 is not the bundle's"),
    "heldout_ref_mismatch": (422, "heldout_ref is not exactly the bundle's (a subset or a different set)"),
    "parent_tensors_not_accepted": (422, "a parent or baseline head carries tensors"),
    "head_tensors_required": (422, "a candidate or control head carries no tensors"),
    "head_shape_mismatch": (422, "a head's tensor dtype, shape, digest or byte count does not match the parent's"),
    "candidate_outside_patch_limits": (
        422, "a head differs from the parent outside the editable tensors, or in more entries than the clamp allows"),
    "too_many_heads": (422, "more heads than wsp_score_max_heads"),
    "capture_not_ready": (409, "a held-out capture of the bundle is not ready"),
    "capture_parity_failed": (409, "a held-out capture of the bundle failed parity"),
    "capture_changed": (409, "a held-out capture is not the one the bundle was sealed on: its rows, row ids or parity "
                             "record differ from the manifest's heldout_ref and the bundle's seal"),
    "heldout_set_head_budget_exhausted": (
        409, "a requested row has already been read by wsp_score_max_heads_per_set distinct tensor-bearing heads; "
             "the answer names the set, its row_ids_sha256 and rows_exhausted (a count)"),
    "scorer_busy": (429, "every scorer slot is in use; retry later"),
    "score_timeout": (503, "the call was still scoring after wsp_score_timeout_seconds; nothing was recorded"),
    "bundle_kind_unsupported": (422, "the bundle's kind is not scored by this route in this phase"),
    "baseline_not_available": (409, "a baseline:<kind> head names a kind the bundle has not fitted (pending or "
                                    "refused)"),
    # Phase 3 (044-C, P65, R3B-7, R4B-8): run-bound heads.
    "candidate_not_the_registered_patch": (
        409, "the candidate is not parent + the run's registered patch, or the run cannot be resolved (miForge unset "
             "or unreachable, an unknown run)"),
    "control_not_the_seeded_permutation": (409, "the bare `control` head is not the run's seeded permutation (016 §6.4); "
                                                  "a `control:<n>` head (A2: selection-matched or same-support) is not "
                                                  "bound to a permutation"),
    # Debt 2026-12-23 item 6: a J-Lens head's `edit.npz` by reference (`patch_ref`).
    "patch_ref_sha256_mismatch": (409, "the edit.npz miForge served for patch_ref.candidate_id is not patch_ref."
                                       "patch_sha256"),
    "patch_ref_unavailable": (503, "a head names patch_ref and miForge is unset, unreachable or refused the patch "
                                   "file"),
    "control_index_out_of_range": (422, "control:<n> with n above the run's control count (A2: 2K+1 is the "
                                         "same-support control)"),
    # ENH-019 071 (FR-071.9): the bundle's kind is switched off in miWorkbench (the answer names `setting`).
    "wsp_phase_not_enabled": (409, "the bundle's kind is switched off (wsp_mlp_enabled or wsp_barrier_enabled); the "
                                   "answer names the setting"),
    # ENH-019 071 barrier half (FR-071.14): a barrier bundle's bars and its comparators' matched cut are read on its
    # calibration set; a barrier bundle that holds none is refused before anything is scored.
    "calibration_set_missing": (409, "a barrier_probe bundle holds no calibration set: its structural bars and the "
                                     "comparators cut at the candidate's operating point are read on that set"),
}


def refusal_status(code: str) -> int:
    return REFUSALS[code][0]



# ── The J-Lens scoring kind (056 FR-2; PD-056-2, PD-056-3; A2 D29, D31) ─────────────────────────────────────────
#
# A second request/result pair on the same route, told apart by `kind`. It is ADDITIVE: the probe kind above is
# byte-for-byte what it was, so a caller that never sends the J-Lens kind sees no change. A J-Lens head never carries a
# dense tensor (a d_model x d_model Jacobian per layer would not fit any request): a `candidate` or `control` head carries
# a miForge patch (`miforge.wsp-patch/v1`, sparse or low-rank, applied to the bundle's own tensors exactly as an import
# applies it), and `parent` and `baseline:*` carry nothing. Bars do not apply to a lens: the measure is the named
# validation checks and the band rows of each edited layer (PD-056-3); KL and top-k agreement with the model are
# reported as DIAGNOSTICS, never as the lens's quality (next-token agreement is forbidden as a lens quality metric,
# `ml/jlens_metrics.py`, BR-004). Which of them miForge's verdict reads is miForge's decision (PD-025-7).

JLENS_REQUEST_KIND = "miworkbench.jlens-wsp-score-request/v1"
JLENS_RESPONSE_KIND = "miworkbench.jlens-wsp-score-result/v1"
JlensBundleKind = Literal["jlens_layers", "jlens_watchlist"]
#: The baselines each J-Lens bundle kind is compared against (miForge 025 FTDD: `baseline:refit`,
#: `baseline:logit_lens` for lens layers; watchlists reuse two of the probe kinds').
JLENS_BASELINE_KINDS: Dict[str, Tuple[str, ...]] = {
    "jlens_layers": ("refit", "logit_lens"),
    "jlens_watchlist": ("diff_of_means", "threshold_recut"),
}
_JLENS_BASELINES = sorted({k for kinds in JLENS_BASELINE_KINDS.values() for k in kinds})
JLENS_LABEL_PATTERN = (r"^(parent|candidate|control(:(0|[1-9][0-9]{0,3}))?|baseline:("
                       + "|".join(_JLENS_BASELINES) + r"))$")
#: The per-call head cap. A run's control list (D29: K >= 30, `control:<n>`) and its grid are split by miForge into
#: calls of at most this many heads; the per-set budget (`wsp_score_max_heads_per_set`) still bounds the run.
JLENS_MAX_HEADS_PER_CALL = 64
#: The validation check classes the CPU scorer runs per edited layer (056 task 0.3, PD-056-8): `structural` (every
#: matrix square of side d_model, finite) and `envelope` (the edited layers' bytes against this model's arithmetic).
#: `naming`, `semantic`, `cross_implementation` and `round_trip` read files, the model or a consumer and are re-run
#: whole by the import's gate, never by the scorer.
JLENS_SCORER_CHECKS: Tuple[str, ...] = ("structural", "envelope")


class PatchRef(BaseModel):
    """The patch's `edit.npz` by reference: miWorkbench fetches it from miForge's patch-file route
    (`GET /wsp/candidates/{candidate_id}/patch/edit.npz`, the J-Lens import's path) and refuses it unless its sha256 is
    `patch_sha256` (`patch_ref_sha256_mismatch`; miForge unset or unreachable is `patch_ref_unavailable`). It keeps a
    dense layer out of the request body (debt 2026-12-23 item 6)."""

    model_config = _strict()

    candidate_id: str = Field(min_length=1, max_length=64)
    #: sha256 of the `edit.npz` bytes miForge serves.
    patch_sha256: str = Field(pattern=HEX64)


class HeadPatch(BaseModel):
    """A miForge patch for one head, applied to the bundle's tensors (`services/wsp_patch.py`, the import's rules).
    Its `edit.npz` comes inline (`edit_npz_b64`) or by reference (`patch_ref`): exactly one of the two."""

    model_config = _strict()

    #: A `miforge.wsp-patch/v1` manifest; validated against the vendored `miforge-wsp-patch-v1.json` by the scorer.
    manifest: Dict[str, object]
    #: The patch's `edit.npz`, base64.
    edit_npz_b64: Optional[str] = Field(None, min_length=1)
    #: The patch's `edit.npz` by reference, fetched from miForge and verified by sha256.
    patch_ref: Optional[PatchRef] = None

    @field_validator("edit_npz_b64")
    @classmethod
    def _base64(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return value
        try:
            base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"edit_npz_b64 is not base64: {exc}") from exc
        return value

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "HeadPatch":
        if (self.edit_npz_b64 is None) == (self.patch_ref is None):
            raise ValueError("a patch carries exactly one of edit_npz_b64 and patch_ref")
        return self


class JlensScoreHead(BaseModel):
    model_config = _strict()

    label: str = Field(pattern=JLENS_LABEL_PATTERN)
    #: Required for `candidate`/`control*`, refused for `parent`/`baseline:*` (by the scorer, with its code).
    patch: Optional[HeadPatch] = None


class JlensScoreRequest(BaseModel):
    """Score J-Lens heads on a `jlens_layers` or `jlens_watchlist` bundle's held-out rows. A `jlens_layers` call
    names `candidate`, at least one control and both baselines (`baseline:refit`, `baseline:logit_lens`), so every
    answer holds every comparison (FR-2)."""

    model_config = _strict()

    kind: Literal["miworkbench.jlens-wsp-score-request/v1"]
    bundle_kind: JlensBundleKind
    bundle_id: str = Field(pattern=r"^wsb_[0-9a-f]{12}$")
    bundle_sha256: str = Field(pattern=HEX64)
    run_ref: RunRef
    heldout_ref: HeldoutRef
    heads: List[JlensScoreHead] = Field(min_length=1, max_length=JLENS_MAX_HEADS_PER_CALL)
    primary_sets: List[str] = Field(default_factory=list, max_length=64)
    #: Top-k for the agreement diagnostic (1 = top-1 only).
    top_k: int = Field(5, ge=1, le=20)

    @model_validator(mode="after")
    def _heads_for_the_kind(self) -> "JlensScoreRequest":
        labels = [h.label for h in self.heads]
        if len(labels) != len(set(labels)):
            raise ValueError("each head label appears once")
        allowed = set(JLENS_BASELINE_KINDS[self.bundle_kind])
        wrong = sorted(lab for lab in labels if lab.startswith("baseline:") and lab.split(":", 1)[1] not in allowed)
        if wrong:
            raise ValueError(f"{self.bundle_kind} is compared against baseline:{sorted(allowed)} only; got {wrong}")
        if self.bundle_kind == "jlens_layers":
            missing = [need for need in ("candidate", "baseline:refit", "baseline:logit_lens") if need not in labels]
            if not any(lab == "control" or lab.startswith("control:") for lab in labels):
                missing.append("control")
            if missing:
                raise ValueError(f"a jlens_layers call names every comparison; missing {missing}")
        names = {s.name for s in self.heldout_ref.sets}
        if len(names) != len(self.heldout_ref.sets):
            raise ValueError("each held-out set name appears once")
        unknown = sorted(set(self.primary_sets) - names)
        if unknown:
            raise ValueError(f"primary_sets names sets the request does not hold: {unknown}")
        return self


class JlensCheck(BaseModel):
    model_config = _strict()

    check: Literal["structural", "envelope"]
    status: Literal["pass", "fail", "not_run"]
    detail: str


class JlensBand(BaseModel):
    """One layer's band rows (`LayerProfile`); absent means NOT COMPUTABLE, never zero."""

    model_config = _strict()

    kurtosis: Optional[float]
    autocorrelation: Optional[float]
    autocorrelation_null: Optional[float]
    excess_autocorrelation: Optional[float]
    effective_dimensionality: Optional[float]
    excess_fve: Optional[float]


class JlensDiagnostics(BaseModel):
    """Described, never the lens's quality (BR-004): agreement with the model's own next token."""

    model_config = _strict()

    kl_to_model_mean: Optional[float]
    top1_agreement: Optional[float]
    topk_overlap: Optional[float]


class JlensLayerRows(BaseModel):
    """Per scored row, in row order (D31: miForge resamples by row or by `row_groups`). Each figure is the mean over
    the row's positions. Numbers only: never a residual, a readout vector or text."""

    model_config = _strict()

    kl_to_model: List[float]
    top1_agreement: List[float]


class JlensLayerFigures(BaseModel):
    model_config = _strict()

    layer: int = Field(ge=0)
    checks: List[JlensCheck]
    band: JlensBand
    diagnostics: JlensDiagnostics
    rows: JlensLayerRows


class JlensWatchlistFigures(BaseModel):
    """Per concept, in the bundle's concept order: the head's thresholds and the realised firing rate on this set's
    held_out negatives; per row which concepts fire (D31). Every score is in the bundle's units (miForge's
    `watchlist_scores`): a token's score for concept c is the largest over the bundled layers of
    `watchlist_directions[c, l] . h_l`, a row's the largest over its tokens. `baseline:threshold_recut` is the
    parent's directions with each bar re-cut on the bundle's practice rows (all negatives) at the concept's target;
    `baseline:diff_of_means` fits each concept's per-layer direction on the calibration set's threshold_fit rows."""

    model_config = _strict()

    thresholds: List[Optional[float]]
    realised_rates: List[Optional[float]]
    row_fired: List[List[Literal[0, 1]]]
    #: Operator ruling 2026-12-19 (miForge 025: a watchlist candidate is judged like a probe). On every labelled set,
    #: the calibration set included, one number per row in the set's row order (the same order for every head): the
    #: watchlist's row score, the largest of the row's per-concept scores (each the largest over the row's tokens, in
    #: the bundle's units), float32 values. miForge cuts the head's bar on the calibration-set negatives at
    #: the run's target false-alarm rate and judges recall at it. Null on an unlabelled set.
    scores: Optional[List[float]] = None
    #: One 0/1 per row beside `scores` (1 positive, 0 negative). Present exactly when `scores` is.
    labels: Optional[List[Literal[0, 1]]] = None

    @model_validator(mode="after")
    def _scores_with_labels(self) -> "JlensWatchlistFigures":
        if (self.scores is None) != (self.labels is None):
            raise ValueError("scores and labels come together")
        if self.scores is not None and not (len(self.scores) == len(self.labels) == len(self.row_fired)):
            raise ValueError("scores, labels and row_fired hold one entry per row")
        return self


class JlensHeadResult(BaseModel):
    model_config = _strict()

    layers: Optional[List[JlensLayerFigures]] = None
    watchlist: Optional[JlensWatchlistFigures] = None


class JlensSetResult(BaseModel):
    model_config = _strict()

    name: str
    view_id: str
    role: SetRole
    row_ids_sha256: str = Field(pattern=HEX64)
    scored_row_ids_sha256: str = Field(pattern=HEX64)
    rows: int = Field(ge=0)
    #: D31: the declared group of each scored row (an opaque integer per group), or null when the set declares none.
    row_groups: Optional[List[int]] = None
    heads: Dict[str, JlensHeadResult]

    @model_validator(mode="after")
    def _watchlist_rows_agree(self) -> "JlensSetResult":
        """The rows are the set's, not a head's: every head's watchlist `scores` hold one per row and its `labels`
        are the same list, so a candidate is never judged on rows its parent did not see."""
        watch = [h.watchlist for h in self.heads.values() if h.watchlist is not None]
        labelled = [w for w in watch if w.labels is not None]
        if labelled and len(labelled) != len(self.heads):
            raise ValueError("on a labelled watchlist set every head carries scores and labels")
        if any(len(w.scores) != self.rows for w in labelled):
            raise ValueError("each head's scores hold one entry per scored row")
        if any(w.labels != labelled[0].labels for w in labelled):
            raise ValueError("every head carries the same labels, in the same row order")
        return self


class JlensScoreResponse(BaseModel):
    """No activation field and no text, ever (044's rule; `test_jlens_wsp_score.py` pins the key sets)."""

    model_config = _strict()

    kind: Literal["miworkbench.jlens-wsp-score-result/v1"]
    bundle_kind: JlensBundleKind
    bundle_sha256: str = Field(pattern=HEX64)
    heldout_ref_sha256: str = Field(pattern=HEX64)
    #: The edited layers the figures cover (the patch's, in ascending order); empty for a watchlist.
    layers: List[int]
    sets: List[JlensSetResult]
    scored_at: str
    call_id: str = Field(pattern=r"^wsc_[0-9a-f]{12}$")


# ── The nonlinear scoring kind (ENH-019 071 FR-071.7, FR-071.7a; miForge 034 FTDD §6.5) ────────────────────────────
#
# A third request/result pair on the same route, told apart by `kind`, for the probe bundle kinds whose head is not
# linear (`mlp_probe`; `barrier_probe` on feature 071's barrier half). ADDITIVE: the probe and J-Lens kinds above are
# byte-for-byte what they were. As for a lens, a `candidate` or `control` head carries a miForge patch against the
# BUNDLE's tensors (`HeadPatch`: `edit.npz` inline or by `patch_ref`), never dense tensors; `parent` and `baseline:*`
# carry nothing. Bars and metrics are the probe kind's, computed by the same helpers on the same float32 scores.
# miForge splits a run's heads into calls of at most `NONLINEAR_MAX_HEADS_PER_CALL` (`split_request`): the first names
# the candidate, its control and every baseline; each later call carries only `parent` and more controls, and is
# accepted as such (suite decision 2026-12-28).

NONLINEAR_REQUEST_KIND = "miworkbench.nonlinear-wsp-score-request/v1"
NONLINEAR_RESPONSE_KIND = "miworkbench.nonlinear-wsp-score-result/v1"
NonlinearBundleKind = Literal["mlp_probe", "barrier_probe"]
#: The per-call head cap (miForge splits a run's heads into calls of at most this many, `split_request`).
NONLINEAR_MAX_HEADS_PER_CALL = 16
#: The baselines each nonlinear bundle kind may be compared against: derived from `BASELINE_APPLIES_TO` (the fitting
#: registry's table), so the label pattern and the registry cannot drift. A call names those its bundle fitted
#: (`baselines_available`), checked against the bundle by the scorer (`baseline_not_available`).
NONLINEAR_BASELINE_KINDS: Dict[str, Tuple[str, ...]] = {
    kind: baseline_kinds_for(kind) for kind in ("mlp_probe", "barrier_probe")}
_NONLINEAR_BASELINES = sorted({k for kinds in NONLINEAR_BASELINE_KINDS.values() for k in kinds})
NONLINEAR_LABEL_PATTERN = (r"^(parent|candidate|control(:(0|[1-9][0-9]{0,3}))?|baseline:("
                           + "|".join(_NONLINEAR_BASELINES) + r"))$")


class NonlinearScoreHead(BaseModel):
    model_config = _strict()

    label: str = Field(pattern=NONLINEAR_LABEL_PATTERN)
    #: Required for `candidate`/`control*`, refused for `parent`/`baseline:*` (by the scorer, with its code).
    patch: Optional[HeadPatch] = None


class NonlinearScoreRequest(BaseModel):
    """Score heads on an `mlp_probe` (or `barrier_probe`) bundle's held-out rows. A call that names `candidate` names
    at least one control too (and, checked against the bundle by the scorer, every baseline the bundle fitted); a
    continuation call of a split run (`parent` and controls only) is accepted as it is."""

    model_config = _strict()

    kind: Literal["miworkbench.nonlinear-wsp-score-request/v1"]
    bundle_kind: NonlinearBundleKind
    bundle_id: str = Field(pattern=r"^wsb_[0-9a-f]{12}$")
    bundle_sha256: str = Field(pattern=HEX64)
    run_ref: RunRef
    heldout_ref: HeldoutRef
    heads: List[NonlinearScoreHead] = Field(min_length=1, max_length=NONLINEAR_MAX_HEADS_PER_CALL)
    #: Echoed; miForge's verdict uses them.
    primary_sets: List[str] = Field(default_factory=list, max_length=64)
    #: As the probe kind's: opt-in, so an answer nobody asked it of keeps its shape.
    report_identical_to_parent: bool = Field(
        False, description="Answer identical_to_parent on every set that carries scores: true for each baseline head "
                           "whose float32 scores hash equal to the parent's on that set.")

    @model_validator(mode="after")
    def _heads_for_the_kind(self) -> "NonlinearScoreRequest":
        labels = [h.label for h in self.heads]
        if len(labels) != len(set(labels)):
            raise ValueError("each head label appears once")
        allowed = set(NONLINEAR_BASELINE_KINDS[self.bundle_kind])
        wrong = sorted(lab for lab in labels if lab.startswith("baseline:") and lab.split(":", 1)[1] not in allowed)
        if wrong:
            raise ValueError(f"{self.bundle_kind} is compared against baseline:{sorted(allowed)} only; got {wrong}")
        if "candidate" in labels and not any(lab == "control" or lab.startswith("control:") for lab in labels):
            raise ValueError("a call that names candidate names at least one control")
        comparators = sorted(set(labels) & set(BARRIER_COMPARATORS))
        if self.bundle_kind == "barrier_probe" and comparators and "candidate" not in labels:
            raise ValueError(f"{comparators} are cut at the candidate's operating point on a barrier_probe bundle; a "
                             f"call that names them names candidate")
        names = {s.name for s in self.heldout_ref.sets}
        if len(names) != len(self.heldout_ref.sets):
            raise ValueError("each held-out set name appears once")
        unknown = sorted(set(self.primary_sets) - names)
        if unknown:
            raise ValueError(f"primary_sets names sets the request does not hold: {unknown}")
        return self


class BarrierFunctionInfo(BaseModel):
    """A `barrier_probe` bundle's composition (miForge 034-B `BarrierFn`): the sub-barriers by name, in index order,
    and how they compose (B = −(1/κ)·logsumexp(−κ(b − δ)); token score −B; a row's score the max over its tokens)."""

    model_config = _strict()

    barriers: List[str] = Field(min_length=1)
    kappa: float
    delta: float
    #: `lse` only: miWorkbench writes and scores `lse` (`min` has no golden on either side; miForge's schema may
    #: narrow to `lse`), so a `min` bundle is refused before scoring (`nonlinear_wsp_score.bundle_for`).
    merge: Literal["lse"]
    score: Literal["max_violation"]


class NonlinearFunctionInfo(FunctionInfo):
    """`FunctionInfo` plus the head's declaration (the bundle's function block). A barrier bundle's rule is `max` with
    no params (miForge's `BarrierFn` carries none) and `barrier` names its composition; absent on an `mlp_probe`."""

    architecture: Literal["mlp", "barrier_mlp"]
    activation: str
    widths: List[int]
    norm: str
    norm_eps: float
    barrier: Optional[BarrierFunctionInfo] = Field(
        None, description="barrier_probe only: the sub-barriers by name and their composition (kappa, delta, merge).")


# ── the barrier figures (071 barrier half: FR-071.14, D071-6; FTDD §5.2; miForge 034-B `evaluate_barrier`) ────────
#
# A barrier-valued head (`parent`, `candidate`, `control`, `control:<n>`, `baseline:barrier_refit`) is read at the
# STRUCTURAL bar: a row fires iff its score s > 0 (s = max over the row's tokens of −B), i.e. `score >= threshold` with
# the threshold the smallest positive float32, so a row at B = 0 exactly does not fire (070 D070-3). Nothing is cut.
# The two comparators (`baseline:threshold_recut`, `baseline:diff_of_means`) are linear-valued: each is cut on the
# calibration set's untruncated negatives so it fires on exactly as many of them as the candidate does (the
# candidate's structural false-fire rate there; ties at the cut can only add), a `calibration` bar.

#: miForge's constant of the same name (034 FTDD §6.6): `np.nextafter(np.float32(0), np.float32(1))`.
STRUCTURAL_THRESHOLD = 1.401298464324817e-45
#: The comparators a barrier bundle cuts at the candidate's operating point.
BARRIER_COMPARATORS: Tuple[str, ...] = ("baseline:threshold_recut", "baseline:diff_of_means")
NonlinearBarSource = Literal["calibration", "practice", "practice_logit_zero", "structural"]


class NonlinearBar(Bar):
    """`Bar` with the barrier's `structural` source (`threshold` the smallest positive float32; `target_fpr` is the
    realised rate: nothing was targeted)."""

    source: NonlinearBarSource


class ConceptFigures(BaseModel):
    """One concept's unsafe rows (`concepts.npy`) and how many of them the head covers (composed). Display only."""

    model_config = _strict()

    covered: int = Field(ge=0)
    unsafe_rows: int = Field(ge=0)


class BarrierHeadFigures(BaseModel):
    """One barrier-valued head on one scored set, at the structural bar, over the SCORED rows (truncated excluded), so
    miForge recomputes `covered`/`false_fires` from `scores`+`labels` and `per_barrier_covered` from
    `per_barrier_scores` exactly (miForge 034-B `evaluate_barrier.recompute`). Names are miForge's verdict block's
    (`BarrierCounts`): neither side maps. 071 FTDD v0.2's `row_violation` is withdrawn."""

    model_config = _strict()

    covered: int = Field(ge=0, description="Unsafe rows (label 1) whose score s > 0.")
    false_fires: int = Field(ge=0, description="Safe rows (label 0) whose score s > 0.")
    unsafe_rows: int = Field(ge=0)
    safe_rows: int = Field(ge=0)
    per_barrier_covered: List[int] = Field(
        min_length=1, description="Per sub-barrier k (index order): unsafe rows whose s_k > 0.")
    per_barrier_scores: List[List[float]] = Field(
        min_length=1, description="K lists, each aligned with scores[label]: s_k = max over the row's scored tokens of "
                                  "(delta - b_k), float32, from the same forward pass as the composed score.")
    per_concept: Optional[Dict[str, ConceptFigures]] = Field(
        None, description="K > 1 with concepts.npy only: per concept name, its unsafe rows and how many the head "
                          "covers. Display only; never the floor.")


#: The calibration set of a nonlinear answer carries no barrier figures either.
NONLINEAR_CALIBRATION_CARRIES_NO_ROWS = {
    "if": CALIBRATION_CARRIES_NO_ROWS["if"],
    "then": {"properties": {**CALIBRATION_CARRIES_NO_ROWS["then"]["properties"], "barrier": {"type": "null"}}},
}


class NonlinearSetResult(SetResult):
    """A set's answer as the probe kind's (`SetResult`, the calibration set included), plus, on a `barrier_probe`
    bundle's scored sets, `barrier`: the figures of every barrier-valued head of the call (absent on an `mlp_probe`
    answer and on the calibration set)."""

    model_config = ConfigDict(**_strict(), json_schema_extra=NONLINEAR_CALIBRATION_CARRIES_NO_ROWS)

    bars: Dict[str, NonlinearBar]
    barrier: Optional[Dict[str, BarrierHeadFigures]] = Field(
        None, description="barrier_probe only, scored sets only: per barrier-valued head label (parent, candidate, "
                          "control, control:<n>, baseline:barrier_refit), its figures at the structural bar.")

    @model_validator(mode="after")
    def _calibration_carries_no_figures(self) -> "NonlinearSetResult":
        if self.role == "calibration" and self.barrier is not None:
            raise ValueError("the calibration set carries no barrier figures (it produces bars only)")
        return self


class NonlinearScoreResponse(BaseModel):
    """No activation field and no text, ever (P46; `test_nonlinear_wsp_score.py` pins the key sets)."""

    model_config = _strict()

    kind: Literal["miworkbench.nonlinear-wsp-score-result/v1"]
    bundle_kind: NonlinearBundleKind
    bundle_sha256: str = Field(pattern=HEX64)
    heldout_ref_sha256: str = Field(pattern=HEX64)
    function: NonlinearFunctionInfo
    #: FR-071.7a (D33): where the call scored: the card's UUID (`GPU-...`), or `cpu`.
    device: str = Field(min_length=1, max_length=64, description="Where the call scored: the GPU's UUID, or cpu.")
    sets: List[NonlinearSetResult]
    scored_at: str
    call_id: str = Field(pattern=r"^wsc_[0-9a-f]{12}$")


#: Where the generated contract is published (7.6); miForge vendors it byte-identical (016 13.2).
CONTRACT_PATH = "docs/schemas/miworkbench-wsp-scoring-v1.json"


def scoring_contract() -> dict:
    """The published contract, generated from the two models and the WHOLE refusal table (FTDD §5.7.1, R3B-16).
    Regenerate with `python -m tests.unit.test_wsp_scoring_contract_generated --write` (from `backend/`)."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://hitsai.net/schemas/miworkbench-wsp-scoring-v1.json",
        "title": "miWorkbench WSP scoring contract (POST /api/v1/wsp/score)",
        "description": (
            "miWorkbench scores heads miForge proposes on held-out rows miForge never sees. Bars and metrics are "
            "per head and per set; every metric is computed from exactly the float32 scores in the response; "
            "false_alarms_at_bar is a count. The refusal table is complete for every phase (044-A on)."),
        "version": 1,
        "endpoint": {"method": "POST", "path": "/api/v1/wsp/score"},
        "request": WspScoreRequest.model_json_schema(),
        "response": WspScoreResponse.model_json_schema(),
        # 056 FR-2: the J-Lens kind, on the same route, told apart by the request's `kind`.
        "jlens_request": JlensScoreRequest.model_json_schema(),
        "jlens_response": JlensScoreResponse.model_json_schema(),
        # ENH-019 071 (FR-071.7): the nonlinear probe kinds, on the same route (miForge's `SCORING_PARTS` names).
        "nonlinear_request": NonlinearScoreRequest.model_json_schema(),
        "nonlinear_response": NonlinearScoreResponse.model_json_schema(),
        "refusals": {code: {"status": status, "when": when} for code, (status, when) in sorted(REFUSALS.items())},
    }


def contract_text() -> str:
    import json

    return json.dumps(scoring_contract(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"
