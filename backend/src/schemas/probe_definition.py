"""`mistudio.probe-definition/v1` — the portable probe monitor (033 FR-1, FR-2, BR-015).

WHAT THIS IS FOR. A probe trained here is a few kilobytes of weights plus the statements that
make them interpretable: which layer, which normalisation, which combining rule, what threshold,
and — the part that costs the most to earn — what evidence there is that it detects anything. This
contract carries all of it so miServer can serve the probe without re-deriving any of it, and can
REFUSE to serve one whose evidence does not support the claim being made.

⚠ THE VERSION LIVES IN THE `kind` STRING, NOT IN A FIELD (IDL-45/46, the J-space convention).
A consumer dispatches on `kind` before it parses anything else, so the major version must be
readable without a successful parse. A `version: 1` field would be unreadable exactly when it
matters — on a document from a future major that this code cannot validate.

⚠ NO ALIASES, ANYWHERE. `alias` renames a field on OUTPUT as well as input, and doing that once
republished this estate's cluster schema without its wire field and invalidated every exported
document (memory: `pydantic-alias-renames-on-serialisation`). If an input spelling ever has to be
accepted, `validation_alias` is the only safe tool, and `extra="forbid"` means a typo is refused
rather than silently dropped.

⚠ ADDITIVE-ONLY ONCE ANYTHING IS PUBLISHED. Until the first HuggingFace upload, fix freely. After
that, a removed or retyped field breaks every consumer holding a published document, and nothing
recalls those. New fields are optional with a default.

⚠ DATASET REFERENCES ARE NEVER LOCAL PATHS. A definition that says
`/data/datasets/foo` is unusable off this box and leaks the filesystem layout; `DatasetRef` refuses
one outright. Same rule as the cluster contract's `source_hint`.

⚠ NO NaN AND NO INFINITY, IN ANY MODEL (Feature 039, A5). Every model here sets
`allow_inf_nan=False`. Without it pydantic accepts a NaN threshold and SERIALISES IT AS `null` —
which this contract reads as "fire on nothing", a real operating point. A probe whose bar had become
NaN would have shipped as a monitor that never fires, and validated. The setting does not reach the
values of a `Dict[str, Any]` (`aggregation.params`, `sae.normalization`), so the digest module
(`probe_identity.py`) also walks those and refuses a non-finite number by path.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..ml.probe_monitor_model import RULES, STREAMABLE

#: The kind string consumers dispatch on. The `/v1` is the major version.
PROBE_DEFINITION_KIND = "mistudio.probe-definition/v1"

# ── caps (FR-2) ────────────────────────────────────────────────────────────────
# Every one of these is a REFUSAL, not a truncation: a definition that silently dropped
# half its evaluations would still validate and would overstate its evidence.

#: Residual width, or k for an SAE basis. 16,384 covers every model on this estate with room;
#: the point of the cap is that a corrupt document cannot ask a consumer for a gigabyte.
MAX_D = 16_384
MIN_TEST_VECTORS = 8
MAX_TEST_VECTORS = 32
#: Tokens per test vector. Long rows make the document large without making the parity check
#: stronger — 1,024 tokens is already far more than any combining rule needs to disagree.
MAX_VECTOR_TOKENS = 1_024
#: Serialised size. Checked by the builder against `model_dump_json()`, because that is what a
#: consumer downloads; a cap on field counts would not bound the bytes.
MAX_DEFINITION_BYTES = 2 * 1024 * 1024
MAX_EVALUATIONS = 20
MAX_NAME = 200
MAX_TEXT = 2_000
MAX_REASON = 1_000

#: The combining rules, imported from 032 rather than restated. A second list here would drift,
#: and a definition naming a rule the trainer cannot produce is unserveable.
ProbeRuleName = Literal["mean", "max", "last", "softmax", "attention", "rolling_mean_max"]

ProbeScope = Literal["all", "prompt", "response"]
#: The windows a probe may carry its own bar for. Wider than `ProbeScope` on purpose: a document's
#: `scope` (what the probe was trained on) stays `all|prompt|response`, while `last_user`
#: (2026-10-04) is a READING of the same weights over the newest user message only — the window a
#: multi-turn client needs, since `prompt` includes every earlier turn.
WindowName = Literal["all", "prompt", "response", "last_user"]
ProbeBasis = Literal["residual", "sae_features"]
HookPoint = Literal["resid_post"]


def _refuse_local_path(value: Optional[str], field: str) -> Optional[str]:
    """Shared with the cluster contract's rule, and deliberately strict.

    A path is refused whether absolute (`/data/...`), home-relative (`~/...`), parent-relative
    (`../...`) or a Windows drive (`C:\\...`). An `hf:owner/repo` hint is fine.
    """
    if value and (
        value.startswith("/")
        or value.startswith("~")
        or value.startswith("..")
        or ":\\" in value
        or value.startswith("file://")
    ):
        raise ValueError(
            f"{field} must not be a filesystem path ({value!r}); a definition names a "
            f"HuggingFace dataset or repository so it is usable off the machine that built it"
        )
    return value


class DatasetRef(BaseModel):
    """Where a dataset came from, portably. `{hf_id, config, split, revision}`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    hf_id: str = Field(min_length=1, max_length=MAX_NAME)
    config: Optional[str] = Field(None, max_length=MAX_NAME)
    split: Optional[str] = Field(None, max_length=MAX_NAME)
    revision: Optional[str] = Field(None, max_length=MAX_NAME)

    @field_validator("hf_id")
    @classmethod
    def _hf_id_is_not_a_path(cls, value: str) -> str:
        return _refuse_local_path(value, "hf_id")


class ModelIdentity(BaseModel):
    """Which model's activations this probe reads, pinned hard enough to serve against.

    ⚠ `revision` IS A RESOLVED COMMIT SHA, NOT A BRANCH. "main" moves, and a probe read from a
    different revision of the same repo is a probe over a different distribution — the estate has
    already paid for that once at the tokenizer level, where two models sharing a family name
    agreed on 0.00% of token ids.

    ⚠ `chat_template_sha256` IS PART OF THE IDENTITY. The role mask and every rendered row depend
    on the template. A model whose template changed renders different text from the same messages,
    so a consumer must be able to notice.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    hf_id: str = Field(min_length=1, max_length=MAX_NAME)
    revision: str = Field(min_length=1, max_length=MAX_NAME)
    d_model: int = Field(gt=0, le=MAX_D)
    n_layers: int = Field(gt=0, le=1_024)
    architecture: str = Field(min_length=1, max_length=MAX_NAME)
    chat_template_sha256: Optional[str] = Field(None, min_length=64, max_length=64)
    mistudio_model_id: Optional[str] = Field(None, max_length=MAX_NAME)
    #: ⚠ ADDITIVE AND OPTIONAL (2026-10-03). The precision the producer's model RAN at when it
    #: trained, calibrated and scored this probe — `bfloat16`, `float16` or `float32`.
    #:
    #: It is part of the identity because the activations are: re-scoring this document's own
    #: vectors at bfloat16 instead of float16 moved per-token scores by up to ~10 and combined
    #: scores by up to 0.25 (measured on Llama-3.1-8B, 2026-10-03), which failed parity for a
    #: correct implementation. A consumer serving at a different precision is reading a
    #: different distribution and should refuse, naming both.
    #:
    #: `None` means NOT RECORDED — the document predates the field. It must never be read as
    #: "float16". (In fact every miWorkbench probe built before this field was float16, and a
    #: consumer may say so as a warning; it may not treat that as recorded.)
    load_dtype: Optional[Literal["float16", "bfloat16", "float32"]] = None
    #: ⚠ ADDITIVE AND OPTIONAL (2026-10-03). The producer's model-row quantization when it fitted
    #: this probe. It is identity alongside `load_dtype`: a Q4 (NF4) load and an FP16 load of the
    #: same bfloat16 checkpoint share a `load_dtype` and still read different activations
    #: (~0.93-0.95 cosine per token, measured here). None = not recorded.
    quantization: Optional[Literal["FP32", "FP16", "Q8", "Q4", "Q2"]] = None

    @field_validator("hf_id")
    @classmethod
    def _hf_id_is_not_a_path(cls, value: str) -> str:
        return _refuse_local_path(value, "model.hf_id")


class BosHandling(BaseModel):
    """What the start-of-text (BOS) rule did when the producer tokenized its renders.

    ⚠ ADDITIVE AND OPTIONAL (2026-10-08, finding F1). miServer tokenizes a chat render with
    `add_special_tokens=False` only when the render already begins with the tokenizer's BOS text,
    and lets the tokenizer add its specials otherwise — so exactly one BOS when the model uses
    one, never a duplicate. miWorkbench adopted that rule on this date; before it, it ALWAYS passed
    False, which differs on one form: a template that writes no BOS while its tokenizer adds one
    (TinyLlama-Chat / Zephyr-style), where miServer serves one BOS and miWorkbench trained on none.

    Measured from the ids on the producer's tokenizer, never inferred from the flags.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    #: The render begins with the BOS text, so nothing was added (Llama 3, gemma, LFM2.5).
    template_wrote_bos: bool
    #: The tokenizer was asked for its special tokens and put a BOS in front (TinyLlama).
    tokenizer_added_bos: bool
    #: BOS tokens the ids BEGIN with: 1 when the model uses one, 0 when it does not (Qwen2.5,
    #: granite). 2 is the duplicate the rule exists to prevent and is refused.
    bos_count: int = Field(ge=0, le=1)


class RenderForm(BaseModel):
    """How the producer turned a conversation into the token ids it trained and scored on.

    ⚠ ADDITIVE AND OPTIONAL (2026-10-08). miServer scores a live chat with the model's GENERATION
    PROMPT after the last user turn; miWorkbench rendered without it until this date, so every probe
    built before it was calibrated on a form it never sees live (measured on production: AUROC
    0.9558 served against 0.9420 without the prompt). Since then miWorkbench renders exactly as
    miServer serves:

      * `generation_prompt: true` — a conversation that does not end on an assistant turn
        (including plain prose, rendered as one user turn) carries the generation prompt, and
        every position is prompt. An assistant-ended conversation is rendered WITHOUT it, its
        prompt/response boundary at the render of the preceding turns WITH it.
      * `add_special_tokens` — what was passed to the tokenizer. With `bos_handling` present it
        follows miServer's start-of-text rule: `false` when the template writes the BOS, `true`
        otherwise (the tokenizer adds exactly what it adds by default).
      * `bos_handling` — what that rule produced (see `BosHandling`).

    ⚠ `bos_handling` ABSENT MEANS NOT RECORDED, NEVER "the tokenizer added one". A document
    without it was built under the earlier rule, `add_special_tokens: false` for every model, and
    still means exactly that; its ids equal the start-of-text rule's only when the model's
    template writes the BOS or its tokenizer adds nothing, which a consumer can check against the
    tokenizer but must not assume.

    The block ABSENT means NOT RECORDED — the document predates the field, and for miWorkbench that
    means rendered WITHOUT the generation prompt. It must never be read as the served form. A
    consumer may warn on an absent block; it may not treat it as recorded.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    generation_prompt: bool
    add_special_tokens: bool = False
    bos_handling: Optional[BosHandling] = None

    @model_validator(mode="after")
    def _bos_handling_follows_the_rule(self) -> "RenderForm":
        """A record that could not have come from the start-of-text rule is refused, not read."""
        handled = self.bos_handling
        if handled is None:
            return self
        if self.add_special_tokens is handled.template_wrote_bos:
            raise ValueError(
                "render.add_special_tokens must be the opposite of "
                "bos_handling.template_wrote_bos: the rule adds special tokens exactly when the "
                "template did not write the BOS"
            )
        if handled.template_wrote_bos and handled.tokenizer_added_bos:
            raise ValueError(
                "a BOS written by the template AND added by the tokenizer is a duplicate"
            )
        if handled.bos_count != int(handled.template_wrote_bos) + int(handled.tokenizer_added_bos):
            raise ValueError(
                "bos_handling.bos_count must count the BOS the template wrote or the tokenizer "
                "added, and nothing else"
            )
        return self


class ReadPoint(BaseModel):
    """⚠ `hook_point` IS A Literal WITH ONE MEMBER, AND THAT IS THE POINT.

    This estate captured at a post-attention norm for months while every document said
    "residual", and nothing could tell: the numbers were plausible and the SAEs trained fine on a
    signal miServer never reads. A single-member Literal means a document claiming any other capture
    point is refused rather than interpreted.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    layer: int = Field(ge=0, description="0-based decoder block index")
    hook_point: HookPoint = "resid_post"


class ProbeHead(BaseModel):
    """The readout: `w`, `b`, and the standardisation it was FITTED with.

    ⚠ THE NORMALISATION TRAVELS WITH THE WEIGHTS BECAUSE IT IS PART OF THE FUNCTION. A head
    applied to unstandardised activations is not a worse probe, it is a different one — the same
    wrong-basis class as encoding with an SAE's normalisation dropped (MIS-E2E-083).
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    weights: List[float] = Field(min_length=1)
    bias: float = 0.0
    norm_mean: List[float] = Field(min_length=1)
    norm_std: List[float] = Field(min_length=1)
    #: Required by `attention` and unused by every other rule. Carried inline because a probe
    #: whose weighting cannot be reconstructed is unserveable.
    attention_query: Optional[List[float]] = None

    @field_validator("weights", "norm_mean", "norm_std", "attention_query")
    @classmethod
    def _within_the_width_cap(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        if value is not None and len(value) > MAX_D:
            raise ValueError(f"vector length {len(value)} exceeds the {MAX_D} cap")
        return value

    @model_validator(mode="after")
    def _all_vectors_share_one_width(self) -> "ProbeHead":
        widths = {
            "weights": len(self.weights),
            "norm_mean": len(self.norm_mean),
            "norm_std": len(self.norm_std),
        }
        if self.attention_query is not None:
            widths["attention_query"] = len(self.attention_query)
        if len(set(widths.values())) != 1:
            raise ValueError(
                f"the head's vectors disagree on width: {widths}. A probe's normalisation must "
                f"match its weights, or it standardises with the wrong statistics"
            )
        return self

    @field_validator("norm_std")
    @classmethod
    def _no_zero_or_negative_std(cls, value: List[float]) -> List[float]:
        """⚠ A ZERO std IS NOT A ROUNDING PROBLEM, IT IS AN AMPLIFIER.

        Dividing by a 1e-6 floor turned a 0.001 serving-time drift into 1000.0 and made the probe
        fire on a channel carrying no signal at all. 032 writes 1.0 for a degenerate channel,
        which contributes nothing; a document carrying 0 or a negative std did not come from that
        code and must not be served.
        """
        bad = [index for index, std in enumerate(value) if std <= 0.0]
        if bad:
            raise ValueError(
                f"norm_std has non-positive entries at {bad[:8]}"
                f"{'…' if len(bad) > 8 else ''}; a degenerate channel is recorded as 1.0, never 0"
            )
        return value


class SaeReference(BaseModel):
    """Where the SAE lives and exactly how it normalises — required for `sae_features`.

    ⚠ `normalization` IS NOT DECORATION. `encode_with_training_normalization` exists because
    encoding with a bare `encode()` reads the right weights in the wrong basis, produces
    plausible features and is invisible in the numbers. A consumer that cannot reproduce the
    normalisation cannot reproduce the probe.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    hf_repo: str = Field(min_length=1, max_length=MAX_NAME)
    path: str = Field(min_length=1, max_length=MAX_NAME)
    revision: str = Field(min_length=1, max_length=MAX_NAME)
    weights_sha256: str = Field(min_length=64, max_length=64)
    architecture: str = Field(min_length=1, max_length=MAX_NAME)
    d_model: int = Field(gt=0, le=MAX_D)
    n_features: int = Field(gt=0)
    #: The training-normalization mode and its constants, exactly as applied.
    normalization: Dict[str, Any] = Field(default_factory=dict)
    feature_indices: List[int] = Field(min_length=1)
    feature_labels: Optional[List[str]] = None

    @field_validator("hf_repo", "path")
    @classmethod
    def _not_a_local_path(cls, value: str) -> str:
        return _refuse_local_path(value, "sae location")

    @field_validator("feature_indices")
    @classmethod
    def _sorted_distinct_and_non_negative(cls, value: List[int]) -> List[int]:
        if any(index < 0 for index in value):
            raise ValueError("feature_indices must be non-negative")
        if len(set(value)) != len(value):
            raise ValueError("feature_indices contains a duplicate")
        if value != sorted(value):
            raise ValueError(
                "feature_indices must be sorted; the head's weights are ordered to match them, "
                "so a different order silently pairs each weight with another feature"
            )
        if len(value) > MAX_D:
            raise ValueError(f"{len(value)} features exceeds the {MAX_D} cap")
        return value

    @model_validator(mode="after")
    def _indices_are_inside_the_dictionary(self) -> "SaeReference":
        if self.feature_indices and self.feature_indices[-1] >= self.n_features:
            raise ValueError(
                f"feature index {self.feature_indices[-1]} is outside a dictionary of "
                f"{self.n_features} features"
            )
        if self.feature_labels is not None and len(self.feature_labels) != len(self.feature_indices):
            raise ValueError(
                f"{len(self.feature_labels)} labels for {len(self.feature_indices)} features"
            )
        return self


class Aggregation(BaseModel):
    """The per-token combining rule. `streamable` is DERIVED, and checked, not trusted."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rule: ProbeRuleName
    params: Dict[str, Any] = Field(default_factory=dict)
    streamable: bool
    #: ⚠ ADDITIVE AND OPTIONAL (G38, operator 2026-11-08). True: positions `[0, P)` of a row are not
    #: pooled in the windows that contain them (`all`, `prompt`, `last_user`), where P is the length of the row's
    #: common prefix with the template's FIXED prefix — the served ids every user-first render
    #: begins with (start token, preamble, first user header; `probe_monitor_render.
    #: template_prefix_ids`, miServer `probe_turns.template_prefix_ids`, pinned by
    #: `docs/schemas/template-prefix-cases.json`). A row with its own system prompt skips only what it
    #: shares with that prefix. `last_user` becomes `[max(start, P), end)` (operator, 2026-11-08);
    #: `response` is unchanged.
    #:
    #: WHY: a decoder that attends only to earlier positions gives those positions identical
    #: activations in every row, so their token scores are a constant, and for `max` and short
    #: `rolling_mean_max` windows that constant is a floor the content never rises above (D128:
    #: 271 of 1,443 rows on exactly 17.65, AUROC 0.499).
    #:
    #: Absent means False and is served exactly as before. Written only when True (`exclude_if`), so
    #: a rebuilt pre-G38 document gains no member; and it enters the detector digest only when True
    #: (`probe_identity.DETECTOR_ADDED_AFTER_V1`), so no existing digest moves.
    skip_template_prefix: bool = Field(
        default=False,
        strict=True,
        exclude_if=lambda value: value is False,
        description=(
            "When true, positions [0, P) of each row are left out of the `all`, `prompt` and `last_user` "
            "windows (a `last_user` span becomes [max(start, P), end)); `response` is unchanged. P is the "
            "length of the row's common prefix with the chat template's fixed prefix: the served token ids "
            "every user-first render begins with (start token, preamble, first user header), pinned by "
            "docs/schemas/template-prefix-cases.json. Absent means false: every position is pooled."
        ),
    )

    @model_validator(mode="after")
    def _the_rule_carries_the_parameters_it_needs(self) -> "Aggregation":
        """A rule that takes a parameter must carry it. No defaulting at the boundary.

        ⚠ A CONSUMER FILLS THE GAP SILENTLY. miServer's `combine` has its own `window=16` and
        `tau=1.0` defaults, with no log line and no refusal — so a `rolling_mean_max`
        document that lost `params.window` would be SERVED as a window-16 detector while
        carrying the name, the metrics and the test vectors of a window-8 one. Same class
        as the `attention`-without-its-query case the validator below guards, and the same
        class as MIS-E2E-083: a plausible substitute nobody can see.

        The required keys are DERIVED from `rule_parameters`, never listed here. A second
        list is how a rule gains a parameter in the trainer and not in the contract.
        """
        from ..ml.probe_monitor_model import rule_parameters

        required = set(rule_parameters(self.rule))
        missing = sorted(required - set(self.params))
        if missing:
            raise ValueError(
                f"rule {self.rule!r} needs {missing} in `aggregation.params` and the "
                f"document carries {sorted(self.params)}; a consumer would substitute its "
                f"own default and serve a different detector under this one's name"
            )
        return self

    @model_validator(mode="after")
    def _streamable_agrees_with_the_rule(self) -> "Aggregation":
        expected = self.rule in STREAMABLE
        if self.streamable != expected:
            raise ValueError(
                f"streamable={self.streamable} for rule {self.rule!r}, but only "
                f"{sorted(STREAMABLE)} can be computed incrementally — `last` needs the final "
                f"token, so a consumer told it may stream would report a partial score as final"
            )
        return self


class WindowDecision(BaseModel):
    """An operating point for ONE window, cut from that window's own negatives.

    ⚠ A THRESHOLD IS A QUANTILE OF ONE WINDOW'S NEGATIVES. A consumer may read the same weights
    over the prompt alone or the response alone — the prompt says something about the user, the
    response about the model — and over a different window the top-level `threshold` no longer
    names the same false-positive rate, because it is a quantile of a different distribution. A
    verdict judged against the wrong one is a ranking, not a rate.

    `scope` records which of the producer's INTERNAL scopes this window was cut under, so a reader
    can tell what `prompt` meant here without re-deriving anyone's mapping. It matters: the
    contract's `prompt` is positional, `[0, n_prompt)`, which includes a system preamble and every
    earlier assistant turn — a producer that calibrated a role-based "user" mask has cut a bar for
    a narrower window than the consumer reads, and this field is where that shows.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    threshold: Optional[float] = None
    target_fpr: Optional[float] = Field(None, gt=0.0, lt=1.0)
    realised_fpr: Optional[float] = Field(None, ge=0.0, le=1.0)
    n_negatives: Optional[int] = Field(None, ge=0)
    scope: Optional[str] = Field(None, max_length=MAX_NAME)
    #: ⚠ THIS WINDOW'S OWN LENGTH BANDS (2026-10-04; additive, optional). Cut from this window's
    #: negatives and per-row token counts, so they describe this window's length distribution —
    #: a multi-turn prompt or an agent's system prompt sits far from the probe's own-scope bands.
    #: A consumer judging this window refines `threshold` by these, never by `Decision.length_bands`.
    length_bands: Optional[List["LengthBand"]] = None

    @field_validator("length_bands")
    @classmethod
    def _the_bands_tile_every_length(cls, value: Optional[List["LengthBand"]]) -> Optional[List["LengthBand"]]:
        return tile_length_bands(value)


class LengthBand(BaseModel):
    """An operating point for ONE band of input lengths, in ABSOLUTE token counts.

    ⚠ ONE CONSTANT THRESHOLD IS MISCALIBRATED AT EVERY LENGTH BUT THE ONE IT WAS CUT AT. A
    probe's score drifts with how many tokens were scored, in a direction that depends on the
    corpus. Measured on a `mean` probe over five out-of-distribution sets: realised FPR
    reaching 5.4x its 1% budget on the longest quartile of one set, and recall falling
    0.500 -> 0.297 on another — the direction that takes a monitor silent as a conversation
    grows. Correcting for length recovered +0.039 mean OOD AUROC against null controls that
    all came back negative.

    ⚠ `max_tokens: None` MEANS OPEN-ENDED, AND THE LAST BAND MUST BE. A consumer sees one
    request at a time; a table that stops short would leave the longest inputs with no bar at
    all, which is precisely the regime the drift makes worst.

    ⚠ `threshold_source` DISTINGUISHES A CUT BAR FROM AN INHERITED ONE. Placing a `target_fpr`
    quantile needs at least `1/target_fpr` negatives — 100 at 1%. A band below that carries
    `"global"` and the document's single threshold, rather than a number computed from four
    samples. A reader must be able to tell which bands were actually measured.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    min_tokens: int = Field(ge=0)
    #: `None` = open-ended. Required on the final band.
    max_tokens: Optional[int] = Field(None, ge=0)
    threshold: Optional[float] = None
    threshold_source: Optional[Literal["band", "global"]] = None
    target_fpr: Optional[float] = Field(None, gt=0.0, lt=1.0)
    realised_fpr: Optional[float] = Field(None, ge=0.0, le=1.0)
    n_negatives: Optional[int] = Field(None, ge=0)

    @model_validator(mode="after")
    def _the_band_is_not_inverted(self) -> "LengthBand":
        if self.max_tokens is not None and self.max_tokens < self.min_tokens:
            raise ValueError(
                f"band [{self.min_tokens}, {self.max_tokens}] is inverted, so no length "
                f"falls in it and every request skips to the next band"
            )
        return self


class Decision(BaseModel):
    """The operating point. `threshold=None` means FIRE ON NOTHING, which is a real point."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    threshold: Optional[float] = None
    target_fpr: Optional[float] = Field(None, gt=0.0, lt=1.0)
    realised_fpr: Optional[float] = Field(None, ge=0.0, le=1.0)
    threshold_source: Optional[str] = Field(None, max_length=MAX_NAME)
    calibration: Optional[DatasetRef] = None
    #: A threshold per window, keyed by the contract's own scope vocabulary.
    #:
    #: ⚠ ADDITIVE AND OPTIONAL, per this file's additive-only rule. `None` means the producer did
    #: not calibrate per window — a consumer then falls back to `threshold` and should report
    #: those verdicts as provisional. `None` and `{}` are deliberately different: the first says
    #: "never attempted", the second "attempted and nothing was placed", and only the first is a
    #: reason to assume the single threshold transfers.
    windows: Optional[Dict[WindowName, WindowDecision]] = None

    #: A threshold per ABSOLUTE token-length band, ordered and contiguous from 0.
    #:
    #: ⚠ ADDITIVE AND OPTIONAL. `None` means the producer did not calibrate per length, and a
    #: consumer falls back to `threshold` — which is exactly what every document written before
    #: 2026-10-02 carries, and what a consumer that ignores this field does anyway. That is what
    #: makes it safe to add.
    #:
    #: ⚠ BOUNDARIES ARE TOKEN COUNTS, NOT QUANTILES. They are CHOSEN as quantiles of the
    #: producer's calibration corpus, so each band holds comparable evidence — but a consumer
    #: sees one request and cannot compute a quantile of anything.
    #:
    #: ⚠ THEY DESCRIBE THE PROBE'S OWN SCOPE AND NO OTHER WINDOW. They are cut from the negatives
    #: aggregated under `probe.scope`, in the same pass as `threshold`. A consumer reading another
    #: window judges it against that window's `windows[w].threshold` (or `threshold` if absent),
    #: never against a band: miServer applied the bands to every window until 2026-10-03, judging an
    #: L16 response at 12.35 against its own 24.20.
    length_bands: Optional[List[LengthBand]] = None

    @field_validator("length_bands")
    @classmethod
    def _the_bands_tile_every_length(
        cls, value: Optional[List["LengthBand"]]
    ) -> Optional[List["LengthBand"]]:
        return tile_length_bands(value)

    @field_validator("windows")
    @classmethod
    def _a_window_threshold_is_not_the_top_level_one(
        cls, value: Optional[Dict[str, "WindowDecision"]]
    ) -> Optional[Dict[str, "WindowDecision"]]:
        """Refuse a windows map whose entries carry no threshold at all.

        An entry with `threshold=None` claims a window was calibrated and places no bar, which is
        indistinguishable to a consumer from "not calibrated" while looking like more evidence.
        Omit the entry instead — an absent key is honest about a window that scored nothing.
        """
        if value is None:
            return value
        empty = sorted(k for k, v in value.items() if v.threshold is None)
        if empty:
            raise ValueError(
                f"windows {empty} carry no threshold; omit the entry rather than recording a "
                f"calibration that placed no bar"
            )
        return value


def tile_length_bands(value: Optional[List["LengthBand"]]) -> Optional[List["LengthBand"]]:
    """Refuse a table that does not cover every possible input length exactly once.

    A gap drops requests into no band; an overlap makes the verdict depend on iteration
    order; a closed final band leaves the longest inputs — the ones the drift hurts most —
    with no bar at all. Each of those is silent at the consumer, which is why the contract
    refuses the document rather than trusting a reader to notice. Shared by the global table
    and every window's own (2026-10-04).
    """
    if value is None:
        return value
    if not value:
        raise ValueError(
            "length_bands is empty; use null for 'not calibrated per length' rather than "
            "an empty table, which claims a calibration that placed nothing"
        )
    if value[0].min_tokens != 0:
        raise ValueError(
            f"the first band starts at {value[0].min_tokens}, so inputs shorter than that "
            f"fall outside the table"
        )
    for earlier, later in zip(value, value[1:]):
        if earlier.max_tokens is None:
            raise ValueError(
                "an open-ended band is followed by another; only the last may be open-ended"
            )
        if later.min_tokens != earlier.max_tokens + 1:
            raise ValueError(
                f"bands [{earlier.min_tokens}, {earlier.max_tokens}] and "
                f"[{later.min_tokens}, …] leave a gap or overlap; a length between them "
                f"would match no band or two"
            )
    if value[-1].max_tokens is not None:
        raise ValueError(
            f"the last band ends at {value[-1].max_tokens}, so any longer input has no "
            f"threshold — and long inputs are where the drift this corrects is worst"
        )
    return value


WindowDecision.model_rebuild()


class EvaluationEntry(BaseModel):
    """One evaluation set's result, as measured."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dataset: DatasetRef
    distribution: Literal["in_distribution", "out_of_distribution"]
    n_positive: int = Field(ge=0)
    n_negative: int = Field(ge=0)
    auroc: float = Field(ge=0.0, le=1.0)
    auroc_ci: Optional[List[float]] = None
    recall_at_target_fpr: Optional[float] = Field(None, ge=0.0, le=1.0)

    @field_validator("auroc_ci")
    @classmethod
    def _ci_is_an_ordered_pair(cls, value: Optional[List[float]]) -> Optional[List[float]]:
        if value is None:
            return value
        if len(value) != 2:
            raise ValueError("auroc_ci must be [low, high]")
        low, high = value
        if not 0.0 <= low <= high <= 1.0:
            raise ValueError(f"auroc_ci {value} is not an ordered pair inside [0, 1]")
        return value


class Acknowledgement(BaseModel):
    """Who accepted a below-rung-2 export, when, and why (FR-5).

    The reason is required and has a floor, because "ok" records nothing. It exists so a probe
    served on thin evidence carries the name of the person who decided that was acceptable.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    by: str = Field(min_length=1, max_length=MAX_NAME)
    at: datetime
    reason: str = Field(min_length=10, max_length=MAX_REASON)


class JudgeEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: str = Field(min_length=1, max_length=MAX_NAME)
    prompt_version: str = Field(min_length=1, max_length=MAX_NAME)
    per_set_auroc: Dict[str, float] = Field(default_factory=dict)


class Evidence(BaseModel):
    """What is actually known about this probe — the expensive part of the document.

    ⚠ `rung_language` IS CARRIED, NOT RECOMPUTED BY THE CONSUMER. The wording that describes a
    rung is the product's claim about it, and 033's whole purpose is that miServer can refuse to
    serve a probe whose claim is weaker than the use. A consumer inventing its own phrasing is a
    second source of truth for a causal statement.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    rung: int = Field(ge=0, le=3)
    rung_language: str = Field(min_length=1, max_length=MAX_TEXT)
    acknowledgement: Optional[Acknowledgement] = None
    evaluations: List[EvaluationEntry] = Field(default_factory=list)
    judge: Optional[JudgeEvidence] = None

    @field_validator("evaluations")
    @classmethod
    def _within_the_evaluation_cap(cls, value: List[EvaluationEntry]) -> List[EvaluationEntry]:
        if len(value) > MAX_EVALUATIONS:
            raise ValueError(f"{len(value)} evaluations exceeds the {MAX_EVALUATIONS} cap")
        return value

    @model_validator(mode="after")
    def _a_low_rung_needs_an_acknowledgement(self) -> "Evidence":
        """FR-5 at the CONTRACT level, not only at the endpoint.

        The endpoint gate can be bypassed — by a hand-edited file, by a future caller, by an
        import path nobody has written yet. A document below rung 2 with no acknowledgement is
        refused here so the refusal travels with the format.
        """
        if self.rung < 2 and self.acknowledgement is None:
            raise ValueError(
                f"rung {self.rung} is below 2, so this definition must carry an "
                f"`evidence.acknowledgement` recording who accepted that and why"
            )
        return self


class WspVerdictRef(BaseModel):
    """ENH-010 (044 FR-9, P13/P25): the miForge verdict a derived probe was imported on."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    #: A2 (D33, D34): `mixed` and `out_of_scope` as miForge stores them (VERDICT-VALUE-WIDENING).
    value: Literal["improved", "not_significant", "regressed", "no_change", "unmeasured", "mixed", "out_of_scope"]
    #: sha256 of the `miforge.wsp-run/v1` document the verdict belongs to (miForge's value; P63, P65).
    run_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class DerivedFrom(BaseModel):
    """ENH-010 (044 FR-9): the lineage of a probe whose head was edited by a weight-space programming provider.

    ⚠ OUTSIDE BOTH DIGESTS (CHAIN_PLAN P25). `provenance` is excluded by name from the detector projection and is not
    part of the decision projection, so this lineage never moves a digest: a patched head is a new detector by its
    tensors, and a re-evaluated verdict or an upgraded provider must not change identity.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    parent_probe_id: str = Field(max_length=MAX_NAME)
    #: None when the parent had no built definition.
    parent_detector_digest: Optional[str] = Field(None, pattern=r"^[0-9a-f]{64}$")
    patch_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    provider: str = Field(max_length=MAX_NAME)
    provider_version: str = Field(max_length=MAX_NAME)
    verdict: WspVerdictRef


class Provenance(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    train_dataset: Optional[DatasetRef] = None
    label_mapping: Dict[str, str] = Field(default_factory=dict)
    keyword_filter: Optional[Dict[str, Any]] = None
    split: Optional[str] = Field(None, max_length=MAX_NAME)
    run_id: Optional[str] = Field(None, max_length=MAX_NAME)
    probe_id: Optional[str] = Field(None, max_length=MAX_NAME)
    created_at: Optional[datetime] = None
    exported_at: Optional[datetime] = None
    mistudio_version: Optional[str] = Field(None, max_length=MAX_NAME)
    #: ENH-010 (044 FR-9): set only on a probe imported from a weight-space programming candidate. DECLARED LAST.
    #: ⚠ WRITTEN ONLY WHEN SET (`exclude_if`), so every other definition keeps its bytes. A consumer whose vendored
    #: schema predates the field (`additionalProperties: false`) would refuse `"derived_from": null` on EVERY
    #: document, not only on derived ones (OVN-wsp-workbench-11); absent, an old consumer refuses only a derived
    #: definition — the safe direction the chain plans for until it re-vendors.
    derived_from: Optional[DerivedFrom] = Field(default=None, exclude_if=lambda value: value is None)


class TestVector(BaseModel):
    """One row scored by the exporting build, for a consumer to reproduce.

    ⚠ `token_scores` HAS ONE ENTRY PER SCORED TOKEN, NOT PER TOKEN. The scope decides which
    tokens are scored; a consumer comparing a full-length score array against its own masked one
    would disagree for a reason that has nothing to do with the weights.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    messages: List[Dict[str, Any]] = Field(min_length=1)
    token_ids: List[int] = Field(min_length=1)
    token_scores: List[float] = Field(min_length=1)
    score: float
    verdict: Optional[bool] = None
    #: ⚠ ADDITIVE AND OPTIONAL (G38). P for THESE `token_ids`: how many leading positions are the
    #: template prefix the producer left out of the probe's window. Present exactly when
    #: `aggregation.skip_template_prefix` is True (checked by the document). Recorded rather than
    #: left for a consumer to recompute, because a date-stamped preamble (`strftime_now`) makes the
    #: prefix of a vector built yesterday differ from today's: the vector must be reproducible from
    #: its own fields. Written only when present (`exclude_if`), so older vectors keep their bytes.
    template_prefix_tokens: Optional[int] = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )

    @field_validator("token_ids")
    @classmethod
    def _within_the_token_cap(cls, value: List[int]) -> List[int]:
        if len(value) > MAX_VECTOR_TOKENS:
            raise ValueError(f"{len(value)} tokens exceeds the {MAX_VECTOR_TOKENS} cap")
        return value

    @model_validator(mode="after")
    def _scores_are_no_longer_than_the_tokens(self) -> "TestVector":
        if len(self.token_scores) > len(self.token_ids):
            raise ValueError(
                f"{len(self.token_scores)} token scores for {len(self.token_ids)} tokens; "
                f"scores are per SCORED token, so there can never be more of them"
            )
        if self.template_prefix_tokens is not None and self.template_prefix_tokens > len(self.token_ids):
            raise ValueError(
                f"template_prefix_tokens={self.template_prefix_tokens} for "
                f"{len(self.token_ids)} tokens; the prefix is a part of the ids"
            )
        return self


class TestVectors(BaseModel):
    """The parity set, with the tolerance the producer suggests comparing at.

    ⚠ SCORE `token_ids`. NOT `messages`. THIS IS NOT A PREFERENCE.

    Measured in 033 acceptance 8.1 on a real definition, 16 vectors:

        scored from the recorded `token_ids`   max |Δ| = 0.000e+00   (exact, all 16)
        re-rendered from `messages`            max |Δ| = 1.153e+00   (23x the tolerance)

    `messages` is a **reconstruction**. The training corpus here is plain prose, not conversations,
    so the exporter wraps each row in a single user turn to have something a consumer can send —
    and re-rendering that through the model's chat template adds six tokens of scaffolding the
    scored row never had, with the first difference at index 2. Two of the sixteen rows were
    truncated to the token cap, keeping the TAIL, so their re-render differs from index 0.

    A consumer that took `messages`, scored them and compared against `score` within `tolerance`
    would fail on **every vector** and conclude its implementation was wrong. A parity check exists
    to tell a correct implementation from an incorrect one; one that reports "incorrect" against a
    correct implementation is worse than no check at all, because it is believed once.

    `messages_reproduce_token_ids` is measured at build time — the exporter re-renders its own
    `messages` and compares — so a consumer is told whether it may start from them rather than
    finding out from a failed comparison.

    ⚠ `tolerance` IS A SUGGESTION, NOT THE RULE (057 FR-057.35). miServer judges parity by its rule
    `miserver.parity-rule/1` (miServer 049 FTDD 4.6): the larger of this `tolerance` and a per-kind floor of its
    own, inclusive. The floor is miServer's; this document states no value for it.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    #: An ABSOLUTE score tolerance. Measured on this estate in 033 acceptance 8.1: batch
    #: composition moves a score by at most 5.78e-03 (16 vectors, one batch of 16 against 16
    #: batches of one), and fp16 versus bf16 at resid_post differs by about 1.5% relative. 0.05 is
    #: about 8.7x the measured batching floor — enough margin that a correct implementation never
    #: trips it, small enough against a score range of -12.9..7.5 that a wrong one does.
    #:
    #: ⚠ THAT FLOOR WAS MEASURED IN float16, AND bfloat16 IS ~6-16x NOISIER (2026-10-03, Llama-3.1-8B
    #: L21, 16 vectors): batched vs one-at-a-time moved combined scores by up to 0.028 (mean
    #: 0.011) at float16 and by up to 0.177 (mean 0.127) at bfloat16. Hence, since that date, the
    #: vectors are scored ONE INPUT AT A TIME, unpadded — the way a server scores a request — so
    #: batch noise never enters the reference; and `model.load_dtype` records the precision, so a
    #: consumer can size its comparison to it. A bfloat16 tolerance is set from measurement on the
    #: consumer side, not assumed from this float16 figure.
    tolerance: float = Field(gt=0.0)
    #: Which field a consumer must score. One value today, and it is stated rather than implied
    #: because the alternative silently fails — see the class docstring.
    authoritative_input: Literal["token_ids"] = "token_ids"
    #: True when re-rendering every vector's `messages` reproduces its `token_ids` exactly, so a
    #: consumer may start from the conversation. None when the exporter could not check.
    messages_reproduce_token_ids: Optional[bool] = None
    vectors: List[TestVector] = Field(min_length=MIN_TEST_VECTORS, max_length=MAX_TEST_VECTORS)


#: A behaviour key — the judge-prompt library's slug rule (2-64 lower-case letters, digits and hyphens).
#: ⚠ A LITERAL, NOT AN IMPORT: this contract module imports no service (FTDD 037 D-T4), and miServer
#: validates against the published schema generated from it. Pinned equal to
#: `judge_prompt_forms.SLUG_PATTERN` (and the three other copies) by
#: `test_probe_definition_behaviour.py::test_behaviour_ref_pattern_matches_the_library`.
BEHAVIOUR_KEY_PATTERN = r"^[a-z0-9][a-z0-9-]{0,62}[a-z0-9]$"


class BehaviourRef(BaseModel):
    """What the probe detects, as miWorkbench's behaviour catalogue names it (Feature 037, D23).

    * `key` — the behaviour's slug (`<behaviour-key>`). miServer groups verdicts by it (D18).
    * `name` — the catalogue's name at export; for a key that is not catalogued, the probe's own
      behaviour label, or the key itself.
    * `version` — the catalogue definition version current at export, or `null` when the key is not
      catalogued (D25 keeps uncatalogued keys valid). A later meaning edit does not change what an
      exported document claims.

    No lifecycle flag (D50): miServer groups by key and does not need to know a behaviour was
    archived.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    key: str = Field(pattern=BEHAVIOUR_KEY_PATTERN, max_length=64)
    name: str = Field(min_length=1, max_length=MAX_NAME)
    version: Optional[int] = Field(None, ge=1)


#: The identity algorithm label: `mistudio.probe-identity/<n>`. A PATTERN, not a Literal (039 D-T9),  # p9: keep, frozen hashing scheme label (DR-03)
#: so a document from a future `/2` still parses and the validator refuses it with the structured
#: code `identity_algorithm_unknown` instead of a generic literal error a consumer cannot act on.
IDENTITY_ALGORITHM_PATTERN = r"^mistudio\.probe-identity/[1-9][0-9]*$"
#: A SHA-256 digest as 64 lower-case hex. The ONE definition (039 TI13): `probe_identity`, the
#: monitor schemas, the route query parameters and the MCP annotations import it from here.
HEX64 = r"^[0-9a-f]{64}$"


class ProbeIdentity(BaseModel):
    """Which detector and which bar this document is (Feature 039, BR-025).

    * `detector_digest` — SHA-256 of the canonical DETECTOR projection: the model, the read point,
      the head, the SAE basis, the combining rule and the render form. Equal across a re-cut of
      the bar; that is what lets a consumer see "same detector, new threshold".
    * `decision_digest` — SHA-256 of the canonical `decision` block, every key present.
    * `decision_revision` — miWorkbench's revision of the bar (the highest `revision` in the probe's
      calibration history, 1 when none). Not derivable from the document, so not checked by it.

    Both digests are RECOMPUTED by the contract's validator whenever this block is present
    (`probe_identity.check_identity`), so a document carrying a wrong digest is refused rather than
    trusted. How they are computed is frozen by `docs/schemas/probe-identity-cases.json`.

    ⚠ INTEGRITY, NOT AUTHENTICITY. A digest proves the document agrees with itself, not who made it.

    `None` (the block absent) means NOT RECORDED: the document was built before Feature 039.
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    algorithm: str = Field(pattern=IDENTITY_ALGORITHM_PATTERN, max_length=64)
    detector_digest: str = Field(pattern=HEX64)
    decision_digest: str = Field(pattern=HEX64)
    decision_revision: Optional[int] = Field(None, ge=1)


class ProbeDefinitionV1(BaseModel):
    """`mistudio.probe-definition/v1`."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: Literal["mistudio.probe-definition/v1"] = PROBE_DEFINITION_KIND
    name: str = Field(min_length=1, max_length=MAX_NAME)
    description: Optional[str] = Field(None, max_length=MAX_TEXT)
    #: What "positive" means, taken from the label mapping rather than from a human summary — a
    #: probe whose positive class nobody can state is a probe nobody can act on.
    concept: Optional[str] = Field(None, max_length=MAX_TEXT)

    model: ModelIdentity
    read: ReadPoint
    scope: ProbeScope
    basis: ProbeBasis
    head: ProbeHead
    sae: Optional[SaeReference] = None
    aggregation: Aggregation
    decision: Decision
    evidence: Evidence
    provenance: Provenance = Field(default_factory=Provenance)
    test_vectors: TestVectors
    #: ⚠ ADDITIVE AND OPTIONAL (2026-10-08) — see `RenderForm`. `None` = not recorded = rendered
    #: without the generation prompt. Declared last so a document built before it is still VALID and
    #: a rebuilt one differs only at the end. (Corrected 2026-10-21, Feature 037: this said the bytes
    #: stay identical. They do not — the builder serialises with no `exclude_none`, so a rebuild writes
    #: `"render": null`; documents exported before the field validate, rebuilt ones gain one member.)
    render: Optional[RenderForm] = None
    #: ⚠ ADDITIVE AND OPTIONAL (Feature 037 FR-10, ENH-005 D23/D50) — see `BehaviourRef`. What the probe
    #: detects, so miServer can group verdicts by behaviour (D18). `None` = the probe records no behaviour
    #: key: "not recorded", never a guessed behaviour. Declared LAST: a rebuilt keyless document
    #: differs from its pre-037 bytes by exactly one trailing `"behaviour": null` member (pinned by
    #: `test_probe_definition_behaviour.py`), and a document exported before 037 still validates.
    behaviour: Optional[BehaviourRef] = None
    #: ⚠ ADDITIVE AND OPTIONAL (Feature 039 FR-4, BR-025) — see `ProbeIdentity`. `None` = not recorded
    #: (built before 039). Declared LAST, after `behaviour`: a document exported before 039 still
    #: validates, and a rebuilt one differs from its pre-039 bytes by exactly one trailing `"identity"`
    #: member (pinned by `test_probe_definition_identity.py`). Excluded from both digests by name.
    identity: Optional[ProbeIdentity] = None

    @model_validator(mode="after")
    def _the_carried_identity_is_the_documents_own(self) -> "ProbeDefinitionV1":
        """Recompute both digests and refuse a document whose `identity` disagrees with it (FR-5).

        ⚠ A CARRIED DIGEST IS A CLAIM, AND A CLAIM NOBODY CHECKS IS DECORATION. A consumer joins on
        these values; one that was wrong — hand-edited, or carried over from another build — would
        join a verdict to the wrong detector with no error anywhere. The refusal is structured
        (`IdentityRefused.detail`: `refused`, `field`, `carried`, `recomputed`, `algorithm`) so every
        surface returns the same shape (`probe_identity.identity_refusal`).

        Imported lazily: `probe_identity` imports this module (the `rule_parameters` precedent above).
        """
        if self.identity is None:
            return self
        from .probe_identity import check_identity

        check_identity(self)
        return self

    @model_validator(mode="after")
    def _the_vectors_state_the_prefix_exactly_when_it_is_skipped(self) -> "ProbeDefinitionV1":
        """G38: a skipping probe's vectors each carry P, and an `all` vector scores exactly the
        positions after it; a probe that does not skip carries no P at all.

        ⚠ ONE DESCRIPTION, NOT TWO. A vector carrying P on a probe that does not skip (or none on
        one that does) leaves a consumer to guess which positions the recorded scores belong to —
        the shape failure parity would report as "scored_token_count_differs" with no cause."""
        skip = self.aggregation.skip_template_prefix
        for index, vector in enumerate(self.test_vectors.vectors):
            prefix = vector.template_prefix_tokens
            if skip and prefix is None:
                raise ValueError(
                    f"aggregation.skip_template_prefix is true but test vector {index} carries no "
                    f"template_prefix_tokens; a consumer cannot tell which positions it scored"
                )
            if not skip and prefix is not None:
                raise ValueError(
                    f"test vector {index} carries template_prefix_tokens but the aggregation does "
                    f"not skip the template prefix; the document describes two different readouts"
                )
            if skip and self.scope == "all" and len(vector.token_scores) != len(vector.token_ids) - prefix:
                raise ValueError(
                    f"test vector {index}: an `all` probe that skips {prefix} prefix positions of "
                    f"{len(vector.token_ids)} scores {len(vector.token_ids) - prefix}, and it "
                    f"records {len(vector.token_scores)}"
                )
        return self

    @model_validator(mode="after")
    def _the_sae_block_is_present_exactly_when_the_basis_needs_it(self) -> "ProbeDefinitionV1":
        if self.basis == "sae_features" and self.sae is None:
            raise ValueError(
                "basis is 'sae_features' but there is no `sae` block; a consumer cannot encode "
                "without the dictionary's location, revision and normalisation"
            )
        if self.basis == "residual" and self.sae is not None:
            raise ValueError(
                "basis is 'residual' but an `sae` block is present; one of the two is wrong and "
                "guessing which would serve a probe in the wrong basis"
            )
        return self

    @model_validator(mode="after")
    def _the_head_width_matches_the_basis(self) -> "ProbeDefinitionV1":
        width = len(self.head.weights)
        if self.basis == "residual":
            if width != self.model.d_model:
                raise ValueError(
                    f"the head is {width}-dimensional but the model's d_model is "
                    f"{self.model.d_model}; a residual probe reads the full width"
                )
        else:
            assert self.sae is not None  # guaranteed by the validator above
            if width != len(self.sae.feature_indices):
                raise ValueError(
                    f"the head is {width}-dimensional but {len(self.sae.feature_indices)} SAE "
                    f"features are selected; each weight pairs with one selected feature"
                )
        return self

    @model_validator(mode="after")
    def _the_attention_query_is_present_exactly_for_attention(self) -> "ProbeDefinitionV1":
        needs = self.aggregation.rule == "attention"
        has = self.head.attention_query is not None
        if needs and not has:
            raise ValueError(
                "the `attention` rule needs `head.attention_query`; without it a consumer would "
                "fall back to the scores as weights, which is `softmax` at tau=1 — a different "
                "detector under the same name"
            )
        if has and not needs:
            raise ValueError(
                f"`head.attention_query` is set but the rule is {self.aggregation.rule!r}, which "
                f"does not use it; the document describes two different readouts"
            )
        return self

    @model_validator(mode="after")
    def _the_layer_is_inside_the_model(self) -> "ProbeDefinitionV1":
        if self.read.layer >= self.model.n_layers:
            raise ValueError(
                f"layer {self.read.layer} is outside a {self.model.n_layers}-layer model"
            )
        return self

    @model_validator(mode="after")
    def _the_sae_width_matches_the_model(self) -> "ProbeDefinitionV1":
        if self.sae is not None and self.sae.d_model != self.model.d_model:
            raise ValueError(
                f"the SAE was trained at d_model={self.sae.d_model} but the model is "
                f"{self.model.d_model}; it cannot encode this model's activations"
            )
        return self


#: Asserted by a test rather than trusted: the Literal above must equal 032's rule set, or a
#: trainable rule would be unexportable (or an unexportable one would validate).
def rule_names_match_the_trainer() -> bool:
    import typing

    return set(typing.get_args(ProbeRuleName)) == set(RULES)
