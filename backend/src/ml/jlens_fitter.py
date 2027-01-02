"""
Fit a Jacobian lens for any loadable model.

WHAT IS BEING COMPUTED, in the source paper's own terms:

    J_l = E_t [ sum_{t' >= t} d h_target,t' / d h_l,t ]

an expectation over SOURCE positions `t` of the total downstream effect on every
subsequent target position `t'`, averaged again over a corpus. Read out as
`softmax(W_U norm(J_l h_l))`, with the logit lens being the degenerate case
`J_l = I`.

FOUR RECIPE CHOICES CHANGE THE ARTIFACT and are recorded with it (BRD A.2):
target layer (default PENULTIMATE — the last block is specialised for
next-token calibration and adds noise), attention-gradient treatment (default
FULL backward; frozen Q/K is an ablation, recommended only for intervention
artifacts), target-position scope (all subsequent), and aggregation (mean).

FREEZING IS NOT THE DEFAULT. An earlier version of this module froze attention
patterns and norm statistics unconditionally, which makes the map exactly affine
— convenient, and not what the paper computes. Its J is a local linearisation
and the departure is REPORTED rather than engineered away.

MODEL-AGNOSTIC BY CONSTRUCTION (BR-032, PADR IDL-41). Structure comes from
`discover_transformer_structure`; freezing is applied by patching the operations
themselves, not by knowing which modules an architecture happens to use. There
is deliberately no architecture name in the executable path.

THE HOOK TARGET IS `structure.layers_module[L]`, NEVER A NORM MODULE. On a
hybrid model `residual_norm_module` resolves to a post-attention RMSNorm, and a
lens fitted there is renormalised away — plausible numbers with the signal
scaled out, and no error anywhere. This project has already paid for that
confusion once in steering (PADR IDL-38).

`W_U J` IS NEVER FORMED (BR-006, PADR IDL-42). This module produces `J` alone.

CONVERGENCE IS MEASURED ON `J` ITSELF, never on a readout-quality proxy. Any
such proxy drifts toward next-token agreement, which BR-004 forbids as a quality
metric anywhere in the product — the J-lens is deliberately WORSE on that
measure than the logit lens through most of the network, so a fitter that
optimises for it is optimising for the wrong thing.
"""

from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import torch

logger = logging.getLogger(__name__)

# Appendix A.2. v0.1 of the BRD assumed ~10 sequences; both reference
# implementations disagree and this is the corrected figure. Fitting fewer is
# refused rather than warned about — an under-fitted lens is indistinguishable
# from a fitted one by inspection.
MIN_PROMPTS = 100

# Output dimensions differentiated in one batched backward.
#
# RETUNED FOR REVERSE MODE. Under the old forward-mode path this bounded a
# [chunk, d_model] evaluation on a LENGTH-1 sequence, and 128 was cheap. The
# batched-cotangent backward instead allocates chunk x S x d_model floats PER
# CAPTURED LAYER — at chunk=128, S=60 and 26 layers that is ~1.8 GB of gradient
# on top of a resident model and a retained graph, which is how a fit that
# passes every test OOMs on the first real card.
DEFAULT_CHUNK = 32

#: Ceiling on the transient allocation for ONE batched backward.
#:
#: A retuned constant is not a bound: sequence length varies across the corpus,
#: so a chunk that is safe on a 60-token prompt is not safe on a 400-token one.
#: The chunk is NARROWED to fit rather than the fit being refused — a smaller
#: chunk is slower and correct, whereas refusing would make long prompts
#: unfittable for a reason the caller cannot act on.
MAX_BACKWARD_BYTES = 2 * 1024 ** 3

# --------------------------------------------------------------------------
# Positions and corpus (ENH-016 B4, matching the reference implementation)
# --------------------------------------------------------------------------
#
# The reference fitter (github.com/anthropics/jacobian-lens, jlens/fitting.py,
# Apache-2.0) excludes the first SKIP_FIRST_N_POSITIONS positions and the final
# position from BOTH the source average and the target cotangent:
#
#     mask[skip_first : seq_len - 1] = True
#
# Early positions act as attention sinks with atypical residual statistics; the
# final position has no next-token target. A prompt too short to keep any
# position is SKIPPED and NOT COUNTED. This fitter averaged over every position
# until ENH-016 B4.

#: Leading positions excluded from source and target (the reference's value).
SKIP_FIRST_N_POSITIONS = 16

#: Tokens each prompt is truncated to (the reference's and the paper's value).
#: Replaces the 400-550 character proxy that stood in for it.
DEFAULT_MAX_SEQ_LEN = 128

# --------------------------------------------------------------------------
# Stopping
# --------------------------------------------------------------------------
#
# THE STOP RULE MEASURES THE REFERENCE'S RUNNING-MEAN RELATIVE CHANGE (ENH-016 B4;
# corrected 2026-12-16), the MEAN over the fitted SOURCE layers (never the target
# layer, where J = I, nor any above it) of
#
#     || mean_l(n) - mean_l(n-1) || / || mean_l(n) ||
#
# (the reference's `mean_rel_change`, jlens/fitting.py). The default rule
# (`window_mean`) averages the last W = `stop_window` of these once `min_prompts`
# have been counted and stops when that falls below `convergence_delta`, as the
# reference's `fit_lens.py --stop_at_delta` does. 0.002 is the standard recipe's
# `convergence_delta`. Until 2026-12-16 this took the MAX over layers, normalised
# by the previous mean, and counted the target layer: on Llama-3.1-8B (31 source
# layers) that stopped about 3.5x later than the reference. The max is still
# recorded (`last_max_layer_change`), as a diagnostic that never stops a fit.
#
# The recipe scripts passed 0.002 to the SPLIT-HALF rule this fitter used from
# MIS-E2E-080 until B4, where it measured a different quantity (two halves'
# disagreement shrinks as sigma/sqrt(n), the running mean's step as sigma/n), so
# no 053 part could converge. Split-half agreement is still COMPUTED and
# RECORDED as a diagnostic (`split_half_delta`); it no longer stops the fit.
#
# CAVEAT, kept honest (MIS-E2E-080): a running-mean step shrinks because n
# grows, so its stop point scales with per-prompt variance. That is why the
# split-half figure travels with every artifact: a reader who wants "would a
# different half of this corpus give the same lens?" reads that number.
#
# `stop_rule="fixed_count"` ignores the threshold and fits `max_prompts` (or the
# whole corpus), as the reference fitter itself does; `converged` then still
# says whether the STANDARD rule (window_mean, the reference's quantity) was met at the end.
DEFAULT_CONVERGENCE_DELTA = 0.002

#: Stamped into the artifact so a reader can tell WHICH test a lens passed.
#: Artifacts fitted before MIS-E2E-080 carry no criterion; those fitted between
#: MIS-E2E-080 and ENH-016 B4 carry `split_half_agreement`. Absent is therefore
#: meaningful, and must not be defaulted to this value on read.
CONVERGENCE_CRITERION = "running_mean_relative_change"
# THE STANDARD RECIPE'S STOP RULE is `window_mean`: after EVERY counted prompt the per-prompt change of the running
# mean, the MEAN over source layers of ||mean_n - mean_{n-1}|| / ||mean_n||, is recorded; the fit stops once
# `min_prompts` (100) are counted and the MEAN of the last `stop_window` (10) of those changes is under
# `convergence_delta` (0.002). It is the reference library's per-prompt `mean_rel_change` and its `fit_lens.py`
# stop rule. `running_mean` (one change over W prompts, the same mean over source layers, normalised by the current
# mean) and `fixed_count` stay available.
#: Which per-prompt statistic `FitState.deltas` holds. A state saved before 2026-12-16 has none: its deltas are the old
#: max over layers normalised by the previous mean, and a continuation starts its window afresh (`delta_statistic_since`).
DELTA_STATISTIC = "mean_source_layers_rel_new_mean"
LEGACY_DELTA_STATISTIC = "max_layers_rel_prev_mean"
STOP_RULES = ("window_mean", "running_mean", "fixed_count")
DEFAULT_STOP_RULE = "window_mean"
DEFAULT_STOP_WINDOW = 10
#: Consecutive checks below the threshold before stopping. 1, as the
#: reference recipe's `stop_at_delta` reads.
PATIENCE = 1


class PromptTooShort(ValueError):
    """The prompt keeps no position after the skip; it is skipped and not counted (as the reference does)."""


def valid_position_mask(seq_len: int, *, skip_first: int = SKIP_FIRST_N_POSITIONS) -> torch.Tensor:
    """The reference's mask: `mask[skip_first : seq_len - 1] = True`, for source AND target positions."""
    if skip_first < 0:
        raise ValueError(f"skip_first must be >= 0, got {skip_first}")
    mask = torch.zeros(int(seq_len), dtype=torch.bool)
    mask[skip_first: int(seq_len) - 1] = True
    if int(mask.sum()) == 0:
        raise PromptTooShort(f"prompt too short: seq_len={seq_len}, need > {skip_first + 1} tokens")
    return mask


#: Serialises the process-wide SDPA patch — see `frozen_attention_and_norms`.
_FREEZE_LOCK = threading.Lock()

# How far the frozen sub-network may depart from its own linearisation before
# the fit is refused. Non-zero only to absorb floating-point error: freezing is
# meant to make the map exactly affine, so anything above this means a norm or
# an attention pattern escaped the freeze and the extracted matrix is not a lens.
# MAX_AFFINE_RESIDUAL was REMOVED (MIS-E2E-079).
#
# `CLAUDE.md` claimed "`affine_residual` refuses a fit whose freeze leaked", and
# an audit found the threshold stored and compared to nothing. Reinstating the
# comparison is the WRONG fix: freezing does not make the map affine — the MLP
# activation stays non-linear — so a global-affine gate reports a large
# departure for every real model and would refuse every genuine fit. That is
# why the check was replaced by `linearisation_residual`, a recorded diagnostic.
#
# A configured threshold that nothing reads is worse than no threshold: it
# reads like a guard, so nobody looks for the missing one. Removed, and the
# real gap — a freeze that silently applies to nothing — is closed by
# `frozen_attention_and_norms` below, which is a direct check that the patch
# landed rather than an inference from the resulting matrix.

#: Relative Frobenius distance from the identity below which a fitted layer is
#: DEGENERATE — the lens there is the logit lens, exactly.
#:
#: The last decoder layer has no blocks after it, so its sub-network is the
#: identity map and `J = I` by construction. That is correct, and it means the
#: Jacobian lens adds nothing at the top of the stack: a Diff there is empty
#: because the two lenses ARE the same lens, not because they happen to agree.
#: Read without knowing that, an empty top row looks like a finding.
IDENTITY_TOLERANCE = 1e-4


def narrowed_chunk(chunk: int, seq_len: int, d_model: int, n_inputs: int) -> int:
    """Output dimensions in one batched backward, narrowed so its gradients stay under MAX_BACKWARD_BYTES."""
    per_dim = int(seq_len) * int(d_model) * 4 * max(int(n_inputs), 1)
    return max(1, min(int(chunk), MAX_BACKWARD_BYTES // max(per_dim, 1)))


def fit_working_bytes(
    *,
    d_model: int,
    intermediate: int,
    layers_to_target: int,
    n_captured: int,
    max_seq_len: int,
    vocab: int,
    heads: int,
    activation_bytes: int = 2,
    chunk: int = DEFAULT_CHUNK,
) -> int:
    """An upper bound on what fitting ONE prompt allocates beyond the model's weights.

    The placement of a fit asks for this on top of the weights (review round 3).
    It used to ask for the loader preflight's fixed 2 GiB, which is a forward
    pass's headroom; a fit keeps the whole forward graph for a batched backward,
    and at the default 550-character prompts (about 128 tokens) the bound for
    gemma-4-12b-it is 3.1 GiB, for OLMo-2-13B 2.9 GiB.

    The terms, ``S`` the longest prompt's tokens and ``p`` the activation bytes:

    * the forward graph kept for the backward, every layer up to the target:
      ``layers_to_target x S x p x (12 d + 5 i)``;
    * the head's logits and one transformed copy at the end of the forward: ``2 S V p``;
    * the batched gradients kept for every captured layer: ``chunk x S x d x p x n_captured``;
    * the fp32 cotangent: ``chunk x S x d x 4``;
    * one layer's batched backward: ``chunk x S x p x (4 i + 4 d) + chunk x heads x S^2 x p``;
    * the per-layer fp32 copy of a gradient with its mean and spread: ``chunk x S x d x 4 x 3``;

    with ``chunk`` narrowed exactly as :meth:`JacobianFitter._fit_one` narrows it.
    VALIDATED against the real ``_fit_one`` under torch's MemTracker at bf16 over
    thirteen shapes (sequence 64-1,024, width 128-320, 4-8 layers, every
    captured-layer count): 1.09-2.25x the measured peak, never below it
    (``tests/unit/test_jlens_fit_is_placed_for_its_backward.py``).
    """
    seq = max(int(max_seq_len), 1)
    p = int(activation_bytes)
    width = narrowed_chunk(chunk, seq, d_model, n_captured)
    graph = int(layers_to_target) * seq * p * (12 * d_model + 5 * intermediate)
    logits = 2 * seq * int(vocab) * p
    captured = width * seq * d_model * p * max(int(n_captured), 1)
    cotangent = width * seq * d_model * 4
    backward = width * seq * p * (4 * intermediate + 4 * d_model) + width * int(heads) * seq * seq * p
    temporaries = width * seq * d_model * 4 * 3
    return int(graph + logits + captured + cotangent + backward + temporaries)


def identity_distance(matrix: torch.Tensor) -> float:
    """Relative Frobenius distance from the identity. 0.0 means J == I exactly."""
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return float("inf")
    eye = torch.eye(matrix.shape[0], device=matrix.device, dtype=matrix.dtype)
    denom = float(torch.linalg.norm(eye))
    return float(torch.linalg.norm(matrix.float() - eye) / max(denom, 1e-12))


#: fp16's largest finite magnitude. The contract stores fp16 (Appendix A.1), and
#: a Jacobian that exceeds this saturates to inf on the cast.
FP16_MAX = 65504.0


#: Headroom below fp16's ceiling. A matrix scaled to exactly the maximum has
#: no room for the rounding the cast itself introduces.
FP16_TARGET_PEAK = FP16_MAX / 4.0


def _to_storage_dtype(matrix: torch.Tensor, layer: int):
    """Cast to the contract's fp16, RESCALING so the cast cannot saturate.

    FOUND ON THE FIRST REAL FIT, and it is not a marginal overflow: GPT-2's
    accumulated Jacobian at layer 6 peaks at 1.7e7, roughly 256x fp16's 65504
    ceiling. The naive cast saturated 0.3% of entries to `inf`, and that
    artifact is the worst kind — it deserialises cleanly, is exactly the right
    shape and exactly the right size, passes STRUCTURAL, NAMING and ENVELOPE,
    and every readout taken through it is garbage.

    A recorded per-layer SCALE fixes it without touching the contract's dtype or
    its size arithmetic: the tensor stays fp16 and the envelope bound is
    unchanged. The scale is stored in the artifact's `config.yaml`, so the
    matrix is reconstructible rather than merely smaller.

    Ranking is invariant to a positive scalar, so a readout is unaffected either
    way — but the ARTIFACT must be faithful, because a consumer that multiplies
    by W_U for anything other than ranking would get the wrong magnitudes.
    """
    if not torch.isfinite(matrix).all():
        raise ValueError(
            f"layer {layer}: the accumulated Jacobian is not finite before "
            "casting. The fit diverged; refusing to write it."
        )

    peak = float(matrix.abs().max())
    scale = 1.0
    if peak > FP16_TARGET_PEAK:
        scale = peak / FP16_TARGET_PEAK
        matrix = matrix / scale

    cast = matrix.to(torch.float16)
    if not torch.isfinite(cast).all():
        # Belt and braces: if rescaling somehow failed to make the cast safe,
        # the artifact must not be written. An inf here is undetectable later.
        raise ValueError(
            f"layer {layer}: the fp16 cast still saturated after rescaling "
            f"(peak {peak:.1f}). Refusing to write a non-finite lens."
        )
    return cast, scale


@dataclass
class FitProgress:
    #: Prompts COUNTED into the lens so far (all runs, for a resumed fit).
    prompts_seen: int
    #: The running-mean relative change at the last check (the stop rule's value).
    last_delta: Optional[float]
    converged: bool
    #: Split-half disagreement, recorded as a diagnostic; never stops the fit.
    split_half_delta: Optional[float] = None
    #: Prompts counted by THIS run (a resumed fit's continuation only).
    run_prompts: int = 0
    #: Prompts skipped as too short (all runs).
    prompts_skipped: int = 0
    #: DIAGNOSTIC ONLY: the largest single source layer's change at the last prompt. Never stops the fit.
    max_layer_change: Optional[float] = None


@dataclass
class FitState:
    """Everything the fit loop carries from one prompt to the next.

    The halves are kept in fp32 and never cast, so a fit continued from this
    state (ENH-016 B4, Part B) is the same computation as one uninterrupted run.
    `recipe` holds every field that changes the arithmetic; a continuation under
    a different recipe is refused, naming the field.
    """

    recipe: Dict[str, Any]
    layers: List[int]
    half_a: Dict[int, torch.Tensor] = field(default_factory=dict)
    half_b: Dict[int, torch.Tensor] = field(default_factory=dict)
    count_a: int = 0
    count_b: int = 0
    #: SHA-256 of every prompt consumed (counted or skipped), in order.
    consumed: List[str] = field(default_factory=list)
    #: The subset of `consumed` skipped as too short.
    skipped: List[str] = field(default_factory=list)
    #: Running-mean snapshot at the last window boundary (only for stop_window > 1).
    snapshot: Dict[int, torch.Tensor] = field(default_factory=dict)
    snapshot_n: int = 0
    stable: int = 0
    last_running_mean_change: Optional[float] = None
    last_split_half: Optional[float] = None
    converged: bool = False
    #: Every running-mean check, (counted prompts, change).
    deltas: List[float] = field(default_factory=list)
    #: The statistic `deltas` holds from index `delta_statistic_since` on (`DELTA_STATISTIC`); None = a state saved
    #: before the statistic was named, whose deltas are `LEGACY_DELTA_STATISTIC`. Earlier entries are never mixed
    #: into a window with later ones.
    delta_statistic: Optional[str] = DELTA_STATISTIC
    delta_statistic_since: int = 0
    #: The PROMPT COUNT at which a legacy state switched to `DELTA_STATISTIC` (None: it never switched), so a
    #: trajectory reader can find the seam.
    delta_statistic_since_prompt: Optional[int] = None
    #: DIAGNOSTIC: the largest single source layer's per-prompt change at the last prompt. Never stops the fit.
    last_max_layer_change: Optional[float] = None
    #: (counted, running-mean change, split-half) at each checkpoint and at the end.
    trajectory: List[List[Any]] = field(default_factory=list)
    residual_sums: Dict[int, float] = field(default_factory=dict)
    residual_max: Dict[int, float] = field(default_factory=dict)
    residual_counts: Dict[int, int] = field(default_factory=dict)
    seq_len_sum: int = 0
    #: The corpus record as a chain: one segment per run, in order.
    segments: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def counted(self) -> int:
        return self.count_a + self.count_b

    def mean(self) -> Dict[int, torch.Tensor]:
        """The whole-corpus running mean (count-weighted halves), fp32."""
        out: Dict[int, torch.Tensor] = {}
        for layer in set(self.half_a) | set(self.half_b):
            a = self.half_a.get(layer)
            b = self.half_b.get(layer)
            if a is None:
                out[layer] = b.clone()
            elif b is None:
                out[layer] = a.clone()
            else:
                total = self.count_a + self.count_b
                out[layer] = (a * self.count_a + b * self.count_b) / total
        return out


@dataclass
class FitResult:
    """A fitted lens plus everything needed to defend it (BR-007)."""

    jacobians: Dict[int, torch.Tensor]
    #: Per-layer factor the stored matrix was divided by so the fp16 cast could
    #: not saturate. 1.0 when no rescaling was needed. Recorded in config.yaml,
    #: because a scaled matrix with an unrecorded scale is simply wrong.
    scales: Dict[int, float]
    d_model: int
    n_layers: int
    prompts_seen: int
    converged: bool
    convergence_delta: float
    #: Which convergence test the flag above refers to (MIS-E2E-080, ENH-016 B4).
    convergence_criterion: str = CONVERGENCE_CRITERION
    deltas: List[float] = field(default_factory=list)
    #: The stop rule that ran and its parameters (ENH-016 B4), recorded in config.yaml.
    stop_rule: str = DEFAULT_STOP_RULE
    stop_window: int = DEFAULT_STOP_WINDOW
    #: The running-mean relative change at the last check: the measured value `converged` compares.
    final_running_mean_change: Optional[float] = None
    #: DIAGNOSTIC: the largest single source layer's per-prompt change at the end; never the stop rule.
    final_max_layer_change: Optional[float] = None
    #: Which statistic `deltas` holds (`DELTA_STATISTIC`), and from which index (a resumed legacy state).
    delta_statistic: str = DELTA_STATISTIC
    delta_statistic_since: int = 0
    #: Split-half disagreement at the end: a DIAGNOSTIC, never the stop rule.
    split_half_delta: Optional[float] = None
    #: Prompts skipped as too short to keep any position (not counted in `prompts_seen`).
    prompts_skipped: int = 0
    skip_first_positions: int = SKIP_FIRST_N_POSITIONS
    max_seq_len: int = DEFAULT_MAX_SEQ_LEN
    #: The loop's full fp32 state, for a continuation (Part B).
    state: Optional[FitState] = None
    #: Per-layer mean and worst local-linearisation residual over the CORPUS.
    #: The mean says how local the lens usually is; the max says how bad it
    #: gets, and that is the number a reader should judge it on.
    #: MEAN and MAX of the per-layer SOURCE-POSITION SPREAD, over the corpus.
    #:
    #: MIS-E2E-081. These were published as `linearisation_residual_mean` and
    #: `linearisation_residual_max`, and they are not that. The value is
    #: `std across source positions / |J|.mean()` — how much the Jacobian's rows
    #: vary with WHERE in the sequence they were taken, which is a statement
    #: about positional stability. `linearisation_residual()` measures something
    #: else entirely (how well J predicts the map in a neighbourhood) and has no
    #: production caller.
    #:
    #: The artifact TRAVELS — to HuggingFace and into miServer — so a consumer
    #: reading a field named after the affine approximation was getting a number
    #: about positional variation with no way to tell. Renamed rather than
    #: dual-published: keeping the old key would perpetuate exactly the
    #: mislabelling, and a missing key is a question a consumer can ask.
    position_spread_mean: Dict[int, float] = field(default_factory=dict)
    position_spread_max: Dict[int, float] = field(default_factory=dict)
    #: Mean prompt length the fit actually ran over.
    #:
    #: Meaningful again now that the whole sequence is used. Under the old
    #: single-position path this was 1 for every fit, which said nothing.
    mean_seq_len: float = 0.0
    #: Layers whose fitted J is the identity to within IDENTITY_TOLERANCE — the
    #: lens there IS the logit lens. Recorded rather than dropped silently, so a
    #: consumer can say WHY the two agree instead of reporting an empty Diff.
    degenerate_layers: List[int] = field(default_factory=list)

    def size_bytes(self, dtype_bytes: int = 2) -> int:
        return self.d_model * self.d_model * dtype_bytes * len(self.jacobians)


# --------------------------------------------------------------------------
# Freezing
# --------------------------------------------------------------------------


@contextmanager
def frozen_attention_and_norms(
    model: Any, freeze_qk: bool = False, freeze_norms: bool = False
) -> Iterator[None]:
    """Hold attention patterns and normalisation statistics fixed.

    Applied by patching the OPERATIONS rather than the modules, so it works on
    any architecture that reaches them — which is the point of BR-032. Two
    patches:

    * `scaled_dot_product_attention` recomputed with the attention weights
      detached, so gradient flows through V but not through Q/K. This is the
      "frozen Q/K" recipe variant (Appendix A.2 choice 2).
    * every normalisation module's scale computed from detached statistics, so
      the norm behaves as a fixed diagonal rescaling.

    BOTH DEFAULT TO FALSE, so the plain call is a NO-OP and gradients flow
    fully — the paper's standard recipe. An earlier version froze norms
    unconditionally and only made Q/K optional, which meant "full backward" was
    never actually available: the map was always forced affine.

    Each is a legitimate variant and the artifact records which was used, per
    layer — freezing Q/K is INAPPLICABLE on a layer that does not attend, which
    is not the same as unused.
    """
    patched: List[Callable[[], None]] = []

    # MIS-E2E-082: EVERYTHING below is inside the try.
    #
    # The lock acquisition and the SDPA patch used to sit ABOVE it. An
    # exception anywhere between them and the `yield` — a model whose norm
    # predicate matches nothing, a bad layer index, an OOM while walking the
    # modules — escaped without running the `finally`, so the process-wide
    # attention patch stayed installed for every subsequent forward pass in
    # that worker, and `_FREEZE_LOCK` was never released, so every later fit
    # blocked forever on a lock nobody held. Both failures are silent and
    # permanent, and the second one only ever presents as a hung worker.
    try:

        # PROCESS-WIDE MUTATION, SERIALISED. Patching
        # `torch.nn.functional.scaled_dot_product_attention` reaches every model in
        # this process, not only the one being fitted. That reach is the point — it
        # is what makes the freeze architecture-agnostic — but it means two
        # concurrent fits would nest their patches and restore each other's
        # originals in the wrong order, leaving attention permanently frozen for
        # everything afterwards, with no error and no way to notice.
        #
        # The task queue serialises fits today, so this guards the invariant rather
        # than a symptom already seen. It is worth closing anyway: the failure is
        # silent, permanent, and would present as "readouts went strange".
        # ONLY WHEN SOMETHING IS ACTUALLY PATCHED. With both flags off this context
        # touches no global state, and taking the lock anyway would serialise fits
        # that cannot interfere with each other.
        if freeze_qk or freeze_norms:
            _FREEZE_LOCK.acquire()
            patched.append(_FREEZE_LOCK.release)

        if freeze_qk:
            original_sdpa = torch.nn.functional.scaled_dot_product_attention

            def frozen_sdpa(query, key, value, *args, **kwargs):
                # Recover the pattern with Q/K detached, then apply it to V. The
                # pattern is a constant; V still carries gradient.
                with torch.no_grad():
                    weights = original_sdpa(
                        query,
                        key,
                        torch.eye(
                            value.shape[-2], device=value.device, dtype=value.dtype
                        ).expand(*value.shape[:-1], value.shape[-2]),
                        *args,
                        **kwargs,
                    )
                # GROUPED-QUERY ATTENTION. Under GQA there are fewer KV heads than
                # query heads, and callers may hand SDPA the un-repeated K/V with
                # `enable_gqa=True` and let it broadcast internally. The recovered
                # pattern then has one row group per QUERY head while `value` still
                # has only the KV heads, and the matmul is a shape error — which is
                # the good case. The head counts are read off the tensors rather
                # than off a config, so this covers MHA (n_rep == 1, a no-op), GQA
                # and MQA without naming an architecture (BR-032).
                n_rep = weights.shape[-3] // value.shape[-3]
                if n_rep > 1:
                    # repeat_interleave, not repeat: transformers' repeat_kv expands
                    # then reshapes, which places each KV head next to its own query
                    # group. `repeat` would tile the whole block and silently pair
                    # every query head with the WRONG KV head — same shape, wrong
                    # attention output, no error anywhere.
                    value = value.repeat_interleave(n_rep, dim=-3)
                return weights @ value

            torch.nn.functional.scaled_dot_product_attention = frozen_sdpa
            patched.append(
                lambda: setattr(
                    torch.nn.functional, "scaled_dot_product_attention", original_sdpa
                )
            )

        handles = [_freeze_norm(m) for m in _norm_modules(model)] if freeze_norms else []

        # THE FREEZE MUST HAVE ACTUALLY APPLIED (MIS-E2E-079).
        #
        # This is the gate `CLAUDE.md` promised under the name `affine_residual`,
        # implemented soundly. The affine version could not work — freezing does not
        # make the map affine, so it would refuse every genuine fit — but the hazard
        # it was aimed at is real: an incomplete freeze yields a matrix of the right
        # shape that passes STRUCTURAL, NAMING and ENVELOPE validation and reads out
        # plausible nonsense, and the artifact then records `freeze_qk: true` as
        # though it held.
        #
        # Checking that the patch LANDED is direct, cheap and certain, where
        # inferring it from the matrix is neither. `_norm_modules` is the specific
        # reason this matters: it once used a substring match, and a model whose
        # norm modules do not match the predicate yields an EMPTY list here — a
        # `freeze_norms=True` fit that froze nothing at all, silently.
        # No manual undo before these raises: they are inside the `try` now
        # (MIS-E2E-082), so the `finally` unwinds `patched`. Running both would
        # release `_FREEZE_LOCK` twice — `RuntimeError: release unlocked lock`,
        # which is what the existing tests caught the moment the try moved up.
        if freeze_qk and torch.nn.functional.scaled_dot_product_attention is not frozen_sdpa:
            raise RuntimeError(
                "freeze_qk was requested but the SDPA patch is not in place — "
                "something replaced torch.nn.functional.scaled_dot_product_attention "
                "after it was patched. Refusing to fit: the lens would record "
                "freeze_qk=true for a fit that was not frozen."
            )
        if freeze_norms and not handles:
            raise RuntimeError(
                "freeze_norms was requested but no norm module was found on this "
                "model, so nothing was frozen. Refusing to fit rather than "
                "recording freeze_norms=true for an unfrozen fit. Check that "
                "_norm_modules' predicate matches this architecture's norm layers."
            )

        yield
    finally:
        # Reverse order: the lock was acquired first and must be released
        # last, after every patch it protects has been undone.
        for undo in reversed(patched):
            undo()
        for handle in handles:
            handle()


def _norm_modules(model: Any) -> List[Any]:
    """Every normalisation module, by class name.

    A name search over the module tree, not an architecture branch: `RMSNorm`,
    `LayerNorm`, `GemmaRMSNorm` and their per-family spellings all END with
    "norm".

    ENDSWITH, not CONTAINS. A substring match also captures anything merely
    NAMED for a norm — a `NormedBlock`, a `NormalizedAttention` — and freezing a
    decoder block is not a no-op: it would replace the whole block with an
    elementwise rescaling and produce a lens with no error anywhere.
    """
    if not hasattr(model, "modules"):
        return []
    return [m for m in model.modules() if type(m).__name__.lower().endswith("norm")]


def _freeze_norm(module: Any) -> Callable[[], None]:
    """Make one norm module use detached statistics; returns the undo."""
    original_forward = module.forward

    def frozen_forward(hidden_states, *args, **kwargs):
        # Run the real norm on a detached input to obtain the scale it WOULD
        # apply, then apply that scale to the live input. The statistics become
        # constants; the linear path stays differentiable.
        with torch.no_grad():
            reference = original_forward(hidden_states.detach(), *args, **kwargs)
        # Second guard, independent of the name rule above: anything that does
        # not return a single tensor is not a norm, whatever it is called. Left
        # untouched rather than coerced — a wrong guess here is silent.
        if not isinstance(reference, torch.Tensor) or not isinstance(
            hidden_states, torch.Tensor
        ):
            return original_forward(hidden_states, *args, **kwargs)
        denom = hidden_states.detach()
        scale = torch.where(
            denom.abs() > 1e-9,
            reference / torch.where(denom.abs() > 1e-9, denom, torch.ones_like(denom)),
            torch.ones_like(denom),
        )
        return hidden_states * scale

    module.forward = frozen_forward
    return lambda: setattr(module, "forward", original_forward)


# --------------------------------------------------------------------------
# Jacobian extraction
# --------------------------------------------------------------------------


def jacobian_by_jvp(
    fn: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
) -> torch.Tensor:
    """`d fn / d point` by one forward-mode pass per input dimension.

    THE REFERENCE IMPLEMENTATION, not the production path. It makes no
    assumption about `fn` at all, which is exactly what makes it the right thing
    to check the fast path against — and exactly what makes it unusable at
    scale: d_model jvp calls per layer per prompt is millions of forward passes
    on a real model.

    NEITHER OF THESE RUNS IN PRODUCTION ANY MORE. The fitter moved to reverse
    mode — `JacobianFitter._fit_one` — because the paper's quantity is an
    expectation over source positions of the effect on all subsequent target
    positions, and a forward-mode sub-network at one position cannot express
    it. This docstring previously said "`jacobian_batched` is what actually
    runs", which stopped being true and is exactly the kind of stale claim that
    sends a reader to the wrong file.

    They are kept as a REFERENCE IMPLEMENTATION: `test_jlens_fitter` uses them
    to check the batched extraction against a JVP computed a different way, so
    the linear-algebra core stays independently verified.
    """
    d_in = point.numel()
    columns: List[torch.Tensor] = []
    for i in range(d_in):
        tangent_in = torch.zeros_like(point).reshape(-1)
        tangent_in[i] = 1.0
        _, tangent = torch.autograd.functional.jvp(
            fn, point, tangent_in.view_as(point), create_graph=False
        )
        columns.append(tangent.reshape(-1))
    return torch.stack(columns, dim=1)


def jacobian_batched(
    fn: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
    chunk: int = DEFAULT_CHUNK,
) -> torch.Tensor:
    """`d fn / d point` AT THE POINT, by vectorised automatic differentiation.

    CORRECTED AFTER A HARDWARE RUN. The first version computed
    `J[:, i] = fn(e_i) - fn(0)` — secants — on the premise that freezing
    attention and normalisation makes `fn` AFFINE. It does not. Freezing removes
    the strongly input-dependent parts, but the MLP's activation (GELU on the
    model this was first run against) stays non-linear, so the residual-to-
    residual map is not affine and never was.

    A secant is not a Jacobian for a non-affine map. It answers "where does a
    unit step land", which for a curved map is a different question and gives a
    matrix that is plausible, well-shaped, and wrong.

    On the first real fit `affine_residual` measured a departure of 40.3 against
    a 1e-3 limit — the guard from review round 1 catching a premise error rather
    than a coding one, which is the only reason this was found before an
    artifact shipped.

    `vectorize=True` batches the backward passes, so this keeps the speed the
    secant version was reaching for without buying it with the wrong math.
    """
    jac = torch.autograd.functional.jacobian(
        fn, point, vectorize=True, create_graph=False
    )
    return jac.reshape(-1, point.numel())


def linearisation_residual(
    fn: Callable[[torch.Tensor], torch.Tensor],
    point: torch.Tensor,
    jacobian: torch.Tensor,
    step: float = 1e-2,
) -> float:
    """How well `J` predicts `fn` in a NEIGHBOURHOOD of the fitting point.

    A DIAGNOSTIC, recorded with the fit — not a gate. This is the corrected form
    of what was `affine_residual`, and the correction matters:

    The old version compared `J h + fn(0)` against `fn(h)` — a GLOBAL affine
    prediction — on the premise that freezing makes `fn` affine. It does not
    (the MLP activation stays non-linear), so it reported a large departure for
    every real model and would have refused every genuine fit.

    A Jacobian IS a local linearisation; asking it to hold globally is asking
    the wrong question. What is worth recording is how far the linearisation
    holds LOCALLY, which is what makes a lens more or less trustworthy away from
    the exact point it was taken at. Large is informative, not disqualifying.
    """
    with torch.no_grad():
        direction = torch.randn_like(point)
        direction = direction / torch.linalg.norm(direction) * step * float(
            torch.linalg.norm(point)
        )
        predicted = fn(point).reshape(-1) + jacobian @ direction.reshape(-1)
        actual = fn(point + direction).reshape(-1)
        denom = float(torch.linalg.norm(actual.to(torch.float32)))
        if denom == 0.0:
            return 0.0
        return float(torch.linalg.norm((predicted - actual).to(torch.float32)) / denom)


# --------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------


def merge_shards(shards: Sequence[Dict[int, torch.Tensor]], weights: Sequence[int]) -> Dict[int, torch.Tensor]:
    """Combine per-shard means into one weighted mean.

    Fitting parallelises by splitting the CORPUS and merging, never by splitting
    the model (BRD v0.3 assumptions). Weighting by prompt count is what makes
    the merge equal to a single run over the concatenated corpus; an unweighted
    mean silently over-weights a short shard.
    """
    if not shards:
        return {}
    if len(shards) != len(weights):
        raise ValueError(f"{len(shards)} shards but {len(weights)} weights")
    total = sum(weights)
    if total <= 0:
        raise ValueError("shard weights sum to zero")

    layers = set(shards[0])
    for s in shards[1:]:
        if set(s) != layers:
            raise ValueError("shards cover different layer sets")

    merged: Dict[int, torch.Tensor] = {}
    for layer in sorted(layers):
        acc = torch.zeros_like(shards[0][layer], dtype=torch.float32)
        for shard, weight in zip(shards, weights):
            acc += shard[layer].to(torch.float32) * weight
        merged[layer] = (acc / total).to(shards[0][layer].dtype)
    return merged


def relative_change(previous: Dict[int, torch.Tensor], current: Dict[int, torch.Tensor]) -> float:
    """Relative Frobenius change across all layers.

    THE CONVERGENCE SIGNAL, and deliberately a property of `J` alone. A
    readout-quality proxy would drift toward next-token agreement, which BR-004
    forbids as a quality metric — the J-lens is meant to be worse on it.
    """
    num = 0.0
    den = 0.0
    for layer, cur in current.items():
        prev = previous.get(layer)
        if prev is None:
            return float("inf")
        num += float(torch.linalg.norm((cur - prev).to(torch.float32)) ** 2)
        den += float(torch.linalg.norm(cur.to(torch.float32)) ** 2)
    if den == 0.0:
        return 0.0
    return (num / den) ** 0.5


def _source_layer_changes(previous: Dict[int, torch.Tensor], current: Dict[int, torch.Tensor],
                          target_index: Optional[int]) -> Optional[List[float]]:
    """Per SOURCE layer, ||current - previous|| / ||current|| (fp64): the reference's per-layer term.

    Layers at or above `target_index` are left out (the target's J is the identity; above it J is zero). A layer
    whose new mean has zero norm is left out, as the reference does. None when a layer has no previous mean."""
    out: List[float] = []
    for layer, cur in current.items():
        if target_index is not None and int(layer) >= int(target_index):
            continue
        prev = previous.get(layer)
        if prev is None:
            return None
        den = float(torch.linalg.norm(cur.to(torch.float64)))
        if den > 0.0:
            out.append(float(torch.linalg.norm((cur - prev).to(torch.float64))) / den)
    return out


def per_prompt_change(previous: Dict[int, torch.Tensor], current: Dict[int, torch.Tensor],
                      target_index: Optional[int] = None) -> Optional[float]:
    """One prompt's change of the running mean: the MEAN over source layers of ||current - previous|| / ||current||.

    The reference library's per-prompt `mean_rel_change` (jlens/fitting.py): the target layer (and any above it) is
    excluded via `target_index`, and the denominator is the NEW mean. The `window_mean` stop rule averages the last W
    of these. (Before 2026-12-16 this was the max over layers over the PREVIOUS mean, mislabelled `max_d_mean`.)
    None when no source layer has a nonzero new mean (only the target fitted, or all-zero means): the reference's NaN,
    which it never records, so such a fit cannot "converge" on zeros."""
    terms = _source_layer_changes(previous, current, target_index)
    if terms is None:
        return float("inf")
    return sum(terms) / len(terms) if terms else None


def per_prompt_max_change(previous: Dict[int, torch.Tensor], current: Dict[int, torch.Tensor],
                          target_index: Optional[int] = None) -> Optional[float]:
    """DIAGNOSTIC ONLY: the largest single source layer's ||current - previous|| / ||current||. Never stops a fit;
    it says which slow layer the mean hides."""
    terms = _source_layer_changes(previous, current, target_index)
    if terms is None:
        return float("inf")
    return max(terms) if terms else None


def running_mean_change(previous: Dict[int, torch.Tensor], current: Dict[int, torch.Tensor],
                        target_index: Optional[int] = None) -> Optional[float]:
    """The `running_mean` rule's value: the same mean over source layers as `per_prompt_change`, taken between the
    snapshot W prompts back and now (one change over W prompts, normalised by the current mean)."""
    return per_prompt_change(previous, current, target_index)


def prompt_sha256(prompt: str) -> str:
    """The SHA-256 of a prompt's UTF-8 text: how a fit state remembers what it consumed."""
    import hashlib

    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def chain_digest(hashes: Sequence[str]) -> str:
    """One SHA-256 over an ordered list of prompt hashes (a segment's digest)."""
    import hashlib

    h = hashlib.sha256()
    for item in hashes:
        h.update(item.encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()


class ReusedPrompt(ValueError):
    """A continuation offered a prompt the fit state already consumed (plan item 3)."""

    code = "jlens_fit_prompt_reused"

    def __init__(self, digest: str, why: str) -> None:
        super().__init__(f"prompt sha256 {digest[:16]}... is {why}; a lens fitted twice on one prompt overweights it")
        self.digest = digest
        self.field = "prompts"


class FitStateMismatch(ValueError):
    """A continuation's recipe differs from the saved state's; `field` names the first difference."""

    code = "jlens_fit_state_mismatch"

    def __init__(self, field: str, saved: Any, requested: Any) -> None:
        super().__init__(
            f"the saved fit state was made with {field}={saved!r}, and this fit asks for {requested!r}; "
            "a continuation under a different recipe is a different lens"
        )
        self.field = field
        self.saved = saved
        self.requested = requested


def check_state_matches(state: "FitState", recipe: Dict[str, Any]) -> None:
    """Refuse a continuation whose recipe differs from the state's, naming the field (every key of either)."""
    for key in list(recipe) + [k for k in state.recipe if k not in recipe]:
        saved = state.recipe.get(key)
        wanted = recipe.get(key)
        if saved != wanted:
            raise FitStateMismatch(key, saved, wanted)


def _with_open_segment(state: "FitState", segment: Dict[str, Any], hashes: Sequence[str]) -> "FitState":
    """The state as a checkpoint must record it: the open segment closed at its current length.

    A shallow copy: the tensors are shared (they are only read by the writer)."""
    import copy

    snap = copy.copy(state)
    closed = dict(segment, n_prompts=len(hashes), prompt_digest=chain_digest(hashes))
    snap.segments = list(state.segments) + [closed]
    snap.trajectory = list(state.trajectory)
    return snap


def _batch_kwargs(kwargs: Dict[str, Any], batch: int) -> Dict[str, Any]:
    """Reshape recorded layer kwargs to the extraction batch size.

    The reference forward ran with batch 1 and the real sequence length; the
    extraction runs with batch `n` and ONE position. Tensors whose leading
    dimension is the batch are expanded and their sequence dimension truncated
    to the final position — the position the lens is taken at.

    Anything not recognisably batch-shaped is passed through untouched rather
    than reshaped on a guess: a wrong reshape here produces a running model and
    a wrong lens.
    """
    out: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[0] == 1:
            sliced = value[:, -1:] if value.shape[1] > 1 else value
            out[key] = sliced.expand(batch, *sliced.shape[1:])
        elif isinstance(value, tuple) and value and all(
            isinstance(v, torch.Tensor) for v in value
        ):
            # Rotary embeddings arrive as a (cos, sin) tuple.
            out[key] = tuple(_batch_kwargs({"v": v}, batch)["v"] for v in value)
        else:
            out[key] = value
    return out


def _expand_kwargs(kwargs: Dict[str, Any], batch: int) -> Dict[str, Any]:
    """Expand recorded kwargs to `batch` WITHOUT touching the sequence axis.

    The counterpart to `_batch_kwargs`, which truncates to one position. Here
    the whole sequence is replayed, so masks, position ids and rotary tables
    must arrive at their ORIGINAL length — truncating them is exactly what
    makes the cheap path unfaithful.
    """
    out: Dict[str, Any] = {}
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor) and value.dim() >= 2 and value.shape[0] == 1:
            out[key] = value.expand(batch, *value.shape[1:])
        elif isinstance(value, tuple) and value and all(
            isinstance(v, torch.Tensor) for v in value
        ):
            out[key] = tuple(_expand_kwargs({"v": v}, batch)["v"] for v in value)
        else:
            out[key] = value
    return out


class JacobianFitter:
    """Fits `J` per layer over a corpus, with convergence-based stopping."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        structure: Any,
        *,
        freeze_qk: bool = False,
        freeze_norms: bool = False,
        target_layer: str = "final",
        convergence_delta: float = DEFAULT_CONVERGENCE_DELTA,
        min_prompts: int = MIN_PROMPTS,
        chunk: int = DEFAULT_CHUNK,
        skip_first_positions: int = SKIP_FIRST_N_POSITIONS,
        max_seq_len: int = DEFAULT_MAX_SEQ_LEN,
        stop_rule: str = DEFAULT_STOP_RULE,
        stop_window: int = DEFAULT_STOP_WINDOW,
        chunk_n_inputs: Optional[int] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.structure = structure
        #: FULL BACKWARD BY DEFAULT, matching the paper. Freezing attention
        #: patterns is an ABLATION there, not the standard recipe — it slightly
        #: reduces readout quality while tending to produce directions that respond
        #: more strongly to intervention — an association the source paper
        #: reports, never a validated property of any artifact fitted here. It
        #: stays selectable and is suggested when the lens is built for
        #: intervention work rather than reading (BRD A.2 choice 2).
        self.freeze_qk = freeze_qk
        #: Norm freezing is likewise opt-in. Freezing makes the map exactly
        #: affine, which is convenient but is not what the paper computes: its
        #: J is a local linearisation and the residual is reported rather than
        #: engineered away.
        self.freeze_norms = freeze_norms
        #: Which block's output the Jacobian is taken TO (BRD A.2 choice 1).
        if target_layer not in ("final", "penultimate"):
            raise ValueError(
                f"target_layer must be 'final' or 'penultimate', got {target_layer!r}"
            )
        self.target_layer = target_layer
        #: The RUNNING-MEAN threshold (ENH-016 B4); see DEFAULT_CONVERGENCE_DELTA.
        self.convergence_delta = convergence_delta
        self.min_prompts = min_prompts
        self.chunk = chunk
        if int(skip_first_positions) < 0:
            raise ValueError(f"skip_first_positions must be >= 0, got {skip_first_positions}")
        if int(max_seq_len) < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {max_seq_len}")
        if stop_rule not in STOP_RULES:
            raise ValueError(f"stop_rule must be one of {STOP_RULES}, got {stop_rule!r}")
        if int(stop_window) < 1:
            raise ValueError(f"stop_window must be >= 1, got {stop_window}")
        self.skip_first_positions = int(skip_first_positions)
        self.max_seq_len = int(max_seq_len)
        self.stop_rule = stop_rule
        self.stop_window = int(stop_window)
        #: THE CHUNK PIN (053 I53-D5). `narrowed_chunk` narrows the backward's width by the number of captured
        #: layers, so a layer-group fit (fewer layers) runs wider batched backwards than the one-pass fit of the same
        #: layers, and a GPU's batched kernels can round differently at another width. Pinning this to the ONE-PASS
        #: layer count makes every group run the one-pass widths, which is what lets a merge of group parts equal a
        #: one-pass fit bit for bit. None keeps the captured count.
        if chunk_n_inputs is not None and int(chunk_n_inputs) < 1:
            raise ValueError(f"chunk_n_inputs must be >= 1, got {chunk_n_inputs}")
        self.chunk_n_inputs = None if chunk_n_inputs is None else int(chunk_n_inputs)
        #: The loop's state. Per-layer position spread, ACCUMULATED over the
        #: corpus (mean and max) lives here: it once held the last prompt's
        #: value only while being written into the artifact as though it
        #: described the fit. `fit()` replaces it with the run's own state.
        self._state = FitState(recipe={}, layers=[])

    def recipe(self, layers: Sequence[int]) -> Dict[str, Any]:
        """Every fitter field that changes the arithmetic, as a continuation compares them (Part B)."""
        return {
            "layers": sorted(int(l) for l in layers),
            "target_layer": self.target_layer,
            "freeze_qk": bool(self.freeze_qk),
            "freeze_norms": bool(self.freeze_norms),
            "skip_first_positions": self.skip_first_positions,
            "max_seq_len": self.max_seq_len,
            "stop_rule": self.stop_rule,
            "stop_window": self.stop_window,
            "convergence_delta": float(self.convergence_delta),
        }

    def fit(
        self,
        prompts: Sequence[str],
        layers: Optional[Sequence[int]] = None,
        on_progress: Optional[Callable[[FitProgress], None]] = None,
        *,
        state: Optional[FitState] = None,
        recover: bool = False,
        max_prompts: Optional[int] = None,
        corpus_name: str = "unspecified",
        checkpoint_every: Optional[int] = None,
        on_checkpoint: Optional[Callable[[FitState], None]] = None,
    ) -> FitResult:
        """Accumulate a mean `J` per layer until the running mean stops moving.

        Refuses a corpus below the floor rather than warning: an under-fitted
        lens is indistinguishable from a fitted one by inspection, and the whole
        point of the validation suite is that structure can be perfect while
        content is absent.

        `state` continues a fit (Part B): its recipe must equal this fitter's,
        and a prompt it already consumed is refused (`ReusedPrompt`) unless
        `recover` is set, in which case the already-consumed run of prompts is
        skipped in order, which is how a killed job resumes from its checkpoint.
        `max_prompts` caps the prompts THIS run counts. `on_checkpoint` receives
        the state every `checkpoint_every` counted prompts.
        """
        already = state.counted if state is not None else 0
        if len(prompts) + already < self.min_prompts:
            raise ValueError(
                f"{len(prompts) + already} prompts is below the floor of {self.min_prompts} "
                "(Appendix A.2). An under-fitted lens looks exactly like a "
                "fitted one; fitting fewer is refused rather than warned about."
            )

        target_index = self._target_layer_index()
        # "EVERY LAYER" MEANS EVERY LAYER THAT CAN BE FITTED. Layers above the
        # target have a zero Jacobian to it, so including them in the default
        # would make the ordinary `layers=None` call raise.
        selected = (
            list(layers) if layers is not None else list(range(target_index + 1))
        )

        # NO LAYER PAST THE TARGET. The Jacobian runs from a source layer to the
        # TARGET block's output, so a source ABOVE the target is downstream of
        # it and its gradient is identically ZERO — the model cannot route
        # information backwards. A zero J is not a degenerate-but-honest lens
        # like the identity: every readout through it is `softmax(W_U norm(0))`,
        # a uniform distribution rendered as confident-looking tokens.
        #
        # Refused rather than dropped, because silently narrowing the layer set
        # produces an artifact with less coverage than the caller asked for and
        # nothing saying so.
        beyond = [l for l in selected if l > target_index]
        if beyond:
            raise ValueError(
                f"layers {beyond} are above the {self.target_layer} target "
                f"(block {target_index}); their Jacobian to it is zero by "
                "causality, and a zero lens reads out as uniform noise wearing "
                "a confident face. Fit up to the target, or set "
                "target_layer='final'."
            )

        recipe = self.recipe(selected)
        if state is None:
            state = FitState(recipe=recipe, layers=sorted(selected))
        else:
            check_state_matches(state, recipe)
            if state.delta_statistic != DELTA_STATISTIC:
                # A STATE SAVED UNDER THE OLD STATISTIC (max over layers, previous-mean denominator). Its deltas
                # cannot be recomputed (the per-prompt means are gone), so they are KEPT, labelled, and never mixed
                # into a window with the corrected statistic: the window starts afresh here, and the old verdict
                # does not carry over.
                logger.warning("fit state's deltas use %s; the stop window restarts at prompt %d under %s",
                               state.delta_statistic or LEGACY_DELTA_STATISTIC, state.counted, DELTA_STATISTIC)
                state.delta_statistic = DELTA_STATISTIC
                state.delta_statistic_since = len(state.deltas)
                state.delta_statistic_since_prompt = state.counted
                state.last_running_mean_change = None
                state.converged = False
                state.stable = 0
                state.snapshot, state.snapshot_n = {}, 0
        self._state = state

        # TWO INDEPENDENT HALVES are still kept (MIS-E2E-080): their
        # disagreement is the split-half DIAGNOSTIC, and their count-weighted
        # combination is the lens. They no longer decide when to stop.
        half_a, half_b = state.half_a, state.half_b
        consumed = set(state.consumed)
        # RECOVERY walks the already-consumed run IN ORDER: a killed job's
        # re-run carries the same prompt list, and its consumed prefix must be
        # skipped, not refused and not refitted.
        recover_pos: Optional[int] = None
        run_counted = 0
        segment = {"corpus_name": corpus_name, "start": len(state.consumed), "n_prompts": 0, "n_skipped": 0,
                   "prompt_digest": None}
        segment_hashes: List[str] = []
        if recover and state.segments and state.segments[-1].get("corpus_name") == corpus_name:
            # A RECOVERED RUN IS THE SAME SEGMENT: reopen the checkpoint's last
            # segment rather than record one run as two.
            segment = dict(state.segments.pop())
            skipped_set = set(state.skipped)
            segment_hashes = [h for h in state.consumed[segment["start"]:] if h not in skipped_set]
        stopped = False

        with frozen_attention_and_norms(
            self.model, freeze_qk=self.freeze_qk, freeze_norms=self.freeze_norms
        ):
            for prompt in prompts:
                digest = prompt_sha256(prompt)
                if digest in consumed:
                    if recover:
                        pos = state.consumed.index(digest) if recover_pos is None else recover_pos
                        if state.consumed[pos] != digest:
                            raise ReusedPrompt(digest, "out of order with the checkpoint being recovered")
                        recover_pos = pos + 1
                        if recover_pos >= len(state.consumed):
                            recover_pos = None
                            recover = False
                        continue
                    # NO PROMPT COUNTED TWICE (plan item 3): a lens fitted twice
                    # on one prompt overweights it with nothing saying so.
                    raise ReusedPrompt(digest, "already consumed by this fit")
                if max_prompts is not None and run_counted >= int(max_prompts):
                    break

                try:
                    per_prompt = self._fit_one(prompt, selected)
                except PromptTooShort as exc:
                    # SKIPPED AND NOT COUNTED, as the reference does.
                    logger.debug("skipping prompt: %s", exc)
                    state.consumed.append(digest)
                    state.skipped.append(digest)
                    consumed.add(digest)
                    segment["n_skipped"] += 1
                    continue

                state.consumed.append(digest)
                consumed.add(digest)
                segment_hashes.append(digest)
                run_counted += 1

                # Alternate, so the halves are interleaved rather than
                # sequential: a corpus ordered by topic would otherwise put all
                # of one subject in half A and guarantee disagreement. Parity
                # is the counted total, so a continuation keeps it.
                # fixed_count MEASURES with the standard rule's quantity (window_mean) and never stops on it. It used the
                # running_mean branch, a change over W prompts, judged against the same 0.002. For an i.i.d. running
                # mean the change over W prompts is about sqrt(W) x the per-prompt change, not W x (corrected
                # 2026-12-16; RECIPE_reference_replication.md), so that branch read high by ~sqrt(10) and a
                # fixed-count fit was judged by a different quantity from the standard rule's.
                windowed = self.stop_rule in ("window_mean", "fixed_count")
                before = state.mean() if (self.stop_window == 1 or windowed) and state.counted else None
                if state.counted % 2 == 0:
                    state.count_a += 1
                    target, n = half_a, state.count_a
                else:
                    state.count_b += 1
                    target, n = half_b, state.count_b

                for layer, mat in per_prompt.items():
                    if layer in target:
                        target[layer] += (mat - target[layer]) / n
                    else:
                        target[layer] = mat.clone()

                counted = state.counted
                if state.count_a and state.count_b:
                    # A DIAGNOSTIC: would the other half of the corpus give the same lens?
                    state.last_split_half = relative_change(half_a, half_b)

                if windowed:
                    if before is not None:
                        after = state.mean()
                        change = per_prompt_change(before, after, target_index)
                        state.last_max_layer_change = per_prompt_max_change(before, after, target_index)
                        # NO STATISTIC (no source layer with a nonzero mean) is never recorded, as the reference
                        # never records its NaN: the window cannot fill on zeros.
                        tail: List[float] = []
                        if change is not None:
                            state.deltas.append(change)
                            start = max(state.delta_statistic_since, len(state.deltas) - self.stop_window)
                            tail = state.deltas[start:]
                        if len(tail) == self.stop_window:
                            state.last_running_mean_change = sum(tail) / len(tail)
                            if counted >= self.min_prompts:
                                state.converged = state.last_running_mean_change < self.convergence_delta
                elif counted % self.stop_window == 0:
                    current = state.mean()
                    if self.stop_window == 1:
                        previous, have_previous = before, before is not None
                    else:
                        previous = state.snapshot
                        have_previous = bool(state.snapshot) and state.snapshot_n == counted - self.stop_window
                        state.snapshot = {l: m.clone() for l, m in current.items()}
                        state.snapshot_n = counted
                    if have_previous:
                        change = running_mean_change(previous, current, target_index)
                        if change is not None:
                            state.last_running_mean_change = change
                            state.deltas.append(change)
                        if change is not None and counted >= self.min_prompts:
                            state.stable = state.stable + 1 if change < self.convergence_delta else 0
                            state.converged = state.stable >= PATIENCE

                if on_progress:
                    on_progress(FitProgress(
                        counted, state.last_running_mean_change, state.converged,
                        split_half_delta=state.last_split_half, run_prompts=run_counted,
                        prompts_skipped=len(state.skipped), max_layer_change=state.last_max_layer_change,
                    ))
                if checkpoint_every and counted % int(checkpoint_every) == 0:
                    state.trajectory.append([counted, state.last_running_mean_change, state.last_split_half])
                    if on_checkpoint is not None:
                        on_checkpoint(_with_open_segment(state, segment, segment_hashes))
                if self.stop_rule in ("running_mean", "window_mean") and state.converged:
                    stopped = True
                    break

        segment["n_prompts"] = len(segment_hashes)
        segment["prompt_digest"] = chain_digest(segment_hashes)
        state.segments.append(segment)
        if not state.trajectory or state.trajectory[-1][0] != state.counted:
            state.trajectory.append([state.counted, state.last_running_mean_change, state.last_split_half])
        if state.counted == 0:
            raise ValueError(
                f"no prompt kept a position after skipping the first {self.skip_first_positions} "
                f"and the last (max_seq_len {self.max_seq_len}); nothing was fitted"
            )
        logger.info("fit: %d prompts counted (%d this run), stopped=%s", state.counted, run_counted, stopped)
        return self._result(state)

    def _result(self, state: FitState) -> FitResult:
        """The lens and its defence, from the loop's state."""
        # The published lens is the WHOLE corpus, not either half — the split is
        # the diagnostic, not the estimate.
        accumulated = state.mean()
        cast_and_scale = {
            k: _to_storage_dtype(v, k) for k, v in accumulated.items()
        }
        return FitResult(
            jacobians={k: cast_and_scale[k][0] for k in cast_and_scale},
            scales={k: cast_and_scale[k][1] for k in cast_and_scale},
            d_model=int(next(iter(accumulated.values())).shape[0]) if accumulated else 0,
            n_layers=len(accumulated),
            prompts_seen=state.counted,
            # MEANS THE RUNNING-MEAN RULE WAS MET (ENH-016 B4), whatever the stop rule.
            converged=state.converged,
            convergence_delta=self.convergence_delta,
            deltas=list(state.deltas),
            stop_rule=self.stop_rule,
            stop_window=self.stop_window,
            final_running_mean_change=state.last_running_mean_change,
            final_max_layer_change=state.last_max_layer_change,
            delta_statistic=state.delta_statistic or DELTA_STATISTIC,
            delta_statistic_since=state.delta_statistic_since,
            split_half_delta=state.last_split_half,
            prompts_skipped=len(state.skipped),
            skip_first_positions=self.skip_first_positions,
            max_seq_len=self.max_seq_len,
            position_spread_mean={
                l: state.residual_sums[l] / max(state.residual_counts[l], 1)
                for l in state.residual_sums
            },
            position_spread_max=dict(state.residual_max),
            mean_seq_len=(state.seq_len_sum / state.counted if state.counted else 0.0),
            degenerate_layers=sorted(
                l for l, m in accumulated.items()
                if identity_distance(m) <= IDENTITY_TOLERANCE
            ),
            state=state,
        )

    @property
    def device(self) -> torch.device:
        """Where the fitter's INPUTS go: the input embedding's device, taken from the model.

        Not a constructor argument and not inherited from the ambient default:
        a fitter told one device while the model sits on another produces
        `Expected all tensors to be on the same device` at the embedding, and
        only when a GPU is actually present. Every CPU test passes, because
        there the two agree by accident.

        The EMBEDDING's device, not the first parameter's: on a model split
        across cards they differ whenever the checkpoint registers another
        module first. Fits themselves still run on one card (see
        `jlens_fit_tasks.fit_jlens_artifact`); this keeps the input right if
        that changes. A model with no embedding falls back to its first
        parameter, then to the CPU.
        """
        from .model_devices import input_device

        try:
            return input_device(self.model)
        except (ValueError, AttributeError, TypeError, StopIteration):
            pass
        try:
            return next(self.model.parameters()).device
        except (StopIteration, AttributeError):
            return torch.device("cpu")

    def _fit_one(self, prompt: str, layers: Sequence[int]) -> Dict[int, torch.Tensor]:
        """One prompt's contribution to `J`, for every requested layer at once.

        REVERSE MODE, MATCHING THE SOURCE PAPER. The quantity is

            J_l = E_t [ sum_{t' >= t} d h_target,t' / d h_l,t ]

        — an expectation over SOURCE positions `t`, of the total downstream
        effect on every subsequent target position `t'`. Three properties of
        that definition drive this implementation, and the previous forward-mode
        one satisfied none of them:

        * ALL SOURCE POSITIONS. A single backward pass yields the gradient at
          every position simultaneously, so one sweep per output dimension fills
          the whole (layer, source-position) grid. The old path took one source
          position per prompt — for a 60-token prompt that is 60x fewer samples,
          which is most of why the fit plateaued rather than converging.
        * ALL SUBSEQUENT TARGET POSITIONS. The cotangent is 1 at every target
          position, so the gradient arriving at source `t` is already the sum
          over `t' >= t`. Causality does the masking: a decoder cannot route
          information backwards, so terms with `t' < t` are identically zero and
          need no explicit mask.
        * EVERY LAYER FROM ONE SWEEP. Gradients w.r.t. all captured layers come
          out of the same backward, so cost is O(d_model) sweeps per prompt
          rather than O(d_model x n_layers) forward passes.
        """
        import torch as _torch

        encoded = self.tokenizer(prompt, return_tensors="pt")
        # TRUNCATED BY TOKENS to `max_seq_len` (the reference's `max_length`),
        # sliced here rather than through tokenizer kwargs so every tokenizer
        # truncates the same way (right side, keeping the BOS).
        input_ids = encoded["input_ids"][:, : self.max_seq_len]
        # THE REFERENCE'S MASK, decided before the forward so a too-short
        # prompt costs nothing: it raises PromptTooShort and `fit` skips it.
        position_mask = valid_position_mask(int(input_ids.shape[1]), skip_first=self.skip_first_positions)
        # MOVED TO THE MODEL'S DEVICE. The tokenizer always returns CPU tensors;
        # a model on CUDA then fails inside index_select at the embedding, and
        # that is invisible on a CPU-only test stack.
        input_ids = input_ids.to(self.device)

        captured: Dict[int, _torch.Tensor] = {}
        target_holder: Dict[str, _torch.Tensor] = {}

        def capture(idx: int):
            def hook(_module, _inputs, output):
                hidden = output[0] if isinstance(output, tuple) else output
                captured[idx] = hidden
            return hook

        def capture_target(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            target_holder["h"] = hidden

        target_index = self._target_layer_index()
        handles = [
            self._capture_module(l).register_forward_hook(capture(l)) for l in layers
        ]
        handles.append(
            self.structure.layers_module[target_index].register_forward_hook(
                capture_target
            )
        )
        try:
            # NO torch.no_grad HERE. The graph is the point.
            self.model(input_ids=input_ids)
        finally:
            for h in handles:
                h.remove()

        target = target_holder["h"]           # [1, S, d_model]
        self._state.seq_len_sum += int(target.shape[1])
        valid = position_mask.nonzero(as_tuple=True)[0].to(target.device)
        d_model = int(target.shape[-1])
        inputs = [captured[l] for l in layers if l in captured]
        present = [l for l in layers if l in captured]
        missing = [l for l in layers if l not in captured]
        if missing:
            # SILENT COVERAGE LOSS OTHERWISE. The layer would simply not appear
            # in the result, never accumulate, and the artifact would ship with
            # fewer layers than requested and nothing saying which.
            raise ValueError(
                f"layers {missing} never produced an activation during the "
                "forward pass, so nothing was captured for them."
            )
        if not inputs:
            return {}

        sums: Dict[int, _torch.Tensor] = {
            l: _torch.zeros(d_model, d_model, dtype=_torch.float32) for l in present
        }
        # HOW MUCH J VARIES BY SOURCE POSITION. `J` is a mean over positions, so
        # the honest companion number is the spread it was averaged from — not a
        # "linearisation residual", which is what this used to report and which
        # no longer describes anything: it compared the MEAN J against a SINGLE
        # position's activation and the SUMMED target, three different objects.
        #
        # For intervention work this is the number that matters: a lens with
        # large position spread transports differently depending on where in the
        # sequence you apply it.
        spread: Dict[int, _torch.Tensor] = {
            l: _torch.zeros(d_model, dtype=_torch.float32) for l in present
        }

        # NARROWED TO FIT, per prompt. Sequence length varies across the corpus,
        # so a chunk that is safe on a short prompt can OOM on a long one — the
        # bound has to be recomputed rather than chosen once at construction.
        chunk = narrowed_chunk(self.chunk, int(target.shape[1]), d_model,
                               self.chunk_n_inputs if self.chunk_n_inputs is not None else len(inputs))
        if chunk < self.chunk:
            logger.debug(
                "narrowing backward chunk %d -> %d to stay under %d bytes",
                self.chunk, chunk, MAX_BACKWARD_BYTES,
            )

        for start in range(0, d_model, chunk):
            stop = min(start + chunk, d_model)
            width = stop - start
            # BATCHED COTANGENTS. cot[c] selects output dimension (start + c) at
            # EVERY target position, so one backward per output dimension
            # returns that row of J summed over t' — for all source positions
            # and all layers at once.
            # fp32 COTANGENT on an fp16 model. The gradient is averaged
            # over hundreds of prompts; accumulating it in half precision
            # throws away resolution the averaging is trying to recover.
            #
            # bf16 STAYS bf16 (ENH-016 B4, A4), as the reference does: it runs
            # the model in bf16 and its cotangent is `zeros_like` the bf16
            # target. bf16 has fp32's exponent range, so nothing saturates; the
            # per-prompt rows are cast to fp32 below before any averaging, and
            # every accumulator (halves, mean, state) is fp32.
            cot = _torch.zeros(
                (width, *target.shape),
                dtype=torch.float32 if target.dtype == torch.float16 else target.dtype,
                device=target.device,
            )
            # ONLY THE VALID TARGET POSITIONS carry the one-hot (the reference's
            # mask): the first `skip_first_positions` and the last are excluded
            # from the sum over t' exactly as they are from the mean over t.
            for c in range(width):
                cot[c, 0, valid, start + c] = 1.0

            grads = _torch.autograd.grad(
                outputs=target,
                inputs=inputs,
                grad_outputs=cot,
                retain_graph=True,
                allow_unused=True,
                is_grads_batched=True,
            )
            for layer, g in zip(present, grads):
                if g is None:
                    # REFUSED, not skipped. `sums[layer]` starts at zeros, so
                    # skipping would leave that block of rows at zero and
                    # accumulate it as though it had been measured — a lens
                    # with a dead band that reads out as confident uniform
                    # noise, with nothing anywhere saying so.
                    raise ValueError(
                        f"layer {layer} received no gradient from the target "
                        "block. It is not on the path to the target, so its "
                        "Jacobian is undefined rather than zero."
                    )
                # g: [width, 1, S, d_model]. Rows are the mean over SOURCE
                # positions; the spread across them is kept separately.
                # Only the VALID SOURCE positions enter the mean (the reference's mask).
                per_position = g[:, 0][:, valid.to(g.device)].to(_torch.float32)   # [width, n_valid, d_model]
                sums[layer][start:stop, :] = per_position.mean(dim=1).detach()
                spread[layer][start:stop] = (
                    per_position.std(dim=1).mean(dim=-1).detach()
                    if per_position.shape[1] > 1
                    else _torch.zeros(per_position.shape[0])
                )

        out: Dict[int, _torch.Tensor] = {}
        for layer in present:
            jac = sums[layer]
            out[layer] = jac
            # RECORDED, not gated. A Jacobian is a local linearisation by
            # definition, so a non-zero residual is expected on any real model.
            # Measured against the captured point at the LAST source position,
            # which is the one the readout is most often taken at.
            scale = float(jac.abs().mean()) or 1.0
            rel_spread = float(spread[layer].mean()) / scale
            st = self._state
            st.residual_sums[layer] = st.residual_sums.get(layer, 0.0) + rel_spread
            st.residual_max[layer] = max(st.residual_max.get(layer, 0.0), rel_spread)
            st.residual_counts[layer] = st.residual_counts.get(layer, 0) + 1
        return out

    def _capture_module(self, layer: int):
        """The module whose output IS the residual stream at `layer`.

        A SEAM, on purpose. This is the decoder block itself — never a norm
        module — and it is the most expensive lesson in this repo: hooking
        `residual_norm_module` puts the norm's rescaling outside the fitted map
        and yields plausible numbers with the signal scaled away, no error
        anywhere (PADR IDL-38). `test_jlens_fitter` overrides this method to
        reproduce the wrong hook and assert the resulting lens DIFFERS, so the
        mistake cannot ship undetected.
        """
        return self.structure.layers_module[layer]

    def _target_layer_index(self) -> int:
        """Which block's output the Jacobian is taken TO.

        FINAL BY DEFAULT (operator decision 2026-12-13, superseding D57's
        default clause): it matches the reference fitter (anthropics/jacobian-lens
        581d398) and the Neuronpedia public lenses; a final-target Llama-3.1-8B
        fit matched the public lens (top-64 overlap 0.91-0.99) where a
        penultimate refit reached 0.020 at L30. `penultimate` stays selectable.
        With `final` the last layer's J is the identity by construction.
        """
        n = int(self.structure.num_layers)
        if self.target_layer == "final":
            return n - 1
        return max(0, n - 2)

    # `_sub_network` REMOVED. It built a forward-mode sub-network at a single
    # source position and, in its cheap variant, on a length-1 sequence — which
    # gave the perturbed position full attention weight instead of its real
    # share. Both are superseded by the reverse-mode path in `_fit_one`, and
    # keeping it would leave two ways to compute J that answer different
    # questions while looking interchangeable.

