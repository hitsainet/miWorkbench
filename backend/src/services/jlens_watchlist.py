"""
Watchlists and the cost envelope (BR-025, BR-026, BR-028).

THIS INCREMENT EMITS ONLY. Runtime evaluation is miServer's plane; miWorkbench
authors, validates, versions and exports the artifact.

A WATCHLIST IS A DETECTOR DEFINITION, NOT A LIST OF WORDS. Three things travel
together or none of them mean anything:

  * the DIRECTIONS, which are artifact-specific — lens coordinates only mean
    something relative to the lens they were computed in;
  * the THRESHOLDS;
  * the SCORING DEFINITION, because a threshold applied to a differently
    computed score is a different detector at the far end, and the consumer has
    no way to notice.

THE EVALUATION-AWARENESS SCORE IS A DIFFERENCE (BR-026). The subtraction is not
a refinement of the measurement, it IS the measurement: common tokens carry high
log-probability everywhere, so the raw mean makes every prompt look
evaluation-aware — a detector that fires constantly and is therefore never
consulted. The subtraction lives inside the function rather than in the caller,
because a caller who must remember to subtract will eventually not.
"""

from __future__ import annotations

import math

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WatchedConcept:
    """One concept and the threshold at which it counts as detected."""

    token: str
    threshold: float


@dataclass
class Watchlist:
    """A portable detector definition (BR-025).

    `scoring_definition` and `artifact_ref` are REQUIRED. A watchlist missing
    either is refused at construction rather than exported and discovered
    later: the consumer cannot tell a mis-scored detector from a working one.
    """

    name: str
    concepts: List[WatchedConcept]
    scoring_definition: str
    artifact_ref: str
    control_set: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.scoring_definition.strip():
            raise ValueError(
                "a watchlist requires its scoring definition. A threshold "
                "applied to a differently computed score is a different "
                "detector, and the consumer has no way to notice."
            )
        if not self.artifact_ref.strip():
            raise ValueError(
                "a watchlist requires the artifact it was built against. Lens "
                "coordinates are artifact-specific and mean nothing elsewhere."
            )
        if not self.concepts:
            raise ValueError("a watchlist with no concepts detects nothing")


def evaluation_awareness_score(
    eval_token_logprobs: Sequence[float],
    control_token_logprobs: Sequence[float],
) -> float:
    """The source paper's evaluation-awareness score, per layer.

    THE SUBTRACTION IS THE MEASUREMENT. Reporting the raw mean over the
    evaluation tokens makes every prompt look evaluation-aware, because common
    tokens have high log-probability everywhere. The control set is unrelated
    concrete nouns, and the difference is what carries signal.

    Kept inside this function rather than left to the caller for the obvious
    reason: a caller who must remember to subtract will eventually not, and the
    resulting detector fires constantly while looking like it works.
    """
    if not eval_token_logprobs:
        raise ValueError("no evaluation-awareness tokens were scored")
    if not control_token_logprobs:
        raise ValueError(
            "no control tokens were scored. Without the control this is a raw "
            "mean, which is high for common tokens in any prompt."
        )
    # ONE IMPLEMENTATION (051 FR-051.7): the registry's per-position definition, at one position, averaged over
    # the evaluation tokens. Log-probabilities give the same difference as logits (the normaliser cancels).
    import torch

    from .jlens_scoring_definitions import DEFINITION_ID, get

    row = torch.tensor([list(eval_token_logprobs) + list(control_token_logprobs)], dtype=torch.float64)
    per_concept = get(DEFINITION_ID).score({0: row}, len(eval_token_logprobs))
    return float(per_concept.to(torch.float64).mean())


def score_across_layers(
    per_layer: Sequence[tuple],
) -> float:
    """Average the per-layer difference across layers.

    Averaging the DIFFERENCES, not differencing the averages — they coincide
    only when every layer contributes equally, which is not guaranteed when a
    layer is skipped.
    """
    if not per_layer:
        raise ValueError("no layers were scored")
    scores = [evaluation_awareness_score(e, c) for e, c in per_layer]
    return sum(scores) / len(scores)


# ---------------------------------------------------------------- envelope


class OperationClass(str, Enum):
    """Every J-space operation that costs something AND EXISTS (BR-028).

    A price for an operation the product cannot run is not an estimate, it is
    an advertisement: an agent reads ``annotation_sweep`` in the known list and
    plans a sweep nobody can start. ``decomposition``, ``annotation_sweep`` and
    ``template_lens_build`` were quoted here with no route behind any of them,
    and were removed on 2026-10-16 (suite decision D13). A class is added back
    together with the route that serves it — `OPERATION_ROUTES` pins the pair,
    and `test_jlens_cost_envelope_prices_only_real_operations.py` fails when a
    class has no served route.
    """

    ARTIFACT_CONSTRUCTION = "artifact_construction"
    READOUT = "readout"
    INTERVENTION_RUN = "intervention_run"
    #: Re-added 2026-10-16 WITH its route (`POST /jlens/decompose`, 022 task 6.3) and a
    #: basis taken from the solver's own arithmetic — the old quote priced an operation
    #: that did not exist.
    DECOMPOSITION = "decomposition"
    #: Re-added 2026-10-16 with its route (`POST /jlens/annotation-sweeps`, 024 4.4).
    ANNOTATION_SWEEP = "annotation_sweep"
    #: Re-added 2026-10-16 with its route (`POST /jlens/template-lens`, 027 4.3).
    TEMPLATE_LENS_BUILD = "template_lens_build"


#: The served route that RUNS each priced operation. One entry per class, and
#: the route must be in the app's served schema — a quote without one is the
#: defect this map exists to prevent.
OPERATION_ROUTES = {
    OperationClass.ARTIFACT_CONSTRUCTION: ("post", "/api/v1/jlens/fit"),
    OperationClass.READOUT: ("post", "/api/v1/jlens/readout"),
    OperationClass.INTERVENTION_RUN: ("post", "/api/v1/jlens/interventions"),
    OperationClass.DECOMPOSITION: ("post", "/api/v1/jlens/decompose"),
    OperationClass.ANNOTATION_SWEEP: ("post", "/api/v1/jlens/annotation-sweeps"),
    OperationClass.TEMPLATE_LENS_BUILD: ("post", "/api/v1/jlens/template-lens"),
}

#: Order-of-magnitude CPU throughput the decomposition estimate divides by. The
#: pursuit runs on the readout's compute device; CPU throughput is the conservative bound.
_CPU_FLOPS_PER_SECOND = 2e10


@dataclass(frozen=True)
class CostEstimate:
    """An ORDER-OF-MAGNITUDE estimate, and labelled as one.

    False precision invites planning against a number nobody measured. These
    are derived from the operation's own arithmetic, not from a benchmark, and
    the field name says so.
    """

    operation: OperationClass
    order_of_magnitude_seconds: float
    order_of_magnitude_peak_bytes: int
    basis: str
    #: A FIT's two peaks, in their two places (053 FTDD §3, finding 1): the CARD holds the weights and the backward's
    #: workspace; the HOST holds the per-layer fp32 accumulators. `order_of_magnitude_peak_bytes` stays their sum for
    #: older readers. None for every other operation.
    card_peak_bytes: Optional[int] = None
    host_peak_bytes: Optional[int] = None

    @property
    def is_estimate(self) -> bool:
        return True


#: fp32 copies of the d_model x d_model Jacobian held PER CAPTURED LAYER: the
#: running mean, the two split-half accumulators and the working buffers the
#: update needs. Seven reproduces the 0.41 GB per layer measured on the
#: gemma-4-12B fit (7 x 3840^2 x 4 = 413 MB), which is how it was chosen.
_ACCUMULATOR_COPIES_PER_LAYER = 7

#: Seconds per (batched-backward iteration x captured layer), calibrated on the
#: ONLY end-to-end fit anyone has measured (gemma-4-12B at Q8, d_model 3840, four
#: layers, 600 prompts, 2026-09-05): 41 s/prompt at 120 iterations per prompt and
#: four layers gives 41 / (120 x 4). The estimate is therefore EXACT at that point
#: by construction and an extrapolation everywhere else, with the exponents taken
#: from the algorithm rather than guessed.
_SECONDS_PER_ITERATION_PER_LAYER = 41.0 / (120 * 4)

#: The reference point, kept next to the constant it calibrates so a future
#: measurement can be checked against it instead of replacing it silently.
FIT_REFERENCE = {
    "model": "gemma-4-12b-it @ Q8",
    "d_model": 3840,
    "n_layers": 4,
    "n_prompts": 600,
    "measured_seconds_per_prompt": 41.0,
    "measured_peak_bytes": int(16.6 * 1024 ** 3),
    "measured_weights_bytes": int(12.79 * 1024 ** 3),
    "recorded": "0xcc/tasks/DEBT_TASKS|JLens_Fit_On_24GB_2026-09-05.md",
}


@dataclass(frozen=True)
class FitPoint:
    """One measured end-to-end fit (050 FR-050.30; 053 records the points).

    ``blocks_to_target`` counts the blocks the backward traverses: from the FIRST fitted layer up to the target
    (``n_blocks - min(layers)`` for target ``final``). It is what the fit's time follows (053 11.1, 2026-12-20): on both
    measured models the shallow range was the slow one, by about the ratio of blocks traversed. ``layers_to_target``
    (deepest fitted index + 1) still sizes the backward WORKSPACE, not the time."""

    model: str
    d_model: int
    layers: tuple[int, ...]
    layers_to_target: int
    blocks_to_target: int
    n_prompts: int
    n_positions: int
    seconds_per_prompt: float
    peak_bytes: int
    host_peak_bytes: int
    measured_on: str
    gpu_name: str
    measurement_id: str = ""


#: Measured fits at known depths (`measure_only`, miWorkbench `jlens_fit_measurements`), beside `FIT_REFERENCE`
#: (050 FR-050.30, PD-050-18; 053 FTASKS 2.6/11.1). The depth term and the host baseline are DERIVED from these rows
#: (never from a model name): add a row, and both re-derive.
FIT_MEASUREMENTS: tuple[FitPoint, ...] = (
    FitPoint(model="meta-llama/Llama-3.1-8B-Instruct", d_model=4096, layers=(2, 3, 4, 5), layers_to_target=6,
             blocks_to_target=30, n_prompts=20, n_positions=128, seconds_per_prompt=122.389,
             peak_bytes=17668123648, host_peak_bytes=3710652416, measured_on="2026-12-20",
             gpu_name="NVIDIA GeForce RTX 3090", measurement_id="793dd818-a0f9-478b-ba42-9984e2677b30"),
    FitPoint(model="meta-llama/Llama-3.1-8B-Instruct", d_model=4096, layers=(26, 27, 28, 29), layers_to_target=30,
             blocks_to_target=6, n_prompts=20, n_positions=128, seconds_per_prompt=22.234,
             peak_bytes=17668123648, host_peak_bytes=3842392064, measured_on="2026-12-20",
             gpu_name="NVIDIA GeForce RTX 3090", measurement_id="070b4afb-295b-49e2-9b6d-371f4c6d51f9"),
    FitPoint(model="google/gemma-2-2b", d_model=2304, layers=(2, 3, 4, 5), layers_to_target=6,
             blocks_to_target=24, n_prompts=20, n_positions=128, seconds_per_prompt=26.279,
             peak_bytes=6291417088, host_peak_bytes=3969282048, measured_on="2026-12-15",
             gpu_name="NVIDIA GeForce RTX 3090", measurement_id="b3a8bbf1-df32-443d-8946-bbe1898bb226"),
    FitPoint(model="google/gemma-2-2b", d_model=2304, layers=(20, 21, 22, 23), layers_to_target=24,
             blocks_to_target=6, n_prompts=20, n_positions=128, seconds_per_prompt=5.869,
             peak_bytes=6291417088, host_peak_bytes=4341305344, measured_on="2026-12-15",
             gpu_name="NVIDIA GeForce RTX 3090", measurement_id="710155e9-3922-4f08-a9bd-e6c093fe3484"),
)

#: The tolerance the fit estimate states (FR-050.30): a factor of 2 either way.
FIT_TOLERANCE_FACTOR = 2.0


def _base_seconds_per_prompt(d_model: int, n_layers: int, n_positions: int) -> float:
    """The depth-free per-prompt time: iterations (the fitter's own chunking) x layers x the calibrated constant."""
    from ..ml.jlens_fitter import DEFAULT_CHUNK, narrowed_chunk

    chunk = narrowed_chunk(DEFAULT_CHUNK, max(1, n_positions), d_model, n_layers)
    return math.ceil(d_model / max(1, chunk)) * n_layers * _SECONDS_PER_ITERATION_PER_LAYER


def seconds_per_block(points: Optional[tuple[FitPoint, ...]] = None) -> Optional[float]:
    """The depth term's one coefficient: the geometric mean over the measured points of
    ``measured s/prompt / (depth-free s/prompt x blocks_to_target)``. None with no points."""
    pts = FIT_MEASUREMENTS if points is None else points
    ratios = [p.seconds_per_prompt / (_base_seconds_per_prompt(p.d_model, len(p.layers), p.n_positions)
                                      * p.blocks_to_target)
              for p in pts if p.blocks_to_target > 0 and p.seconds_per_prompt > 0]
    if not ratios:
        return None
    return math.exp(sum(math.log(r) for r in ratios) / len(ratios))


def depth_factor(blocks_to_target: int, *, points: Optional[tuple[FitPoint, ...]] = None) -> float:
    """The time multiplier for a fit whose backward traverses ``blocks_to_target`` blocks (053 2.6).

    Time grows LINEARLY with the blocks between the first fitted layer and the target: every prompt's backward runs
    from the target down to the shallowest fitted layer. 1.0 when the blocks are unknown (``<= 0``) or nothing has
    been measured; otherwise ``blocks_to_target x seconds_per_block()``.
    """
    k = seconds_per_block(points)
    if blocks_to_target <= 0 or k is None:
        return 1.0
    return blocks_to_target * k


def host_baseline_bytes(points: Optional[tuple[FitPoint, ...]] = None) -> int:
    """The fit worker's host memory beyond the accumulators (the process, the CUDA runtime, the corpus): the mean
    over the measured points of host peak RSS minus their accumulators. 0 with no points."""
    pts = FIT_MEASUREMENTS if points is None else points
    rest = [p.host_peak_bytes - _ACCUMULATOR_COPIES_PER_LAYER * p.d_model * p.d_model * 4 * len(p.layers)
            for p in pts if p.host_peak_bytes > 0]
    return int(max(0, sum(rest) / len(rest))) if rest else 0


def _fit_estimate(
    *,
    d_model: int,
    n_layers: int,
    n_positions: int,
    n_prompts: int,
    weights_bytes: int,
    layers_to_target: int = 0,
    intermediate: int = 0,
    vocab: int = 0,
    heads: int = 0,
    group_layers: int = 0,
    blocks_to_target: int = 0,
) -> CostEstimate:
    """Cost of fitting a J-lens, built on the FITTER'S OWN chunking.

    LAYER GROUPS (ENH-016 053, operator decision 2026-12-10). With ``0 < group_layers < n_layers`` the fit is priced
    as ``ceil(n_layers / group_layers)`` group fits (each a separate task on one card, then a CPU merge):
    the PEAK is one group's (the largest group, at the given ``layers_to_target``, the deepest), and the TIME is the
    sum of the groups' (one card; with more cards the group tasks can run side by side).

    The previous model was ~14x low on the one run anyone has measured — it
    predicted 24 minutes for a fit that took nearly seven hours — and it modelled
    an algorithm the fitter does not use. Two structural facts it missed:

    * **The backward is CAPPED, not proportional.** `narrowed_chunk` shrinks the
      chunk so `chunk x seq_len x d_model x n_layers x 4` stays under
      `MAX_BACKWARD_BYTES`, so peak memory does NOT grow with layer count — only
      the per-layer accumulators do. Peak was modelled as `d_model^2 x 2 x
      n_layers`, which is 118 MB for the reference fit against 16.6 GB measured,
      because the resident weights were not in the model at all.
    * **Time grows with layer count** either way: when the cap binds, more layers
      mean a narrower chunk and proportionally more `autograd.grad` iterations;
      when it does not, each iteration backpropagates through more captured
      layers. Both are linear, so the estimate multiplies by `n_layers` once.

    This calls `narrowed_chunk` rather than restating it, so the estimate cannot
    drift from the fitter's chunking.
    """
    from ..ml.jlens_fitter import DEFAULT_CHUNK, MAX_BACKWARD_BYTES, fit_working_bytes, narrowed_chunk

    if 0 < group_layers < n_layers:
        sizes = [group_layers] * (n_layers // group_layers) + ([n_layers % group_layers] if n_layers % group_layers else [])
        shape = dict(d_model=d_model, n_positions=n_positions, n_prompts=n_prompts, weights_bytes=weights_bytes,
                     layers_to_target=layers_to_target, intermediate=intermediate, vocab=vocab, heads=heads)
        # Group i starts sum(sizes[:i]) layers deeper than the first, so its backward traverses that many fewer blocks.
        offsets = [sum(sizes[:i]) for i in range(len(sizes))]
        per_group = [_fit_estimate(n_layers=size, blocks_to_target=(max(1, blocks_to_target - off)
                                                                    if blocks_to_target > 0 else 0), **shape)
                     for size, off in zip(sizes, offsets)]
        largest = per_group[0]
        return CostEstimate(
            OperationClass.ARTIFACT_CONSTRUCTION,
            order_of_magnitude_seconds=sum(g.order_of_magnitude_seconds for g in per_group),
            order_of_magnitude_peak_bytes=largest.order_of_magnitude_peak_bytes,
            card_peak_bytes=largest.card_peak_bytes,
            host_peak_bytes=max(g.host_peak_bytes for g in per_group),
            basis=(
                f"LAYER GROUPS: {n_layers} layers as {len(sizes)} group fits of at most {group_layers} layers "
                f"({sizes}), each its own task, merged on the CPU (merge_jlens_parts). Peak is PER GROUP "
                f"(the largest group at the deepest target); time is the sum of the groups, as on one card (more "
                f"cards can run groups side by side). Per group: "
                + largest.basis
            ),
        )

    chunk = narrowed_chunk(DEFAULT_CHUNK, max(1, n_positions), d_model, n_layers)
    iterations_per_prompt = math.ceil(d_model / max(1, chunk))
    depth = depth_factor(blocks_to_target)
    seconds = (
        n_prompts * iterations_per_prompt * n_layers * _SECONDS_PER_ITERATION_PER_LAYER * depth
    )

    accumulators = _ACCUMULATOR_COPIES_PER_LAYER * d_model * d_model * 4 * n_layers
    # FR-050.30: the backward workspace is the fitter's own bound when the shape is known (the depth, the MLP width, the
    # vocabulary and the heads); otherwise the flat cap, and the basis says which.
    shaped = layers_to_target > 0 and intermediate > 0 and vocab > 0 and heads > 0
    workspace = (
        fit_working_bytes(d_model=d_model, intermediate=intermediate, layers_to_target=layers_to_target,
                          n_captured=n_layers, max_seq_len=max(1, n_positions), vocab=vocab, heads=heads)
        if shaped else MAX_BACKWARD_BYTES
    )
    card_peak = int(max(0, weights_bytes) + workspace)
    baseline = host_baseline_bytes()
    host_peak = int(accumulators + baseline)
    peak = card_peak + host_peak
    workspace_said = (
        f"the fitter's fit_working_bytes ({workspace / 1024 ** 3:.2f} GiB at {layers_to_target} layers to the target)"
        if shaped else f"the {MAX_BACKWARD_BYTES / 1024 ** 3:.0f} GiB backward cap (no shape given for fit_working_bytes)"
    )
    depth_said = (
        f" x depth factor {depth:.3f} ({blocks_to_target} blocks from the first fitted layer to the target x "
        f"{seconds_per_block():.4f}, fitted on {len(FIT_MEASUREMENTS)} measured fits)"
        if depth != 1.0 else " (depth factor 1.0: blocks_to_target not given)"
    )

    basis = (
        f"{n_prompts} prompts x {iterations_per_prompt} batched-backward iterations "
        f"(d_model/chunk, chunk={chunk} from the fitter's own narrowed_chunk) x "
        f"{n_layers} layers, at {_SECONDS_PER_ITERATION_PER_LAYER:.4f}s each{depth_said}, "
        f"calibrated on the measured gemma-4-12B fit. Peak = resident weights "
        f"({weights_bytes / 1024 ** 3:.2f} GiB as given) + {workspace_said} "
        f"on the CARD ({card_peak / 1024 ** 3:.2f} GiB), + {_ACCUMULATOR_COPIES_PER_LAYER} fp32 d_model^2 "
        f"accumulators per layer + the worker's measured baseline ({baseline / 1024 ** 3:.2f} GiB) on the HOST "
        f"({host_peak / 1024 ** 3:.2f} GiB; the fitter allocates the accumulators in host memory). Pass weights_bytes: omitted, the peak EXCLUDES the model, "
        f"which dominates it. Tolerance: within a factor of {FIT_TOLERANCE_FACTOR:g} either way."
    )
    return CostEstimate(
        OperationClass.ARTIFACT_CONSTRUCTION,
        order_of_magnitude_seconds=max(60.0, seconds),
        order_of_magnitude_peak_bytes=peak,
        basis=basis,
        card_peak_bytes=card_peak,
        host_peak_bytes=host_peak,
    )


def estimate_cost(
    operation: OperationClass,
    *,
    d_model: int,
    n_layers: int,
    n_positions: int = 1,
    n_prompts: int = 1,
    weights_bytes: int = 0,
    n_vocab: int = 0,
    k: int = 8,
    n_features: int = 0,
    layers_to_target: int = 0,
    intermediate: int = 0,
    heads: int = 0,
    group_layers: int = 0,
    blocks_to_target: int = 0,
    lens_type: Optional[str] = None,
) -> CostEstimate:
    """Estimate before committing (BR-028).

    ``lens_type`` (ENH-016 055, PD-055-2): ``"jacobian"`` prices a decomposition's atom norms (``V x d_model^2`` per
    layer, once), which dominate a few cells on a large vocabulary; ``"logit"``, ``"template"`` or None do not.

    An UNKNOWN operation class RAISES rather than returning a cheap default. A
    defaulted-cheap estimate is worse than none at all: it invites exactly the
    run it should have warned about, and an agent has no way to tell the
    difference between "cheap" and "unmeasured".
    """
    dtype_bytes = 4

    if operation is OperationClass.READOUT:
        cells = n_positions * n_layers
        return CostEstimate(
            operation,
            order_of_magnitude_seconds=max(1.0, cells / 200.0),
            order_of_magnitude_peak_bytes=n_positions * d_model * dtype_bytes,
            basis="positions x layers matvecs, plus the resident model",
        )

    if operation is OperationClass.ARTIFACT_CONSTRUCTION:
        return _fit_estimate(
            d_model=d_model,
            n_layers=n_layers,
            n_positions=n_positions,
            n_prompts=n_prompts,
            weights_bytes=weights_bytes,
            layers_to_target=layers_to_target,
            intermediate=intermediate,
            vocab=n_vocab,
            heads=heads,
            group_layers=group_layers,
            blocks_to_target=blocks_to_target,
        )

    if operation is OperationClass.INTERVENTION_RUN:
        # Doubled: every run executes against its control (BR-018).
        return CostEstimate(
            operation,
            order_of_magnitude_seconds=max(2.0, n_positions * n_layers / 100.0) * 2,
            order_of_magnitude_peak_bytes=n_positions * d_model * dtype_bytes * 2,
            basis="paired clean/intervened passes, doubled for the mandatory control",
        )

    if operation is OperationClass.TEMPLATE_LENS_BUILD:
        # One forward pass per context (phrases' and baseline's together, passed as
        # n_prompts) plus a d_model x d_model inverse per layer.
        passes = max(1, n_prompts)
        return CostEstimate(
            operation,
            order_of_magnitude_seconds=max(5.0, passes * max(1, n_positions) / 200.0)
            + n_layers * (d_model ** 3) / _CPU_FLOPS_PER_SECOND,
            order_of_magnitude_peak_bytes=weights_bytes
            + n_layers * (2 * d_model * d_model * 8 + passes * d_model * dtype_bytes),
            basis=(
                "one forward per context (n_prompts = phrase contexts + baseline contexts), "
                "plus a float64 d_model^2 covariance and its inverse per layer; plus the "
                "resident model (pass weights_bytes)"
            ),
        )

    if operation is OperationClass.ANNOTATION_SWEEP:
        if n_vocab <= 0 or n_features <= 0:
            raise ValueError(
                "an annotation-sweep estimate needs n_vocab and n_features: each feature "
                "is one projection over the whole vocabulary"
            )
        # One [n_vocab, d_model] matvec per feature, on CPU; plus loading W_U once.
        flops = n_features * 2.0 * n_vocab * d_model
        return CostEstimate(
            operation,
            order_of_magnitude_seconds=max(1.0, flops / _CPU_FLOPS_PER_SECOND),
            order_of_magnitude_peak_bytes=n_vocab * d_model * dtype_bytes
            + 2 * n_features * d_model * dtype_bytes,
            basis=(
                "one vocabulary projection per feature on CPU (no forward pass, no GPU); "
                "peak is W_U in fp32 plus the SAE's two surfaces"
            ),
        )

    if operation is OperationClass.DECOMPOSITION:
        if n_vocab <= 0:
            raise ValueError(
                "a decomposition estimate needs n_vocab: every pursuit iteration is a "
                "pass over the whole vocabulary, so the cost cannot be stated without it"
            )
        cells = max(1, n_positions) * max(1, n_layers)
        # Two pursuits per cell (the residual and its size-matched control, BR-009), up
        # to 4k iterations each, each iteration ~2 matvecs over [n_vocab, d_model].
        flops = cells * 2 * (4 * k) * 2 * (2.0 * n_vocab * d_model)
        jacobian = lens_type == "jacobian"
        # ENH-016 055 (PD-055-2): a Jacobian lens normalises its atoms first, one [n_vocab, d_model] @ [d_model,
        # d_model] product per layer. Said in the basis before 055 and never added; at V 256k, d 2304 it is ~68 s per
        # layer against ~7.5 s per cell.
        atom_flops = max(1, n_layers) * float(n_vocab) * d_model * d_model if jacobian else 0.0
        return CostEstimate(
            operation,
            order_of_magnitude_seconds=max(1.0, (flops + atom_flops) / _CPU_FLOPS_PER_SECOND),
            order_of_magnitude_peak_bytes=3 * n_vocab * dtype_bytes
            + n_positions * d_model * dtype_bytes,
            basis=(
                "cells x 2 (residual + its size-matched control) x up to 4k pursuit "
                "iterations x 2 vocabulary matvecs, on CPU; plus the resident model for "
                "the capture. "
                + ("INCLUDED: the Jacobian lens's atom norms, n_vocab x d_model^2 per layer, once"
                   if jacobian else
                   "A Jacobian lens (lens_type=jacobian) adds n_vocab x d_model^2 per layer once, for the atom "
                   "norms; not included here")
            ),
        )

    raise ValueError(
        f"no cost estimator for {operation!r}. Refusing to default: a "
        "cheap-looking estimate invites exactly the run it should warn about."
    )
