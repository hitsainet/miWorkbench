"""The replication measures (050 FR-050.24; FTDD TQ6 (a); FTASKS 5.3), written from the reference implementation.

Reference: `anthropics/jacobian-lens` at commit 581d398613e5602a5af361e1c34d3a92ea82ba8e (read 2026-12-09, recorded in
`0xcc/reviews/050_implementation_controls_2026-12-09.md` §P0 0.3). The repository ships prompts only
(`data/evaluations/README.md`: "Each {slug}.json is prompts only"); its formulas are stated in prose, per set:

* **Readout position.** One position per item, across all layers: the token before `target` for multihop,
  multilingual and order-ops; the last newline for poetry; the final prompt token for association and typo.
* **pass@k** (`data/evaluations/README.md`, every set's "Metric" paragraph): the mean over items of the fraction of the
  item's `intermediates` whose MIN-OVER-LAYERS lens rank is <= k. order-ops expands each intermediate to a synonym set
  and takes the min over its single-token synonyms (`intermediate_rank`).
* **Normalised pass@k AUC: miWorkbench's reading, not the reference's** (the reference defines no AUC): the area under
  pass@k against log k for k = 1..k_max, divided by the log axis's length, so it lies in [0, 1]; with k_max = 1 it is
  pass@1.
* **Ablation KL and coordinate-swap success are NOT computed over the six sets by the reference.** Its swap is an
  experiment (`data/experiments/README.md`, `probe-swap`: replace the intermediate's direction with `swap_to` across
  the band at every prompt position; success = the next token at the final position is `swap_answer`). Here:
  `ablation_kl` is KL(clean || ablated) of the next-token distribution at the readout position, reported as the excess
  over the size-matched control's KL (`excess_ablation_kl`); `swap_success_rate` is the share of swaps whose next token
  is the swap answer.

Ranks are 1-based (rank 1 = the top token), as `jlens_causal`'s rank helper answers. Pure functions on hand-made
inputs; the task (`workers/jlens_replication_tasks.py`) feeds them.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence

#: The default k_max of a run (`ReplicationRunRequest.k_max`).
DEFAULT_K_MAX = 100


def intermediate_rank(ranks_by_layer: Sequence[Sequence[int]]) -> int:
    """The rank of ONE intermediate: the min over layers, and over its synonyms when it has several (order-ops).

    `ranks_by_layer[s][l]` is synonym `s`'s rank at layer `l` (one synonym: a one-row list). A synonym the tokenizer
    splits is left out by the caller (single-token synonyms only)."""
    best = min((min(row) for row in ranks_by_layer if len(row)), default=None)
    if best is None:
        raise ValueError("an intermediate needs at least one single-token synonym with a rank at one layer")
    if best < 1:
        raise ValueError(f"ranks are 1-based; got {best}")
    return int(best)


def pass_at_k(item_ranks: Sequence[Sequence[int]], k: int) -> float:
    """pass@k over a set: the mean over items of the fraction of the item's intermediates whose rank is <= k.

    `item_ranks[i]` holds item `i`'s intermediates' ranks (`intermediate_rank` of each). An item with no intermediate
    is refused: it would divide by zero, and dropping it silently shrinks the set."""
    if k < 1:
        raise ValueError("k is at least 1")
    if not item_ranks:
        raise ValueError("pass@k needs at least one item")
    total = 0.0
    for i, ranks in enumerate(item_ranks):
        if not ranks:
            raise ValueError(f"item {i} has no intermediate")
        total += sum(1 for r in ranks if r <= k) / len(ranks)
    return total / len(item_ranks)


def pass_at_k_auc(item_ranks: Sequence[Sequence[int]], k_max: int = DEFAULT_K_MAX) -> float:
    """The normalised area under pass@k against log k, k = 1..k_max (trapezoids on ln k), in [0, 1]."""
    if k_max < 1:
        raise ValueError("k_max is at least 1")
    curve = [pass_at_k(item_ranks, k) for k in range(1, k_max + 1)]
    if k_max == 1:
        return curve[0]
    area = 0.0
    for k in range(1, k_max):
        width = math.log(k + 1) - math.log(k)
        area += width * (curve[k - 1] + curve[k]) / 2
    return area / math.log(k_max)


def _log_softmax(logits: Sequence[float]) -> List[float]:
    top = max(logits)
    log_total = top + math.log(sum(math.exp(x - top) for x in logits))
    return [x - log_total for x in logits]


def ablation_kl(clean_logits: Sequence[float], ablated_logits: Sequence[float]) -> float:
    """KL(clean || ablated) of the next-token distributions, in nats. Zero when the ablation changed nothing."""
    if len(clean_logits) != len(ablated_logits) or not clean_logits:
        raise ValueError("the two logit vectors must be non-empty and of one vocabulary size")
    p, q = _log_softmax(clean_logits), _log_softmax(ablated_logits)
    return max(0.0, sum(math.exp(lp) * (lp - lq) for lp, lq in zip(p, q)))


def excess_ablation_kl(clean_logits: Sequence[float], ablated_logits: Sequence[float],
                       control_logits: Iterable[Sequence[float]]) -> float:
    """The ablation's KL above the mean KL of its size-matched control ablations (`jlens_intervention.build_control`):
    an effect a random direction of the same size also has is not the lens's."""
    controls = [ablation_kl(clean_logits, c) for c in control_logits]
    if not controls:
        raise ValueError("an ablation KL is reported against its size-matched control; none was given")
    return ablation_kl(clean_logits, ablated_logits) - sum(controls) / len(controls)


def swap_success_rate(next_tokens: Sequence[int], swap_answers: Sequence[int]) -> Optional[float]:
    """The share of coordinate swaps whose next token at the final position is the swap answer; None with no swap
    (not measured, never zero)."""
    if len(next_tokens) != len(swap_answers):
        raise ValueError("one swap answer per swapped prompt")
    if not next_tokens:
        return None
    return sum(1 for got, want in zip(next_tokens, swap_answers) if got == want) / len(next_tokens)
