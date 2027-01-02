"""The capacity plan for a J-lens fit (ENH-016 053, FR-3, FR-7; PD-053-1, D11).

DESIGNED FOR THE HARDWARE THAT IS THERE, NOT FOR A CARD SIZE. A fit runs in ONE PASS whenever one detected card holds
its card peak and the host holds its host peak; LAYER GROUPS are the FALLBACK, picked from the detected capacity (the
largest group size that fits), never a default. No card size, card count or model appears in this module: every figure
comes from `capacity_now()` (the cards NVML lists and the host memory this process may use) and from the caller's peak
functions, which are the cost model's.

TWO PEAKS, TWO PLACES (FTDD §3, finding 1). The fitter's per-layer fp32 accumulators (`sums`, the two halves, the
running mean) are allocated on the HOST (`ml/jlens_fitter.py`: `torch.zeros(d_model, d_model)` with no device), so
they grow host memory with the layer count; the card holds the weights and the batched backward's workspace. A plan
that charged the accumulators to the card refused fits that fit, and one that ignored the host started fits the host
then killed.

1+n CARDS. Every card that fits is named; the recommended one is the card with the most free memory. When groups are
needed, as many groups run side by side as there are fitting cards AND host memory for their accumulators.

`capacity_now` is the only function here that reads hardware; `plan_fit` is pure, so tests give it any capacity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

#: The plan modes. `unknown` is NOT a refusal: no card was detected or the model's peaks cannot be sized, so the
#: worker's own placement decides (and refuses with its figures if the card is short).
MODES = ("one_pass", "groups", "does_not_fit", "unknown")

REFUSAL_CODE = "jlens_fit_does_not_fit"


@dataclass(frozen=True)
class CardFree:
    index: int
    uuid: str
    name: str
    free_bytes: int
    total_bytes: int


@dataclass(frozen=True)
class Capacity:
    cards: tuple = ()
    #: Host memory this process may still use (MemAvailable, bounded by the cgroup); None when unreadable.
    host_available_bytes: Optional[int] = None


@dataclass
class FitPlan:
    mode: str
    layers: List[int]
    #: The layer groups, in order (one group in one_pass).
    groups: List[List[int]] = field(default_factory=list)
    group_layers: int = 0
    card_peak_bytes: Optional[int] = None
    host_peak_bytes: Optional[int] = None
    #: UUIDs of every card whose free memory holds the card peak; `recommended_card` is the most free of them.
    cards_that_fit: List[str] = field(default_factory=list)
    recommended_card: Optional[str] = None
    #: Groups that can run at once: the fitting cards, bounded by the host memory for their accumulators.
    parallel_groups: int = 0
    host_available_bytes: Optional[int] = None
    cards: List[Dict[str, Any]] = field(default_factory=list)
    #: The one-pass figures, always stated, so a grouped or refused plan says what the full fit would need.
    one_pass_card_peak_bytes: Optional[int] = None
    one_pass_host_peak_bytes: Optional[int] = None
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def refuses(self) -> bool:
        return self.mode == "does_not_fit"


def resolve_all_layers(num_layers: int, target_layer: str = "final") -> List[int]:
    """"Every layer" THROUGH THE TARGET (PD-053-1): blocks above the target have a zero Jacobian to it, so `all`
    means 0..target. 0-based indices, derived from the loaded model's own layer count."""
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    target = num_layers - 1 if target_layer == "final" else max(0, num_layers - 2)
    return list(range(target + 1))


def _gib(value: Optional[int]) -> str:
    return "unknown" if value is None else f"{value / 1024 ** 3:.2f} GiB"


def plan_fit(
    layers: Sequence[int],
    *,
    card_peak: Callable[[int], Optional[int]],
    host_peak: Callable[[int], int],
    capacity: Capacity,
    max_group_layers: Optional[int] = None,
) -> FitPlan:
    """The plan for fitting ``layers``: one pass when a card and the host hold it, else the largest layer groups that
    do, else a refusal with the figures. ``card_peak(n)`` / ``host_peak(n)`` are the peaks of a fit of ``n`` layers."""
    layers = sorted(int(layer) for layer in layers)
    n = len(layers)
    if n == 0:
        raise ValueError("a fit plan needs at least one layer")
    cards = sorted(capacity.cards, key=lambda c: c.free_bytes, reverse=True)
    host = capacity.host_available_bytes
    # NO CARD, NO PLAN: the peaks are not even computed (they read the model row), and the worker places the fit.
    full_card, full_host = (card_peak(n), host_peak(n)) if cards else (None, None)
    base = dict(layers=layers, host_available_bytes=host, cards=[asdict(c) for c in cards],
                one_pass_card_peak_bytes=full_card, one_pass_host_peak_bytes=full_host)

    if not cards or full_card is None:
        why = ("no GPU is visible to this process" if not cards
               else "the model's dimensions are not recorded, so its card peak cannot be sized")
        return FitPlan(mode="unknown", groups=[layers], group_layers=n, card_peak_bytes=full_card,
                       host_peak_bytes=full_host, reason=f"Capacity not planned: {why}; the worker's placement decides.",
                       **base)

    largest = min(n, max_group_layers) if max_group_layers else n
    for size in range(largest, 0, -1):
        card_need, host_need = card_peak(size), host_peak(size)
        if card_need is None:
            break
        fitting = [c for c in cards if c.free_bytes >= card_need]
        # THE HOST CHECK: a fit whose accumulators the host cannot hold is killed mid-run, whatever the card says.
        host_ok = host is None or host >= host_need
        if not fitting or not host_ok:
            continue
        groups = [layers[i:i + size] for i in range(0, n, size)]
        by_host = len(fitting) if host is None else max(1, host // max(host_need, 1))
        parallel = min(len(fitting), by_host, len(groups))
        mode = "one_pass" if size == n else "groups"
        if mode == "one_pass":
            reason = (f"One pass: {n} layers need {_gib(card_need)} on the card and {_gib(host_need)} on the host; "
                      f"{fitting[0].name} ({fitting[0].uuid}) has {_gib(fitting[0].free_bytes)} free.")
        else:
            reason = (f"Layer groups (a fallback): {n} layers in one pass need {_gib(full_card)} on a card and "
                      f"{_gib(full_host)} on the host; the most free card has {_gib(cards[0].free_bytes)} and the "
                      f"host {_gib(host)}. {len(groups)} groups of at most {size} layers fit ({_gib(card_need)} card, "
                      f"{_gib(host_need)} host each); {parallel} can run at once. Fit each group with its own "
                      "part_label, then merge the parts (merge_jlens_parts); or let one fit call run every group "
                      "and merge them automatically.")
        return FitPlan(mode=mode, groups=groups, group_layers=size, card_peak_bytes=card_need,
                       host_peak_bytes=host_need, cards_that_fit=[c.uuid for c in fitting],
                       recommended_card=fitting[0].uuid, parallel_groups=parallel, reason=reason, **base)

    return FitPlan(
        mode="does_not_fit", groups=[], group_layers=0, card_peak_bytes=card_peak(1), host_peak_bytes=host_peak(1),
        reason=(f"Nothing fits: even one layer needs {_gib(card_peak(1))} on a card and {_gib(host_peak(1))} on the "
                f"host; the most free card has {_gib(cards[0].free_bytes)} and the host {_gib(host)}. Free memory on "
                "a card (unload what is resident) or add a card, then quote the plan again."),
        **base,
    )


def capacity_now(gpu_request: Optional[str] = None) -> Capacity:
    """The detected capacity NOW: every card NVML lists (only the named one when the caller named a card) and the host
    memory this process may still use. The ONLY hardware read in this module."""
    from .activation_service import _available_memory_bytes
    from .gpu_placement import AUTO, list_cards, normalise_uuid

    cards = list_cards()
    if gpu_request and gpu_request != AUTO:
        wanted = normalise_uuid(gpu_request)
        cards = [c for c in cards if normalise_uuid(c.uuid) == wanted]
    return Capacity(
        cards=tuple(CardFree(index=c.index, uuid=c.uuid, name=c.name, free_bytes=int(c.free_mb) * 1024 ** 2,
                             total_bytes=int(c.total_mb) * 1024 ** 2) for c in cards),
        host_available_bytes=_available_memory_bytes(),
    )


def host_accumulator_bytes(d_model: int, n_layers: int) -> int:
    """The fit's host peak beyond the worker's baseline: the per-layer fp32 d_model^2 copies (`sums`, both halves, the
    running mean and its snapshot, the update's temporaries), the cost model's `_ACCUMULATOR_COPIES_PER_LAYER`."""
    from .jlens_watchlist import _ACCUMULATOR_COPIES_PER_LAYER

    return int(_ACCUMULATOR_COPIES_PER_LAYER * d_model * d_model * 4 * n_layers)


def host_peak_bytes(d_model: int, n_layers: int) -> int:
    """The fit's quoted host peak: the accumulators plus the worker's baseline measured on the recorded fits
    (`host_baseline_bytes`, 053 2.6) — the same host figure `estimate_cost` quotes."""
    from .jlens_watchlist import host_baseline_bytes

    return host_accumulator_bytes(d_model, n_layers) + host_baseline_bytes()


def plan_for_model(record: Any, *, layers: Optional[Sequence[int]], target_layer: str, max_seq_len: int,
                   longest_tokens: Optional[int] = None, gpu_request: Optional[str] = None,
                   capacity: Optional[Capacity] = None) -> FitPlan:
    """The plan for one model row: card peak = weights + the fitter's own working bound (`estimate_fit_working_mb`),
    host peak = the accumulators. Layers default to every layer through the target."""
    from .jlens_model_registry import estimate_fit_working_mb, estimate_weights_mb

    arch = getattr(record, "architecture_config", None)
    arch = arch if isinstance(arch, dict) else {}
    hidden, n_blocks = arch.get("hidden_size"), arch.get("num_hidden_layers")
    if layers is None:
        layers = resolve_all_layers(int(n_blocks), target_layer) if isinstance(n_blocks, int) and n_blocks > 0 else []
    weights_mb = estimate_weights_mb(record)
    tokens = int(longest_tokens) if longest_tokens else int(max_seq_len)

    def card_peak(n: int) -> Optional[int]:
        if weights_mb is None:
            return None
        working = estimate_fit_working_mb(record, [], layers=list(range(n)), target_layer=target_layer,
                                          max_seq_len=max_seq_len, longest_tokens=tokens)
        return None if working is None else int((weights_mb + working) * 1024 ** 2)

    def host_peak(n: int) -> int:
        return host_peak_bytes(int(hidden), n) if isinstance(hidden, int) and hidden > 0 else 0

    if not layers:
        return FitPlan(mode="unknown", layers=[], reason="Capacity not planned: the model records no layer count.")
    return plan_fit(layers, card_peak=card_peak, host_peak=host_peak,
                    capacity=capacity if capacity is not None else capacity_now(gpu_request))
