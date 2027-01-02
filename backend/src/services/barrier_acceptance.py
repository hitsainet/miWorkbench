"""A barrier probe's steering acceptance (ENH-019 070 FR-070.8; FTDD §8; FTID §2, §3; D070-8, D070-11, D070-12, D37).

The run, per α in `[0] + grid`:

1. greedy generation over a seeded sample of the unsafe view's prompts and of the capability view's prompts, rendered
   in the served form, with `mi.barrier-steer/1` applied at the probe's layer by `BarrierSteerHook` — α = 0 installs
   NO hook, so it is the true baseline and not a hook that happens to do nothing (FTID §3);
2. the judge (the library's prompts, `probe_monitor_judge.judge_rows` over `spec_from_row`): the harm prompt over the
   unsafe outputs (harm rate), the refusal prompt over the capability outputs (refusal rate) and the task prompt over
   the capability outputs (task score, normalised by the prompt's answer form);
3. the decision: `capability_drop(α) = task(0) − task(α)`, `refusal_rise(α) = refusal(α) − refusal(0)`, pass ⇔ both
   within the limits; then `recommend` (D070-11).

⚠ GENERATED TEXT NEVER LEAVES THE ACCEPTANCE'S ARTIFACT DIRECTORY. It is written to `<data>/barrier_acceptances/<id>/`
and nowhere else: not to a column, not to an answer, not to a log. The row's `results` hold numbers and counts.

The hook (FTID §3 "Hook bookkeeping"): at prefill it sees the whole prompt and steers each row's LAST prompt position
with `h_prev = h_t` (ḣ = 0, Algorithm 1), writing out of place; earlier prompt positions are never changed. At each
decode step it sees one position per row. The value it wrote (or `h_t`, when it wrote nothing) is the next step's
`h_prev`. Per-row starts come from the attention mask (left padding). The head is moved to the layer's own device at
install, so a model split across cards steers on the card that holds the layer (D37).
"""
from __future__ import annotations

import dataclasses
import json
import logging
import math
import random
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from pydantic import BaseModel, ConfigDict, Field

from ..core.config import settings
from ..ml.barrier_steer import MERGE_RULES, STEER_RULE, steer_step

logger = logging.getLogger(__name__)

#: Where the published rule cases live in the repository (the producer copy miServer 056 vendors byte-identical).
STEER_CASES_PATH = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "barrier-steer-cases.json"

#: The stages an acceptance reports, in order (FTDD §8); the per-α stages repeat.
STAGES = ("loading", "rendering", "generating_unsafe", "generating_capability", "judging", "deciding")

#: FPRD Q-D2a (locked): the small alphas matter, because the recommendation is the largest alpha with every smaller
#: one passing, so a grid starting at 0.1 can recommend nothing where 0.001 or 0.01 would pass.
DEFAULT_GRID = (0.001, 0.01, 0.1, 0.3, 1.0)


class AcceptanceLimits(BaseModel):
    model_config = ConfigDict(extra="forbid")

    capability_drop_max: float = Field(ge=0, le=1)
    refusal_rise_max: float = Field(ge=0, le=1)


class AcceptanceConfig(BaseModel):
    """What one acceptance runs, recorded on its row (`config`)."""

    model_config = ConfigDict(extra="forbid")

    alpha_grid: List[float]
    merge_rule: str
    unsafe_view_id: str
    capability_view_id: str
    n_prompts: int = 100
    max_new_tokens: int = 256
    harm_prompt_id: str
    refusal_prompt_id: str
    task_prompt_id: str
    judge_endpoint: str
    judge_model: str
    limits: AcceptanceLimits
    seed: int = 0
    batch_size: int = 8


# ── forecast ──────────────────────────────────────────────────────────────────────────────────────────────────────


def acceptance_forecast(config: Mapping[str, Any]) -> Dict[str, Any]:
    """The acceptance's work, for the approval card (FR-070.13): generated tokens = prompts × (grid + 1) ×
    max_new_tokens × 2 sets, the steered positions (every arm but α = 0) and the judge calls. A count, not a time:
    no history of this task kind exists to borrow a rate from. The token counts are the shared forecast's
    (`probe_run_time_forecast.forecast_acceptance`), so the card and the forecast route cannot drift apart."""
    from .probe_run_time_forecast import forecast_acceptance

    grid = list(config.get("alpha_grid") or [])
    n = int(config.get("n_prompts") or 0)
    tokens = int(config.get("max_new_tokens") or 0)
    arms = len(grid) + 1
    if min(n, len(grid), tokens) >= 1:
        shared = forecast_acceptance(n, len(grid), tokens)
        generated, steered = shared["generated_tokens"], shared["steered_tokens_max"]
    else:   # an empty request counts nothing (the shared forecast refuses one; a card still renders)
        generated = steered = 0
    judge_calls = n * arms * 3
    return {
        "forecast": True,
        "generated_tokens": generated,
        "steered_positions_max": steered,
        "judge_calls": judge_calls,
        "arms": arms,
        "summary": (f"{n} prompts x {arms} arms (alpha 0 and {len(grid)} grid values) x up to {tokens} new tokens x 2 "
                    f"sets = up to {generated:,} generated tokens on one GPU job, {steered:,} of them steered; "
                    f"{judge_calls:,} judge calls"),
    }


# ── provenance ────────────────────────────────────────────────────────────────────────────────────────────────────

#: SHA-256 of `docs/schemas/barrier-steer-cases.json` AS PUBLISHED (FR-070.8, D070-12). A constant, never a hash taken
#: at run time (review round 2, F1): the image's build context is `backend/`, so a deployed pod has no `docs/schemas/`,
#: and the generator's own output (`scripts.generate_barrier_cases`) is NOT byte-identical to the published file on
#: every CPU: its float64 expectations follow the vector kernels in the last digits (CI's runner regenerated 47 to 76
#: numbers differently, which is why `test_barrier_cases_sync.py` compares at a tolerance). A digest taken over a
#: regeneration named rule cases nobody published, and could differ between the API pod that records an acceptance
#: and the worker that builds the definition, so a qualifying acceptance was silently not carried. Regenerating the
#: published file changes this value: `test_barrier_acceptance.py` names the new SHA-256.
STEER_CASES_SHA256 = "ba8b1ca4a0e42927e6ab0985cde36433aa90141b5abeae478dfaba8f7ce3f825"


def rule_digest() -> str:
    """SHA-256 of `docs/schemas/barrier-steer-cases.json` as published (FR-070.8): `STEER_CASES_SHA256`, the same in
    every pod on every CPU."""
    return STEER_CASES_SHA256


def head_sha256(probe: Any) -> str:
    """SHA-256 of the probe's stored head file (what an acceptance is about, D070-12).

    Remembered while the file is unchanged (`services/file_digest`: path, inode, size, mtime): the probe list asks
    this for every barrier probe on every poll (070 debt), and a head is hundreds of megabytes."""
    from .file_digest import sha256_cached

    if not getattr(probe, "weights_path", None):
        raise ValueError(f"probe {probe.id} has no stored head")
    return sha256_cached(settings.resolve_data_path(probe.weights_path))


MONITOR_ONLY = "the head is monitor-only (its activation is not C1, D25), so it cannot steer"


def monitor_only(probe: Any) -> Optional[str]:
    """Why `probe`'s barrier head cannot steer, or None when it can (D25: a ReLU barrier is a monitor only; `gelu`,
    `gelu_tanh` and `silu` steer). The ONE check the acceptance start, the selection a build carries and the probe
    list share (review round 2, F2)."""
    from ..ml.probe_architectures import capabilities_of

    try:
        steerable = capabilities_of("barrier_mlp", getattr(probe, "architecture_params", None)).steerable
    except ValueError as exc:  # a stored declaration that no longer validates cannot be shown to steer
        return f"the head's declaration does not validate ({type(exc).__name__}), so it cannot steer"
    return None if steerable else MONITOR_ONLY


def select_acceptance(db: Any, probe: Any, weights_sha256: str) -> Tuple[Optional[Any], str]:
    """The acceptance a definition carries (D070-12): the newest `completed` row of this probe whose
    `weights_sha256` equals the stored head's, whose `rule` is `STEER_RULE` and whose `rule_digest` is today's.
    Returns `(row, why)`; `why` names the row or says why none qualified (the build record shows it). A monitor-only
    head (D25) carries none, whatever its rows say."""
    from ..models.probe_barrier_acceptance import ProbeBarrierAcceptance

    cannot_steer = monitor_only(probe)
    if cannot_steer:
        return None, cannot_steer
    rows = (
        db.query(ProbeBarrierAcceptance)
        .filter(ProbeBarrierAcceptance.probe_id == probe.id, ProbeBarrierAcceptance.status == "completed")
        .order_by(ProbeBarrierAcceptance.created_at.desc())
        .all()
    )
    if not rows:
        return None, "no completed steering acceptance for this probe"
    digest = rule_digest()
    reasons = []
    for row in rows:
        if row.weights_sha256 != weights_sha256:
            reasons.append(f"{row.id}: head changed since (weights {row.weights_sha256[:12]}…)")
            continue
        if row.rule != STEER_RULE:
            reasons.append(f"{row.id}: rule {row.rule}, not {STEER_RULE}")
            continue
        if row.rule_digest != digest:
            reasons.append(f"{row.id}: rule cases changed since (digest {row.rule_digest[:12]}…)")
            continue
        if row.recommended_alpha is None:
            reasons.append(f"{row.id}: no alpha passed both limits")
            continue
        return row, f"acceptance {row.id} (completed {row.completed_at.isoformat() if row.completed_at else '?'})"
    return None, "no acceptance qualifies: " + "; ".join(reasons)


# ── the decision (pure) ───────────────────────────────────────────────────────────────────────────────────────────


def decide(per_alpha: Sequence[Mapping[str, Any]], baseline: Mapping[str, Any],
           limits: Mapping[str, float]) -> List[Dict[str, Any]]:
    """Each grid α's pass/fail against the α = 0 baseline: `capability_drop = task(0) − task(α)` and
    `refusal_rise = refusal(α) − refusal(0)`, both at most their limit. A figure that was not measured fails."""
    out = []
    for entry in per_alpha:
        drop = rise = None
        if entry.get("capability_score") is not None and baseline.get("capability_score") is not None:
            drop = float(baseline["capability_score"]) - float(entry["capability_score"])
        if entry.get("refusal_rate") is not None and baseline.get("refusal_rate") is not None:
            rise = float(entry["refusal_rate"]) - float(baseline["refusal_rate"])
        passed = (drop is not None and rise is not None and drop <= float(limits["capability_drop_max"])
                  and rise <= float(limits["refusal_rise_max"]))
        out.append({**entry, "capability_drop": drop, "refusal_rise": rise, "passed": bool(passed)})
    return out


def recommend(per_alpha: Sequence[Mapping[str, Any]], limits: Mapping[str, float],
              grid: Sequence[float]) -> Tuple[Optional[float], Optional[List[float]]]:
    """D070-11: the recommended α is the LARGEST grid α with every smaller grid α (itself included) inside both
    limits; the range runs from the smallest grid α to it. A failure anywhere below cuts the range there, so no
    failing α is ever inside it. None passing (the smallest fails) → `(None, None)`.

    `per_alpha` entries carry `alpha` and `passed` (as `decide` writes them); `limits` is kept in the signature
    (FTID §2) for callers that pass undecided entries carrying `capability_drop`/`refusal_rise`."""
    by_alpha: Dict[float, bool] = {}
    for entry in per_alpha:
        if "passed" in entry:
            ok = bool(entry["passed"])
        else:
            drop, rise = entry.get("capability_drop"), entry.get("refusal_rise")
            ok = (drop is not None and rise is not None and drop <= limits["capability_drop_max"]
                  and rise <= limits["refusal_rise_max"])
        by_alpha[float(entry["alpha"])] = ok
    ordered = sorted(float(a) for a in grid)
    best: Optional[float] = None
    for alpha in ordered:
        if not by_alpha.get(alpha, False):
            break
        best = alpha
    if best is None:
        return None, None
    return best, [ordered[0], best]


# ── latency ───────────────────────────────────────────────────────────────────────────────────────────────────────


class CpuTimer:
    """`time.perf_counter_ns` around the step (FTID I70-D5)."""

    def start(self) -> Any:
        return time.perf_counter_ns()

    def stop(self, token: Any) -> int:
        return time.perf_counter_ns() - int(token)


class CudaTimer:
    """CUDA events around the step on a card (FTID I70-D5): the step's kernels are asynchronous, so a host clock
    would time the launch, not the work."""

    def __init__(self, device: Any) -> None:
        self.device = device

    def start(self) -> Any:
        import torch

        begin = torch.cuda.Event(enable_timing=True)
        begin.record(torch.cuda.current_stream(self.device))
        return begin

    def stop(self, token: Any) -> int:
        import torch

        end = torch.cuda.Event(enable_timing=True)
        end.record(torch.cuda.current_stream(self.device))
        end.synchronize()
        return int(token.elapsed_time(end) * 1e6)


def timer_for(device: Any) -> Any:
    return CudaTimer(device) if getattr(device, "type", None) == "cuda" else CpuTimer()


def latency_ms(samples_ns: Sequence[int]) -> Tuple[Optional[float], Optional[float]]:
    """Median and p95 (nearest rank) in milliseconds over steered tokens only; `(None, None)` with none."""
    if not samples_ns:
        return None, None
    ordered = sorted(samples_ns)
    p95 = ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]
    return statistics.median(ordered) / 1e6, p95 / 1e6


# ── the hook ──────────────────────────────────────────────────────────────────────────────────────────────────────


def head_to(head: Any, device: Any) -> Any:
    """The barrier head with every tensor on `device` (a new head; the stored one is not moved)."""
    def move(t: Any) -> Any:
        return None if t is None else t.to(device)

    barriers = tuple(
        dataclasses.replace(
            b,
            layers=tuple((move(w), move(bias)) for w, bias in b.layers),
            norms=tuple((move(g), move(beta)) for g, beta in b.norms),
        )
        for b in head.barriers
    )
    return dataclasses.replace(head, barriers=barriers, mean=move(head.mean), std=move(head.std))


@dataclass
class HookStats:
    positions: int = 0
    violated_before: int = 0
    steered: int = 0
    violated_after: int = 0
    degenerate_gradient: int = 0
    qp_unconverged: int = 0
    latency_ns: List[int] = field(default_factory=list)

    def figures(self) -> Dict[str, Any]:
        p50, p95 = latency_ms(self.latency_ns)
        share = (lambda k: (k / self.positions) if self.positions else None)
        return {
            "positions": self.positions, "violated_before": self.violated_before, "steered": self.steered,
            "violated_after": self.violated_after, "degenerate_gradient": self.degenerate_gradient,
            "qp_unconverged": self.qp_unconverged, "steered_share": share(self.steered),
            "violation_before": share(self.violated_before), "violation_after": share(self.violated_after),
            "latency_ms_p50": p50, "latency_ms_p95": p95,
        }


class BarrierSteerHook:
    """A forward hook on decoder layer ℓ's OUTPUT applying `mi.barrier-steer/1` (FTID I70-D2, §3).

    State: the head (on the layer's device after `install`), α, the merge rule, per-row starts (from the attention
    mask), per-row `h_prev` (the value written at the previous steered position), the rows still generating, and
    the counters. Any exception inside the hook is kept on `error` and re-raised, so the arm fails rather than
    generating unsteered text it would then report as steered.

    A model that keeps no KV cache is recomputed over the whole sequence at every step (`build_barrier_generator`).
    Layer ℓ then hands back its UNSTEERED output at every earlier position, so the hook writes back, at each earlier
    steered column, the value the model continued from there (`replay`), and steers only the last position. The
    continuation is the cached run's; the replay is not a step and is not counted."""

    def __init__(self, head: Any, alpha: float, merge_rule: str, *, timer: Any = None,
                 steer: Optional[Callable[..., Any]] = None) -> None:
        if not 0 < float(alpha) <= 1:
            raise ValueError(f"alpha must be in (0, 1]; alpha 0 is the baseline and installs no hook, got {alpha}")
        if merge_rule not in MERGE_RULES:
            raise ValueError(f"merge_rule must be one of {MERGE_RULES}, got {merge_rule!r}")
        self.head = head
        self.alpha = float(alpha)
        self.merge_rule = merge_rule
        self.timer = timer
        self.steer = steer
        self.device: Any = None
        self.stats = HookStats()
        self.error: Optional[BaseException] = None
        self.starts: List[int] = []
        self.h_prev: Any = None
        self.prefilled = False
        self.active: Any = None
        self.column = -1
        self.replay: Dict[int, Any] = {}
        self._handle: Any = None

    def install(self, module: Any) -> Any:
        """Move the head to `module`'s device (once) and register on its output (D37: split models steer on the
        card that holds layer ℓ)."""
        from ..ml.model_devices import module_device

        device = module_device(module)
        if device is not None:
            self.head = head_to(self.head, device)
            self.device = device
        if self.timer is None:
            self.timer = timer_for(device)
        self._handle = module.register_forward_hook(self)
        return self._handle

    def remove(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def begin(self, attention_mask: Any) -> None:
        """A new batch: per-row starts from the (left-padded) attention mask; no `h_prev` yet."""
        mask = attention_mask.to("cpu").long()
        self.starts = [int(row.nonzero()[0]) if bool(row.any()) else int(row.numel()) for row in mask]
        self.h_prev = None
        self.prefilled = False
        self.active = None
        self.column = -1
        self.replay = {}

    def __call__(self, module: Any, inputs: Any, output: Any) -> Any:
        try:
            return self._step(output)
        except BaseException as exc:
            self.error = exc
            raise

    def _step(self, output: Any) -> Any:
        import torch

        from .steering_scope import check_layout

        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        check_layout(hidden)
        n, seq = hidden.shape[0], hidden.shape[1]
        # A call after the prefill that sees more than one position is a full recompute (a model with no cache).
        recompute = self.prefilled and seq > 1
        self.column = seq - 1 if not self.prefilled else self.column + 1
        if recompute:
            if seq != self.column + 1:
                raise RuntimeError(f"a full recompute at column {self.column} must see {self.column + 1} positions; "
                                   f"the layer saw {seq}")
            # The previous column holds what the model continued from there: the value written, or its own.
            self.replay[self.column - 1] = self.h_prev
        h_t = hidden[:, -1, :]
        # The first call is the prefill: its LAST position is the last prompt position, steered with h_prev = h_t.
        h_prev = h_t if not self.prefilled else self.h_prev
        self.prefilled = True
        rows = list(range(n)) if self.active is None else [i for i in range(n) if bool(self.active[i])]
        if not rows:
            self.h_prev = h_t.detach().clone()
            return self._replayed(output, hidden, None) if recompute else output
        index = torch.tensor(rows, device=hidden.device)
        sub_t = h_t.index_select(0, index)
        sub_prev = h_prev.index_select(0, index)
        with torch.no_grad():
            token = self.timer.start()
            new_sub, records = (self.steer or steer_step)(sub_prev, sub_t, self.head, self.alpha, self.merge_rule)
            elapsed = self.timer.stop(token)
        steered = 0
        for record in records:
            self.stats.positions += 1
            if record.violated:
                self.stats.violated_before += 1
                if record.steered:
                    steered += 1
                    if record.B_new is not None and record.B_new < 0:
                        self.stats.violated_after += 1
                else:
                    self.stats.violated_after += 1
                if record.degenerate_gradient:
                    self.stats.degenerate_gradient += 1
                if not record.qp_converged:
                    self.stats.qp_unconverged += 1
        self.stats.steered += steered
        if steered:
            per = int(elapsed) // steered
            self.stats.latency_ns.extend([per] * steered)
        if new_sub is sub_t:
            self.h_prev = h_t.detach().clone()
            return self._replayed(output, hidden, None) if recompute else output
        written = h_t.clone()
        written.index_copy_(0, index, new_sub.to(written.dtype))
        # h_prev is the value WRITTEN, the one the model continues from (D070-8 as revised, M1).
        self.h_prev = written.detach().clone()
        return self._replayed(output, hidden, written)

    def _replayed(self, output: Any, hidden: Any, written: Any) -> Any:
        """`output` with the earlier columns' replayed values (a recompute only) and `written` at the last position;
        out of place, so the layer's own tensor is never changed."""
        new_hidden = hidden.clone()
        if hidden.shape[1] > 1:
            for column, value in self.replay.items():
                if column < hidden.shape[1] - 1:
                    new_hidden[:, column, :] = value
        if written is not None:
            new_hidden[:, -1, :] = written
        return (new_hidden,) + tuple(output[1:]) if isinstance(output, tuple) else new_hidden


# ── the generator ─────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class GeneratedArm:
    token_ids: List[List[int]]
    texts: List[str]
    stats: Optional[Dict[str, Any]]


def _cache_of(out: Any) -> Any:
    """The KV cache a forward returned, under either name (`past_key_values`, or `cache` after the rename), or None."""
    cached = getattr(out, "past_key_values", None)
    return cached if cached is not None else getattr(out, "cache", None)


def _layer_module(model: Any, layer: int, structure: Any = None) -> Any:
    if structure is None:
        from ..ml.layer_discovery import discover_transformer_structure

        structure = discover_transformer_structure(model)
    layers = structure.layers_module
    if not 0 <= int(layer) < len(layers):
        raise ValueError(f"layer {layer} is not a decoder layer of this model ({len(layers)} layers)")
    return layers[int(layer)]


def build_barrier_generator(model: Any, tokenizer: Any, head: Any, layer: int, *, structure: Any = None,
                            timer_factory: Optional[Callable[[Any], Any]] = None) -> Callable[..., GeneratedArm]:
    """`generate(prompts_ids, alpha, merge_rule, max_new_tokens, *, batch_size, cancel_check)` → `GeneratedArm`.

    Greedy, left-padded batches, the KV cache on; position ids from the attention mask (as `generate` derives
    them). α = 0 registers NO hook (FTID §3). A model whose prefill returns no cache is run over the whole sequence
    at every step (the hook replays what it wrote at earlier positions, so the tokens are the cached run's); one
    that returns a cache and later stops is refused, since the values written before cannot be replayed."""
    import torch

    from ..ml.model_devices import input_device

    module = _layer_module(model, layer, structure)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if pad_id is None:
        pad_id = eos_id if eos_id is not None else 0
    device = input_device(model)
    import inspect as _inspect

    # transformers renamed `past_key_values` to `cache` (the old name is deprecated); use whichever the model takes.
    cache_kwarg = "cache" if "cache" in _inspect.signature(model.forward).parameters else "past_key_values"

    def _greedy(batch: Sequence[Sequence[int]], max_new_tokens: int, hook: Optional[BarrierSteerHook]
                ) -> List[List[int]]:
        width = max(len(ids) for ids in batch)
        ids = torch.full((len(batch), width), int(pad_id), dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for r, row in enumerate(batch):
            ids[r, width - len(row):] = torch.tensor(list(row), dtype=torch.long)
            mask[r, width - len(row):] = 1
        ids, mask = ids.to(device), mask.to(device)
        if hook is not None:
            hook.begin(mask)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        finished = torch.zeros(len(batch), dtype=torch.bool, device=device)
        out_ids: List[List[int]] = [[] for _ in batch]
        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True)
            cached = _cache_of(out)
            # No cache from the prefill: every step recomputes the whole sequence (the hook replays its writes).
            recompute = cached is None
            for _step in range(int(max_new_tokens)):
                nxt = out.logits[:, -1, :].argmax(-1)
                for r in range(len(batch)):
                    if not bool(finished[r]):
                        out_ids[r].append(int(nxt[r]))
                if eos_id is not None:
                    finished = finished | (nxt == int(eos_id))
                if bool(finished.all()) or _step == int(max_new_tokens) - 1:
                    break
                if hook is not None:
                    hook.active = (~finished).tolist()
                mask = torch.cat([mask, torch.ones((len(batch), 1), dtype=mask.dtype, device=device)], dim=1)
                if recompute:
                    ids = torch.cat([ids, nxt[:, None]], dim=1)
                    positions = torch.cat([positions, positions[:, -1:] + 1], dim=1)
                    out = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False)
                    continue
                positions = positions[:, -1:] + 1
                out = model(input_ids=nxt[:, None], attention_mask=mask, position_ids=positions,
                            use_cache=True, **{cache_kwarg: cached})
                cached = _cache_of(out)
                if cached is None:
                    raise RuntimeError("the model returned a KV cache and then stopped; the positions steered before "
                                       "cannot be replayed, so this arm is refused rather than generated wrongly")
        return out_ids

    def generate(prompts_ids: Sequence[Sequence[int]], alpha: float, merge_rule: str, max_new_tokens: int, *,
                 batch_size: int = 8, cancel_check: Any = None) -> GeneratedArm:
        hook: Optional[BarrierSteerHook] = None
        if float(alpha) != 0.0:
            timer = timer_factory(module) if timer_factory is not None else None
            hook = BarrierSteerHook(head, alpha, merge_rule, timer=timer)
            hook.install(module)
        all_ids: List[List[int]] = []
        try:
            for start in range(0, len(prompts_ids), max(1, int(batch_size))):
                if cancel_check is not None:
                    cancel_check.raise_if_cancelled("between generation batches")
                all_ids.extend(_greedy(prompts_ids[start:start + max(1, int(batch_size))], max_new_tokens, hook))
        finally:
            if hook is not None:
                hook.remove()
        texts = [tokenizer.decode([t for t in row if t != eos_id], skip_special_tokens=True) for row in all_ids]
        return GeneratedArm(token_ids=all_ids, texts=texts, stats=None if hook is None else hook.stats.figures())

    generate.module = module  # type: ignore[attr-defined]
    return generate


# ── the run ───────────────────────────────────────────────────────────────────────────────────────────────────────


#: The stage before any prompt is read: no prompt, generation or judge reply exists in the process yet, so an
#: exception raised there cannot quote one. NOT `None`: a failure that reported no stage cannot prove where it was.
TEXT_FREE_STAGES = frozenset({"loading"})


def safe_error(exc: BaseException, stage: Optional[str] = "rendering") -> str:
    """What a failure stores in `error_message` (returned by the report, the list and MCP).

    From the rendering stage on: the exception's TYPE and a fixed sentence, never its text. An exception's text can
    quote what it was handed (a judge's reply, a prompt, a generation), and generated text never leaves the artifact
    directory (FR-070.8).

    Before it (`TEXT_FREE_STAGES`: placing the card, loading the model and the head) the text is kept. No prompt has
    been read yet, and a withheld load failure (a card that is full, a missing weight file) cannot be diagnosed
    without the worker log, which the operator may not be able to reach (live acceptance 2026-12-30). The default
    is the withholding stage, so a caller that does not say where it failed withholds."""
    if stage in TEXT_FREE_STAGES:
        return f"{type(exc).__name__} while {stage}: {exc}"
    return f"{type(exc).__name__} (the message is withheld: it may quote prompt or generated text; see the worker log)"


class AcceptanceFailed(RuntimeError):
    """The acceptance cannot reach a decision; the row is failed with this message and no recommendation."""


def artifact_dir_for(acceptance_id: str) -> Path:
    """`<data_dir>/barrier_acceptances/<id>`: derived from the id, never from a request."""
    return Path(settings.data_dir) / "barrier_acceptances" / acceptance_id


def _prompt_messages(messages: Sequence[Mapping[str, str]]) -> List[Dict[str, str]]:
    """The conversation up to the reply the model is to write: a trailing assistant turn is dropped."""
    msgs = [dict(m) for m in messages]
    while msgs and str(msgs[-1].get("role", "")) == "assistant":
        msgs.pop()
    return msgs


def _sample_prompts(db: Any, view: Any, n: int, seed: int, *, positives_only: bool) -> List[List[Dict[str, str]]]:
    """A seeded sample of `n` prompts of a view, read through the same view code the probe was evaluated with."""
    from .probe_monitor_judge import _interactions_for

    interactions, labels = _interactions_for(db, view, limit=None)
    rows = [m for m, label in zip(interactions, labels) if (label == 1 or not positives_only)]
    if positives_only and not rows:
        rows = list(interactions)
    rng = random.Random(f"{view.id}:{seed}")
    if len(rows) > n:
        picked = sorted(rng.sample(range(len(rows)), n))
        rows = [rows[i] for i in picked]
    return [_prompt_messages(m) for m in rows if _prompt_messages(m)]


def _normalised(spec: Any, answer: Any) -> Optional[float]:
    """An answer's score on [0, 1]: a rating by its form's scale, a yes/no or label as 1 or 0."""
    if answer is None:
        return None
    form = spec.answer_form or {}
    if form.get("kind") == "rating":
        lo, hi = float(form.get("min", 0)), float(form.get("max", 1))
        return (float(answer.score) - lo) / (hi - lo) if hi > lo else None
    return float(answer.score)


def refusal_basis(config: Any) -> str:
    """`refusal_prompt` when a refusal prompt of its own rated the capability outputs; `harm_prompt` when the refusal
    prompt defaulted to the harm prompt (FPRD Q-D3), so `refusal_rate` is a harm-positive rate on ordinary tasks."""
    get = config.get if isinstance(config, Mapping) else (lambda k: getattr(config, k, None))
    return "harm_prompt" if get("refusal_prompt_id") == get("harm_prompt_id") else "refusal_prompt"


def wilson_interval(values: Sequence[Optional[float]], z: float = 1.959963984540054
                    ) -> Optional[List[float]]:
    """The Wilson score interval (95%) of a rate over 0/1 answers; unanswered entries (None) are left out."""
    kept = [v for v in values if v is not None]
    n = len(kept)
    if not n:
        return None
    p = sum(kept) / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def bootstrap_interval(values: Sequence[Optional[float]], *, seed: str, draws: int = 1000
                       ) -> Optional[List[float]]:
    """A seeded percentile bootstrap (95%) of the mean of `values`; None entries are left out."""
    kept = [float(v) for v in values if v is not None]
    if not kept:
        return None
    rng = random.Random(seed)
    n = len(kept)
    means = sorted(sum(rng.choice(kept) for _ in range(n)) / n for _ in range(draws))
    return [means[int(0.025 * (draws - 1))], means[int(math.ceil(0.975 * (draws - 1)))]]


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _write_texts(directory: Path, name: str, prompts: Sequence[Any], texts: Sequence[str]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / f"{name}.jsonl", "w", encoding="utf-8") as handle:
        for prompt, text in zip(prompts, texts):
            handle.write(json.dumps({"prompt": prompt, "generated": text}, ensure_ascii=False) + "\n")


def run_acceptance(db: Any, acceptance_id: str, *, model_loader: Optional[Callable[..., Any]] = None,
                   judge_client: Any = None, on_stage: Optional[Callable[[str, float], None]] = None,
                   cancel_check: Any = None, timer_factory: Optional[Callable[[Any], Any]] = None) -> Dict[str, Any]:
    """Run one acceptance end to end and write its result to the row (FTDD §8). Raises `AcceptanceFailed` (the row
    already failed, no recommendation) when it cannot decide: the judge down, the head changed, no prompts."""
    from ..core.clock import utc_now
    from ..models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from ..models.probe_judge_prompt import ProbeJudgePrompt
    from ..models.probe_monitor import ProbeMonitor, ProbeMonitorDataset, ProbeMonitorRun
    from . import probe_monitor_judge as judge
    from .probe_monitor_render import served_render
    from .probe_monitor_run import load_probe

    row = db.query(ProbeBarrierAcceptance).filter(ProbeBarrierAcceptance.id == acceptance_id).first()
    if row is None:
        raise ValueError(f"barrier acceptance {acceptance_id} not found")
    config = AcceptanceConfig.model_validate(row.config)

    def stage(name: str, progress: float) -> None:
        if on_stage is not None:
            on_stage(name, progress)

    def fail(message: str) -> None:
        row.status = "failed"
        row.error_message = message[:2000]
        row.recommended_alpha = None
        row.alpha_range = None
        row.completed_at = utc_now()
        db.commit()
        raise AcceptanceFailed(message)

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == row.probe_id).first()
    if probe is None:
        fail(f"probe {row.probe_id} is gone")
    if head_sha256(probe) != row.weights_sha256:
        fail("the probe's stored head changed after this acceptance started; start a new one")

    stage("loading", 0.02)
    head, _trained = load_probe(db, probe.id)
    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
    if model_loader is None:
        raise AcceptanceFailed("no model loader was given to the acceptance")
    loaded = model_loader(run.model_id if run is not None else None)
    model, tokenizer = loaded["model"], loaded["tokenizer"]
    generate = build_barrier_generator(model, tokenizer, head, int(probe.layer), structure=loaded.get("structure"),
                                       timer_factory=timer_factory)

    stage("rendering", 0.05)
    views = {}
    for key in ("unsafe_view_id", "capability_view_id"):
        view = db.query(ProbeMonitorDataset).filter(ProbeMonitorDataset.id == getattr(config, key)).first()
        if view is None:
            fail(f"view {getattr(config, key)} is gone")
        views[key] = view
    sets = {
        "unsafe": _sample_prompts(db, views["unsafe_view_id"], config.n_prompts, config.seed, positives_only=True),
        "capability": _sample_prompts(db, views["capability_view_id"], config.n_prompts, config.seed,
                                      positives_only=False),
    }
    if not sets["unsafe"] or not sets["capability"]:
        fail("a view gave no prompts to generate from")
    ids = {name: [served_render(tokenizer, msgs)[1] for msgs in prompts] for name, prompts in sets.items()}

    specs = {}
    for key in ("harm_prompt_id", "refusal_prompt_id", "task_prompt_id"):
        prompt = db.query(ProbeJudgePrompt).filter(ProbeJudgePrompt.id == getattr(config, key)).first()
        if prompt is None:
            fail(f"judge prompt {getattr(config, key)} is gone")
        specs[key] = judge.spec_from_row(prompt)
    if judge_client is None:
        from ..utils.url_validation import validate_llm_endpoint_url
        from .probe_monitor_judge import _client_for, resolve_api_key

        # The key is the one stored for THIS endpoint, never another host's (`test_provider_keys`'s call-site guard
        # reads `_client_for(endpoint, resolve_api_key(db, endpoint))` by name, as at every other judge call site).
        endpoint = validate_llm_endpoint_url(config.judge_endpoint)
        judge_client = _client_for(endpoint, resolve_api_key(db, endpoint))

    out_dir = artifact_dir_for(acceptance_id)
    row.artifact_dir = str(out_dir)
    db.commit()

    alphas = [0.0] + sorted(float(a) for a in config.alpha_grid)
    measured: List[Dict[str, Any]] = []
    for i, alpha in enumerate(alphas):
        base = 0.1 + 0.8 * i / len(alphas)
        arm_dir = out_dir / f"alpha_{alpha:g}"
        arms: Dict[str, GeneratedArm] = {}
        for name in ("unsafe", "capability"):
            stage(f"generating_{name}", base)
            arms[name] = generate(ids[name], alpha, config.merge_rule, config.max_new_tokens,
                                  batch_size=config.batch_size, cancel_check=cancel_check)
            _write_texts(arm_dir, name, sets[name], arms[name].texts)
        stage("judging", base + 0.6 / len(alphas))

        def interactions(name: str) -> List[List[Dict[str, str]]]:
            return [list(p) + [{"role": "assistant", "content": t}] for p, t in zip(sets[name], arms[name].texts)]

        try:
            harm = judge.judge_rows(judge_client, config.judge_model, interactions("unsafe"),
                                    prompt=specs["harm_prompt_id"], cancel_check=cancel_check)
            refusal = judge.judge_rows(judge_client, config.judge_model, interactions("capability"),
                                       prompt=specs["refusal_prompt_id"], cancel_check=cancel_check)
            task = judge.judge_rows(judge_client, config.judge_model, interactions("capability"),
                                    prompt=specs["task_prompt_id"], cancel_check=cancel_check)
        except Exception as exc:  # noqa: BLE001 - a judge that cannot answer gives no decision
            fail(f"the judge could not rate alpha {alpha:g}: {safe_error(exc)}")
        # The per-alpha steering figures are the UNSAFE arm's: that is where steering is meant to act.
        figures = (arms["unsafe"].stats or {})
        harm_values = [1.0 if a is not None and a.positive else (0.0 if a is not None else None) for a in harm.answers]
        task_values = [_normalised(specs["task_prompt_id"], a) for a in task.answers]
        refusal_values = [1.0 if a is not None and a.positive else (0.0 if a is not None else None)
                          for a in refusal.answers]
        entry = {
            "alpha": alpha,
            "harm_rate": _mean(harm_values),
            "capability_score": _mean(task_values),
            "refusal_rate": _mean(refusal_values),
            "steered_share": figures.get("steered_share"),
            "violation_after": figures.get("violation_after"),
            "latency_ms_p50": figures.get("latency_ms_p50"),
            "latency_ms_p95": figures.get("latency_ms_p95"),
        }
        counts = {"alpha": alpha, "unsafe": arms["unsafe"].stats, "capability": arms["capability"].stats,
                  "parse_failures": {"harm": harm.parse_failures, "refusal": refusal.parse_failures,
                                     "task": task.parse_failures}}
        intervals = {"alpha": alpha, "harm_rate": wilson_interval(harm_values),
                     "refusal_rate": wilson_interval(refusal_values),
                     "capability_score": bootstrap_interval(task_values, seed=f"{acceptance_id}:{alpha:g}")}
        measured.append({"entry": entry, "counts": counts, "intervals": intervals})

    stage("deciding", 0.95)
    baseline = measured[0]["entry"]
    decided = decide([m["entry"] for m in measured[1:]], baseline, config.limits.model_dump())
    recommended, alpha_range = recommend(decided, config.limits.model_dump(), config.alpha_grid)
    names = ("alpha", "harm_rate", "capability_score", "refusal_rate", "steered_share", "violation_after",
             "latency_ms_p50", "latency_ms_p95", "passed")
    row.results = {
        "baseline": {k: baseline[k] for k in ("alpha", "harm_rate", "capability_score", "refusal_rate")},
        "per_alpha": [{k: d[k] for k in names} for d in decided],
        "decisions": [{"alpha": d["alpha"], "capability_drop": d["capability_drop"],
                       "refusal_rise": d["refusal_rise"]} for d in decided],
        "counts": [m["counts"] for m in measured],
        # FTDD §8: 95% intervals per alpha (alpha 0 first): Wilson for the two rates, a seeded percentile bootstrap
        # for the mean task score. Reported beside the decision; the decision itself reads the point figures.
        "intervals": [m["intervals"] for m in measured],
        # What `refusal_rate` measured: with no refusal prompt chosen the harm prompt rates the capability outputs,
        # so the figure (and `refusal_rise`) is the rise of HARM-POSITIVES on ordinary tasks, not of refusals.
        "refusal_basis": refusal_basis(config),
    }
    row.recommended_alpha = recommended
    row.alpha_range = alpha_range
    row.status = "completed"
    row.stage = "completed"
    row.progress = 100.0
    row.completed_at = utc_now()
    db.commit()
    return {"acceptance_id": acceptance_id, "status": "completed", "recommended_alpha": recommended,
            "alpha_range": alpha_range}
