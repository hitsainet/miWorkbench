"""One steering time budget, derived from the work a request asks for (2026-12-05).

Raising ``max_new_tokens`` used to fail Compare: every layer had a fixed limit (the page waited
5 minutes per prompt, 230 s for Blended; the watchdog killed a generation at the base limit + 30 s)
while the work grows with tokens × generations. Every layer now reads the figures below:

* **request budget** = ``steering_timeout_seconds`` (the operator's base limit: queueing, model and
  SAE load, one-off overhead) + ``steering_seconds_per_token`` × ``max_new_tokens`` ×
  (1 + ``max_new_tokens`` / 1024, see :data:`LENGTH_SCALE_TOKENS`) × generations × ``num_samples``,
  capped at :data:`BUDGET_CEILING_SECONDS`. The route computes it, returns it with
  the task (``timeout_budget_seconds``) and passes it to Celery as the task's time limits; the page
  waits that long (plus a margin) before giving up.
* **generation budget** (the watchdog, per ``model.generate`` call) = base + that generation's
  token time (same length-aware term) + 30 s, so a long-token generation is no longer killed at
  base + 30.

``num_samples`` multiplies the request budget although the steering service makes one generation per
configuration today: the field is accepted by the schema, so a budget that ignored it would go short
silently the day it is honoured. Over-budgeting only lengthens how long a client waits on a hung
task; the per-generation watchdog still stops a hang.

Pure: no torch, no database; the route, the worker and the tests import it.
"""

from __future__ import annotations

from typing import Any, Mapping

#: The hard upper bound on one request's budget (6 hours). A request whose derived budget is larger
#: is capped, not refused: the per-token figure is a generous estimate, not a measurement.
BUDGET_CEILING_SECONDS = 6 * 60 * 60

#: Seconds the watchdog allows past one generation's own budget before it kills the worker.
WATCHDOG_GRACE_SECONDS = 30

#: Tokens at which the per-token figure has doubled (2026-12-05 review). Without the KV cache --
#: Gemma-2 under steering hooks (``steering_service._needs_cache_disabled``) -- every step re-runs the
#: whole sequence, so step cost grows with length and a generation costs O(n^2), which no linear
#: per-token figure covers at 1-2k tokens. Each generation's token seconds are therefore
#: ``per_token x n x (1 + n / LENGTH_SCALE_TOKENS)``: x1.1 at 100 tokens, x2 at 1024, x3 at 2048.
#: Estimate behind it (no GPU measurement): Gemma-2-2B, bf16, 3090, no cache, ~50-prompt tokens,
#: ~4e9 FLOP per token per forward -> ~8.8e15 FLOP for 2048 tokens (~175 s at ~50 TFLOPS) plus
#: ~30 ms per-step overhead (~60 s) = ~235 s per generation; the linear 0.1 s/token gave 205 s,
#: short by ~30 s per generation (a 4-generation Compare exhausts the 120 s base), while the
#: length-aware figure gives 614 s (2.6x headroom). It over-budgets cached models at long lengths,
#: which only delays the detection of a hung generation.
LENGTH_SCALE_TOKENS = 1024

#: The operator-facing names of the two settings, as the Settings page shows them (RUNTIME_KEYS).
BASE_SETTING = "steering_timeout_seconds"
PER_TOKEN_SETTING = "steering_seconds_per_token"


def _settings():
    from ..core.runtime_settings import effective

    return effective()


def token_seconds(max_new_tokens: int, per_token: float) -> float:
    """One generation's token time: per-token x n x (1 + n / LENGTH_SCALE_TOKENS)."""
    n = max(0, int(max_new_tokens))
    return float(per_token) * n * (1.0 + n / LENGTH_SCALE_TOKENS)


def generation_budget_seconds(max_new_tokens: int | None) -> float:
    """One generation's budget: base + its token time (the watchdog adds its grace)."""
    s = _settings()
    return float(s.steering_timeout_seconds) + token_seconds(max_new_tokens or 0, s.steering_seconds_per_token)


def watchdog_timeout_seconds(max_new_tokens: int | None = None) -> float:
    """The watchdog's hard timeout for a generation of ``max_new_tokens`` tokens."""
    return generation_budget_seconds(max_new_tokens) + WATCHDOG_GRACE_SECONDS


def count_generations(kind: str, request: Mapping[str, Any]) -> int:
    """How many ``model.generate`` calls one request of ``kind`` makes (an upper bound).

    compare: the baseline (``include_unsteered``) + per feature 1 + its ``additional_strengths``.
    sweep: the baseline + one per strength value. combined: the baseline (``include_baseline``) + 1.
    """
    if kind == "compare":
        n = 1 if request.get("include_unsteered", True) else 0
        for f in request.get("selected_features") or []:
            n += 1 + len(f.get("additional_strengths") or [])
        return max(n, 1)
    if kind == "sweep":
        return 1 + len(request.get("strength_values") or [])
    if kind == "combined":
        return (1 if request.get("include_baseline", True) else 0) + 1
    raise ValueError(f"unknown steering task kind: {kind!r}")


def request_budget_seconds(kind: str, request: Mapping[str, Any]) -> int:
    """The whole request's budget in whole seconds, capped at :data:`BUDGET_CEILING_SECONDS`."""
    s = _settings()
    params = request.get("generation_params") or {}
    tokens = max(1, int(params.get("max_new_tokens") or 100))
    samples = max(1, int(params.get("num_samples") or 1))
    work = token_seconds(tokens, s.steering_seconds_per_token) * count_generations(kind, request) * samples
    budget = float(s.steering_timeout_seconds) + work
    return int(min(BUDGET_CEILING_SECONDS, -(-budget // 1)))


def celery_time_limits(budget_seconds: int) -> dict[str, int]:
    """Per-call Celery limits that scale with the budget.

    The steering worker runs ``--pool=solo``, which does not enforce task time limits; the watchdog
    is the real guard there. They are passed anyway so that any pool that does enforce them (prefork)
    never kills a long-token task at the decorator's fixed figure.
    """
    return {"soft_time_limit": budget_seconds + 30, "time_limit": budget_seconds + 60}
