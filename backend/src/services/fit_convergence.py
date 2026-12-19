"""A running J-Lens fit's convergence, as one dict for its task record and its Celery state.

WHY (2026-12-15): the fit published prompts seen, the stop rule's value and its threshold only in its Celery
`PROGRESS` meta, so `get_task_status`, `GET /task-queue/{id}` and `list_active_jobs` answered a percentage, and a
page reload lost "delta vs threshold". `jlens_fit_tasks` now writes this dict to the row's `progress_detail` and puts
the same dict under `progress_detail` in its Celery meta.

THE PROJECTION IS AN ESTIMATE. The stop rule's value (the running mean's relative change, averaged over the fitted
source layers as the reference's `mean_rel_change` is; corrected 2026-12-16 from a max over layers) falls roughly as c/n. `c` is fitted by
least squares over the recent (prompts_seen, last_delta) readings the worker keeps (`HISTORY`), and the projected
prompt count is n* = c / convergence_delta. Null before `MIN_PROMPTS_FOR_PROJECTION` prompts, or when there is no
positive delta or threshold to fit. Per-prompt variance moves it; it is a guide, never a promise.
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Deque, Dict, Iterable, Optional, Tuple

#: No projection before this many prompts: the fitter's own `min_prompts` (100), before which the c/n shape has not
#: settled and the stop rule is not applied.
MIN_PROMPTS_FOR_PROJECTION = 100
#: Recent readings kept for the least-squares fit of c.
HISTORY = 50

#: The reading's `kind`, so a reader that renders several kinds of `progress_detail` can tell this one apart.
KIND = "jlens_fit"

FIELDS = (
    "kind", "prompts_seen", "total_prompts", "last_delta", "convergence_delta", "delta_ratio", "stop_rule", "stop_window",
    "converged", "split_half_delta", "prompts_skipped", "max_layer_change", "projected_converged_at_prompt",
)


def fit_c(points: Iterable[Tuple[int, float]]) -> Optional[float]:
    """Least-squares c for delta = c / n over (n, delta) points with n > 0 and delta > 0; None when there are none.

    Minimises sum (d - c/n)^2: c = sum(d/n) / sum(1/n^2). One point gives c = d * n."""
    num = den = 0.0
    for n, d in points:
        if n and n > 0 and d is not None and d > 0 and math.isfinite(d):
            num += d / n
            den += 1.0 / (n * n)
    if den <= 0 or num <= 0:
        return None
    return num / den


def project_converged_at(prompts_seen: int, convergence_delta: Optional[float],
                         points: Iterable[Tuple[int, float]]) -> Optional[int]:
    """n* = c / convergence_delta (rounded up), or None before `MIN_PROMPTS_FOR_PROJECTION` or when not estimable."""
    if prompts_seen is None or int(prompts_seen) < MIN_PROMPTS_FOR_PROJECTION:
        return None
    if convergence_delta is None or not convergence_delta > 0:
        return None
    c = fit_c(points)
    if c is None:
        return None
    # Rounded to 6 places before the ceiling, so float noise on an exact c/n history cannot add a prompt.
    return int(math.ceil(round(c / float(convergence_delta), 6)))


class ConvergenceTracker:
    """Keeps the recent readings and builds the `progress_detail` dict for each prompt."""

    def __init__(self, *, convergence_delta: Optional[float], stop_rule: Optional[str],
                 stop_window: Optional[int], total_prompts: int) -> None:
        self.convergence_delta = convergence_delta
        self.stop_rule = stop_rule
        self.stop_window = stop_window
        self.total_prompts = int(total_prompts)
        self.history: Deque[Tuple[int, float]] = deque(maxlen=HISTORY)

    def detail(self, progress: Any) -> Dict[str, Any]:
        seen = int(progress.prompts_seen)
        last = progress.last_delta
        if last is not None and last > 0:
            self.history.append((seen, float(last)))
        threshold = self.convergence_delta
        ratio = (float(last) / float(threshold)) if (last is not None and threshold) else None
        return {
            "kind": KIND,
            "prompts_seen": seen,
            "total_prompts": self.total_prompts,
            "last_delta": last,
            "convergence_delta": threshold,
            "delta_ratio": ratio,
            "stop_rule": self.stop_rule,
            "stop_window": self.stop_window,
            "converged": bool(progress.converged),
            "split_half_delta": getattr(progress, "split_half_delta", None),
            "prompts_skipped": getattr(progress, "prompts_skipped", 0),
            # A DIAGNOSTIC (the slowest source layer); the ratio and projection use `last_delta`, the stop rule's value.
            "max_layer_change": getattr(progress, "max_layer_change", None),
            "projected_converged_at_prompt": project_converged_at(seen, threshold, self.history),
        }
