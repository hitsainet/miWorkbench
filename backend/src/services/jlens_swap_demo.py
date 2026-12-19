"""The swap demonstration (054 FR-2, BR-117; PD-054-2), run by the corrected method (ENH-016 B1).

A demo names a lens (`lens_slug` + `lens_sha256`), a pair source (rows with `pair_id`, `pair_role` a|b, `concept`,
`answer`, `prompt`), layers (null = the lens's workspace band), bases and positions. A run groups pairs by their answer
pair and, per group and basis, dispatches TWO ordinary `coordinate_swap` interventions, each with its
displacement-matched control: the `a` prompts with target `b`'s answer, and the `b` prompts with target `a`'s answer.

THE METHOD IS RECORDED ON THE RUN, not implied: the pseudoinverse exchange (`swap_formula: "pseudoinverse"`), the
positions perturbed, the layers and where they came from, alpha, the control's construction and seed, and that each
figure is a top-1 rate with a Wilson 95% interval scored at the last position.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .jlens_causal import MIN_TRIALS_FOR_SEPARATION
from .jlens_row_sources import SourceRefused, require_columns

BASES = ("jacobian_pullback", "unembedding")
PAIR_COLUMNS = ("pair_id", "pair_role", "concept", "answer", "prompt")


@dataclass
class InterventionPlan:
    group: str
    basis: str
    direction: str  # "a_to_b" | "b_to_a"
    direction_token: str
    target_token: str
    prompts: List[str] = field(default_factory=list)

    @property
    def n_trials(self) -> int:
        return len(self.prompts)


def groups_of(rows: Sequence[Dict[str, Any]]) -> Dict[tuple, Dict[str, List[str]]]:
    """{(answer_a, answer_b): {"a": [prompts], "b": [prompts]}}, from complete pairs only."""
    require_columns(rows, PAIR_COLUMNS)
    by_pair: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        role = str(r["pair_role"]).lower()
        if role not in ("a", "b"):
            raise SourceRefused("jlens_pair_columns_missing", f"pair_role must be 'a' or 'b', not {role!r}",
                                missing=["pair_role"])
        by_pair.setdefault(str(r["pair_id"]), {})[role] = r
    out: Dict[tuple, Dict[str, List[str]]] = {}
    for pair in by_pair.values():
        if "a" not in pair or "b" not in pair:
            continue
        key = (str(pair["a"]["answer"]), str(pair["b"]["answer"]))
        slot = out.setdefault(key, {"a": [], "b": []})
        slot["a"].append(str(pair["a"]["prompt"]))
        slot["b"].append(str(pair["b"]["prompt"]))
    if not out:
        raise SourceRefused("jlens_pair_columns_missing", "no complete pair (both an 'a' and a 'b' row)",
                            missing=["pair_role"])
    return out


def plan_demo_run(rows: Sequence[Dict[str, Any]], bases: Sequence[str]) -> List[InterventionPlan]:
    """Two plans per group and basis. Refuses before dispatch when a group has too few trials."""
    unknown = [b for b in bases if b not in BASES]
    if unknown or not bases:
        raise SourceRefused("jlens_swap_basis_unknown", f"bases must be drawn from {list(BASES)}", bases=list(bases))
    plans: List[InterventionPlan] = []
    for (answer_a, answer_b), prompts in groups_of(rows).items():
        n = min(len(prompts["a"]), len(prompts["b"]))
        group = f"{answer_a}↔{answer_b}"
        if n < MIN_TRIALS_FOR_SEPARATION:
            raise SourceRefused("jlens_swap_too_few_trials",
                                f"group {group} has {n} trials; separation from the control needs at least "
                                f"{MIN_TRIALS_FOR_SEPARATION}", group=group, count=n,
                                minimum=MIN_TRIALS_FOR_SEPARATION)
        for basis in bases:
            plans.append(InterventionPlan(group, basis, "a_to_b", answer_a, answer_b, list(prompts["a"])))
            plans.append(InterventionPlan(group, basis, "b_to_a", answer_b, answer_a, list(prompts["b"])))
    return plans


def method_record(*, layers: Optional[Sequence[int]], positions: Any, alpha: float, control_seed: int) -> Dict[str, Any]:
    from .jlens_intervention import MEASURED_POSITIONS, SWAP_FORMULA
    from ..workers.jlens_intervention_tasks import CONTROL_CONSTRUCTION

    return {
        "primitive": "coordinate_swap",
        "swap_formula": SWAP_FORMULA,
        "positions": positions,
        "measured_positions": MEASURED_POSITIONS,
        "layers": None if layers is None else list(layers),
        "layers_source": "request" if layers is not None else "workspace_band",
        "alpha": alpha,
        "control": {"construction": CONTROL_CONSTRUCTION, "seed": control_seed, "k": 1},
        "statistics": "top-1 rate with Wilson 95% interval; separated_from_control = disjoint intervals",
        "min_trials_for_separation": MIN_TRIALS_FOR_SEPARATION,
    }


def dispatch_payload(demo: Any, plan: InterventionPlan) -> Dict[str, Any]:
    """The kwargs one intervention task receives: an ordinary intervention, its control seed always passed."""
    return {
        "model_id": demo.model_id,
        "prompt": plan.prompts[0],
        "prompts": list(plan.prompts),
        "primitive": "coordinate_swap",
        "direction_token": plan.direction_token,
        "target_token": plan.target_token,
        "layers": None if demo.layers is None else list(demo.layers),
        "direction": None,
        "strength": float(demo.alpha),
        "k": 1,
        "control_seed": int(demo.control_seed),
        "positions": demo.positions,
        "artifact_id": demo.lens_slug,
        "direction_basis": plan.basis,
    }


def result_of(task_id: str) -> Dict[str, Any]:
    """A dispatch's state and, once done, the figures the card shows (control beside intervened, never alone)."""
    try:
        from celery.result import AsyncResult

        from ..core.celery_app import celery_app

        res = AsyncResult(task_id, app=celery_app)
        state = res.state
        payload = res.result if state == "SUCCESS" and isinstance(res.result, dict) else None
    except Exception:  # noqa: BLE001 - a broker hiccup reads as unknown, not as a figure
        return {"state": "UNKNOWN"}
    out: Dict[str, Any] = {"state": state}
    if payload:
        for key in ("intervened_top1", "control_top1", "baseline_top1", "separated_from_control",
                    "separation_attainable", "n_trials", "excess_top1_over_control"):
            out[key] = payload.get(key)
    return out
