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

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .jlens_causal import MIN_TRIALS_FOR_SEPARATION
from .jlens_row_sources import SourceRefused, require_columns

logger = logging.getLogger(__name__)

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


# ── multi-token answers (demo gap G-C, 2026-12-19) ───────────────────────────────────────────────────────────────

#: A swap scores the rank of the target's FIRST piece and steers along the MEAN of its pieces' rows; an answer the
#: model splits (" Juniper" = 2 pieces on some vocabularies) is weaker evidence than a single token. The token check
#: (`jlens_token_check`) has always said so, but nothing read it: a demo with a split answer saved and ran silently.
MULTI_TOKEN_CODE = "jlens_swap_multi_token_answer"


def answers_of(rows: Sequence[Dict[str, Any]]) -> List[str]:
    """Every answer a demo's groups target, in group order, without repeats."""
    seen: List[str] = []
    for answer_a, answer_b in groups_of(rows):
        for answer in (answer_a, answer_b):
            if answer not in seen:
                seen.append(answer)
    return seen


def split_answers(answers: Sequence[str], tokenizer: Any) -> List[Dict[str, Any]]:
    """`[{answer, n_tokens, ids}]` for each answer that is NOT exactly one token in this vocabulary (the encoding the
    intervention itself uses: no special tokens)."""
    out: List[Dict[str, Any]] = []
    for answer in answers:
        ids = [int(i) for i in tokenizer.encode(answer, add_special_tokens=False)]
        if len(ids) != 1:
            out.append({"answer": answer, "n_tokens": len(ids), "ids": ids})
    return out


def tokenizer_of_model(model_id: str) -> Any:
    """The model's own tokenizer (no weights). Raises when the model is unknown or its files are absent."""
    from ..core.database import get_sync_db
    from ..models.model import Model
    from .jlens_model_registry import tokenizer_for

    with get_sync_db() as s:
        record = s.query(Model).filter(Model.id == model_id).first()
        if record is None:
            raise LookupError(f"no model {model_id!r}")
        s.expunge(record)
    return tokenizer_for(record)


def answer_token_check(rows: Sequence[Dict[str, Any]], model_id: str, *, acknowledged: bool,
                       tokenizer_loader: Any = None) -> Dict[str, Any]:
    """`{token_check, multi_token_answers}` for a demo's answers; REFUSES (`jlens_swap_multi_token_answer`, 409) when an
    answer is not one token unless `acknowledged`. `token_check`: "checked", or "unavailable" (the vocabulary could
    not be read: nothing is refused, and the answer says it was not checked)."""
    loader = tokenizer_loader or tokenizer_of_model
    try:
        tokenizer = loader(model_id)
    except Exception as exc:  # noqa: BLE001 - an unreadable vocabulary is reported, not a 500
        return {"token_check": "unavailable", "token_check_reason": type(exc).__name__, "multi_token_answers": []}
    split = split_answers(answers_of(rows), tokenizer)
    if split and not acknowledged:
        raise SourceRefused(
            MULTI_TOKEN_CODE,
            f"{len(split)} answer(s) are not one token in this model's vocabulary "
            f"({', '.join(repr(s['answer']) + ': ' + str(s['n_tokens']) for s in split)}): the swap scores only the "
            "first piece, which is weaker evidence. Use the single-token form (often with a leading space), or pass "
            "acknowledge_multi_token=true.",
            status=409, multi_token_answers=split, argument="acknowledge_multi_token")
    return {"token_check": "checked", "multi_token_answers": split}


# ── the figures, kept (2026-12-19): Celery's result backend expires ───────────────────────────────────────────────

FIGURE_KEYS = ("intervened_top1", "control_top1", "baseline_top1", "separated_from_control",
               "separation_attainable", "n_trials", "excess_top1_over_control")


def figures_of(payload: Dict[str, Any]) -> Dict[str, Any]:
    return {"state": "SUCCESS", **{key: payload.get(key) for key in FIGURE_KEYS}}


def persist_dispatch_result(run_id: str, task_id: str, result: Dict[str, Any]) -> bool:
    """Write a finished dispatch's figures into its run row (`dispatches[i].result`), under a row lock so two tasks of
    one run finishing together do not overwrite each other. False when the run or the dispatch is not (yet) there."""
    from sqlalchemy.orm.attributes import flag_modified

    from ..core.database import get_sync_db
    from ..models.jlens_records import JLensSwapDemoRun

    with get_sync_db() as s:
        run = (s.query(JLensSwapDemoRun).filter(JLensSwapDemoRun.id == run_id).with_for_update().first())
        if run is None:
            return False
        dispatches = [dict(d) for d in (run.dispatches or [])]
        hit = False
        for d in dispatches:
            if d.get("task_id") == task_id:
                d["result"] = dict(result)
                hit = True
        if not hit:
            return False
        run.dispatches = dispatches
        flag_modified(run, "dispatches")
        s.commit()
        return True


#: G-H/G-L (2026-12-21): a dispatch whose figures are gone. Before the run row kept them (2026-12-19) a dispatch's
#: figures lived only in the Celery result backend, which forgets a task after `result_expires` (one hour); Celery then
#: answers PENDING for ever, and the card and `list_jlens_swap_demos` read "pending" for a run that finished days ago.
#: This state is TERMINAL and carries no figure: nothing is recovered that was not kept.
RESULT_EXPIRED = "RESULT_EXPIRED"
RESULT_EXPIRED_MESSAGE = (
    "This dispatch finished, but its figures were never kept on the run (they lived only in the task backend, which "
    "forgets a result after an hour), so they cannot be shown. Run the demo again to measure it: "
    "run_jlens_swap_demo, or Run on the J-Lens page's Swap demonstration card.")
#: The task-queue row's terminal statuses, as the state a dispatch answers once Celery has forgotten the task.
_ROW_TERMINAL_STATES = {"completed": RESULT_EXPIRED, "failed": "FAILURE", "cancelled": "REVOKED"}
_DEFAULT_RESULT_EXPIRES = 3600


def expired_result() -> Dict[str, Any]:
    return {"state": RESULT_EXPIRED, "figures_kept": False, "message": RESULT_EXPIRED_MESSAGE,
            "next": "run_jlens_swap_demo"}


def dispatch_result(run_id: str, dispatch: Dict[str, Any], run_created_at: Any = None) -> Dict[str, Any]:
    """The figures of one dispatch: the KEPT ones when the run row has them (they survive the result backend's
    expiry); otherwise the backend's, kept on the first successful read. When the backend no longer knows the task
    (PENDING), the task's own kept result (`task_results`) is used if it holds every figure; failing that the
    task-queue row decides: a finished task answers `RESULT_EXPIRED` (terminal, no figures), a failed or cancelled one
    its failure; with no row, a run older than the backend's expiry answers `RESULT_EXPIRED` too."""
    kept = dispatch.get("result")
    if isinstance(kept, dict) and kept.get("state") == "SUCCESS":
        return kept
    task_id = dispatch["task_id"]
    live = result_of(task_id)
    if live.get("state") == "SUCCESS":
        _keep(run_id, task_id, live)
        return live
    if live.get("state") != "PENDING":
        return live
    return _settle_forgotten(run_id, task_id, run_created_at) or live


def _keep(run_id: str, task_id: str, figures: Dict[str, Any]) -> None:
    try:
        persist_dispatch_result(run_id, task_id, figures)
    except Exception as exc:  # noqa: BLE001 - the read still answers; the next one tries again
        logger.warning("Could not keep swap-demo figures for %s: %s", run_id, type(exc).__name__)


def _settle_forgotten(run_id: str, task_id: str, run_created_at: Any) -> Optional[Dict[str, Any]]:
    """What a PENDING dispatch really is, or None when it may still be waiting to run."""
    from . import task_results

    own = task_results.read(task_id)
    if isinstance(own, dict) and not own.get("omitted") and all(key in own for key in FIGURE_KEYS):
        figures = figures_of(own)
        _keep(run_id, task_id, figures)
        return figures
    status = _row_status(task_id)
    if status in _ROW_TERMINAL_STATES:
        state = _ROW_TERMINAL_STATES[status]
        return expired_result() if state == RESULT_EXPIRED else {"state": state, "figures_kept": False}
    if status is None and _older_than_expiry(run_created_at):
        return expired_result()
    return None


def _row_status(task_id: str) -> Optional[str]:
    try:
        from ..core.database import get_sync_db
        from ..models.task_queue import TaskQueue

        with get_sync_db() as s:
            row = s.query(TaskQueue.status).filter(TaskQueue.task_id == task_id).first()
            return str(row[0]).lower() if row is not None and row[0] is not None else None
    except Exception as exc:  # noqa: BLE001 - an unreadable row decides nothing
        logger.warning("Could not read the task row of %s: %s", task_id, type(exc).__name__)
        return None


def _older_than_expiry(created_at: Any) -> bool:
    from datetime import datetime, timezone

    if not isinstance(created_at, datetime):
        return False
    try:
        from ..core.celery_app import celery_app

        raw = celery_app.conf.result_expires or _DEFAULT_RESULT_EXPIRES
        expires = raw.total_seconds() if hasattr(raw, "total_seconds") else float(raw)
    except Exception:  # noqa: BLE001 - the configured value is unreadable: use Celery's setting here
        expires = float(_DEFAULT_RESULT_EXPIRES)
    when = created_at if created_at.tzinfo else created_at.replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - when).total_seconds() > expires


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
    if payload:
        return figures_of(payload)
    return {"state": state}
