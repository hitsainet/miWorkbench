"""Cooperative cancellation: the row is the channel, and the task polls it.

WHY THIS IS NOT `revoke(terminate=True)`.
Every Celery worker in this deployment is `--pool=solo -c 1` — the GPU worker
(`k8s/base/backend.yaml`), the CPU worker (same manifest, see its comment), and
the steering worker. Celery's `terminate` signals a POOL CHILD, and solo has
none. Worse, a solo worker executing a task is not reading the control queue at
all, so the revoke is never even delivered: it returns cleanly, changes nothing,
and the worker does not appear in `inspect()`. Verified on hardware 2026-09-05
against a running gemma-4-12B J-lens fit, which then needed a SIGKILL on the
worker PID.

SIGKILL IS NOT THE FALLBACK. `workers/steering_worker_state.py` records what
happens: killing a solo worker mid-task crashed the pool with celery's "cannot
unpack non-iterable ExceptionInfo" and stranded the in-flight `acks_late`
message for the full 12-hour `visibility_timeout`, leaving zombie rows. PID-kill
remains an operator escape hatch, never an automated one.

So: an endpoint writes the request to a row, and the task reads that row at a
checkpoint it chooses. This module is the one implementation of that, and
`SCOPES` below is the one place the project's several terminal vocabularies are
written down.

THIS DOCSTRING IS THE SINGLE HOME FOR THE ABOVE. The solo-pool explanation was
duplicated, with drift, across seven files — every copy correct, none
authoritative, and each one an invitation to rediscover the same finding a
ninth time. Modules that need it now point here rather than restating it.

────────────────────────────────────────────────────────────────────────────
OPERATOR PROCEDURE — killing a wedged worker. NOT A CODE PATH.

Cooperative cancellation cannot help with a task that is stuck below its
finest checkpoint: a single `from_pretrained` on a 70B model, an NCCL collective
that never returns. For those the only recourse is a signal, and it is an
OPERATOR action taken deliberately, never something the product does on a
timer.

  1. Find the worker:  `ps -o pid,etime,cmd -C python | grep celery`
     Match on `/proc/<pid>/cmdline`, NOT on a `pgrep -f` pattern — a pattern
     that appears in your own command line matches your own shell, and a wait
     loop written that way never exits. That has cost real time here twice.
  2. Prefer SIGTERM first. Dataset tokenization installs an owner-bound handler
     that reaps its `Dataset.map` child pool and saves completed work.
  3. SIGKILL only if SIGTERM does nothing after a minute, and EXPECT THE COST:
     the pool dies with celery's "cannot unpack non-iterable ExceptionInfo",
     and the in-flight `acks_late` message is redelivered only after the full
     12-hour `visibility_timeout`. Clear the stranded row by hand.
  4. Never `pkill -f`. Use the tracked PIDs — for steering,
     `api/v1/endpoints/steering.py` keeps them precisely so a pattern kill is
     never needed.

If you find yourself doing this routinely for one task, that task is missing a
checkpoint. Add one here instead.
────────────────────────────────────────────────────────────────────────────

THE GUARD IS NOT OPTIONAL. Between the endpoint writing "cancelled" and the task
noticing, the task is still reporting progress. Without `record_progress`'s
terminal guard its next status write overwrites the cancellation — which is
worse than having no cancel at all, because the operator is told it worked.
Generalised from two independent rediscoveries of the same rule:
`workers/jlens_progress.update_row` and `workers/training_tasks.py:90-98`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Literal, Optional

logger = logging.getLogger(__name__)

#: Poll at most this often. See `cancel_checker` for why this is time and not a
#: call count.
DEFAULT_MIN_INTERVAL_S = 2.0

#: `OperatorCancelled.reason` for a job stopped because it can no longer prove it
#: holds its GPU lease (multi-GPU Phase 3; `services/gpu_job_claim.LeaseRenewer`).
#: NOT the operator's stop: the row is not terminal, so the stop is recorded as
#: the job's failure, with why (`cooperative_cancel`).
GPU_LEASE_LOST = "gpu_lease_lost"


def _gpu_lease_lost() -> Optional[str]:
    """Why the job in this process lost its GPU lease, or None. Never raises.

    Imported lazily: `src.core` must not import `src.services` at module load.
    """
    try:
        from ..services.gpu_job_claim import lease_lost_reason

        return lease_lost_reason()
    except Exception as exc:  # noqa: BLE001 - a broken check must not stop a job by itself
        logger.warning("Could not check the GPU lease of this job: %s", exc)
        return None


class OperatorCancelled(BaseException):
    """The operator asked this job to stop. NOT an error.

    DERIVES FROM BaseException, DELIBERATELY. An `Exception` here is swallowed
    by code that already exists on the very paths this must work on:

      * `services/activation_service.py` wraps the progress callback in
        `except Exception: logger.warning("Progress callback failed")` — the
        natural checkpoint of the worst-broken task would silently ignore it.
      * MIS-E2E-058: labeling's outer `except Exception` caught its own
        cancellation and wrote FAILED.
      * `workers/neuronpedia_tasks.py` has a bare `except Exception` that calls
        `mark_export_failed`.

    Three independent sites that would turn "the operator stopped it" into
    "it crashed". BaseException cannot be caught by any of them by accident.

    Two consequences to handle deliberately rather than discover later:
      1. `except Exception` cleanup is SKIPPED. Cleanup that must run on
         cancellation belongs in `finally`, not in an exception handler.
      2. Celery's `autoretry_for` tuples are all Exception subclasses, so a
         cancellation can never trigger a retry — which is what we want.
    """

    def __init__(
        self,
        scope: str,
        target_id: Any,
        reason: str = "cancelled",
        detail: str = "",
    ) -> None:
        self.scope = scope
        self.target_id = target_id
        self.reason = reason          # "cancelled" | "deleted"
        self.detail = detail
        super().__init__(
            f"{scope}:{target_id} {reason}" + (f" — {detail}" if detail else "")
        )


@dataclass(frozen=True)
class CancelScope:
    """How one lifecycle expresses "cancelled", "terminal" and "gone".

    `model` is a zero-arg callable rather than a class so the registry can be
    imported from `src.core` without dragging in `src.models` — those import
    `src.core.database.Base`, so a module-level import here is circular. The
    same lazy-import discipline `workers/jlens_progress.py` already follows.
    """

    kind: str
    model: Callable[[], type]
    id_field: str = "id"
    status_field: str = "status"
    #: Set when the status column cannot carry a cancelled value — the three
    #: tables whose status is a NATIVE POSTGRES ENUM with no CANCELLED member
    #: (datasets, models, dataset_tokenizations). Extending a PG enum needs a
    #: non-transactional ALTER TYPE; a nullable timestamp is one additive
    #: migration and separates "the operator asked" from "the job stopped",
    #: which is the conflation behind today's ERROR + "Cancelled by user".
    request_field: Optional[str] = None
    cancelled_values: frozenset = frozenset({"cancelled"})
    terminal_values: frozenset = frozenset({"completed", "failed", "cancelled"})
    #: What a vanished row means. "continue" for a lifecycle where deletion is
    #: unrelated; "cancelled" where deleting the row IS the stop signal — the
    #: labeling DELETE path deletes the row, which currently makes the check
    #: find nothing and return, so the job runs on against a deleted row.
    missing_row: Literal["continue", "cancelled"] = "continue"
    error_field: Optional[str] = "error_message"
    progress_field: Optional[str] = "progress"
    started_at_field: Optional[str] = None
    completed_at_field: Optional[str] = "completed_at"
    min_interval_s: float = DEFAULT_MIN_INTERVAL_S


def _coerce_status(model: type, field: str, value: Any) -> Any:
    """Translate the registry's lowercase vocabulary into the column's own type.

    Scopes are written in plain lowercase strings because that is the only
    vocabulary all fifteen lifecycles share. Half the status columns are bare
    `String`, and the string goes straight in. The other half are `SQLEnum(...)`
    — and `activation_extractions.status` is declared WITHOUT `values_callable`,
    so SQLAlchemy persists the member NAME ("CANCELLED"), not the value. A raw
    "cancelled" assigned there is not a key SQLAlchemy can look up, and it fails
    at flush, inside a write nobody is watching, on the cancellation path.

    Unknown values pass through untouched: an invalid status must fail at the
    column, loudly, rather than be silently dropped here.
    """
    if value is None or not isinstance(value, str):
        return value
    try:
        enum_class = getattr(model.__table__.columns[field].type, "enum_class", None)
    except Exception:  # noqa: BLE001 - a fake row in a test has no __table__
        return value
    if enum_class is None:
        return value
    # MATCHED ON THE VALUE ONLY. A second branch matching `member.name` was here
    # and was pure redundancy — every status enum in this project spells its
    # value as the lowercase of its name, so the two branches always agree and
    # neither could be mutation-tested; a control that disabled one passed
    # silently on the other. Values are the vocabulary the scopes are written
    # in, so that is the one thing translated here. A member whose value does
    # not match falls through to the column, which rejects it loudly.
    wanted = value.lower()
    for member in enum_class:
        if str(getattr(member, "value", member)).lower() == wanted:
            return member
    return value


def _norm(value: Any) -> Optional[str]:
    """Compare statuses as plain lowercase strings.

    Columns are a mix of `SQLEnum(...)` (returning an enum member) and bare
    `String` (returning the value). `str, Enum` members compare equal to their
    value, but `.value` is explicit and survives a non-str enum later.
    """
    if value is None:
        return None
    inner = getattr(value, "value", value)
    return str(inner).lower()


# --------------------------------------------------------------------------
# The registry — the ONE place the vocabularies are reconciled
# --------------------------------------------------------------------------

SCOPES: Dict[str, CancelScope] = {}


def register(scope: CancelScope) -> CancelScope:
    if scope.kind in SCOPES:
        raise ValueError(f"duplicate cancel scope {scope.kind!r}")
    SCOPES[scope.kind] = scope
    return scope


def get_scope(kind: str) -> CancelScope:
    """A missing scope is a PROGRAMMING error, not a 404 — fail loudly."""
    try:
        return SCOPES[kind]
    except KeyError:
        raise KeyError(
            f"no cancel scope registered for {kind!r}. Known: "
            f"{sorted(SCOPES)}. Add one in src/core/cancellation.py rather "
            f"than inventing a second convention."
        ) from None


def _task_queue():
    from ..models.task_queue import TaskQueue
    return TaskQueue


def _activation_extraction():
    from ..models.activation_extraction import ActivationExtraction
    return ActivationExtraction


def _extraction_job():
    from ..models.extraction_job import ExtractionJob
    return ExtractionJob


def _labeling_job():
    from ..models.labeling_job import LabelingJob
    return LabelingJob


def _probe_monitor_run():
    from ..models.probe_monitor import ProbeMonitorRun
    return ProbeMonitorRun


def _probe_monitor_judge_run():
    from ..models.probe_monitor import ProbeMonitorJudgeRun
    return ProbeMonitorJudgeRun


def _probe_spot_check():
    from ..models.probe_spot_check import ProbeSpotCheck
    return ProbeSpotCheck


def _labeling_resume_sweep():
    from ..models.labeling_resume_sweep import LabelingResumeSweep
    return LabelingResumeSweep


def _training():
    from ..models.training import Training
    return Training


def _export_job():
    from ..models.neuronpedia_export import NeuronpediaExportJob
    return NeuronpediaExportJob


def _circuit():
    from ..models.circuit import Circuit
    return Circuit


def _capture_run():
    from ..models.circuit_runs import CircuitCaptureRun
    return CircuitCaptureRun


def _discovery_run():
    from ..models.circuit_runs import CircuitDiscoveryRun
    return CircuitDiscoveryRun


def _record_run():
    from ..models.steering_record_run import SteeringRecordRun
    return SteeringRecordRun


def _enhanced_labeling_job():
    from ..models.enhanced_labeling_job import EnhancedLabelingJob
    return EnhancedLabelingJob


def _grouping_run():
    from ..models.feature_grouping import FeatureGroupingRun
    return FeatureGroupingRun


def _dataset():
    from ..models.dataset import Dataset
    return Dataset


def _model():
    from ..models.model import Model
    return Model


def _tokenization():
    from ..models.dataset_tokenization import DatasetTokenization
    return DatasetTokenization


#: J-space work is tracked in `task_queue`, keyed by the CELERY id. That is one
#: registered scope, NOT the universal channel: task_queue is populated by only
#: three lifecycles, and its key does not exist until after `.delay()` — the
#: race `jlens_progress.mark_running`'s retry loop exists to paper over.
register(CancelScope(
    kind="jlens_task",
    model=_task_queue,
    id_field="task_id",
    started_at_field="started_at",
))

register(CancelScope(
    kind="activation_extraction",
    model=_activation_extraction,
    #: EXTRACTING and LOADING and SAVING are all live; only these three end it.
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    #: A DELETED EXTRACTION STOPS. This was "continue", which made sense while
    #: the task created its own row after starting — a missing row could mean
    #: "not written yet". Since 2a982a5f the API commits the row BEFORE
    #: dispatch and the task refuses to start without one, so a missing row
    #: can only mean someone deleted it. On 2026-09-12 a deleted extraction's
    #: worker kept computing statistics for 20 more minutes over 390 GB of
    #: unlinked files — the space was not freed and every queued job, including
    #: a model download, sat behind it.
    missing_row="cancelled",
))

register(CancelScope(
    kind="probe_monitor_run",
    model=_probe_monitor_run,
    #: `stage` moves through rendering → … → rung and is NOT the status; only
    #: these three end the run.
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    #: A DELETED RUN STOPS, for the reason activation extraction now does: the
    #: API commits the row before dispatch and the task refuses to start without
    #: one, so a missing row can only mean somebody deleted it. A probe run holds
    #: a GPU lease and writes a multi-gigabyte token memmap — continuing over an
    #: unlinked artifact directory would keep the card and the disk while nothing
    #: can ever read the result.
    missing_row="cancelled",
))

register(CancelScope(
    kind="probe_monitor_judge",
    model=_probe_monitor_judge_run,
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    #: Also "cancelled": a judge run is HTTP calls to an external endpoint, and a
    #: deleted row means nobody is waiting for the answers — continuing would
    #: keep spending tokens against the served model for a result with no home.
    missing_row="cancelled",
))

register(CancelScope(
    kind="probe_spot_check",
    model=_probe_spot_check,
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    #: Feature 038. Polled between sampled turns; a deleted check (its items cascade) has nobody waiting
    #: for the answers, so continuing would only spend judge calls on a shared miServer.
    missing_row="cancelled",
))


def _barrier_acceptance():
    from ..models.probe_barrier_acceptance import ProbeBarrierAcceptance
    return ProbeBarrierAcceptance


register(CancelScope(
    kind="barrier_acceptance",
    model=_barrier_acceptance,
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    #: ENH-019 070 (FR-070.8): polled per generation batch and per judged row. A deleted acceptance (its probe
    #: deleted, which cascades) has nobody waiting for the answer.
    missing_row="cancelled",
))

def _probe_rules_evaluation():
    from ..models.rules_evaluation import ProbeRulesEvaluation
    return ProbeRulesEvaluation


register(CancelScope(
    kind="probe_rules_evaluation",
    model=_probe_rules_evaluation,
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    #: Feature 040 S3 (FR-37): polled between chunks of rows. A deleted row has nobody waiting. The `error`
    #: and `progress` columns are JSONB (a code and the rows done), so the scope writes neither as text.
    missing_row="cancelled",
    error_field=None,
    progress_field=None,
    started_at_field="started_at",
    completed_at_field="completed_at",
))

def _probe_blend_report():
    from ..models.probe_blend import ProbeBlendReport
    return ProbeBlendReport


register(CancelScope(
    kind="blend_report",
    model=_probe_blend_report,
    #: Feature 041 (T32, TI7): the request is a timestamp (the route cancels a queued row itself), the
    #: engine stops between folds and candidates; a deleted report has nobody waiting.
    request_field="cancel_requested_at",
    terminal_values=frozenset({"done", "failed", "cancelled"}),
    error_field="failure_message",
    progress_field=None,
    started_at_field="started_at",
    completed_at_field="completed_at",
    missing_row="cancelled",
))

register(CancelScope(
    kind="sae_extraction",
    model=_extraction_job,
    #: `saes.py` currently writes FAILED + "Cancelled by user" on cancel while
    #: `models.py` writes CANCELLED for the sibling lifecycle. The enum has
    #: CANCELLED; this scope is what makes the two agree.
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
))

register(CancelScope(
    kind="nlp_analysis",
    model=_extraction_job,
    status_field="nlp_status",
    #: A DELETED extraction is how the NLP pass learns to stop today, and it
    #: reports "aborted" rather than "cancelled". `missing_row` keeps that
    #: distinction instead of flattening it.
    missing_row="cancelled",
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
    completed_at_field=None,
))

register(CancelScope(
    kind="labeling",
    model=_labeling_job,
    #: THE ROW BEING GONE IS A STOP SIGNAL HERE. `delete_labeling_job` revokes
    #: (inert) and deletes the row, so `_raise_if_cancelled` finds nothing and
    #: returns — the job then runs to completion against a deleted row.
    missing_row="cancelled",
))

#: A SWEEP OUTLIVES ANY ONE OF ITS TASKS, which is exactly why it needs its own
#: scope. Cancelling the batch currently in flight stops that batch; it says
#: nothing about whether the operator wants the remaining twenty-six. Those are
#: different intentions and the two scopes keep them apart: stopping a sweep
#: lets the in-flight batch finish and enqueues nothing more, while cancelling
#: the batch job stops that batch alone.
register(CancelScope(
    kind="labeling_sweep",
    model=_labeling_resume_sweep,
    #: `status` is a plain String here and CAN carry "cancelled", but the sweep
    #: still needs the timestamp: it separates "the operator asked" from "the
    #: sweep stopped", and the gap between those two is a whole batch — up to
    #: 4.4 hours. Without it an operator cannot tell a sweep that is finishing
    #: its current batch from one that has ignored them.
    request_field="cancel_requested_at",
    #: Consistent with `labeling`: the row being gone is a stop signal, since
    #: there is nothing left to record progress against and nobody waiting.
    missing_row="cancelled",
))

#: PENDING/COMPUTING/PACKAGING are all live. The export writer reports
#: progress and a stage and NEVER a status, so this scope is only guarded at
#: all because a terminal row refuses a progress move as well as a status one.
register(CancelScope(
    kind="neuronpedia_export",
    model=_export_job,
    #: `DELETE /export/{job_id}` removes the row outright, so a vanished row is
    #: a stop signal here exactly as it is for labeling — there is nothing left
    #: to write results to and nobody waiting for them. With the default
    #: "continue" the export would run to completion against a deleted row.
    missing_row="cancelled",
    terminal_values=frozenset({"completed", "failed", "cancelled"}),
))

#: Faithfulness (rung 3) runs on a CIRCUIT, not on a discovery run — its own
#: lifecycle with its own status column. `pending|running|completed|failed`
#: were the documented values; `cancelled` was already written by the task's
#: `_FaithfulnessCancelled` handler, which until now could never fire because
#: the task passed `cancel_check=None`.
register(CancelScope(
    kind="circuit_faithfulness",
    model=_circuit,
    status_field="faithfulness_status",
    #: The circuit row long outlives any one faithfulness run, and `error_message`
    #: on a Circuit is not about the run. The manifest is the record.
    error_field=None,
    progress_field=None,
    completed_at_field=None,
))

#: THE THREE NATIVE-ENUM LIFECYCLES. `datasets.status`, `models.status` and
#: `dataset_tokenizations.status` are native Postgres enums with no CANCELLED
#: member, and `ALTER TYPE … ADD VALUE` is non-transactional. They carry
#: `cancel_requested_at` instead (migration f3c8a92b1e07), which is also the
#: better model: it separates "the operator asked" from "the job stopped".
#:
#: Their `terminal_values` are their OWN vocabularies, not the default one —
#: `ready` is this family's success state, and `error` its failure. Using the
#: default {completed, failed, cancelled} here would mean the guard never
#: considered any of these rows terminal, so a straggling progress write could
#: revive a finished download.
#:
#: WHAT THE STATUS ENDS UP AS. These three still finish at `error`, because the
#: enum offers nothing better and extending it is the thing being avoided. That
#: is not a regression — it is what they already did — and `cancel_requested_at`
#: is precisely what makes it survivable: a row with `status = error` AND a
#: non-null request is a stop, one without is a crash. Before this column the
#: two were the same row and no reader could tell them apart.
register(CancelScope(
    kind="dataset_download",
    model=_dataset,
    request_field="cancel_requested_at",
    cancelled_values=frozenset({"cancelled"}),
    terminal_values=frozenset({"ready", "error", "cancelled"}),
    started_at_field=None,
    completed_at_field=None,
    # DELETING THE DATASET IS A STOP. The UI offers cancel-then-delete; with
    # "continue" the delete removed the only row the check reads, so a deleted
    # 313.7 GB download kept running (2026-09-13). The row exists before the task
    # is dispatched, so "missing" can only mean deleted.
    missing_row="cancelled",
))

register(CancelScope(
    kind="model_download",
    model=_model,
    request_field="cancel_requested_at",
    cancelled_values=frozenset({"cancelled"}),
    terminal_values=frozenset({"ready", "error", "cancelled"}),
    started_at_field=None,
    completed_at_field=None,
))

register(CancelScope(
    kind="dataset_tokenization",
    model=_tokenization,
    request_field="cancel_requested_at",
    cancelled_values=frozenset({"cancelled"}),
    terminal_values=frozenset({"ready", "error", "cancelled"}),
    started_at_field=None,
    # Deleting the dataset (or the tokenization) removes this row — a stop, not a
    # reason to keep packing. Safe because tokenize_dataset_task creates the row
    # before its first poll.
    missing_row="cancelled",
))

#: THE CIRCUITS ARC's THREE LIFECYCLES. All healthy already — this is the
#: Phase-5 shim, so the behaviour is unchanged and only the implementation is
#: shared. Their statuses are plain String(16) columns, and each stage has its
#: OWN column on the discovery run so a failed pass never corrupts a completed
#: earlier one.
register(CancelScope(
    kind="circuit_capture",
    model=_capture_run,
    error_field=None,
    progress_field=None,
    completed_at_field=None,
))

register(CancelScope(
    kind="circuit_discovery",
    model=_discovery_run,
    error_field=None,
    progress_field=None,
    completed_at_field=None,
))

register(CancelScope(
    kind="circuit_attribution",
    model=_discovery_run,
    status_field="attribution_status",
    error_field=None,
    progress_field=None,
    completed_at_field=None,
))

register(CancelScope(
    kind="circuit_validation",
    model=_discovery_run,
    status_field="validation_status",
    error_field=None,
    progress_field=None,
    completed_at_field=None,
))

#: PHASE 6 — the five lifecycles that had no cancel route at all. Their jobs
#: were startable and not stoppable: an operator could launch a faithfulness
#: pass or a feature-grouping run and then had no way to reach it short of
#: restarting the pod.
register(CancelScope(
    kind="circuit_calibration",
    model=_circuit,
    status_field="calibration_status",
    error_field=None,
    progress_field=None,
    completed_at_field=None,
))

register(CancelScope(
    kind="steering_record",
    model=_record_run,
    #: This table spells it `error`, not `error_message`. Declared rather than
    #: defaulted, because a wrong name here fails silently: `setattr` would
    #: happily create the attribute on the instance and never persist it.
    error_field="error",
    progress_field=None,
    completed_at_field=None,
))

register(CancelScope(
    kind="enhanced_labeling",
    model=_enhanced_labeling_job,
    progress_field=None,
))

register(CancelScope(
    kind="feature_grouping",
    model=_grouping_run,
    progress_field=None,
))

register(CancelScope(
    kind="training",
    model=_training,
    #: PAUSED is terminal FOR THE GUARD's purposes: a straggling progress write
    #: must not un-pause a job. Training keeps its own dict-return convention
    #: (Feature 21 — cancel must run finalize, not unwind); it adopts the
    #: registry and the guard only.
    terminal_values=frozenset({"completed", "failed", "cancelled", "paused"}),
    started_at_field="started_at",
    #: A DELETED TRAINING STOPS, as a deleted extraction does. The row is
    #: created before dispatch, so a missing row means someone deleted it —
    #: typically Stop then Delete before the loop's next status check. On
    #: 2026-09-14 that crashed the worker with AttributeError and left 18 GB
    #: allocated on the card until its next task.
    missing_row="cancelled",
))


# --------------------------------------------------------------------------
# Reading: the checker
# --------------------------------------------------------------------------

class CancelCheck:
    """Two surfaces on one object, so both existing conventions are drop-in.

    `check()` is the predicate the circuit and J-lens code inject as
    `cancel_check=`; `raise_if_cancelled()` is the labeling shape. Same state,
    same throttle, so a caller can mix them.
    """

    def __init__(
        self,
        scope: CancelScope,
        target_id: Any,
        db: Any = None,
        min_interval_s: Optional[float] = None,
    ) -> None:
        self._scope = scope
        self._target_id = target_id
        self._db = db
        self._min_interval_s = (
            scope.min_interval_s if min_interval_s is None else min_interval_s
        )
        self._calls = 0
        # SEEDED TO NOW, not 0.0. With a zero sentinel the elapsed-time test is
        # trivially true on the first call, which duplicates the explicit
        # `n == 0` branch below — and two mechanisms for one guarantee means
        # neither is load-bearing, so neither can be mutation-tested. Found
        # exactly that way: a mutation that broke the first-call rule left the
        # suite green because the sentinel silently covered for it.
        self._last_poll = time.monotonic()
        self._cancelled = False
        self._reason: Optional[str] = None
        #: Why, when the stop is not the operator's (a lost GPU lease).
        self._detail: Optional[str] = None

    @property
    def reason(self) -> Optional[str]:
        return self._reason

    def _should_poll(self) -> bool:
        # THE FIRST CALL ALWAYS POLLS. Throttling from zero skips the opening
        # checks, so a job cancelled before it started would run to its Nth
        # checkpoint before noticing.
        n = self._calls
        self._calls += 1
        if n == 0:
            return True
        return (time.monotonic() - self._last_poll) >= self._min_interval_s

    def poll_now(self) -> bool:
        """Ignore the throttle. For the boundary just before an expensive
        indivisible step, where being 2 seconds stale is the wrong trade."""
        return self._poll()

    def _poll(self) -> bool:
        if self._cancelled:
            return True
        self._last_poll = time.monotonic()
        # A JOB THAT LOST ITS GPU LEASE STOPS HERE (multi-GPU Phase 3). Asked
        # before the row: the row says nothing about it, and every GPU job's loop
        # already polls this checker at the finest boundary it can abandon work.
        lost = _gpu_lease_lost()
        if lost:
            self._cancelled = True
            self._reason = GPU_LEASE_LOST
            self._detail = lost
            return True
        scope = self._scope
        try:
            if self._db is not None:
                row = self._fetch(self._db)
            else:
                # A SHORT-LIVED SESSION PER POLL, by default. The circuit
                # convention polls on the caller's task session, so an aborted
                # transaction makes the POLL raise — the cancellation check
                # becomes the thing that breaks. A fresh session is immune to
                # the caller's transaction state.
                from .database import get_sync_db
                with get_sync_db() as db:
                    row = self._fetch(db)
        except Exception as exc:  # noqa: BLE001 - a failed poll must not kill the work
            logger.warning(
                "cancel poll failed for %s:%s: %s", scope.kind, self._target_id, exc
            )
            return False

        if row is None:
            if scope.missing_row == "cancelled":
                self._cancelled = True
                self._reason = "deleted"
                return True
            return False

        if scope.request_field is not None:
            if getattr(row, scope.request_field, None) is not None:
                self._cancelled = True
                self._reason = "cancelled"
                return True

        if _norm(getattr(row, scope.status_field, None)) in scope.cancelled_values:
            self._cancelled = True
            self._reason = "cancelled"
            return True
        return False

    def _fetch(self, db: Any) -> Any:
        model = self._scope.model()
        column = getattr(model, self._scope.id_field)
        # populate_existing() defeats the identity map: without it a long-lived
        # task session returns the row as it looked when the task started and
        # can never observe a write from the API process (MIS-E2E-057).
        #
        # ⚠ IT ALSO DISCARDS THE CALLER'S UNCOMMITTED CHANGES, and that has cost real
        # data. Refreshing every attribute from the database reverts any assignment the
        # task has made to this row and not yet committed. A probe run assigned
        # `artifact_dir` and its GPU placement, then reached its first stage boundary —
        # where the cancel check runs BEFORE the stage's own commit — and both were
        # silently NULL on a run that otherwise completed, leaving a 7.7 GB token memmap
        # that `DELETE /runs/{id}` could no longer find. See
        # `services/probe_monitor_run.execute_probe_run`.
        #
        # This is not a bug here: refreshing is the point. Callers that assign to a row
        # and then call a checker on the SAME session must commit first.
        return (
            db.query(model)
            .filter(column == self._target_id)
            .populate_existing()
            .first()
        )

    def __call__(self) -> bool:
        if self._cancelled:
            return True
        if not self._should_poll():
            return False
        return self._poll()

    def raise_if_cancelled(self, detail: str = "") -> None:
        if self():
            raise OperatorCancelled(
                self._scope.kind, self._target_id, self._reason or "cancelled",
                "; ".join(part for part in (self._detail, detail) if part),
            )

    @property
    def detail(self) -> Optional[str]:
        """Why the stop happened, when it was not the operator's (a lost GPU lease)."""
        return self._detail


def cancel_checker(
    kind: str,
    target_id: Any,
    *,
    db: Any = None,
    min_interval_s: Optional[float] = None,
) -> CancelCheck:
    """A checker for the work loop.

    THROTTLED ON TIME, NOT CALL COUNT. Count throttles are wrong in both
    directions and this codebase proves it: the circuit convention's `% 5` over
    attribution batches can be twenty minutes of latency on a large model, while
    training's `% 25` over steps can be milliseconds. Each author guessed a
    number against their own unit cost and none of them travel.

    A time budget makes the caller's rule trivial: CALL THIS AT THE FINEST
    BOUNDARY AT WHICH YOU CAN CLEANLY ABANDON WORK — per token, per prompt, per
    batch. The throttle decides whether the call touches the database. At 2s a
    poll is ~0.05% overhead at any loop rate, and latency is bounded by
    `min_interval_s` plus one indivisible unit of work.

    THE COUNT THROTTLE IS GONE. `every=` existed only so the circuit and J-lens
    shims could keep their old semantics through the migration; both now use
    the time budget and nothing passes it.
    """
    return CancelCheck(get_scope(kind), target_id, db=db, min_interval_s=min_interval_s)


class CancelWatchdog:
    """Stop the enclosed block when its scope says stop — inside code with no callback.

    WHY THIS EXISTS. `load_dataset` is one blocking call, and its only in-process
    hook was tqdm. `datasets` binds its progress-bar class when the library is first
    imported, and the worker imports it at startup (tokenization, extraction and
    training services), so the tqdm swap in `download_dataset_task` never reached the
    bars that actually tick. On 2026-09-13 a download was cancelled and then deleted
    in the UI; it kept pulling a 313.7 GB dataset for another 30 minutes with its
    progress stuck at 0%, and the solo worker had to be SIGKILLed to free the queue.

    HOW. A daemon thread polls the scope (a fresh DB session per poll) and, on a stop,
    raises `OperatorCancelled` in the calling thread via `PyThreadState_SetAsyncExc`.
    That keeps cancellation cooperative: the exception surfaces at the next Python
    bytecode, `finally` blocks and the task's own `except OperatorCancelled` cleanup
    run, and the process survives — unlike killing a solo-pool worker, which strands
    `acks_late` messages. Delivery waits for any C call in progress to return (one
    file's read, one Arrow write), so latency is `interval_s` plus that unit.

    The exception is not injected once the block has exited, so a cancel that arrives
    after the work finished cannot surface in unrelated code.
    """

    def __init__(
        self,
        kind: str,
        target_id: Any,
        *,
        interval_s: float = DEFAULT_MIN_INTERVAL_S,
        checker: Any = None,
    ) -> None:
        self._kind = kind
        self._target_id = target_id
        self._interval_s = interval_s
        self._check = checker if checker is not None else cancel_checker(
            kind, target_id, min_interval_s=0.0
        )
        self._stop = None
        self._lock = None
        self._armed = False
        self._thread = None

    def __enter__(self) -> "CancelWatchdog":
        import threading

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._armed = True
        target_thread = threading.get_ident()
        self._thread = threading.Thread(
            target=self._watch,
            args=(target_thread,),
            name=f"cancel-watchdog:{self._kind}:{self._target_id}",
            daemon=True,
        )
        self._thread.start()
        return self

    def _watch(self, target_thread: int) -> None:
        import ctypes

        while not self._stop.wait(self._interval_s):
            if not self._check.poll_now():  # a failed poll returns False, never raises
                continue
            with self._lock:
                if not self._armed:
                    return
                self._armed = False
                kind, target_id = self._kind, self._target_id
                reason = getattr(self._check, "reason", None) or "cancelled"

                def _init(exc: OperatorCancelled) -> None:
                    OperatorCancelled.__init__(
                        exc, kind, target_id, reason, "stopped by the cancel watchdog"
                    )

                # CPython instantiates the class with no arguments at delivery, so the
                # scope, target and reason are bound into a subclass here.
                exc_type = type("CancelledByWatchdog", (OperatorCancelled,), {"__init__": _init})
                ctypes.pythonapi.PyThreadState_SetAsyncExc(
                    ctypes.c_ulong(target_thread), ctypes.py_object(exc_type)
                )
            return

    def __exit__(self, *exc_info: Any) -> None:
        with self._lock:
            self._armed = False
        self._stop.set()


# --------------------------------------------------------------------------
# Writing: the guard, and the request
# --------------------------------------------------------------------------

def is_cancelled(kind: str, status: Any) -> bool:
    """Does this status mean the operator stopped it, in this scope's terms?

    For the handful of callers that must distinguish "cancelled" from the other
    terminal states — `mark_completed` is the one that matters, since a finished
    run must not overwrite a cancellation with COMPLETED. Goes through the
    registry rather than comparing to a literal, so the vocabulary stays in the
    one place it is written down.
    """
    return _norm(status) in get_scope(kind).cancelled_values


def guard_allows(
    kind: str,
    current_status: Any,
    incoming_status: Any = None,
    *,
    writes_progress: bool = False,
) -> bool:
    """Would a write of this shape be accepted onto a row in this state?

    THE ONE STATEMENT OF THE RULE, so that the writers which cannot borrow
    `record_progress`'s session mechanics still share its semantics rather than
    growing a fourth nearly-identical guard. Two such writers exist and neither
    is going away: `ExtractionService.update_extraction_status` is async and
    holds an `AsyncSession`, and `NeuronpediaTask.update_export_progress`
    already has the row open in a context manager it also emits from.

    THE RULE: a terminal row accepts only an error message, or a deliberate
    terminal -> terminal transition.

      * live row                            -> anything
      * terminal + non-terminal status      -> refused entirely; this is the
        case that loses a cancellation
      * terminal + terminal status          -> allowed, so `cleanup_orphaned_*`
        can still fail an abandoned row
      * terminal + no status, but progress  -> refused; a cancelled export must
        not go on announcing "packaging, 60%"
      * terminal + error_message only       -> allowed, so a stopping task can
        record WHERE it stopped
    """
    scope = get_scope(kind)
    current = _norm(current_status)
    if current not in scope.terminal_values:
        return True
    incoming = _norm(incoming_status)
    if incoming is not None:
        return incoming in scope.terminal_values
    return not writes_progress


def record_progress(
    kind: str,
    target_id: Any,
    *,
    status: Optional[str] = None,
    progress: Optional[float] = None,
    error_message: Optional[str] = None,
    db: Any = None,
    **fields: Any,
) -> bool:
    """Write progress, refusing to resurrect a terminal row.

    THIS IS THE LOAD-BEARING HALF OF COOPERATIVE CANCELLATION. Cancellation is
    asynchronous by construction: the endpoint writes "cancelled" and the task
    notices at its next checkpoint. In between, the task is still reporting.
    Without this guard its next status write overwrites the cancellation and the
    request is silently lost — which is worse than having no cancel at all,
    because the operator was told it worked.

    Concretely: `services/extraction_db_service.update_progress` assigns status
    unconditionally and fires roughly every 10 samples, so a checker added to
    `extract_activations` without this would usually never see the flag.

    The rules, unchanged from the J-lens original because it already has the
    right shape:
      * terminal row + non-terminal status -> refuse, write NOTHING else, False
      * terminal -> terminal -> allow, so the janitors can still fail an
        abandoned row (`cleanup_orphaned_tasks`)
      * error_message-only onto a terminal row -> allow, so a cancelled task can
        record WHERE it stopped

    Returns whether a row was written. A caller that can retry needs to tell
    "no row yet" from "refused"; one that cannot simply ignores it.
    """
    scope = get_scope(kind)

    def _apply(session: Any) -> bool:
        model = scope.model()
        column = getattr(model, scope.id_field)
        row = (
            session.query(model)
            .filter(column == target_id)
            .populate_existing()
            .first()
        )
        if row is None:
            # LOUD, NOT SILENT. A progress write against a row that is gone
            # means the job is narrating into nothing — a deleted extraction
            # whose task is still holding the GPU. That warning was ignored 300
            # times in production once, which is why the task-start guard
            # exists too, but removing it entirely would take away the only
            # signal that the phantom job is running at all.
            logger.warning(
                "%s %s not found for progress update", scope.kind, target_id
            )
            return False

        current = _norm(getattr(row, scope.status_field, None))
        incoming = _norm(status)
        if not guard_allows(
            kind,
            current,
            status,
            writes_progress=progress is not None or bool(fields),
        ):
            logger.info(
                "Ignoring %s update for %s:%s — row is already %s",
                incoming or "progress", scope.kind, target_id, current,
            )
            return False

        now = datetime.now(timezone.utc)
        if status is not None:
            if (
                scope.started_at_field
                and incoming == "running"
                and getattr(row, scope.started_at_field, None) is None
            ):
                setattr(row, scope.started_at_field, now)
            if (
                scope.started_at_field
                and incoming == "completed"
                and getattr(row, scope.started_at_field, None) is None
            ):
                # A task that COMPLETED ran: its first `running` write lost the race with the row's insert (055,
                # 2026-12-17), so `started_at` would stay null on a finished task. A cancelled or failed one may
                # never have started, and keeps null.
                setattr(row, scope.started_at_field, now)
            if (
                scope.completed_at_field
                and incoming in scope.terminal_values
                and getattr(row, scope.completed_at_field, None) is None
            ):
                setattr(row, scope.completed_at_field, now)
            setattr(
                row,
                scope.status_field,
                _coerce_status(model, scope.status_field, status),
            )
        if progress is not None and scope.progress_field:
            # Clamped: a bar past 100% reads as a bug in the bar rather than in
            # whatever produced the number.
            setattr(row, scope.progress_field, max(0.0, min(100.0, float(progress))))
        if error_message is not None and scope.error_field:
            setattr(row, scope.error_field, str(error_message)[:2000])
        for key, value in fields.items():
            setattr(row, key, value)
        session.commit()
        return True

    try:
        if db is not None:
            return _apply(db)
        from .database import get_sync_db
        with get_sync_db() as session:
            return _apply(session)
    except Exception as exc:  # noqa: BLE001 - narration must not break the work
        logger.warning(
            "Could not record progress for %s:%s: %s", kind, target_id, exc
        )
        return False


@dataclass(frozen=True)
class CancelOutcome:
    requested: bool
    was_running: bool
    prior_status: Optional[str]
    detail: str


def request_cancel(
    kind: str,
    target_id: Any,
    *,
    reason: str = "cancelled by operator",
    celery_task_id: Optional[str] = None,
    db: Any = None,
) -> CancelOutcome:
    """Ask a job to stop. Writes the flag; the task notices at its checkpoint.

    ALSO ISSUES `revoke()`, ONCE, CENTRALLY — not as the mechanism, but for the
    one case it genuinely handles: a task that has not started never will.
    Doing it here means no endpoint has to remember it, and no endpoint can
    mistake it for the mechanism. `terminate=` is deliberately NOT passed: it
    only signals a pool child, solo has none, and passing it invites the reader
    to believe it stops a running task.
    """
    scope = get_scope(kind)

    def _apply(session: Any) -> CancelOutcome:
        model = scope.model()
        column = getattr(model, scope.id_field)
        row = (
            session.query(model)
            .filter(column == target_id)
            .populate_existing()
            .first()
        )
        if row is None:
            return CancelOutcome(False, False, None, "no such job")

        prior = _norm(getattr(row, scope.status_field, None))
        if prior in scope.terminal_values:
            return CancelOutcome(
                False, False, prior, f"already {prior}; nothing to cancel"
            )

        now = datetime.now(timezone.utc)
        if scope.request_field is not None:
            setattr(row, scope.request_field, now)
        else:
            setattr(
                row,
                scope.status_field,
                _coerce_status(model, scope.status_field, "cancelled"),
            )
            if scope.completed_at_field and getattr(row, scope.completed_at_field, None) is None:
                setattr(row, scope.completed_at_field, now)
        if scope.error_field:
            setattr(row, scope.error_field, str(reason)[:2000])
        session.commit()

        return CancelOutcome(
            True,
            prior not in (None, "queued", "pending"),
            prior,
            (
                "Cancellation requested. A running job stops at its next "
                "checkpoint, which is bounded by one indivisible unit of work."
                if prior not in (None, "queued", "pending")
                else "Job had not started; it will not run."
            ),
        )

    try:
        if db is not None:
            outcome = _apply(db)
        else:
            from .database import get_sync_db
            with get_sync_db() as session:
                outcome = _apply(session)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not request cancel for %s:%s: %s", kind, target_id, exc)
        return CancelOutcome(False, False, None, f"could not write the request: {exc}")

    if celery_task_id:
        revoke_queued(celery_task_id)
    return outcome


def revoke_queued(celery_task_id: Optional[str]) -> bool:
    """`revoke()` a task's message, WITHOUT `terminate` — the one place this project issues it.

    What it does: every worker that hears the broadcast adds the id to its in-memory revoked set
    and discards the message when it is delivered. What it does NOT do: remove the message from
    the queue (it stays visible until a worker takes it), survive a worker restart (the set is in
    memory), or reach a solo worker busy on a long task (the broadcast is not read while a task
    runs). So it is never the mechanism — the row is (`refuses_terminal_row`, `missing_row`) —
    only the case it genuinely handles: a message that has not started never will.

    ENH-006 G41: deleting an already-cancelled run used to skip this (the run was terminal, so
    `request_cancel` had nothing to write), leaving its message on the queue unrevoked. Returns
    whether the broadcast was sent; never raises.
    """
    if not celery_task_id:
        return False
    try:
        from .celery_app import celery_app
        celery_app.control.revoke(celery_task_id)
        return True
    except Exception:  # noqa: BLE001 - the row is the channel that matters
        logger.warning(
            "revoke() failed for %s; the row still carries the request",
            celery_task_id,
        )
        return False


def clear_cancel_request(kind: str, target_id: Any, *, db: Any = None) -> bool:
    """Clear a stale request so a RETRY of this job can run.

    THE MISSING HALF OF `request_field`. The three native-enum lifecycles record
    the operator's request in `cancel_requested_at`, and nothing ever cleared
    it — so once a download had been cancelled, every retry of it read the old
    timestamp on its first tqdm tick and abandoned immediately. Cancel a
    download once and it could never be downloaded again.

    Verified before fixing: a checker over a row whose `cancel_requested_at` is
    a leftover returns True on tick one.

    Called at task START, not at cancel time: the flag must survive until the
    task that is running has seen it.
    """
    scope = get_scope(kind)
    if scope.request_field is None:
        return False

    def _apply(session: Any) -> bool:
        model = scope.model()
        column = getattr(model, scope.id_field)
        row = (
            session.query(model)
            .filter(column == target_id)
            .populate_existing()
            .first()
        )
        if row is None or getattr(row, scope.request_field, None) is None:
            return False
        setattr(row, scope.request_field, None)
        session.commit()
        logger.info(
            "Cleared a stale cancellation request on %s:%s before starting",
            kind, target_id,
        )
        return True

    try:
        if db is not None:
            return _apply(db)
        from .database import get_sync_db
        with get_sync_db() as session:
            return _apply(session)
    except Exception as exc:  # noqa: BLE001 - must not block the work
        logger.warning("Could not clear the cancel request for %s:%s: %s",
                       kind, target_id, exc)
        return False


def row_state_of(kind: str, target_id: Any) -> Optional[str]:
    """`"missing"` when the scope's row does not exist, else its normalised status (ENH-006 G41).

    `terminal_status_of` answers None for a missing row and a live one alike; a queue reader that
    must tell "deleted" from "waiting" needs the difference."""
    from .database import get_sync_db

    scope = get_scope(kind)
    model = scope.model()
    with get_sync_db() as session:
        found = (
            session.query(getattr(model, scope.status_field))
            .filter(getattr(model, scope.id_field) == target_id)
            .first()
        )
    return "missing" if found is None else _norm(found[0])


def terminal_status_of(kind: str, target_id: Any) -> Optional[str]:
    """The row's status when it is TERMINAL in this scope; None when it is live or there is no row."""
    if target_id is None:
        return None
    from .database import get_sync_db

    scope = get_scope(kind)
    model = scope.model()
    with get_sync_db() as session:
        found = (
            session.query(getattr(model, scope.status_field))
            .filter(getattr(model, scope.id_field) == target_id)
            .first()
        )
    status = _norm(found[0]) if found else None
    return status if status in scope.terminal_values else None


#: Message header a GPU hand-off stamps when the job's row existed as it was republished (`gpu_job.requeue`).
ROW_SEEN_HEADER = "row_seen"


def row_seen_on(request: Any) -> bool:
    """Whether this delivery was republished by a hand-off that saw the job's row."""
    value = getattr(request, ROW_SEEN_HEADER, None)
    if value is None:
        value = (getattr(request, "headers", None) or {}).get(ROW_SEEN_HEADER)
    return bool(value)


def row_exists(kind: str, target_id: Any) -> bool:
    if target_id is None:
        return False
    from .database import get_sync_db

    scope = get_scope(kind)
    model = scope.model()
    with get_sync_db() as session:
        return session.query(getattr(model, scope.id_field)).filter(
            getattr(model, scope.id_field) == target_id).first() is not None


def refuses_terminal_row(kind: str, argument: Optional[str]):
    """Task-boundary decorator: a delivery for a row that has already ended does nothing, and acks.

    THE QUEUE AND THE ROW ARE TWO SOURCES OF TRUTH, AND ONLY THE ROW KNOWS. `task_acks_late` keeps a
    message until its task returns, a revoke lives only in the worker's memory, and a restart redelivers.
    So after any deploy, OOM or wedged worker, a queued message can be for a job the operator cancelled, and
    an unacked one for a job that finished. A task that writes `running` and carries on then raises a
    cancelled job from the dead and re-does a finished one over its own results. Seen live on 2026-11-02:
    `run_probe_monitor` messages for a cancelled run and for a run that had finished were both waiting for
    the next worker (ENH-006 D116 G12); the same loop cost a 53k-feature labeling job 13 hours in 2026-09.

    Outside `@gpu_job`, so the row is read before any precheck can hand the message on, and before any
    lease or model. RETURNS rather than raises, which is what acks the message. A row that cannot be read
    goes on to the task, whose own first write needs the same database, so an outage cannot pass for a yes.
    A row a route re-dispatches may declare this only if the route commits a live status BEFORE dispatching, as the
    circuit stages' `_guard_and_mark` does; otherwise a deliberate retry would be refused as a redelivery.
    `argument` names the task argument holding the row's id. None means the Celery task id, which is how `jlens_task`
    rows (`task_queue`) are keyed: there, a row that does not exist yet is simply not terminal.
    """
    def decorate(fn):
        import functools
        import inspect

        signature = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if argument is None:
                target_id = getattr(getattr(args[0] if args else None, "request", None), "id", None)
            else:
                target_id = signature.bind_partial(*args, **kwargs).arguments.get(argument)
            try:
                status = terminal_status_of(kind, target_id)
            except Exception:  # noqa: BLE001 - see the docstring
                logger.warning("Could not read %s:%s before starting; starting anyway", kind, target_id, exc_info=True)
                status = None
            if status is not None:
                logger.warning(
                    "%s:%s is already %s, so this delivery does nothing: row and artifacts left as they are",
                    kind, target_id, status,
                )
                return {"status": "skipped", "reason": f"already_{status}", "scope": kind, "target_id": target_id}
            # A ROW THAT EXISTED AND IS GONE WAS DELETED (2026-12-13). A missing row is normally "not created yet"
            # (the route dispatches before it opens the row), so it runs. But a delivery a hand-off republished
            # after SEEING the row carries `row_seen`: its row is gone because it was deleted, and the job must
            # not run unseen. A cancelled readout whose row was deleted came back after a rollout and ran.
            if argument is None and row_seen_on(getattr(args[0] if args else None, "request", None)):
                try:
                    gone = not row_exists(kind, target_id)
                except Exception:  # noqa: BLE001 - see the docstring
                    gone = False
                if gone:
                    logger.warning("%s:%s had a row that is now deleted, so this delivery does nothing",
                                   kind, target_id)
                    return {"status": "skipped", "reason": "row_deleted", "scope": kind, "target_id": target_id}
            return fn(*args, **kwargs)

        # Read by the registry test, through the imported task rather than its source.
        wrapper.__refuses_terminal_row__ = (kind, argument)
        return wrapper

    return decorate


def cooperative_cancel(kind: str):
    """Task-boundary decorator: turn OperatorCancelled into a canonical result.

    ONE return shape replaces the four in use today, so a caller never has to
    know which lifecycle it is reading:

        {"status": "cancelled", "scope": ..., "target_id": ..., "reason": ...,
         "detail": ...}

    The task RETURNING (rather than raising) is what acks the `acks_late`
    message — the property that matters, given a 12-hour visibility timeout.
    """
    def decorate(fn):
        import functools

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            try:
                return fn(*args, **kwargs)
            except OperatorCancelled as cancelled:
                tid = cancelled.target_id
                logger.info(
                    "%s:%s stopped by operator (%s) %s",
                    cancelled.scope, tid, cancelled.reason, cancelled.detail,
                )
                if cancelled.reason == GPU_LEASE_LOST:
                    # NOT THE OPERATOR'S STOP. Nothing made the row terminal:
                    # the job lost its GPU lease and stops as a FAILURE, with
                    # why. A scope whose status column has no "failed" still
                    # records the message.
                    message = f"Stopped: {cancelled.detail or 'its GPU lease was lost'}. Run it again."
                    if not record_progress(cancelled.scope, tid, status="failed", error_message=message):
                        record_progress(cancelled.scope, tid, error_message=message)
                # The row is ALREADY terminal — the endpoint set it, which is
                # how the task found out. Record only WHERE it stopped;
                # record_progress refuses to move a terminal row anyway.
                elif cancelled.detail:
                    record_progress(cancelled.scope, tid, error_message=cancelled.detail)
                return {
                    "status": "cancelled",
                    "scope": cancelled.scope,
                    "target_id": tid,
                    "reason": cancelled.reason,
                    "detail": cancelled.detail,
                }

        # Read by the Shape-D registry test, which must locate tasks through the
        # imported object rather than a regex over source — a source-scraping
        # guard fails open, twice observed in this repo.
        wrapper.__cooperative_cancel_scope__ = kind
        return wrapper

    return decorate
