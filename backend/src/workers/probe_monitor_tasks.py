"""Celery tasks for probe monitors (032 FR-5–FR-12).

Four tasks: `run_probe_monitor` (GPU), `evaluate_probe_monitor` (GPU),
`score_probe_monitor` (GPU, short) and `run_probe_monitor_judge` (CPU, HTTP).

⚠ EVERY TASK NAME IS FULLY QUALIFIED, AND THAT IS NOT STYLE. `task_routes` globs
match the TASK NAME, not the module path — so a short name never matches
`src.workers.probe_monitor_tasks.*` and lands silently on the DEFAULT queue. This
estate has already put two GPU trainings on the wrong queue that way, and found it
only with a test that resolves every registered task's route.

⚠ THE ROW IS COMMITTED BY THE API BEFORE DISPATCH, AND THIS TASK REFUSES WITHOUT ONE.
That order is what makes `missing_row="cancelled"` correct on the cancel scope: a
missing row can only mean somebody deleted the run. When a fix once passed an id
without creating the row first, every UI extraction was silently refused for a week —
so the precondition lives beside the guard rather than in a comment elsewhere.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from pathlib import Path

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..core.clock import utc_now
from .base_task import DatabaseTask
from .gpu_job import gpu_job
from .websocket_emitter import (
    emit_probe_definition_built,
    emit_probe_definition_failed,
    emit_probe_definition_published,
    emit_probe_monitor_completed,
    emit_probe_monitor_failed,
    emit_probe_monitor_progress,
)

logger = logging.getLogger(__name__)


def _failure_detail(exc: BaseException) -> str:
    """`TypeName: message (file:line)` — actionable without the pod log.

    `str(IndexError(...))` is exactly "tuple index out of range": no type, no file,
    no line, and that string is all the UI would ever show.
    """
    import traceback

    where = ""
    tb = exc.__traceback__
    if tb is not None:
        frame = traceback.extract_tb(tb)[-1]
        where = f" ({frame.filename.rsplit('/', 1)[-1]}:{frame.lineno})"
    return f"{type(exc).__name__}: {exc}{where}"


def _stamp_finished(db, model_cls, row_id: str) -> None:
    """Record when a row stopped, for any terminal path that is not success.

    ⚠ ONLY THE SUCCESS PATH USED TO DO THIS. A failed or cancelled run kept `completed_at = NULL`,
    and the UI computes a duration as `completed_at or now` minus the start — so a run that died in
    minutes displayed hours, and the number grew on every refresh. The frontend now refuses to
    extrapolate for a terminal row as well, which covers the rows already in the database; this
    makes new ones right at the source.
    """
    row = db.query(model_cls).filter(model_cls.id == row_id).first()
    if row is not None and getattr(row, "completed_at", None) is None:
        row.completed_at = utc_now()
        db.commit()


def _require_row(db, model_cls, row_id: str, what: str):
    """Load a row or refuse. See the module docstring on why absence is an error."""
    row = db.query(model_cls).filter(model_cls.id == row_id).first()
    if row is None:
        raise ValueError(
            f"{what} {row_id} has no row. The API commits it before dispatch, so this "
            f"means it was deleted — the task stops rather than doing work nothing can read"
        )
    return row


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.run_probe_monitor",
    max_retries=0,
)
@refuses_terminal_row("probe_monitor_run", "run_id")
@gpu_job("probe_monitor_run")
def run_probe_monitor(self, run_id: str) -> Dict[str, Any]:
    """Render → pooled capture → layer selection → token capture → train → calibrate.

    Stages are written to the row as they begin, so a run that dies is diagnosable
    from the row alone: "failed at token_capture" and "failed at training" have
    different causes and different fixes.
    """
    from ..core.cancellation import OperatorCancelled, get_scope, record_progress
    from ..models.probe_monitor import ProbeMonitorRun
    from ..services.probe_monitor_run import execute_probe_run

    with self.get_db() as db:
        try:
            _require_row(db, ProbeMonitorRun, run_id, "probe monitor run")
            # IN ONE STATEMENT, because a cancel can land after `refuses_terminal_row` read the row, and
            # writing `running` over it would lose the cancel: `stage()`'s check would then read a live row.
            started = db.query(ProbeMonitorRun).filter(
                ProbeMonitorRun.id == run_id,
                ProbeMonitorRun.status.notin_(tuple(get_scope("probe_monitor_run").terminal_values)),
            ).update({"status": "running"}, synchronize_session=False)
            db.commit()
            if not started:
                logger.warning("Probe monitor run %s ended as this delivery started; it does nothing", run_id)
                return {"status": "skipped", "reason": "ended_while_starting",
                        "scope": "probe_monitor_run", "target_id": run_id}

            def on_stage(stage: str, progress: float, message: Optional[str] = None) -> None:
                # `record_progress` refuses to move a TERMINAL row, which is what stops
                # an in-flight write from overwriting the endpoint's CANCELLED seconds
                # after the operator asked to stop.
                record_progress(
                    "probe_monitor_run", run_id, progress=progress, stage=stage
                )
                emit_probe_monitor_progress(run_id, progress, stage=stage, message=message)

            result = execute_probe_run(db, run_id, on_stage=on_stage)
            emit_probe_monitor_completed(run_id, summary=result)
            return result
        except OperatorCancelled as cancelled:
            # `OperatorCancelled` derives from BaseException so an `except Exception`
            # cannot swallow it. Partial artifacts are KEPT and the row marked, because
            # a cancelled capture's memmap is often worth resuming from.
            logger.info("Probe monitor run %s cancelled on request", run_id)
            _stamp_finished(db, ProbeMonitorRun, run_id)
            emit_probe_monitor_progress(run_id, 0.0, stage="cancelled", status="cancelled")
            return {
                "status": "cancelled",
                "scope": cancelled.scope,
                "target_id": cancelled.target_id,
            }
        except Exception as exc:
            logger.exception("Probe monitor run %s failed", run_id)
            detail = _failure_detail(exc)
            row = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == run_id).first()
            if row is not None:
                row.status = "failed"
                row.error_message = detail[:2000]
                # ⚠ A TERMINAL ROW WITH NO `completed_at` COUNTS UP FOREVER IN THE UI. Only the
                # success path stamped it, so `pmr_5d81ad3b81f2` — which died within minutes —
                # displayed "Took 6h 36m 19s" beside "Finished —", growing every time the panel
                # refreshed. A duration is a fact about the past; a run that ended must record when.
                row.completed_at = utc_now()
                db.commit()
            emit_probe_monitor_failed(run_id, detail[:500])
            raise


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.evaluate_probe_monitor",
    max_retries=0,
)
@gpu_job("probe_monitor_run")
def evaluate_probe_monitor(self, probe_id: str, dataset_ids: list, sample_rows: Optional[int] = None) -> Dict[str, Any]:
    """Evaluate an existing probe on ADDITIONAL sets, then recompute its rung.

    Separate from the run because rung 2 and 3 are reached by adding evaluation sets
    to a probe that already exists — a probe should not have to be retrained to be
    measured on new data.

    ⚠ IT RAN FOR HOURS WITH NOTHING ANYWHERE SAYING HOW FAR IT HAD GOT (operator, 2026-11-27). Its row
    (`probe_evaluation`, opened by the route under this task's id) now moves: running, the rows scored
    of the rows planned and the view it is on (`jlens_progress.RowNarration`), then completed or failed.
    """
    from ..models.probe_monitor import ProbeMonitor
    from ..services.probe_monitor_run import evaluate_probe
    from ..services.gpu_job_claim import JobHandoff
    from .jlens_progress import PROBE_EVALUATION, RowNarration

    narration = RowNarration(self)
    narration.start()
    with self.get_db() as db:
        try:
            _require_row(db, ProbeMonitor, probe_id, "probe monitor")
            # Feature 041 T20: a sampled evaluation scores the view-and-size seeded rows.
            result = evaluate_probe(db, probe_id, list(dataset_ids), sample_rows=sample_rows,
                                    progress=narration.meter(PROBE_EVALUATION))
        except JobHandoff:
            # Re-queued under the same id to wait for a card: the row waits too, it has not failed.
            narration.requeued()
            raise
        except Exception as exc:
            logger.exception("Probe monitor evaluation %s failed", probe_id)
            narration.failed(exc)
            raise
    narration.completed()
    return result


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.recut_probe_windows",
    max_retries=0,
)
@gpu_job("probe_monitor_run")
def recut_probe_windows(
    self, probe_id: str, target_fpr: float, reason: str = "",
    expect_decision_digest: Optional[str] = None,
    require_positions: bool = False,
) -> Dict[str, Any]:
    """Re-score a probe's per-window negatives on the GPU, then move every bar together.

    ⚠ THE SLOW ARM OF A FAST OPERATION, AND IT EXISTS SO THE FAST ARM CAN REFUSE HONESTLY.
    Moving a global threshold is arithmetic over a stored array; moving a per-window bar is not,
    because a window changes which tokens enter each row's aggregate. A probe calibrated before
    the per-window arrays were kept therefore cannot have all its bars moved without the model —
    and moving only the global one would change nothing a consumer serves, since a per-window bar
    takes precedence over it. Rather than silently do nothing, the cheap path refuses and points
    here. After this has run once, that probe never needs it again.
    """
    from ..models.probe_monitor import ProbeMonitor
    from ..services.probe_monitor_run import recut_probe_windows_on_gpu

    with self.get_db() as db:
        try:
            _require_row(db, ProbeMonitor, probe_id, "probe monitor")
            return recut_probe_windows_on_gpu(
                db, probe_id, target_fpr=target_fpr, reason=reason,
                expect_decision_digest=expect_decision_digest,
                # Feature 040 S3 (review R1-5): the reader of `positions_not_recoverable`.
                require_positions=require_positions,
            )
        except Exception:
            logger.exception("Probe monitor window re-cut %s failed", probe_id)
            raise


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.score_probe_monitor",
    max_retries=0,
)
@gpu_job("probe_monitor_run")
def score_probe_monitor(
    self,
    probe_id: str,
    text: Optional[str] = None,
    messages: Optional[list] = None,
) -> Dict[str, Any]:
    """Score one input offline and return the per-token trace (FR-12).

    A GPU task rather than a synchronous route: loading a model in the API process
    would block the event loop for minutes and hold VRAM outside the lease system.
    """
    from ..models.probe_monitor import ProbeMonitor
    from ..services.probe_monitor_run import score_one

    with self.get_db() as db:
        _require_row(db, ProbeMonitor, probe_id, "probe monitor")
        return score_one(db, probe_id, text=text, messages=messages)


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.score_probe_family",
    max_retries=0,
)
@gpu_job("probe_monitor_run")
def score_probe_family(
    self, behaviour_key: str, member_ids: list, text: Optional[str] = None, messages: Optional[list] = None,
    blend_report_id: Optional[str] = None, candidates: Optional[list] = None, include_traces: bool = False,
) -> Dict[str, Any]:
    """Score ONE input with a whole family (Feature 041 FR-22, T18): one model load, every member through
    `score_one(…, loaded=…)`, each named candidate of a blend report applied with its recorded parameters.

    ⚠ ONE TASK PER INPUT (L14): an agent never sees a half-scored input. The result carries
    `behaviour_key`, which the family's result route checks (PT-8)."""
    import json as _json

    from ..models.probe_blend import ProbeBlendReport
    from ..services.probe_family_scoring import score_family

    with self.get_db() as db:
        report = resolved = None
        if blend_report_id:
            row = db.query(ProbeBlendReport).filter(ProbeBlendReport.id == blend_report_id).first()
            if row is None or not row.report_path:
                raise ValueError(f"blend report {blend_report_id} is gone or not done")
            from pathlib import Path as _Path

            report = _json.loads(_Path(row.report_path).read_bytes())
            resolved = row.resolved
        out = score_family(db, list(member_ids), text=text, messages=messages, report=report, resolved=resolved,
                           candidates=candidates, include_traces=include_traces, behaviour_key=behaviour_key)
        out["behaviour_key"] = behaviour_key
        return out


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.publish_probe_family",
    max_retries=0,
)
def publish_probe_family(self, behaviour_key: str, member_ids: list, repo_id: str, private: bool = True,
                         token: Optional[str] = None) -> Dict[str, Any]:
    """Every member's definition, the merged manifest and one README in ONE Hugging Face commit (Feature 041
    FR-24). On `processing` (an HTTP upload). ⚠ THE TOKEN IS NEVER PERSISTED OR LOGGED: an argument, used,
    and written nowhere — as the single publish."""
    from ..services.probe_definition_publisher import publish_family

    with self.get_db() as db:
        result = publish_family(db, list(member_ids), repo_id=repo_id, private=private, token=token)
        result["behaviour_key"] = behaviour_key
        return result


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.run_probe_monitor_judge",
    max_retries=0,
)
@refuses_terminal_row("probe_monitor_judge", "judge_run_id")
def run_probe_monitor_judge(self, judge_run_id: str) -> Dict[str, Any]:
    """The LLM-monitor baseline over the same sets (FR-11). CPU: it is HTTP calls.

    NOT a GPU job — the model is served by miServer, so taking a lease here would idle a
    card for the duration of a network-bound loop.
    """
    from ..models.probe_monitor import ProbeMonitorJudgeRun
    from ..services.probe_monitor_judge import execute_judge_run

    with self.get_db() as db:
        try:
            _require_row(db, ProbeMonitorJudgeRun, judge_run_id, "judge run")
            return execute_judge_run(db, judge_run_id)
        except Exception as exc:
            logger.exception("Probe monitor judge run %s failed", judge_run_id)
            detail = _failure_detail(exc)
            row = (
                db.query(ProbeMonitorJudgeRun)
                .filter(ProbeMonitorJudgeRun.id == judge_run_id)
                .first()
            )
            if row is not None:
                row.status = "failed"
                row.error_message = detail[:2000]
                row.completed_at = utc_now()      # same reason as the run's failure path above
                db.commit()
            raise


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.build_probe_definition",
    max_retries=0,
)
@gpu_job("probe_monitor_definition")
def build_probe_definition(
    self,
    probe_id: str,
    acknowledge_below_rung2: Optional[Dict[str, Any]] = None,
    actor: str = "operator",
    vector_count: int = 16,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Build a probe's definition, and move its task-queue row as it goes (ENH-006 G17).

    ⚠ THE BUILD WAS UNPOLLABLE. The route answered a Celery id and `get_task_status` reads the
    task queue, which had no row for it: 404 for every build. A refusal (the rung gate, an SAE
    with no HuggingFace home, a run in flight) was announced only over the WebSocket, so an agent
    polling `export_probe_definition` read "no built definition" forever. The route now opens a
    `task_queue` row (`probe_definition_build`) and this moves it: running, then completed, or
    failed with the refusal's reason or the exception. Located by the Celery id (`jlens_progress`),
    so a direct `.run()` (no id) writes nothing.
    """
    from .jlens_progress import mark_running, update_row

    task_id = getattr(getattr(self, "request", None), "id", None)
    if task_id:
        mark_running(task_id, progress=0.0)
    try:
        result = _build_definition(
            self, probe_id, acknowledge_below_rung2=acknowledge_below_rung2, actor=actor,
            vector_count=vector_count, seed=seed,
        )
    except BaseException as exc:
        if task_id:
            update_row(task_id, status="failed",
                       error_message=f"{type(exc).__name__}: {exc}"[:2000])
        raise
    if task_id:
        if result.get("status") == "refused":
            update_row(task_id, status="failed",
                       error_message=f"refused ({result.get('http_status')}): {result.get('reason')}"[:2000])
        else:
            # `built_stale` is a finished build whose file was invalidated on arrival: the row is
            # completed, and the probe's `definition_build.invalidated` says why. The result is kept first, so
            # whoever polls the row reads `built_stale`, what moved and the call that rebuilds, not a bare "completed".
            from ..services import task_results

            task_results.write(task_id, {k: v for k, v in result.items() if k != "path"})
            update_row(task_id, status="completed", progress=100.0)
    return result


def _build_definition(
    self,
    probe_id: str,
    acknowledge_below_rung2: Optional[Dict[str, Any]] = None,
    actor: str = "operator",
    vector_count: int = 16,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Build and cache a probe's `mistudio.probe-definition/v1` (033 FR-7, task 2.6).

    ⚠ A GPU JOB, BECAUSE THE TEST VECTORS ARE REAL FORWARD PASSES. The vectors go through
    `forward_scores` — the same code that produced this probe's metrics — so building one loads the
    model and runs it. Doing that on the CPU would produce vectors a consumer could not reproduce:
    fp16 against fp32 already moves a score, and a quantized model moves it further.
    """
    import json

    from ..core.cancellation import record_progress
    from ..core.config import settings
    from ..models.probe_monitor import ProbeMonitor
    from pathlib import Path

    from ..services.probe_definition_builder import (
        STAGED_KEY,
        ProbeExportRefused,
        build,
        definition_json_path,
        definition_parity_path,
        discard_staged,
        new_build_token,
        promote_files,
        staged_path,
        write_definition,
    )

    from .jlens_progress import record_gpu

    task_id = getattr(getattr(self, "request", None), "id", None)

    def on_placed(gpu_uuid, gpu_uuids):
        # The build's card(s) on ITS task-queue row (1+n GPUs); the run row keeps its training card.
        record_gpu(task_id, gpu_uuid, gpu_uuids, attempts=1)

    with self.get_db() as db:
        probe = _require_row(db, ProbeMonitor, probe_id, "probe monitor")
        try:
            definition, record = build(
                db,
                probe_id,
                acknowledge_below_rung2=acknowledge_below_rung2,
                actor=actor,
                vector_count=vector_count,
                seed=seed,
                on_placed=on_placed if task_id else None,
            )
        except ProbeExportRefused as refused:
            # A refusal is a RESULT, not a crash: the caller asked for something the evidence or
            # the configuration does not permit, and the reason is the useful part.
            logger.info("Probe definition for %s refused: %s", probe_id, refused)
            # ⚠ A REFUSAL IS ANNOUNCED. Returning quietly left the UI on "Build queued" with no
            # way to tell a refusal from a job still running.
            emit_probe_definition_failed(
                probe.run_id, probe_id, str(refused), refused=True
            )
            return {"status": "refused", "reason": str(refused), "http_status": refused.status}

        # F3 (069 review): a v2 build has written its weights file (and a barrier's sidecar) under STAGED names
        # (`record["staged"]`, popped here: never stored). The JSON is staged too. Nothing replaces the previous
        # build's files until the commit below, so a failure anywhere before it leaves the current document and the
        # files it names exactly as they were.
        staged = record.pop(STAGED_KEY, None) or {}
        token = staged.get("token") or new_build_token()
        pairs = [(Path(a), Path(b)) for a, b in staged.get("files") or []]
        path = definition_json_path(probe_id)
        staged_json = staged_path(path, token)

        from ..schemas.probe_identity import current_revision
        from ..services.next_calls import after_build_race
        from ..services.probe_definition_builder import mark_invalidated

        try:
            # ⚠ THE WRITE, THE SIZE AND THE DIGEST COME FROM ONE CALL. They used to be three
            # serialisations — the file indented, the sha and the byte count compact — so the row's
            # `definition_sha256` did not match the file it named, and the cap was checked against a
            # form 1.6x smaller than the one on disk. `write_definition` returns the measurements of
            # the bytes it wrote, and is not given the chance to serialise twice.
            written_bytes, written_sha = write_definition(definition, staged_json)

            # ⚠ THE BAR IS RE-READ UNDER A ROW LOCK BEFORE THE FILE IS RECORDED AS CURRENT (Feature 039,
            # C1 — a pre-existing race). `build` read the row minutes ago, before its GPU work; a re-cut
            # or a rung change committed since then would otherwise be overwritten by a file stating the
            # OLD bar, recorded as current. The file is written FIRST and the lock taken after, so no
            # lock is held across the GPU or the disk. "Same bar" is the decision digest AND the
            # revision AND the rung: a re-cut A → B → A gives digest A at two revisions (R-4), and a
            # rung change moves no digest at all.
            locked = (
                db.query(ProbeMonitor)
                .filter(ProbeMonitor.id == probe_id)
                .with_for_update()
                .populate_existing()
                .one()
            )
            resolved = record["resolved"]
            moved = []
            if locked.decision_digest != resolved.get("decision_digest"):
                moved.append("decision")
            if current_revision(locked.calibration_history) != resolved.get("decision_revision"):
                moved.append("decision revision")
            if int(locked.rung or 0) != int(resolved.get("rung") or 0):
                moved.append("rung")

            locked.definition_path = str(path)
            locked.definition_built_at = utc_now()
            locked.definition_sha256 = written_sha
            resolved["bytes"] = written_bytes
            resolved["sha256"] = written_sha
            locked.definition_build = record
            # What consumers holding this file hold — kept even when the file is stale on arrival.
            locked.built_detector_digest = resolved.get("detector_digest")
            stale = bool(moved)
            if stale:
                mark_invalidated(
                    locked,
                    reason=(
                        "rung changed during build" if moved == ["rung"]
                        else "decision changed during build"
                    ),
                    cause="build_race",
                )
            # F3: the files go into place under the row lock, just before the commit that records them: the
            # weights and sidecar first, the document last. A previous build's sidecar the new document does not
            # name (no acceptance qualifies now) is retired with them; the previous files are kept until the commit.
            parity = definition_parity_path(probe_id)
            retire = [parity] if pairs and parity not in {final for _s, final in pairs} and parity.exists() else []
            promotion = promote_files(pairs + [(staged_json, path)], token, retire=retire)
        except BaseException:
            discard_staged([s for s, _f in pairs] + [staged_json])
            raise
        try:
            db.commit()
        except BaseException:
            # The row still names the previous build, so the files must again be the previous build's.
            promotion.rollback()
            raise
        promotion.finish()
        record_progress("probe_monitor_run", locked.run_id, progress=None, db=db)
        identity = {
            key: resolved.get(key)
            for key in ("detector_digest", "decision_digest", "decision_revision")
        }
        result = {
            "status": "built_stale" if stale else "completed",
            "probe_id": probe_id,
            "path": str(path),
            "sha256": written_sha,
            "bytes": written_bytes,
            "vectors": resolved["vectors"],
            "identity": identity,
        }
        if stale:
            logger.info(
                "built_stale probe=%s moved=%s built_decision_digest=%s current_decision_digest=%s",
                probe_id, ",".join(moved), resolved.get("decision_digest"), locked.decision_digest,
            )
            result["moved"] = moved
            result["next"] = after_build_race(probe_id, rung=locked.rung)
        # ⚠ EMITTED AFTER THE COMMIT, so a UI that refetches on this event cannot read a row
        # that has not landed. The same ordering the run task uses.
        emit_probe_definition_built(
            locked.run_id,
            probe_id,
            {"sha256": written_sha, "bytes": written_bytes,
             "vectors": resolved["vectors"], "identity": identity, "stale": stale},
        )
        return result


@celery_app.task(
    bind=True,
    base=DatabaseTask,
    name="src.workers.probe_monitor_tasks.publish_probe_definition",
    max_retries=0,
)
def publish_probe_definition(
    self,
    probe_id: str,
    repo_id: str,
    private: bool = True,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Upload a built definition to HuggingFace (033 FR-8, task 4.2).

    ⚠ NOT A GPU JOB, AND ON THE `processing` QUEUE. It is an HTTP upload: on the GPU queue it
    would take a card's lease and hold it idle for the whole network-bound transfer, which is the
    same reasoning that put the judge run there.

    ⚠ THE TOKEN IS NEVER PERSISTED. It arrives as an argument, is used, and is not written to the
    row, the task result or a log line. A token in `task_queue.args` would be readable by anyone
    who can list tasks.
    """
    from ..models.probe_monitor import ProbeMonitor
    from ..services.probe_definition_publisher import publish

    with self.get_db() as db:
        probe = _require_row(db, ProbeMonitor, probe_id, "probe monitor")
        run_id = probe.run_id
        try:
            result = publish(db, probe_id, repo_id=repo_id, private=private, token=token)
        except Exception as exc:
            # ⚠ ANNOUNCED, then re-raised. Celery records the failure either way, but the UI
            # only ever learns from the socket — without this the publish sits on
            # "Publish queued" for good.
            #
            # ⚠ `str(exc)` and nothing more: a publish carries a HuggingFace token, and an
            # exception repr from this path can contain the request that failed.
            emit_probe_definition_failed(run_id, probe_id, str(exc))
            raise
        emit_probe_definition_published(
            run_id,
            probe_id,
            {k: v for k, v in (result or {}).items() if k in ("repo_id", "url", "files")},
        )
        return result
