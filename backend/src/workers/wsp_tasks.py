"""ENH-010 044 Celery tasks (FTDD §6 `workers/wsp_tasks.py`).

* `capture_wsp_heldout` (queue `extraction`, a GPU job): the held-out capture of FR-1 (`services/wsp_capture.py`).
* `build_wsp_bundle`, `import_wsp_candidate` (queue `wsp`, CPU): with tasks 6.6 and 8.6.
* `evaluate_wsp_experiment`, `advance_wsp_experiments` (queue `wsp`): the experiment driver's evaluation and its beat
  (044 FTASKS 13.2, train W-2, `services/wsp_experiments.py`). They read miForge, so the `wsp` worker carries
  `MIFORGE_API_URL` (k8s/base/backend.yaml, docker-compose.yml).

Routes are exact task names in `core/celery_app.py` (test_wsp_worker_manifest.py, test_audit_mutation_pins.py).
"""
from __future__ import annotations

import logging
import traceback
from typing import Any, Dict, List, Optional

from ..core.celery_app import celery_app
from .base_task import DatabaseTask
from .gpu_job import gpu_job

logger = logging.getLogger(__name__)

#: `progress_detail.kind` of an import task row whose import was refused (`import_wsp_candidate`).
REFUSED_KIND = "wsp_import_refused"


@celery_app.task(bind=True, base=DatabaseTask, name="src.workers.wsp_tasks.capture_wsp_heldout", max_retries=0)
@gpu_job("probe_monitor_run")
def capture_wsp_heldout(self, probe_id: str, capture_ids: List[str]) -> Dict[str, Any]:
    """Capture each held-out set of `capture_ids` for `probe_id`, then check its parity (FR-1).

    Narrated like an evaluation (2026-11-27): the route's `wsp_heldout_capture` task-queue row moves with the
    rows captured of the rows planned and the set it is on (`jlens_progress.RowNarration`)."""
    from ..services.wsp_capture import run_captures
    from ..services.gpu_job_claim import JobHandoff
    from .jlens_progress import WSP_HELDOUT_CAPTURE, RowNarration

    narration = RowNarration(self)
    narration.start()
    with self.get_db() as db:
        try:
            outcome = run_captures(db, probe_id, list(capture_ids), progress=narration.meter(WSP_HELDOUT_CAPTURE))
        except JobHandoff:
            narration.requeued()
            raise
        except Exception as exc:
            narration.failed(exc)
            raise
    narration.completed()
    return outcome


@celery_app.task(bind=True, base=DatabaseTask, name="src.workers.wsp_tasks.build_wsp_bundle", max_retries=0)
def build_wsp_bundle(self, bundle_id: str, heldout_view_ids: Optional[List[str]] = None,
                     supplement_view_ids: Optional[List[str]] = None,
                     used_heldout: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """Build one bundle (FR-2, FR-4): practice rebuild, overlap checks, files, baselines, manifest (CPU). The request's
    named held-out sets and supplements (FU-7a C1, C2), and the held-out uses miForge reported to the route, travel
    with the task; None = every ready held-out set, no supplement, no use known.

    The route's `wsp_bundle_build` task-queue row (train W-2, 2026-11-28) moves with the build: running, the stage it is
    in (`progress_detail`: stage k of n), then completed, or failed with the bundle's own error (a refusal's
    `code: message`). A build that finds its row no longer `building` leaves the task row as the row's state says."""
    from ..services.wsp_bundle import BUILD_STAGES, build_bundle_row
    from ..models.wsp import WspBundle
    from .jlens_progress import WSP_BUNDLE_BUILD, RowNarration, update_row

    narration = RowNarration(self)
    narration.start()

    def stage(name: str) -> None:
        index = BUILD_STAGES.index(name)
        narration.write(100.0 * index / len(BUILD_STAGES),
                        {"kind": WSP_BUNDLE_BUILD, "bundle_id": bundle_id, "stage": name, "stage_index": index,
                         "stage_count": len(BUILD_STAGES)})

    with self.get_db() as db:
        try:
            result = build_bundle_row(db, bundle_id, heldout_view_ids=heldout_view_ids,
                                      supplement_view_ids=supplement_view_ids, used_heldout=used_heldout,
                                      stage=stage)
        except Exception as exc:
            narration.failed(exc)
            raise
        if result.get("status") == "ready":
            narration.completed()
        elif narration.task_id and narration.has_row:
            error = db.query(WspBundle.error).filter(WspBundle.id == bundle_id).scalar()
            update_row(narration.task_id, status="failed",
                       error_message=str(error or result.get("skipped") or result.get("status"))[:2000])
    return result


@celery_app.task(bind=True, base=DatabaseTask, name="src.workers.wsp_tasks.import_wsp_candidate", max_retries=0)
def import_wsp_candidate(self, run_document: Dict[str, Any], patch_manifest: Dict[str, Any], edit_npz_b64: str,
                         acknowledgement: Any = None, experiment_id: Optional[str] = None) -> Dict[str, Any]:
    """Import one verdicted candidate (FR-8, CPU): every check again, then the probe, P23, bar, evaluations, rung.
    A refusal is the task's answer (`{"refused": code, ...}`), never a retry.

    Its `wsp_candidate_import` task-queue row (opened by the route under this task's id, 2026-11-27) is what
    `get_task_status` answers: `running`, then `completed` naming the NEW probe (`jlens_progress.complete_as`), or
    `failed` with `refused <code>: <message>` or the exception. A refusal's whole answer is also on the row's
    `progress_detail` (`{"kind": "wsp_import_refused", "code", "message", ...}`; ENH-019 071 barrier half: a
    `coverage_regressed` names, per set, the lost row ids composed and per sub-barrier), so the experiment view and
    `get_task_status` show it, not only its sentence. `experiment_id` (FR-14, the experiment import): the new
    probe names its experiment (`probe_monitors.wsp_experiment_id`), which the experiment then reads as `imported`.

    A nonlinear candidate is re-scored on a card when its score call was (`wsp_import.rescoring_device`), so the
    card's memory goes back when the import ends, imported, refused or failed (`release_cards`). Live, 2027-01-01:
    this idle worker kept 5.6 GB after two barrier imports, and miServer's next model load found the card full."""
    from ..services import wsp_import
    from ..services.nonlinear_wsp_score import release_cards
    from . import jlens_progress

    task_id: str = getattr(self.request, "id", None) or ""   # "" = run directly: no row
    has_row = bool(task_id) and jlens_progress.mark_running(task_id, progress=0.0)

    def failed(message: str, detail: Optional[Dict[str, Any]] = None) -> None:
        if has_row:
            jlens_progress.update_row(task_id, status="failed", error_message=message[:2000], progress_detail=detail)

    try:
        with self.get_db() as db:
            try:
                result = wsp_import.import_candidate(db, run_document=run_document, patch_manifest=patch_manifest,
                                                     edit_npz=wsp_import.decode_arrays(edit_npz_b64),
                                                     acknowledgement=acknowledgement, experiment_id=experiment_id)
            except wsp_import.ImportRefused as refused:
                logger.warning("WSP candidate import refused: %s", refused.code)
                failed(f"refused {refused.code}: {refused.message}", {"kind": REFUSED_KIND, **refused.detail()})
                return {"refused": refused.code, **refused.detail()}
            except Exception as exc:
                traceback.clear_frames(exc.__traceback__)   # re-raised, and its frames hold the heads
                failed(f"{type(exc).__name__}: {exc}")
                raise
    finally:
        release_cards()
    if has_row:
        jlens_progress.complete_as(task_id, result["probe_id"])
    return result


@celery_app.task(bind=True, base=DatabaseTask, name="src.workers.wsp_tasks.evaluate_wsp_experiment", max_retries=0)
def evaluate_wsp_experiment(self, experiment_id: str) -> Dict[str, Any]:
    """Call miForge's `evaluate` for one experiment's candidate and store the verdict and its id (FR-12, P71; R1B-X8).
    Its `wsp_experiment_evaluation` task-queue row (opened before the send, `wsp_experiments.dispatch_evaluate`) is
    running while miForge scores every head through this app's scorer, then completed, or failed with miForge's
    refusal or why it could not be asked; the experiment then reads `verdicted`, or `awaiting_evaluation` with why."""
    from ..services import wsp_experiments
    from ..services.miforge_wsp_client import MiForgeWsp, Refused, Unavailable
    from .jlens_progress import RowNarration, update_row

    narration = RowNarration(self)
    # Review W-2 (2026-11-28): the row is NOT marked running here. `evaluate` claims it (queued → running, once) under
    # the experiment's lock, and only then is it narrated; a copy that cannot claim it asks miForge nothing.
    with self.get_db() as db:
        try:
            with MiForgeWsp() as forge:
                result = wsp_experiments.evaluate(db, forge, experiment_id, task_id=narration.task_id,
                                                  on_claimed=narration.start)
        except (Refused, Unavailable) as exc:
            handed_off = wsp_experiments.handed_off(exc)
            if handed_off is not None:
                # miForge took the candidate: it replays the run and evaluates the candidate itself (debt
                # 2026-12-26). The hand-off is this task's answer, not a failure; the experiment stays
                # `awaiting_evaluation` and the beat reads the verdict when miForge has one.
                if narration.task_id:
                    update_row(narration.task_id, status="completed", progress=100.0, progress_detail=handed_off)
                return {"experiment_id": experiment_id, "handed_off": handed_off}
            if narration.task_id:
                update_row(narration.task_id, status="failed", error_message=str(exc)[:2000])
            return {"experiment_id": experiment_id, "failed": str(exc)}
        except Exception as exc:
            if narration.task_id:   # before the claim too: a row left `queued` would read in flight forever
                update_row(narration.task_id, status="failed", error_message=f"{type(exc).__name__}: {exc}"[:2000])
            raise
    if "skipped" in result:
        return result   # `evaluate` failed this task's row with why (never a completed one), or left it to the first
                        # execution when this copy is a duplicate of one still running (W-5 D3)
    narration.completed()
    return result


@celery_app.task(bind=True, base=DatabaseTask, name="src.workers.wsp_tasks.rescore_wsp_experiment", max_retries=0)
def rescore_wsp_experiment(self, experiment_id: str, candidate_id: str, settings: Dict[str, Any]) -> Dict[str, Any]:
    """Call miForge's `rescore` for one experiment's candidate (2026-12-26): miForge scores every head through this
    app's scorer again with `settings` and stores a NEW verdict (`GET /wsp/experiments/{id}/rescores` reads it). Its
    `wsp_experiment_rescore` task-queue row is running while miForge scores, then completed, or failed with why."""
    from ..services.miforge_wsp_client import MiForgeWsp, Refused, Unavailable
    from .jlens_progress import RowNarration, update_row

    narration = RowNarration(self)
    narration.start()
    try:
        with MiForgeWsp() as forge:
            verdict = forge.rescore(candidate_id, settings)
    except (Refused, Unavailable) as exc:
        if narration.task_id:
            update_row(narration.task_id, status="failed", error_message=str(exc)[:2000])
        return {"experiment_id": experiment_id, "failed": str(exc)}
    except Exception as exc:
        if narration.task_id:
            update_row(narration.task_id, status="failed", error_message=f"{type(exc).__name__}: {exc}"[:2000])
        raise
    narration.completed()
    return {"experiment_id": experiment_id, "candidate_id": candidate_id, "verdict_id": verdict.get("verdict_id"),
            "verdict": verdict.get("value")}


@celery_app.task(bind=True, base=DatabaseTask, name="src.workers.wsp_tasks.advance_wsp_experiments", max_retries=0)
def advance_wsp_experiments(self) -> Dict[str, Any]:
    """The beat (FTDD §6): every open experiment one step on, so an experiment moves while nobody reads it. miForge
    not configured or not answering is a no-op that says why; a page read takes the same steps."""
    from ..models.wsp import WspExperiment
    from ..services import wsp_experiments
    from ..services.miforge_wsp_client import MiForgeWsp, Unavailable

    with self.get_db() as db:
        rows = db.query(WspExperiment).filter(WspExperiment.status.in_(wsp_experiments.OPEN_STATUSES)).all()
        # A list refreshes only its page, so the ended-but-changeable rows (a candidate miForge may evaluate on its
        # side; a verdict whose probe may land) move here too, least recently read first, a bounded number per beat:
        # a `status` filter and a list's `total` then read current states (review of f5799b9ea, 2026-12-18).
        rows += (db.query(WspExperiment)
                 .filter(WspExperiment.status.in_(wsp_experiments.BEAT_STALE_STATUSES))
                 .order_by(WspExperiment.last_synced_at.asc().nullsfirst(), WspExperiment.id)
                 .limit(wsp_experiments.BEAT_STALE_LIMIT).all())
        if not rows:
            return {"advanced": 0}
        try:
            forge = MiForgeWsp()
        except Unavailable as down:
            return {"advanced": 0, "unavailable": down.reason}
        with forge:
            reason = wsp_experiments.refresh(db, forge, rows)
    return {"advanced": len(rows), "unavailable": reason}
