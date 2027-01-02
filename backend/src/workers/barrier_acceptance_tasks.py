"""A barrier probe's steering acceptance as a GPU task (ENH-019 070 FR-070.8; FTDD §8; D37).

One task, one model load: the probe's model is placed (a split across cards is accepted, D37: the hook moves the
head to the card holding layer ℓ), then `services/barrier_acceptance.run_acceptance` generates every α arm, judges and
decides. Stages and progress go to the row through `record_progress`, which refuses to move a terminal row, so an
operator's cancel is never overwritten; the cancel itself is read per generation batch and per judged row
(`cancel_checker("barrier_acceptance", ...)`).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from ..core.cancellation import cooperative_cancel, refuses_terminal_row
from ..core.celery_app import celery_app
from ..core.clock import utc_now
from .base_task import DatabaseTask
from .gpu_job import gpu_job

logger = logging.getLogger(__name__)

TASK_NAME = "src.workers.barrier_acceptance_tasks.run_barrier_acceptance"


@celery_app.task(bind=True, base=DatabaseTask, name=TASK_NAME, max_retries=0)
@refuses_terminal_row("barrier_acceptance", "acceptance_id")
@gpu_job("barrier_acceptance", can_split=True)
@cooperative_cancel("barrier_acceptance")
def run_barrier_acceptance(self, acceptance_id: str, gpu_request: str = "auto") -> Dict[str, Any]:
    from ..core.cancellation import cancel_checker, get_scope, record_progress
    from ..models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from ..services import barrier_acceptance as service

    placement = None
    loaded: Optional[Dict[str, Any]] = None
    with self.get_db() as db:
        started = db.query(ProbeBarrierAcceptance).filter(
            ProbeBarrierAcceptance.id == acceptance_id,
            ProbeBarrierAcceptance.status.notin_(tuple(get_scope("barrier_acceptance").terminal_values)),
        ).update({"status": "running", "celery_task_id": self.request.id}, synchronize_session=False)
        db.commit()
        if not started:
            return {"status": "skipped", "reason": "ended_while_starting", "scope": "barrier_acceptance",
                    "target_id": acceptance_id}

        # The last stage reached, kept HERE: `row.stage` in this session's identity map is not refreshed by
        # `record_progress`, so reading it after a failure could name an earlier stage. `safe_error` keeps an
        # exception's text only before any prompt is read.
        reached: Dict[str, Optional[str]] = {"stage": None}

        def on_stage(stage: str, progress: float) -> None:
            reached["stage"] = stage
            record_progress("barrier_acceptance", acceptance_id, progress=round(progress * 100.0, 1), stage=stage)

        def model_loader(model_id: Optional[str]) -> Dict[str, Any]:
            nonlocal placement, loaded
            from ..models.model import Model
            from ..services.jlens_identity import model_revision
            from ..services.jlens_model_registry import estimate_weights_mb
            from ..services.steering_core import load_model_and_structure
            from .jlens_progress import place_on_card

            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            placement = place_on_card(self.request.id, gpu_request, required_mb=estimate_weights_mb(record),
                                      allow_shard=True)
            model, tokenizer, structure, _disable_cache, device = load_model_and_structure(
                model_id, db, placement.device, placement=placement)
            # D37: every card the model was placed on, by UUID (a split names several).
            cards = [str(u) for u in (getattr(placement, "uuids", None) or []) if u]
            row = db.query(ProbeBarrierAcceptance).filter(ProbeBarrierAcceptance.id == acceptance_id).first()
            if row is not None:
                row.gpu_uuid = cards[0] if cards else None
                row.gpu_uuids = cards
                # The Model row has NO revision column; the commit is read from the weights on disk.
                revision, unrecorded = model_revision(record)
                row.environment = {"model_id": model_id, "model_revision": revision,
                                   "model_revision_unrecorded": unrecorded,
                                   "load_dtype": str(getattr(model, "dtype", "")), "cards": cards,
                                   "device": str(device)}
                db.commit()
            loaded = {"model": model, "tokenizer": tokenizer, "structure": structure}
            return loaded

        try:
            return service.run_acceptance(
                db, acceptance_id, model_loader=model_loader, on_stage=on_stage,
                cancel_check=cancel_checker("barrier_acceptance", acceptance_id, db=db),
            )
        except service.AcceptanceFailed:
            raise
        except Exception as exc:
            row = db.query(ProbeBarrierAcceptance).filter(ProbeBarrierAcceptance.id == acceptance_id).first()
            if row is not None and row.status in ("pending", "running"):
                row.status = "failed"
                row.error_message = service.safe_error(exc, stage=reached["stage"])[:2000]
                row.recommended_alpha = None
                row.alpha_range = None
                row.completed_at = utc_now()
                db.commit()
            raise
        finally:
            loaded = None  # noqa: F841 - the assignment IS the release
            if placement is not None:
                from .jlens_progress import release_card

                release_card(placement)
