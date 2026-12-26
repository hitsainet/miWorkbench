"""
Training service layer for business logic.

This module contains the TrainingService class which handles all
SAE training-related business logic and database operations.
"""

from typing import List, Optional, Dict, Any
from uuid import uuid4
from datetime import datetime, UTC
import asyncio

from sqlalchemy import select, func, or_, and_, cast
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.postgresql import JSONB

from ..models.training import Training, TrainingStatus
from ..models.training_metric import TrainingMetric
from ..schemas.training import TrainingCreate, TrainingUpdate


def _emit_training_event_sync(training_id: str, event: str, data: Dict[str, Any]):
    """Helper to emit WebSocket events synchronously from async context."""
    try:
        from ..workers.websocket_emitter import emit_training_progress
        emit_training_progress(training_id, event, data)
    except Exception as e:
        import logging
        logging.getLogger(__name__).warning(f"Failed to emit WebSocket event: {e}")



class UnprocessableTrainingRequest(ValueError):
    """A well-formed training request the data named cannot serve; the endpoint answers 422.

    A ValueError, so every caller that already handles the service's refusals still does.
    """


class InsufficientCheckpointDisk(Exception):
    """This training's checkpoints will not fit on the volume; the endpoint answers 409.

    DELIBERATELY NOT A ValueError. ``create_training``'s caller maps ValueError to
    400 — "you sent something invalid" — and this request is not invalid: it is
    well-formed, names real data, and would be accepted tomorrow on an emptier
    disk. What is in conflict is the state of the machine, which is what 409
    says. Inheriting from ValueError would have made this a 400 silently, by
    inheritance, with nobody having decided it.
    """

    def __init__(self, message: str, verdict: Any = None):
        super().__init__(message)
        self.verdict = verdict


async def checkpoint_disk_verdict(
    db: AsyncSession,
    hyperparameters: Dict[str, Any],
    *,
    training_id: Optional[str] = None,
    start_step: int = 0,
):
    """Is there room on the checkpoint volume for what this training would write?

    The async adapter onto ``checkpoint_disk.verdict_from_rows`` — the worker has
    its own sync one, and the RULE lives in neither, so the answer at create time
    and the answer at run time cannot drift.

    The checkpoints of other trainings are loaded ONLY when pruning is actually
    live (enabled and out of dry-run). With retention at its defaults nothing can
    be reclaimed, so the expensive load would compute a number that is discarded.
    """
    from sqlalchemy.orm import selectinload

    from ..models.app_setting import AppSetting
    from .checkpoint_disk import verdict_from_rows
    from .checkpoint_retention import SETTING_KEYS, policy_from_values

    setting_rows = (
        await db.execute(select(AppSetting).where(AppSetting.key.in_(SETTING_KEYS)))
    ).scalars().all()
    policy = policy_from_values({row.key: row.value for row in setting_rows})

    statement = select(Training)
    if policy.enabled and not policy.dry_run:
        statement = statement.options(selectinload(Training.checkpoints))
    rows = (await db.execute(statement)).scalars().all()

    return verdict_from_rows(
        hyperparameters,
        training_id=training_id,
        start_step=start_step,
        rows=list(rows),
        policy=policy,
    )

class TrainingService:
    """Service class for training job operations."""

    @staticmethod
    async def create_training(
        db: AsyncSession,
        training_data: TrainingCreate,
        gpu_request: Optional[str] = None,
    ) -> Training:
        """
        Create a new training job.

        Args:
            db: Database session
            training_data: Training creation data
            gpu_request: ``"auto"`` or a GPU UUID, as the endpoint resolved
                ``training_data.gpu``. When omitted it is resolved here, so a
                direct caller cannot silently drop a named card.

        Returns:
            Created training object

        Raises:
            ValueError: the request names a GPU this node does not have.
        """
        if gpu_request is None:
            from .gpu_placement import AUTO, GpuPlacementError, resolve_request

            try:
                gpu_request = resolve_request(getattr(training_data, "gpu", AUTO))
            except GpuPlacementError as exc:
                raise ValueError(str(exc)) from exc

        # Generate training ID
        training_id = f"train_{uuid4().hex[:8]}"

        # Convert hyperparameters to dict
        hyperparameters_dict = training_data.hyperparameters.model_dump()
        # 057 FR-057.1, .2, .4, .5, .6: the row RECORDS the defaults the run uses (λ from the advice table, the loss
        # convention, aux_k, the dead window, centring). Only absent keys are filled (FTID T11).
        from ..core.framework_defaults import resolve_training_defaults
        hyperparameters_dict = resolve_training_defaults(hyperparameters_dict)

        # Resolve the effective extraction list up-front (extraction_ids takes
        # precedence; extraction_id kept for backward compat)
        extraction_ids = training_data.extraction_ids or (
            [training_data.extraction_id] if training_data.extraction_id else None
        )
        primary_extraction_id = extraction_ids[0] if extraction_ids else training_data.extraction_id
        primary_dataset_id = training_data.dataset_ids[0] if training_data.dataset_ids else ""

        # --- Existence validation (fail fast at API time, not mid-training) ---
        # A missing model/extraction otherwise produces a queued job that dies
        # in the Celery worker instead of a clean 400 to the caller.
        from ..models.model import Model
        from ..models.activation_extraction import ActivationExtraction

        model = (
            await db.execute(select(Model).where(Model.id == training_data.model_id))
        ).scalar_one_or_none()
        if not model:
            raise ValueError(f"Model not found: {training_data.model_id}")

        if extraction_ids:
            requested_hooks = list(hyperparameters_dict.get("hook_types") or ["residual"])
            for ext_id in extraction_ids:
                found = (
                    await db.execute(
                        select(ActivationExtraction.id, ActivationExtraction.hook_types)
                        .where(ActivationExtraction.id == ext_id)
                    )
                ).first()
                if not found:
                    raise ValueError(f"Activation extraction not found: {ext_id}")
                # EVERY REQUESTED HOOK, IN EVERY EXTRACTION (review R1-A, A5). The worker
                # reads layer_{L}_{hook}.npy per SAE and refused a missing hook only at
                # load, after the job was queued and had waited for its card.
                missing = [hook for hook in requested_hooks if hook not in (found.hook_types or [])]
                if missing:
                    raise UnprocessableTrainingRequest(
                        f"Activation extraction {ext_id} holds hook types {list(found.hook_types or [])} "
                        f"and this training asks for {requested_hooks}: it has no activations for "
                        f"{missing}. Extract those hook types, or train on {list(found.hook_types or [])}."
                    )

        if "total_steps" not in hyperparameters_dict:
            raise ValueError("hyperparameters.total_steps is required")

        # WILL ITS CHECKPOINTS FIT? (debt R2D-7 / R3D-15) Refused here, before a row
        # exists and before anything is queued, because the alternative is finding out
        # mid-run: a full disk raises inside the loop, the task's handler marks the run
        # FAILED, and a FAILED run's checkpoints are precisely what its resume needs.
        # The message carries the arithmetic (forecast, free, reserve) so the refusal
        # names its own remedy.
        verdict = await checkpoint_disk_verdict(db, hyperparameters_dict)
        if not verdict.fits:
            raise InsufficientCheckpointDisk(verdict.message(), verdict)

        # Create training record
        db_training = Training(
            id=training_id,
            model_id=training_data.model_id,
            dataset_id=primary_dataset_id,  # Backward compat
            dataset_ids=training_data.dataset_ids,  # Multi-dataset field
            extraction_id=primary_extraction_id,  # Backward compat FK
            extraction_ids=extraction_ids,  # Multi-extraction field
            status=TrainingStatus.PENDING.value,
            progress=0.0,
            current_step=0,
            total_steps=hyperparameters_dict['total_steps'],
            hyperparameters=hyperparameters_dict,
            # The worker reads this at start; a resume re-reads the same row, so
            # a resumed run asks for the card the user chose.
            gpu_request=gpu_request,
        )

        db.add(db_training)
        await db.commit()
        await db.refresh(db_training)

        # Emit training:created event
        _emit_training_event_sync(
            training_id=training_id,
            event="created",
            data={
                "training_id": training_id,
                "model_id": training_data.model_id,
                "dataset_ids": training_data.dataset_ids,
                "dataset_id": primary_dataset_id,  # Backward compat
                "status": TrainingStatus.PENDING.value,
                "total_steps": hyperparameters_dict['total_steps'],
            }
        )

        return db_training

    @staticmethod
    async def get_training(
        db: AsyncSession,
        training_id: str
    ) -> Optional[Training]:
        """
        Get a training job by ID.

        Args:
            db: Database session
            training_id: Training job ID

        Returns:
            Training object or None if not found
        """
        result = await db.execute(
            select(Training).where(Training.id == training_id)
        )
        return result.scalar_one_or_none()

    @staticmethod
    async def list_trainings(
        db: AsyncSession,
        model_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
        status: Optional[TrainingStatus] = None,
        skip: int = 0,
        limit: int = 100,
    ) -> tuple[List[Training], int]:
        """
        List training jobs with optional filtering.

        Args:
            db: Database session
            model_id: Filter by model ID
            dataset_id: Filter by dataset ID
            status: Filter by status
            skip: Number of records to skip
            limit: Maximum number of records to return

        Returns:
            Tuple of (list of trainings, total count)
        """
        # Build query with filters
        query = select(Training)
        filters = []

        if model_id:
            filters.append(Training.model_id == model_id)
        if dataset_id:
            # Check if dataset_id is contained in the dataset_ids JSONB array
            # Uses @> operator: dataset_ids @> '["dataset_id"]'::jsonb
            filters.append(Training.dataset_ids.contains([dataset_id]))
        if status:
            filters.append(Training.status == status.value)

        if filters:
            query = query.where(and_(*filters))

        # Get total count
        count_query = select(func.count()).select_from(Training)
        if filters:
            count_query = count_query.where(and_(*filters))
        total_result = await db.execute(count_query)
        total = total_result.scalar()

        # Get paginated results
        query = query.order_by(Training.created_at.desc()).offset(skip).limit(limit)
        result = await db.execute(query)
        trainings = list(result.scalars().all())

        return trainings, total

    @staticmethod
    async def get_status_counts(
        db: AsyncSession,
        model_id: Optional[str] = None,
        dataset_id: Optional[str] = None,
    ) -> Dict[str, int]:
        """
        Get counts of trainings by status, with optional filtering.

        Args:
            db: Database session
            model_id: Filter by model ID
            dataset_id: Filter by dataset ID

        Returns:
            Dictionary with counts for each status
        """
        # Build base filters (not including status)
        base_filters = []
        if model_id:
            base_filters.append(Training.model_id == model_id)
        if dataset_id:
            # Check if dataset_id is contained in the dataset_ids JSONB array
            base_filters.append(Training.dataset_ids.contains([dataset_id]))

        # Count all trainings
        count_query = select(func.count()).select_from(Training)
        if base_filters:
            count_query = count_query.where(and_(*base_filters))
        total_result = await db.execute(count_query)
        all_count = total_result.scalar() or 0

        # Count running trainings
        running_filters = base_filters + [Training.status == TrainingStatus.RUNNING.value]
        count_query = select(func.count()).select_from(Training).where(and_(*running_filters))
        running_result = await db.execute(count_query)
        running_count = running_result.scalar() or 0

        # Count completed trainings
        completed_filters = base_filters + [Training.status == TrainingStatus.COMPLETED.value]
        count_query = select(func.count()).select_from(Training).where(and_(*completed_filters))
        completed_result = await db.execute(count_query)
        completed_count = completed_result.scalar() or 0

        # Count failed trainings
        failed_filters = base_filters + [Training.status == TrainingStatus.FAILED.value]
        count_query = select(func.count()).select_from(Training).where(and_(*failed_filters))
        failed_result = await db.execute(count_query)
        failed_count = failed_result.scalar() or 0

        return {
            "all": all_count,
            "running": running_count,
            "completed": completed_count,
            "failed": failed_count,
        }

    @staticmethod
    async def update_training(
        db: AsyncSession,
        training_id: str,
        training_update: TrainingUpdate
    ) -> Optional[Training]:
        """
        Update a training job.

        Args:
            db: Database session
            training_id: Training job ID
            training_update: Update data

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        # Update fields — explicit allow-list, never a blind loop
        # (MIS-E2E-106; the same sink as MIS-E2E-071).
        # A narrow request schema at the route closes today's hole; this closes
        # the NEXT one, when someone adds a field to the internal schema or
        # wires a new caller. `cluster_profile_service` and `circuit_service`
        # are the in-repo references for this shape.
        _WRITABLE = {
            "status", "progress", "current_step", "current_loss",
            "current_l0_sparsity", "current_dead_neurons",
            "current_learning_rate", "error_message", "error_traceback",
        }

        update_data = training_update.model_dump(exclude_unset=True)
        rejected = set(update_data) - _WRITABLE
        if rejected:
            raise ValueError(
                f"TrainingService.update_training refused unknown fields: "
                f"{sorted(rejected)}"
            )
        for field, value in update_data.items():
            if field == 'status' and value:
                setattr(db_training, field, value.value)
            else:
                setattr(db_training, field, value)

        await db.commit()
        await db.refresh(db_training)

        return db_training

    @staticmethod
    async def delete_training(
        db: AsyncSession,
        training_id: str
    ) -> Optional[Dict[str, Any]]:
        """
        Delete a training job from database with progress tracking and return file paths for background cleanup.

        This method:
        1. Manually deletes related records (extraction jobs, checkpoints, metrics, features)
        2. Emits WebSocket progress after each deletion step
        3. Deletes the training database record
        4. Returns training directory path for the caller to queue background deletion

        Args:
            db: Database session
            training_id: Training job ID

        Returns:
            Dictionary with deletion info, or None if not found
        """
        from sqlalchemy import text
        from ..workers.websocket_emitter import emit_deletion_progress
        from ..models.extraction_job import ExtractionJob
        from ..models.checkpoint import Checkpoint
        from pathlib import Path
        from ..core.config import settings

        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        # Small delay to allow frontend WebSocket subscription to establish
        import asyncio
        await asyncio.sleep(0.2)

        # Helper to run emit in thread pool (prevents blocking async event loop)
        async def emit_async(training_id: str, task: str, status: str, message: str, count: int = None):
            """Run emit_deletion_progress in thread pool to avoid blocking async loop."""
            try:
                await asyncio.to_thread(emit_deletion_progress, training_id, task, status, message, count)
            except Exception as e:
                # Log but don't fail deletion on emit errors
                import logging
                logging.getLogger(__name__).warning(f"Failed to emit deletion progress: {e}")

        # Capture training directory path before deletion
        # Training directory structure: /data/trainings/{training_id}/
        # checkpoint_dir is: /data/trainings/{training_id}/checkpoints/
        if db_training.checkpoint_dir:
            # Extract training dir from checkpoint_dir
            training_dir = str(Path(db_training.checkpoint_dir).parent)
        else:
            # Construct training dir if checkpoint_dir was never set
            training_dir = str(settings.data_dir / "trainings" / training_id)

        # Manual deletion with progress tracking
        # Step 1: Delete extraction jobs
        await emit_async(training_id, "extractions", "in_progress", "Deleting extraction jobs...")
        extraction_count_result = await db.execute(
            select(func.count()).select_from(ExtractionJob).where(ExtractionJob.training_id == training_id)
        )
        extraction_count = extraction_count_result.scalar() or 0
        if extraction_count > 0:
            await db.execute(
                text("DELETE FROM extraction_jobs WHERE training_id = :training_id"),
                {"training_id": training_id}
            )
            await db.commit()
            await emit_async(training_id, "extractions", "completed", f"Deleted {extraction_count} extraction job(s)", extraction_count)
        else:
            await emit_async(training_id, "extractions", "completed", "No extraction jobs to delete")

        # Step 2: Delete checkpoints
        await emit_async(training_id, "checkpoints", "in_progress", "Deleting checkpoints...")
        checkpoint_count_result = await db.execute(
            select(func.count()).select_from(Checkpoint).where(Checkpoint.training_id == training_id)
        )
        checkpoint_count = checkpoint_count_result.scalar() or 0
        if checkpoint_count > 0:
            await db.execute(
                text("DELETE FROM checkpoints WHERE training_id = :training_id"),
                {"training_id": training_id}
            )
            await db.commit()
            await emit_async(training_id, "checkpoints", "completed", f"Deleted {checkpoint_count} checkpoint(s)", checkpoint_count)
        else:
            await emit_async(training_id, "checkpoints", "completed", "No checkpoints to delete")

        # Step 3: Delete training metrics
        await emit_async(training_id, "metrics", "in_progress", "Deleting training metrics...")
        metrics_count_result = await db.execute(
            select(func.count()).select_from(TrainingMetric).where(TrainingMetric.training_id == training_id)
        )
        metrics_count = metrics_count_result.scalar() or 0
        if metrics_count > 0:
            await db.execute(
                text("DELETE FROM training_metrics WHERE training_id = :training_id"),
                {"training_id": training_id}
            )
            await db.commit()
            await emit_async(training_id, "metrics", "completed", f"Deleted {metrics_count} training metric(s)", metrics_count)
        else:
            await emit_async(training_id, "metrics", "completed", "No training metrics to delete")

        # Step 4: Delete features (cascades to activations and analysis cache)
        await emit_async(training_id, "features", "in_progress", "Deleting features...")
        from ..models.feature import Feature
        feature_count_result = await db.execute(
            select(func.count()).select_from(Feature).where(Feature.training_id == training_id)
        )
        feature_count = feature_count_result.scalar() or 0
        if feature_count > 0:
            # This will cascade delete feature_activations and feature_analysis_cache
            await db.execute(
                text("DELETE FROM features WHERE training_id = :training_id"),
                {"training_id": training_id}
            )
            await db.commit()
            await emit_async(training_id, "features", "completed", f"Deleted {feature_count} feature(s)", feature_count)
        else:
            await emit_async(training_id, "features", "completed", "No features to delete")

        # Step 5: Delete training database record
        await emit_async(training_id, "database", "in_progress", "Removing training record...")
        await db.delete(db_training)
        await db.commit()
        await emit_async(training_id, "database", "completed", "Removed training record")

        return {
            "deleted": True,
            "training_id": training_id,
            "training_dir": training_dir,
        }

    @staticmethod
    async def start_training(
        db: AsyncSession,
        training_id: str,
        celery_task_id: str
    ) -> Optional[Training]:
        """
        Mark a training job as started.

        Args:
            db: Database session
            training_id: Training job ID
            celery_task_id: Celery task ID

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        db_training.status = TrainingStatus.INITIALIZING.value
        db_training.celery_task_id = celery_task_id
        db_training.started_at = datetime.now(UTC)

        await db.commit()
        await db.refresh(db_training)

        return db_training

    @staticmethod
    async def pause_training(
        db: AsyncSession,
        training_id: str
    ) -> Optional[Training]:
        """
        Pause a training job.

        Args:
            db: Database session
            training_id: Training job ID

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        if db_training.status not in [TrainingStatus.RUNNING.value, TrainingStatus.INITIALIZING.value]:
            return None  # Can only pause running/initializing jobs

        db_training.status = TrainingStatus.PAUSED.value

        await db.commit()
        await db.refresh(db_training)

        # Emit training:status_changed event
        _emit_training_event_sync(
            training_id=training_id,
            event="status_changed",
            data={
                "training_id": training_id,
                "status": TrainingStatus.PAUSED.value,
                "current_step": db_training.current_step,
                "progress": db_training.progress,
            }
        )

        return db_training

    @staticmethod
    async def resume_training(
        db: AsyncSession,
        training_id: str,
        celery_task_id: Optional[str] = None
    ) -> Optional[Training]:
        """
        Resume a paused or crashed training job from its newest complete checkpoint.

        Args:
            db: Database session
            training_id: Training job ID
            celery_task_id: New Celery task ID (if restarting)

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        # PAUSED **OR FAILED**. A crashed run — a killed worker, an OOM, a node that
        # rebooted — is reaped to FAILED with its checkpoints intact, and
        # `resume_training_task` already continues from the newest COMPLETE one,
        # refusing when there is none. Before this, the only recoveries a crash left
        # were Finalize (keep the SAE as it stood at that checkpoint and train no
        # further) and Retry (start again at step 0), so a crash at step 120,000 of
        # 150,000 threw away every step — while the machinery to continue it existed
        # and worked. CANCELLED is deliberately excluded: that run was stopped on
        # purpose, and resuming it would undo the operator's decision.
        if db_training.status not in (TrainingStatus.PAUSED.value, TrainingStatus.FAILED.value):
            return None

        resuming_after_a_crash = db_training.status == TrainingStatus.FAILED.value
        db_training.status = TrainingStatus.RUNNING.value
        if resuming_after_a_crash:
            # THE ROW MUST STOP CLAIMING IT CRASHED. Left as they were, a RUNNING row
            # still carries the previous failure's message and traceback and a
            # `completed_at` saying it finished — a record contradicting itself, and
            # the UI would show a crash banner over a live run.
            db_training.error_message = None
            db_training.error_traceback = None
            db_training.completed_at = None
        if celery_task_id:
            db_training.celery_task_id = celery_task_id

        await db.commit()
        await db.refresh(db_training)

        # Emit training:status_changed event
        _emit_training_event_sync(
            training_id=training_id,
            event="status_changed",
            data={
                "training_id": training_id,
                "status": TrainingStatus.RUNNING.value,
                "current_step": db_training.current_step,
                "progress": db_training.progress,
            }
        )

        return db_training

    @staticmethod
    async def stop_training(
        db: AsyncSession,
        training_id: str
    ) -> Optional[Training]:
        """
        Stop a training job (cancel).

        Args:
            db: Database session
            training_id: Training job ID

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        if db_training.status in [TrainingStatus.COMPLETED.value, TrainingStatus.FAILED.value, TrainingStatus.CANCELLED.value]:
            return None  # Already terminal state

        db_training.status = TrainingStatus.CANCELLED.value
        db_training.completed_at = datetime.now(UTC)

        await db.commit()
        await db.refresh(db_training)

        # Emit training:status_changed event
        _emit_training_event_sync(
            training_id=training_id,
            event="status_changed",
            data={
                "training_id": training_id,
                "status": TrainingStatus.CANCELLED.value,
                "current_step": db_training.current_step,
                "progress": db_training.progress,
            }
        )

        return db_training

    @staticmethod
    async def mark_training_failed(
        db: AsyncSession,
        training_id: str,
        error_message: str,
        error_traceback: Optional[str] = None
    ) -> Optional[Training]:
        """
        Mark a training job as failed.

        Args:
            db: Database session
            training_id: Training job ID
            error_message: Error message
            error_traceback: Full error traceback

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        db_training.status = TrainingStatus.FAILED.value
        db_training.error_message = error_message
        db_training.error_traceback = error_traceback
        db_training.completed_at = datetime.now(UTC)

        await db.commit()
        await db.refresh(db_training)

        # Emit training:status_changed event
        _emit_training_event_sync(
            training_id=training_id,
            event="failed",
            data={
                "training_id": training_id,
                "status": TrainingStatus.FAILED.value,
                "error_message": error_message,
                "current_step": db_training.current_step,
                "progress": db_training.progress,
            }
        )

        return db_training

    @staticmethod
    async def mark_training_completed(
        db: AsyncSession,
        training_id: str
    ) -> Optional[Training]:
        """
        Mark a training job as completed.

        Args:
            db: Database session
            training_id: Training job ID

        Returns:
            Updated training object or None if not found
        """
        db_training = await TrainingService.get_training(db, training_id)
        if not db_training:
            return None

        db_training.status = TrainingStatus.COMPLETED.value
        db_training.progress = 100.0
        db_training.completed_at = datetime.now(UTC)

        await db.commit()
        await db.refresh(db_training)

        # Emit training:completed event
        _emit_training_event_sync(
            training_id=training_id,
            event="completed",
            data={
                "training_id": training_id,
                "status": TrainingStatus.COMPLETED.value,
                "final_loss": db_training.current_loss,
                "total_steps": db_training.total_steps,
                "progress": 100.0,
            }
        )

        return db_training

    @staticmethod
    async def add_metric(
        db: AsyncSession,
        training_id: str,
        step: int,
        loss: float,
        **kwargs
    ) -> TrainingMetric:
        """
        Add a training metric record.

        Args:
            db: Database session
            training_id: Training job ID
            step: Training step
            loss: Total loss
            **kwargs: Additional metric fields

        Returns:
            Created training metric object
        """
        db_metric = TrainingMetric(
            training_id=training_id,
            step=step,
            loss=loss,
            **kwargs
        )

        db.add(db_metric)
        await db.commit()
        await db.refresh(db_metric)

        return db_metric

    @staticmethod
    async def get_metrics(
        db: AsyncSession,
        training_id: str,
        start_step: Optional[int] = None,
        end_step: Optional[int] = None,
        limit: int = 1000,
        aggregate_only: bool = False,
    ) -> List[TrainingMetric]:
        """
        Get training metrics for a job.

        Args:
            db: Database session
            training_id: Training job ID
            start_step: Start step (inclusive)
            end_step: End step (inclusive)
            limit: Maximum number of records
            aggregate_only: Only the aggregate rows (layer_idx NULL): one per logged
                step, however many SAEs the run trains. A logged step writes one row
                per SAE and one held-out row per SAE beside its aggregate, so a
                window of N raw rows holds N / (1 + 2 x layers x hook types) steps;
                on a 5-layer, 3-hook run a card asking for 400 rows got 12 steps
                (review R1-A, A5).

        Returns:
            List of training metrics
        """
        query = select(TrainingMetric).where(TrainingMetric.training_id == training_id)
        if aggregate_only:
            query = query.where(TrainingMetric.layer_idx.is_(None))

        if start_step is not None:
            query = query.where(TrainingMetric.step >= start_step)
        if end_step is not None:
            query = query.where(TrainingMetric.step <= end_step)

        # Order by step DESC to get the latest metrics, then reverse to show in chronological order
        query = query.order_by(TrainingMetric.step.desc()).limit(limit)

        result = await db.execute(query)
        metrics = list(result.scalars().all())
        # Reverse to return in ascending step order (oldest first within the window)
        return metrics[::-1]
