"""
Celery tasks for steering operations.

These tasks run in a dedicated GPU worker process, providing:
- Process isolation (crashes don't affect API)
- Full GPU state reset in `finally` blocks after every task

Timeout behavior (CAVEAT — solo pool):
- soft_time_limit/time_limit are declared but the solo pool does NOT enforce
  them the way prefork does (there is no child process to SIGKILL). The
  effective timeout guard is the generation watchdog inside steering_service.
- Similarly, --max-tasks-per-child is ignored by the solo pool; memory cleanup
  relies on the `finally` blocks below (unload models, clear hooks,
  torch.cuda.empty_cache), not worker recycling.

Worker configuration (via celery.sh):
    celery -A src.core.celery_app worker \
        -Q steering \
        --pool=solo \
        --concurrency=1 \
        --max-tasks-per-child=1 \
        --loglevel=info \
        --hostname=steering@%h
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from celery import shared_task
from celery.exceptions import SoftTimeLimitExceeded

from ..core.celery_app import celery_app
from .websocket_emitter import emit_steering_progress
from .gpu_job import STEERING_LEASE_WAIT_S, gpu_job

logger_selfexit = logging.getLogger(__name__ + ".selfexit")

# ---------------------------------------------------------------------------
# Worker self-exit after each GENERATION task.
#
# The steering worker runs with --pool=solo, and Celery's
# --max-tasks-per-child is silently ignored by the solo pool — so the worker
# was surviving its task and holding the loaded model (~5 GB VRAM)
# indefinitely. The design intent is one fresh worker per task
# (_ensure_steering_worker_running kills+respawns), so after a generation
# task's result has been stored we trigger a warm shutdown.
#
# task_postrun fires after the result is stored; the short delay lets Celery
# finish the message lifecycle before SIGTERM lands. cleanup tasks are
# excluded — /steering/cleanup expects the worker to stay alive to answer.
# ---------------------------------------------------------------------------
_SELF_EXIT_TASKS = {"steering.compare", "steering.sweep", "steering.combined"}


def _pidfile_is_ours() -> bool:
    import os
    try:
        # Its card's PID file for a per-card worker (multi-GPU Phase 3), else
        # the single worker's.
        from ..services import steering_worker_card
        pid_file = steering_worker_card.pid_file(steering_worker_card.this_workers_card())
        return pid_file.exists() and int(pid_file.read_text().strip()) == os.getpid()
    except Exception:
        return False


def _schedule_self_exit(delay_seconds: float = 2.0) -> None:
    import os
    import signal
    import threading
    import time

    def _terminate():
        time.sleep(delay_seconds)
        logger_selfexit.info(
            "Steering task finished — warm-shutdown of solo worker (pid %s) to free GPU",
            os.getpid(),
        )
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=_terminate, daemon=True, name="steering-self-exit").start()


from celery.signals import task_postrun, task_prerun

from . import steering_worker_state as _worker_state

_STEERING_TASK_PREFIX = "steering."


@task_prerun.connect
def _steering_task_prerun(sender=None, task_id=None, **kwargs):
    # Busy marker: tells the SIGTERM handler to defer (mid-task SystemExit
    # crashed the solo pool) and tells the API's ensure-worker not to
    # SIGKILL a live generation (which stranded its acks_late message).
    if sender is not None and sender.name.startswith(_STEERING_TASK_PREFIX) \
            and _pidfile_is_ours():
        _worker_state.write_busy_marker(task_id or sender.name)


@task_postrun.connect
def _steering_task_postrun(sender=None, **kwargs):
    if sender is None or not _pidfile_is_ours():
        return
    if sender.name.startswith(_STEERING_TASK_PREFIX):
        deferred = _worker_state.shutdown_deferred
        _worker_state.clear_busy_marker()
        if sender.name in _SELF_EXIT_TASKS or deferred:
            _schedule_self_exit()

logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    name="steering.compare",
    queue="steering",
    soft_time_limit=150,  # SIGTERM after 150s
    time_limit=180,       # SIGKILL after 180s (guaranteed termination)
    max_retries=0,        # No retries for GPU tasks
    acks_late=True,       # Acknowledge after completion
    reject_on_worker_lost=True,  # Requeue if worker dies
    track_started=True,   # Track when task starts
)
@gpu_job("steering", handoff=False, wait_timeout_s=STEERING_LEASE_WAIT_S)
def steering_compare_task(
    self,
    request_dict: Dict[str, Any],
    sae_id: str,
    model_id: str,
    sae_path: str,
    model_path: Optional[str] = None,
    model_quantization: Optional[str] = None,
    sae_layer: Optional[int] = None,
    sae_d_model: Optional[int] = None,
    sae_n_features: Optional[int] = None,
    sae_architecture: Optional[str] = None,
    # MIS-E2E-064: every referenced SAE, so a cross-layer feature is decoded in
    # its own basis instead of the request-level one.
    sae_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute steering comparison in isolated worker process.

    This task:
    1. Loads model and SAE to GPU
    2. Generates unsteered baseline
    3. Generates steered outputs for each feature/strength
    4. Emits progress via WebSocket
    5. Returns result dict

    Args:
        request_dict: Serialized SteeringComparisonRequest as dict
        sae_id: SAE database ID
        model_id: Model identifier for HuggingFace loading
        sae_path: Path to SAE weights file
        model_path: Optional local path to model weights
        sae_layer: SAE layer index
        sae_d_model: SAE model dimension
        sae_n_features: Number of SAE features
        sae_architecture: SAE architecture type

    Returns:
        Dict containing steered and unsteered outputs

    Timeout behavior:
        - At 150s: SIGTERM sent, SoftTimeLimitExceeded raised
        - At 180s: SIGKILL sent, process terminated, GPU memory released
    """
    task_id = self.request.id
    logger.info(f"[Steering Task {task_id}] Starting steering comparison")

    try:
        # CRITICAL: Check for zombie processes holding GPU memory
        # This is a common issue when previous tasks were killed unexpectedly
        try:
            import subprocess
            gpu_apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if gpu_apps.returncode == 0 and gpu_apps.stdout.strip():
                # Check if any process holding GPU memory is a zombie
                import os
                for line in gpu_apps.stdout.strip().split("\n"):
                    if line.strip():
                        parts = line.split(",")
                        if len(parts) >= 2:
                            pid = int(parts[0].strip())
                            mem_mb = int(parts[1].strip())
                            # Check if this PID is a zombie
                            try:
                                with open(f"/proc/{pid}/status", "r") as f:
                                    status = f.read()
                                    if "State:\tZ" in status:
                                        raise RuntimeError(
                                            f"Zombie process {pid} is holding {mem_mb}MB GPU memory. "
                                            f"A system reboot is required to free this memory. "
                                            f"Steering cannot proceed until GPU memory is available."
                                        )
                            except FileNotFoundError:
                                pass  # Process doesn't exist, nvidia-smi data may be stale
        except subprocess.TimeoutExpired:
            logger.warning(f"[Steering Task {task_id}] nvidia-smi timeout during zombie check")
        except RuntimeError:
            raise  # Re-raise zombie detection errors
        except Exception as e:
            logger.warning(f"[Steering Task {task_id}] Zombie check failed: {e}")

        # CRITICAL: Clear GPU state at task start to prevent orphan context issues
        # This ensures we start with a clean GPU regardless of previous task state
        try:
            import torch
            if torch.cuda.is_available():
                # Only the cards steering already placed work on. A bare
                # synchronize() here created a CUDA context on index 0 (the
                # 12 GB card) before the task had chosen where to run.
                from ..services.steering_service import get_steering_service
                get_steering_service().synchronize()
                # Every card steering used: a bare empty_cache() released only
                # the current device, the first card of a split model.
                get_steering_service().empty_caches()
                # Force garbage collection to release any lingering tensors
                import gc
                gc.collect()
                logger.info(f"[Steering Task {task_id}] GPU cache cleared at task start")
        except Exception as e:
            logger.warning(f"[Steering Task {task_id}] Failed to clear GPU cache: {e}")

        # Emit initial progress
        emit_steering_progress(task_id, 0, "Initializing...")

        # Import service lazily to avoid GPU initialization at module load
        from ..services.steering_service import get_steering_service

        service = get_steering_service()

        # Define progress callback for WebSocket updates
        def progress_callback(percent: int, message: str):
            emit_steering_progress(
                task_id=task_id,
                percent=percent,
                message=message,
            )

        # Run the synchronous steering operation
        result = service.generate_comparison_sync(
            request_dict=request_dict,
            sae_path=sae_path,
            model_id=model_id,
            model_path=model_path,
            model_quantization=model_quantization,
            sae_layer=sae_layer,
            sae_d_model=sae_d_model,
            sae_n_features=sae_n_features,
            sae_architecture=sae_architecture,
            sae_meta_map=sae_meta_map,
            progress_callback=progress_callback,
        )

        # Emit completion
        _ok = emit_steering_progress(
            task_id=task_id,
            percent=100,
            message="Complete",
            result=result,
        )
        if not _ok:
            logger.warning(f"[Steering Task {task_id}] WebSocket emit for \'completed\' event failed — frontend may not update")

        logger.info(f"[Steering Task {task_id}] Completed successfully")
        return result

    except SoftTimeLimitExceeded:
        logger.warning(f"[Steering Task {task_id}] Soft time limit exceeded, cleaning up...")
        emit_steering_progress(
            task_id=task_id,
            percent=-1,
            message="Timeout - cleaning up",
            error="Task exceeded time limit (150s). Try reducing max_new_tokens or using fewer features.",
        )

        # Attempt graceful cleanup before SIGKILL
        try:
            from ..services.steering_service import get_steering_service
            service = get_steering_service()
            service.cleanup_gpu()
        except Exception as e:
            logger.error(f"[Steering Task {task_id}] Cleanup failed: {e}")

        raise  # Re-raise to mark task as failed

    except Exception as e:
        logger.exception(f"[Steering Task {task_id}] Failed: {e}")
        error_str = str(e)
        emit_steering_progress(
            task_id=task_id,
            percent=-1,
            message=f"Failed: {error_str[:200]}" if len(error_str) > 200 else f"Failed: {error_str}",
            error=error_str,  # Full error preserved for frontend error display
        )
        raise

    finally:
        # =================================================================
        # Cleanup: Clear hooks and reset state (keep model cached)
        # =================================================================
        # Models stay cached between tasks: clear hooks, reset model state,
        # clean the GPU cache on every card steering used.
        #
        # This said unloading a model dispatched by accelerate "corrupts state". What
        # is true (accelerate 1.12): a dispatched model's `.to()` is wrapped to
        # warn, and to RAISE when any module is offloaded, and moving it leaves
        # its AlignDevicesHooks sending tensors to the old cards. Unloading is
        # safe when the hooks are detached first and the model is not moved,
        # which `SteeringService._release_model` does for a split model.
        # `_clear_all_model_hooks` below only empties `_forward_hooks`;
        # accelerate's hooks live on `_hf_hook`/`forward` and are untouched.
        # =================================================================
        try:
            import torch
            import gc

            # 1. Clear hooks from cached models (but keep them loaded)
            try:
                from ..services.steering_service import get_steering_service
                service = get_steering_service()

                hooks_cleared = 0
                for mid, (model, _) in list(service._loaded_models.items()):
                    try:
                        cleared = service._clear_all_model_hooks(model)
                        hooks_cleared += cleared
                        service._reset_model_state(model)
                    except Exception:
                        pass

                if hooks_cleared > 0:
                    logger.info(f"[Steering Task {task_id}] Cleared {hooks_cleared} hooks")
            except Exception as e:
                logger.warning(f"[Steering Task {task_id}] Hook cleanup failed: {e}")

            # 2. Reset watchdog state
            try:
                from ..services.steering_service import _generation_watchdog
                if _generation_watchdog is not None:
                    _generation_watchdog._generation_active = False
                    _generation_watchdog._generation_start = None
            except Exception:
                pass

            # 3. GC and GPU cleanup
            gc.collect()
            if torch.cuda.is_available():
                from ..services.steering_service import get_steering_service
                get_steering_service().synchronize()
                # Every card steering used: a bare empty_cache() released only
                # the current device, the first card of a split model.
                get_steering_service().empty_caches()

            logger.info(f"[Steering Task {task_id}] Cleanup finished")

        except Exception as cleanup_error:
            logger.warning(f"[Steering Task {task_id}] Cleanup failed: {cleanup_error}")

        # NOTE: Worker restart is handled by the API, not here.
        # The API kills any existing worker before starting a new one,
        # ensuring each task gets a fresh Python/CUDA environment.


@celery_app.task(
    bind=True,
    name="steering.sweep",
    queue="steering",
    soft_time_limit=300,  # Sweeps take longer - 5 min soft limit
    time_limit=360,       # 6 min hard limit
    max_retries=0,
    acks_late=True,
    reject_on_worker_lost=True,
    track_started=True,
)
@gpu_job("steering", handoff=False, wait_timeout_s=STEERING_LEASE_WAIT_S)
def steering_sweep_task(
    self,
    request_dict: Dict[str, Any],
    sae_id: str,
    model_id: str,
    sae_path: str,
    model_path: Optional[str] = None,
    model_quantization: Optional[str] = None,
    sae_layer: Optional[int] = None,
    sae_d_model: Optional[int] = None,
    sae_n_features: Optional[int] = None,
    sae_architecture: Optional[str] = None,
    # MIS-E2E-064: accepted for symmetry with compare and combined. Sweep is
    # single-feature — `feature_idx`/`layer` sit on the request itself — so
    # there is no per-feature routing to do; the map's value here is that the
    # endpoint's shared resolver validated `request.layer == sae.layer` before
    # dispatch, which sweep never checked at all.
    sae_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute strength sweep in isolated worker process.

    Tests a single feature at multiple strength values and returns
    outputs for comparison. Useful for finding optimal steering strength.

    Args:
        request_dict: Serialized SteeringStrengthSweepRequest as dict
        sae_id: SAE database ID
        model_id: Model identifier for HuggingFace loading
        sae_path: Path to SAE weights file
        model_path: Optional local path to model weights
        sae_layer: SAE layer index
        sae_d_model: SAE model dimension
        sae_n_features: Number of SAE features
        sae_architecture: SAE architecture type

    Returns:
        Dict containing sweep results at different strength values
    """
    task_id = self.request.id
    logger.info(f"[Sweep Task {task_id}] Starting strength sweep")

    try:
        # CRITICAL: Check for zombie processes holding GPU memory
        try:
            import subprocess
            gpu_apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if gpu_apps.returncode == 0 and gpu_apps.stdout.strip():
                import os
                for line in gpu_apps.stdout.strip().split("\n"):
                    if line.strip():
                        parts = line.split(",")
                        if len(parts) >= 2:
                            pid = int(parts[0].strip())
                            mem_mb = int(parts[1].strip())
                            try:
                                with open(f"/proc/{pid}/status", "r") as f:
                                    status = f.read()
                                    if "State:\tZ" in status:
                                        raise RuntimeError(
                                            f"Zombie process {pid} is holding {mem_mb}MB GPU memory. "
                                            f"A system reboot is required to free this memory."
                                        )
                            except FileNotFoundError:
                                pass
        except subprocess.TimeoutExpired:
            logger.warning(f"[Sweep Task {task_id}] nvidia-smi timeout during zombie check")
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"[Sweep Task {task_id}] Zombie check failed: {e}")

        # CRITICAL: Clear GPU state at task start to prevent orphan context issues
        try:
            import torch
            if torch.cuda.is_available():
                # Only the cards steering already placed work on. A bare
                # synchronize() here created a CUDA context on index 0 (the
                # 12 GB card) before the task had chosen where to run.
                from ..services.steering_service import get_steering_service
                get_steering_service().synchronize()
                # Every card steering used: a bare empty_cache() released only
                # the current device, the first card of a split model.
                get_steering_service().empty_caches()
                import gc
                gc.collect()
                logger.info(f"[Sweep Task {task_id}] GPU cache cleared at task start")
        except Exception as e:
            logger.warning(f"[Sweep Task {task_id}] Failed to clear GPU cache: {e}")

        emit_steering_progress(task_id, 0, "Initializing sweep...")

        from ..services.steering_service import get_steering_service

        service = get_steering_service()

        def progress_callback(percent: int, message: str):
            emit_steering_progress(
                task_id=task_id,
                percent=percent,
                message=message,
            )

        result = service.generate_strength_sweep_sync(
            request_dict=request_dict,
            sae_path=sae_path,
            model_id=model_id,
            model_path=model_path,
            model_quantization=model_quantization,
            sae_layer=sae_layer,
            sae_d_model=sae_d_model,
            sae_n_features=sae_n_features,
            sae_architecture=sae_architecture,
            sae_meta_map=sae_meta_map,
            progress_callback=progress_callback,
        )

        _ok = emit_steering_progress(
            task_id=task_id,
            percent=100,
            message="Complete",
            result=result,
        )
        if not _ok:
            logger.warning(f"[Sweep Task {task_id}] WebSocket emit for 'completed' event failed — frontend may not update")

        logger.info(f"[Sweep Task {task_id}] Completed successfully")
        return result

    except SoftTimeLimitExceeded:
        logger.warning(f"[Sweep Task {task_id}] Soft time limit exceeded")
        emit_steering_progress(
            task_id=task_id,
            percent=-1,
            message="Timeout",
            error="Task exceeded time limit (300s). Try reducing number of strength values or max_new_tokens.",
        )
        try:
            from ..services.steering_service import get_steering_service
            get_steering_service().cleanup_gpu()
        except Exception:
            pass
        raise

    except Exception as e:
        logger.exception(f"[Sweep Task {task_id}] Failed: {e}")
        error_str = str(e)
        emit_steering_progress(
            task_id=task_id,
            percent=-1,
            message=f"Failed: {error_str[:200]}" if len(error_str) > 200 else f"Failed: {error_str}",
            error=error_str,  # Full error preserved for frontend error display
        )
        raise

    finally:
        # =================================================================
        # Cleanup: Clear hooks and reset state (keep model cached)
        # =================================================================
        try:
            import torch
            import gc

            try:
                from ..services.steering_service import get_steering_service, _generation_watchdog
                service = get_steering_service()

                hooks_cleared = 0
                for mid, (model, _) in list(service._loaded_models.items()):
                    try:
                        cleared = service._clear_all_model_hooks(model)
                        hooks_cleared += cleared
                        service._reset_model_state(model)
                    except Exception:
                        pass

                if hooks_cleared > 0:
                    logger.info(f"[Sweep Task {task_id}] Cleared {hooks_cleared} hooks")
            except Exception as e:
                logger.warning(f"[Sweep Task {task_id}] Hook cleanup failed: {e}")

            try:
                from ..services.steering_service import _generation_watchdog
                if _generation_watchdog is not None:
                    _generation_watchdog._generation_active = False
                    _generation_watchdog._generation_start = None
            except Exception:
                pass

            gc.collect()
            if torch.cuda.is_available():
                from ..services.steering_service import get_steering_service
                get_steering_service().synchronize()
                # Every card steering used: a bare empty_cache() released only
                # the current device, the first card of a split model.
                get_steering_service().empty_caches()

            logger.info(f"[Sweep Task {task_id}] Cleanup finished")

        except Exception as cleanup_error:
            logger.warning(f"[Sweep Task {task_id}] Cleanup failed: {cleanup_error}")

        # NOTE: Worker restart is handled by the API, not here.
        # The API kills any existing worker before starting a new one,
        # ensuring each task gets a fresh Python/CUDA environment.


@celery_app.task(
    bind=True,
    name="steering.cleanup",
    queue="steering",
    soft_time_limit=30,
    time_limit=60,
)
def cleanup_steering_gpu(self) -> Dict[str, Any]:
    """
    Release GPU memory held by the steering worker.

    This task runs on the steering queue and unloads all cached models
    and SAEs from GPU memory. Use this when done with steering to free
    VRAM for other tasks.

    Returns:
        Dict with counts of unloaded models and SAEs, plus memory stats.
    """
    import torch
    from ..ml.model_devices import empty_cache_on
    from ..services.steering_service import get_steering_service

    task_id = self.request.id
    logger.info(f"[Cleanup Task {task_id}] Starting GPU memory cleanup")

    try:
        service = get_steering_service()

        # Memory on the cards steering placed work on, read before the unload
        # forgets them. memory_allocated() with no device read the current
        # device — index 0 — wherever the model actually was.
        devices = service.cuda_devices() if torch.cuda.is_available() else []
        memory_before = sum(torch.cuda.memory_allocated(d) for d in devices) / 1024**3

        # Unload all models and SAEs
        result = service.unload_all()

        if torch.cuda.is_available():
            # The same cards measured above, every card of a split among them.
            empty_cache_on(devices)
        memory_after = sum(torch.cuda.memory_allocated(d) for d in devices) / 1024**3

        memory_freed = memory_before - memory_after

        logger.info(
            f"[Cleanup Task {task_id}] Complete: "
            f"unloaded {result['models_unloaded']} models, "
            f"{result['saes_unloaded']} SAEs, "
            f"freed {memory_freed:.2f}GB VRAM"
        )

        return {
            "success": True,
            "models_unloaded": result["models_unloaded"],
            "saes_unloaded": result["saes_unloaded"],
            "memory_freed_gb": round(memory_freed, 2),
        }

    except Exception as e:
        logger.exception(f"[Cleanup Task {task_id}] Failed: {e}")
        return {
            "success": False,
            "error": str(e),
            "models_unloaded": 0,
            "saes_unloaded": 0,
            "memory_freed_gb": 0,
        }


@celery_app.task(
    bind=True,
    name="steering.combined",
    queue="steering",
    # Must exceed the frontend COMBINED_TIMEOUT_MS (180s) so the worker isn't
    # SIGKILL'd before the client gives up (the old 120/150 were inverted —
    # backend died first). With the KV cache now kept for hook-compatible models
    # a combined run is a few seconds even at 20 features; this budget only
    # matters for a cold start + very long generation.
    soft_time_limit=210,  # SIGTERM at 210s
    time_limit=240,       # SIGKILL at 240s (4 min hard limit)
    max_retries=0,
    acks_late=True,
    reject_on_worker_lost=True,
    track_started=True,
)
@gpu_job("steering", handoff=False, wait_timeout_s=STEERING_LEASE_WAIT_S)
def steering_combined_task(
    self,
    request_dict: Dict[str, Any],
    sae_id: str,
    model_id: str,
    sae_path: str,
    model_path: Optional[str] = None,
    model_quantization: Optional[str] = None,
    sae_layer: Optional[int] = None,
    sae_d_model: Optional[int] = None,
    sae_n_features: Optional[int] = None,
    sae_architecture: Optional[str] = None,
    sae_meta_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Execute combined multi-feature steering in isolated worker process.

    This task applies ALL selected features simultaneously in a single generation
    pass, enabling exploration of synergistic effects and feature interactions.

    Args:
        request_dict: Serialized CombinedSteeringRequest as dict
        sae_id: SAE database ID
        model_id: Model identifier for HuggingFace loading
        sae_path: Path to SAE weights file
        model_path: Optional local path to model weights
        sae_layer: SAE layer index
        sae_d_model: SAE model dimension
        sae_n_features: Number of SAE features
        sae_architecture: SAE architecture type

    Returns:
        Dict containing combined steering output and optional baseline

    Timeout behavior:
        - At 120s: SIGTERM sent, SoftTimeLimitExceeded raised
        - At 150s: SIGKILL sent, process terminated, GPU memory released
    """
    task_id = self.request.id
    logger.info(f"[Combined Task {task_id}] Starting combined multi-feature steering")

    try:
        # CRITICAL: Check for zombie processes holding GPU memory
        try:
            import subprocess
            gpu_apps = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5
            )
            if gpu_apps.returncode == 0 and gpu_apps.stdout.strip():
                import os
                for line in gpu_apps.stdout.strip().split("\n"):
                    if line.strip():
                        parts = line.split(",")
                        if len(parts) >= 2:
                            pid = int(parts[0].strip())
                            mem_mb = int(parts[1].strip())
                            try:
                                with open(f"/proc/{pid}/status", "r") as f:
                                    status = f.read()
                                    if "State:\tZ" in status:
                                        raise RuntimeError(
                                            f"Zombie process {pid} is holding {mem_mb}MB GPU memory. "
                                            f"A system reboot is required to free this memory."
                                        )
                            except FileNotFoundError:
                                pass
        except subprocess.TimeoutExpired:
            logger.warning(f"[Combined Task {task_id}] nvidia-smi timeout during zombie check")
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"[Combined Task {task_id}] Zombie check failed: {e}")

        # CRITICAL: Clear GPU state at task start to prevent orphan context issues
        try:
            import torch
            if torch.cuda.is_available():
                # Only the cards steering already placed work on. A bare
                # synchronize() here created a CUDA context on index 0 (the
                # 12 GB card) before the task had chosen where to run.
                from ..services.steering_service import get_steering_service
                get_steering_service().synchronize()
                # Every card steering used: a bare empty_cache() released only
                # the current device, the first card of a split model.
                get_steering_service().empty_caches()
                import gc
                gc.collect()
                logger.info(f"[Combined Task {task_id}] GPU cache cleared at task start")
        except Exception as e:
            logger.warning(f"[Combined Task {task_id}] Failed to clear GPU cache: {e}")

        # Emit initial progress
        emit_steering_progress(task_id, 0, "Initializing...")

        # Import service lazily to avoid GPU initialization at module load
        from ..services.steering_service import get_steering_service

        service = get_steering_service()

        # Define progress callback for WebSocket updates
        def progress_callback(percent: int, message: str):
            emit_steering_progress(
                task_id=task_id,
                percent=percent,
                message=message,
            )

        # Run the synchronous combined steering operation
        result = service.generate_combined_sync(
            request_dict=request_dict,
            sae_path=sae_path,
            model_id=model_id,
            model_path=model_path,
            model_quantization=model_quantization,
            sae_layer=sae_layer,
            sae_d_model=sae_d_model,
            sae_n_features=sae_n_features,
            sae_architecture=sae_architecture,
            sae_meta_map=sae_meta_map,
            progress_callback=progress_callback,
        )

        # Emit completion
        _ok = emit_steering_progress(
            task_id=task_id,
            percent=100,
            message="Complete",
            result=result,
        )
        if not _ok:
            logger.warning(f"[Combined Task {task_id}] WebSocket emit for \'completed\' event failed — frontend may not update")

        logger.info(f"[Combined Task {task_id}] Completed successfully")
        return result

    except SoftTimeLimitExceeded:
        logger.warning(f"[Combined Task {task_id}] Soft time limit exceeded, cleaning up...")
        emit_steering_progress(
            task_id=task_id,
            percent=-1,
            message="Timeout - cleaning up",
            error="Task exceeded time limit (120s). Try reducing max_new_tokens.",
        )

        # Attempt graceful cleanup before SIGKILL
        try:
            from ..services.steering_service import get_steering_service
            service = get_steering_service()
            service.cleanup_gpu()
        except Exception as e:
            logger.error(f"[Combined Task {task_id}] Cleanup failed: {e}")

        raise  # Re-raise to mark task as failed

    except Exception as e:
        logger.exception(f"[Combined Task {task_id}] Failed: {e}")
        error_str = str(e)
        emit_steering_progress(
            task_id=task_id,
            percent=-1,
            message=f"Failed: {error_str[:200]}" if len(error_str) > 200 else f"Failed: {error_str}",
            error=error_str,
        )
        raise

    finally:
        # =================================================================
        # Cleanup: Clear hooks and reset state (keep model cached)
        # =================================================================
        try:
            import torch
            import gc

            try:
                from ..services.steering_service import get_steering_service, _generation_watchdog
                service = get_steering_service()

                hooks_cleared = 0
                for mid, (model, _) in list(service._loaded_models.items()):
                    try:
                        cleared = service._clear_all_model_hooks(model)
                        hooks_cleared += cleared
                        service._reset_model_state(model)
                    except Exception:
                        pass

                if hooks_cleared > 0:
                    logger.info(f"[Combined Task {task_id}] Cleared {hooks_cleared} hooks")
            except Exception as e:
                logger.warning(f"[Combined Task {task_id}] Hook cleanup failed: {e}")

            try:
                from ..services.steering_service import _generation_watchdog
                if _generation_watchdog is not None:
                    _generation_watchdog._generation_active = False
                    _generation_watchdog._generation_start = None
            except Exception:
                pass

            gc.collect()
            if torch.cuda.is_available():
                from ..services.steering_service import get_steering_service
                get_steering_service().synchronize()
                # Every card steering used: a bare empty_cache() released only
                # the current device, the first card of a split model.
                get_steering_service().empty_caches()

            logger.info(f"[Combined Task {task_id}] Cleanup finished")

        except Exception as cleanup_error:
            logger.warning(f"[Combined Task {task_id}] Cleanup failed: {cleanup_error}")
