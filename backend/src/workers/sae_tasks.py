"""
Celery tasks for SAE management operations.

This module contains background tasks for downloading SAEs from HuggingFace,
uploading SAEs to HuggingFace, and format conversion operations.
"""

import asyncio
import logging
import shutil
import traceback
from pathlib import Path
from typing import Optional

from celery import Task

from ..core.celery_app import celery_app
from ..core.config import settings
from ..core.database import get_sync_db
from ..models.external_sae import ExternalSAE, SAEStatus
from .websocket_emitter import emit_sae_download_progress, emit_sae_upload_progress

logger = logging.getLogger(__name__)


# Retry configuration
MAX_RETRIES = 3
RETRY_BACKOFF = 60  # seconds


class SAETask(Task):
    """Base task class for SAE operations with retry logic."""

    autoretry_for = (Exception,)
    retry_backoff = True
    retry_backoff_max = 300  # max 5 minutes between retries
    retry_jitter = True
    max_retries = MAX_RETRIES


def update_sae_status(
    sae_id: str,
    status: SAEStatus,
    progress: float = 0.0,
    error_message: Optional[str] = None,
    **kwargs,
):
    """Update SAE status in database."""
    with get_sync_db() as db:
        sae = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
        if sae:
            sae.status = status.value
            sae.progress = progress
            if error_message:
                sae.error_message = error_message
            # Update any additional fields
            for key, value in kwargs.items():
                if hasattr(sae, key):
                    setattr(sae, key, value)
            db.commit()


def linked_model_repo(sae_id: str) -> Optional[str]:
    """The Hub repo of the model the SAE row is linked to (its ``model_id``), or None."""
    from ..models.model import Model

    with get_sync_db() as db:
        sae = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
        if sae is None or not sae.model_id:
            return None
        model = db.query(Model).filter(Model.id == sae.model_id).first()
        return model.repo_id if model is not None else None


@celery_app.task(
    bind=True,
    base=SAETask,
    name="sae.download",
    queue="sae",
    time_limit=1800,  # 30 minutes max
    soft_time_limit=1500,  # 25 minutes soft limit
)
def download_sae_task(
    self: Task,
    sae_id: str,
    repo_id: str,
    filepath: str,
    access_token: Optional[str] = None,
    revision: Optional[str] = None,
    hub_auth: str = "anonymous",
) -> dict:
    """
    Download SAE from HuggingFace and convert to miWorkbench format.

    This task:
    1. Downloads SAE files from HuggingFace (0-50% progress)
    2. Converts to miWorkbench format if needed (50-90%)
    3. Updates database with metadata (90-100%)

    Args:
        sae_id: SAE database ID
        repo_id: HuggingFace repository ID
        filepath: Path within repository
        access_token: Optional HuggingFace access token
        revision: Optional Git revision/branch

    Returns:
        Dict with status and local_path
    """
    logger.info(f"Starting SAE download: {sae_id} from {repo_id}/{filepath}")

    try:
        # Update status to downloading
        update_sae_status(sae_id, SAEStatus.DOWNLOADING, progress=0.0)
        emit_sae_download_progress(
            sae_id=sae_id,
            progress=0.0,
            status="downloading",
            message="Starting download...",
            stage="download",
        )

        # Import service (avoid circular imports)
        from ..services.huggingface_sae_service import HuggingFaceSAEService

        # Get local storage path
        local_path = HuggingFaceSAEService.get_sae_storage_path(sae_id)
        local_path.mkdir(parents=True, exist_ok=True)

        # Download from HuggingFace
        def progress_callback(downloaded: float, total: float, message: str):
            """Callback for download progress."""
            if total > 0:
                progress = min(50.0, (downloaded / total) * 50.0)
            else:
                progress = 25.0  # Unknown total, show partial progress
            emit_sae_download_progress(
                sae_id=sae_id,
                progress=progress,
                status="downloading",
                message=message,
                stage="download",
            )
            update_sae_status(sae_id, SAEStatus.DOWNLOADING, progress=progress)

        # Perform download (download_sae is async; run it in a fresh event loop)
        download_result = asyncio.run(HuggingFaceSAEService.download_sae(
            repo_id=repo_id,
            filepath=filepath,
            local_dir=local_path,
            access_token=access_token,
            revision=revision,
            progress_callback=progress_callback,
            hub_auth=hub_auth,  # 045 FR-18
        ))

        # Update progress - download complete
        emit_sae_download_progress(
            sae_id=sae_id,
            progress=50.0,
            status="converting",
            message="Download complete. Converting format...",
            stage="convert",
        )
        update_sae_status(sae_id, SAEStatus.CONVERTING, progress=50.0)

        # Get the actual downloaded path from the result
        # For Gemma Scope, this is the directory containing params.npz
        downloaded_path = Path(download_result.get("local_path", str(local_path)))
        # If it's a file (like params.npz), use its parent directory
        if downloaded_path.is_file():
            sae_path = downloaded_path.parent
        else:
            sae_path = downloaded_path

        logger.info(f"Downloaded SAE path: {sae_path}")

        # A published layout (dictionary_learning, Goodfire) is converted here, once, to the community
        # files every loaded-SAE path reads (ml/published_sae_formats.py).
        from ..ml import published_sae_formats as published_formats

        published_format = published_formats.detect_published(sae_path)
        published_provenance = None
        if published_format:
            try:
                info = published_formats.published_info(sae_path, published_format, repo_id)
                info.refuse_if_blocked()
                published_formats.require_declared_model(info.lm_name, linked_model_repo(sae_id))
                published_provenance = published_formats.convert_published(
                    sae_path, published_format, repo_id=repo_id, filepath=filepath, revision=revision,
                )
            except published_formats.PublishedFormatRefused as refused:
                # A refusal is final: no Celery retry (autoretry_for would re-download it three times).
                message = f"{refused.code}: {refused}"
                logger.warning(f"SAE {sae_id} refused: {message}")
                # Nothing of a refused SAE is kept: its downloaded weights (gigabytes for a Goodfire file) go.
                shutil.rmtree(local_path, ignore_errors=True)
                update_sae_status(sae_id, SAEStatus.ERROR, progress=0.0, error_message=message)
                emit_sae_download_progress(sae_id=sae_id, progress=0.0, status="failed", message=message)
                return {"status": "refused", "sae_id": sae_id, "refusal": refused.code, "reason": str(refused)}

        # Check format and convert if needed
        from ..services.sae_converter import SAEConverterService

        format_type = SAEConverterService.detect_format(str(sae_path))

        metadata = {}
        if format_type == "community_standard":
            # Already in standard format - just extract metadata
            info = SAEConverterService.get_sae_info(str(sae_path))
            metadata = {
                "model_name": info.get("model_name"),
                "layer": info.get("layer"),
                "d_in": info.get("d_in"),
                "d_sae": info.get("d_sae"),
                "architecture": info.get("architecture"),
            }
        elif format_type == "gemma_scope":
            # Gemma Scope format (params.npz) - extract metadata
            info = SAEConverterService.get_sae_info(str(sae_path))
            metadata = {
                "model_name": info.get("model_name"),
                "layer": info.get("layer"),
                "d_in": info.get("d_in"),
                "d_sae": info.get("d_sae"),
                "architecture": info.get("architecture", "jumprelu"),
            }
        elif format_type == "unknown":
            # Try to detect and convert
            logger.warning(f"Unknown format for {sae_id}, attempting auto-detection")

        # The hook the SAE was trained at, from its own cfg.json or its Gemma Scope set's
        # name, else NULL (review R2, B5). Consumers that read every SAE as the residual
        # stream refuse an MLP or attention SAE by this column, and NULL reads as residual.
        from ..services.sae_manager_service import resolve_sae_hook, resolve_sae_layer

        recorded_hook = resolve_sae_hook(sae_path, repo_id, filepath)
        # The layer the SAE reads (review R3-B): get_sae_info reads only the old SAELens
        # ``hook_point_layer``, so every SAELens 5 (``hook_layer``) and 6 (no layer key) download
        # recorded NULL -- which turns off every consumer's own-layer check, and feature
        # extraction hooks layer 0.
        recorded_layer = resolve_sae_layer(sae_path, recorded_hook.hook_type, repo_id, filepath)
        logger.info(
            f"SAE {sae_id} hook_type={recorded_hook.hook_type!r} (source: {recorded_hook.source}), "
            f"layer={recorded_layer!r}"
        )

        emit_sae_download_progress(
            sae_id=sae_id,
            progress=90.0,
            status="converting",
            message="Updating database...",
            stage="convert",
        )

        # Update database with final info - use sae_path which points to actual SAE files
        with get_sync_db() as db:
            sae = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
            if sae:
                sae.status = SAEStatus.READY.value
                sae.progress = 100.0
                sae.local_path = str(sae_path)  # Use the actual SAE path, not root
                sae.hook_type = recorded_hook.hook_type
                from ..services.sae_manager_service import read_config_model_dtype

                sae.sae_metadata = {
                    **(sae.sae_metadata or {}),
                    "hook_source": recorded_hook.source,
                    # What its own cfg.json says it was trained at; None for SAEs from elsewhere.
                    "model_dtype": read_config_model_dtype(Path(sae_path)),
                }
                sae.layer = recorded_layer if recorded_layer is not None else metadata.get("layer")
                if published_provenance is not None:
                    # ``format`` stays community_standard: that is what is on disk after the conversion (and
                    # widening the SAEFormat enum would break the published answers contract). The source
                    # layout is recorded here.
                    sae.format = "community_standard"
                    sae.sae_metadata = {**sae.sae_metadata, "published_format": published_provenance}
                if metadata:
                    sae.model_name = metadata.get("model_name") or sae.model_name
                    sae.d_model = metadata.get("d_in")
                    sae.n_features = metadata.get("d_sae")
                    sae.architecture = metadata.get("architecture")
                # No name was given: the at-a-glance name, now that layer, architecture and width
                # are read from the SAE's own files (services/sae_naming.py).
                if (sae.sae_metadata or {}).get("name_source") == "auto":
                    from ..models.model import Model
                    from ..services.sae_naming import default_sae_name

                    model = db.query(Model).filter(Model.id == sae.model_id).first() if sae.model_id else None
                    sae.name = default_sae_name(sae, model_repo_id=model.repo_id if model else None) or sae.name
                db.commit()

        # Emit completion
        emit_sae_download_progress(
            sae_id=sae_id,
            progress=100.0,
            status="ready",
            message="SAE downloaded and ready",
            stage="complete",
        )

        logger.info(f"SAE download complete: {sae_id}")
        return {
            "status": "success",
            "sae_id": sae_id,
            "local_path": str(local_path),
        }

    except Exception as e:
        error_msg = f"SAE download failed: {str(e)}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")

        # Update database
        update_sae_status(sae_id, SAEStatus.ERROR, progress=0.0, error_message=error_msg)

        # Emit failure
        emit_sae_download_progress(
            sae_id=sae_id,
            progress=0.0,
            status="failed",
            message=error_msg,
        )

        # Re-raise for Celery retry
        raise


@celery_app.task(
    bind=True,
    base=SAETask,
    name="sae.upload",
    queue="sae",
    time_limit=1800,  # 30 minutes max
    soft_time_limit=1500,  # 25 minutes soft limit
)
def upload_sae_task(
    self: Task,
    sae_id: str,
    repo_id: str,
    access_token: str,
    filepath: str = "",
    private: bool = False,
    commit_message: Optional[str] = None,
) -> dict:
    """
    Upload SAE to HuggingFace in Community Standard format.

    This task:
    1. Converts SAE to Community Standard format if needed (0-50% progress)
    2. Uploads to HuggingFace (50-100%)

    Args:
        sae_id: SAE database ID
        repo_id: Target HuggingFace repository ID
        access_token: HuggingFace access token
        private: Whether to create private repository
        commit_message: Optional commit message

    Returns:
        Dict with status and repo_url
    """
    logger.info(f"Starting SAE upload: {sae_id} to {repo_id}")

    try:
        # Get SAE from database
        with get_sync_db() as db:
            sae = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
            if not sae:
                raise ValueError(f"SAE not found: {sae_id}")
            if not sae.local_path:
                raise ValueError(f"SAE has no local path: {sae_id}")

            local_path = settings.resolve_data_path(sae.local_path)
            model_name = sae.model_name
            layer = sae.layer

        if not local_path.exists():
            raise ValueError(f"SAE local path does not exist: {local_path}")

        # Emit initial progress
        emit_sae_upload_progress(
            sae_id=sae_id,
            progress=0.0,
            status="converting",
            message="Preparing SAE for upload...",
            stage="convert",
        )

        # Import services
        from ..services.sae_converter import SAEConverterService
        from ..services.huggingface_sae_service import HuggingFaceSAEService

        # Check format and convert if needed
        format_type = SAEConverterService.detect_format(str(local_path))

        upload_dir = local_path
        if format_type == "mistudio":
            # Need to convert to community standard
            emit_sae_upload_progress(
                sae_id=sae_id,
                progress=10.0,
                status="converting",
                message="Converting to Community Standard format...",
                stage="convert",
            )

            # Create temp directory for conversion
            import tempfile
            with tempfile.TemporaryDirectory() as temp_dir:
                converted_path = SAEConverterService.miworkbench_to_saelens(
                    source_path=str(local_path),
                    target_dir=temp_dir,
                    model_name=model_name or "unknown",
                    layer=layer or 0,
                )
                upload_dir = Path(converted_path)

        emit_sae_upload_progress(
            sae_id=sae_id,
            progress=50.0,
            status="uploading",
            message="Uploading to HuggingFace...",
            stage="upload",
        )

        # Upload to HuggingFace
        def progress_callback(uploaded: float, total: float, message: str):
            """Callback for upload progress."""
            if total > 0:
                progress = 50.0 + min(50.0, (uploaded / total) * 50.0)
            else:
                progress = 75.0
            emit_sae_upload_progress(
                sae_id=sae_id,
                progress=progress,
                status="uploading",
                message=message,
                stage="upload",
            )

        repo_url = asyncio.run(HuggingFaceSAEService.upload_sae(
            local_path=upload_dir,
            repo_id=repo_id,
            filepath=filepath,
            access_token=access_token,
            private=private,
            commit_message=commit_message or f"Upload SAE {sae_id}",
        ))

        # Emit completion
        emit_sae_upload_progress(
            sae_id=sae_id,
            progress=100.0,
            status="completed",
            message="Upload complete!",
            stage="complete",
            repo_url=repo_url,
        )

        logger.info(f"SAE upload complete: {sae_id} -> {repo_url}")
        return {
            "status": "success",
            "sae_id": sae_id,
            "repo_url": repo_url,
        }

    except Exception as e:
        error_msg = f"SAE upload failed: {str(e)}"
        logger.error(f"{error_msg}\n{traceback.format_exc()}")

        # Emit failure
        emit_sae_upload_progress(
            sae_id=sae_id,
            progress=0.0,
            status="failed",
            message=error_msg,
        )

        # Re-raise for Celery retry
        raise
