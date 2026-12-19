"""
SAE Manager service layer.

This module contains business logic for SAE management operations,
including listing, creating, importing from training, and deleting SAEs.
"""

import json
import logging
import re
import shutil
from typing import Optional, Tuple, List, Dict, Any, Mapping, NamedTuple
from pathlib import Path
from uuid import uuid4
from datetime import datetime

from sqlalchemy import select, func, or_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ..core.config import settings
from ..utils.path_containment import contained_in_any
from ..models.external_sae import ExternalSAE, SAESource, SAEStatus, SAEFormat
from ..models.training import Training, TrainingStatus
from ..models.dataset import Dataset
from ..models.training_metric import TrainingMetric
from ..schemas.sae import (
    SAEDownloadRequest,
    SAEImportFromTrainingRequest,
    SAEImportFromFileRequest,
    SAEResponse,
    AvailableSAEInfo,
    ImportedSAEInfo,
    TrainingAvailableSAEsResponse,
    SAEImportFromTrainingResponse,
    SAEUpdateRequest,
)
from .huggingface_sae_service import HuggingFaceSAEService
from .sae_naming import default_sae_name
from ..core.clock import utc_now

logger = logging.getLogger(__name__)


# ============================================================================
# The hook an SAE was trained at, recorded where its row is written (review R2, B5)
# ============================================================================
#
# Feature extraction, the Neuronpedia export and the local push refuse an MLP or
# attention SAE by reading ``external_saes.hook_type``, and a NULL there reads as
# residual. Only SAEs imported from a miWorkbench training ever recorded a hook, so every
# HuggingFace download and local import passed as residual -- a Gemma Scope MLP SAE
# included -- and its features described the wrong activations without a word.
#
# Sources, in order of authority. Nothing is guessed:
#   1. the SAE's own cfg.json: ``hook_name`` (SAELens), ``hook_point`` (older SAELens),
#      or either under ``metadata`` (SAELens 6), stored exactly as written;
#   2. a Gemma Scope repository or directory name ending in -res, -mlp or -att
#      (optionally -canonical), stored in miWorkbench's hook vocabulary;
#   3. nothing, which stays NULL.
# The loaders in ml/community_format.py invent ``blocks.L.hook_resid_post`` for Gemma
# Scope and cfg-less files; that is a default, not a record, and is never consulted here.

HOOK_SOURCE_CFG = "cfg.json"
HOOK_SOURCE_GEMMA_SCOPE_NAME = "gemma_scope_name"
HOOK_SOURCE_SPARSIFY_DIRECTORY = "sparsify_hookpoint"

# REVIEW R3-B. Real configs fetched from HuggingFace showed that reading cfg.json alone
# recorded NULL -- which reads as residual -- for whole published families:
#   * Gemma Scope 2 (google/gemma-scope-2-*): config.json with ``type`` (sae / transcoder /
#     clt / crosscoder) and ``hf_hook_point_out`` (model.layers.L.output,
#     ...post_feedforward_layernorm.output, ...self_attn.o_proj.input); the repository id
#     names no kind, the folder does (resid_post/, mlp_out/, attn_out/, transcoder/, clt/,
#     crosscoder/, each optionally _all);
#   * Llama Scope (fnlp/*): hyperparams.json ``hook_point_in`` / ``hook_point_out``;
#   * Qwen Scope: config.json ``hook_point``; dictionary_learning (andyrdt, canrager):
#     config.json ``trainer.submodule_name`` (resid_post_layer_3);
#   * EleutherAI sparsify: cfg.json with no hook at all -- the hookpoint IS the directory
#     name (layers.10, layers.0.mlp, layers.0.attention, embed_tokens);
#   * Gemma Scope 1 transcoders (-transcoders) and embedding SAEs (the -res sets'
#     embedding/ folders, which the name rule used to record as ``residual``).
# A transcoder reads one point and writes another, so it is recorded as ``transcoder``,
# never by either name. SAELens 5 writes ``hook_layer`` and SAELens 6 no layer at all, so
# the layer is resolved here too (``resolve_sae_layer``); a NULL layer turns off every
# consumer's own-layer check and feature extraction hooks layer 0.

#: The config files an SAE's hook can be read from, in order of authority.
SAE_CONFIG_FILENAMES = ("cfg.json", "config.json", "hyperparams.json")

# Gemma Scope names are parsed segment by segment, in linear time. They were two
# regexes searched over the whole path, which backtracked quadratically on a
# user-supplied name repeating the prefix (`--gemma-scope-` x 4000 took 0.76 s, doubling
# the input quadrupled it) — CodeQL py/polynomial-redos #59/#60.
_GEMMA_SCOPE_PREFIX = "gemma-scope-"
_GEMMA_SCOPE_2_PREFIX = "gemma-scope-2-"
_GEMMA_SCOPE_NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyz0123456789.-")
_GEMMA_SCOPE_KIND_TO_HOOK = {"res": "residual", "mlp": "mlp", "att": "attention", "transcoders": "transcoder"}
_GEMMA_SCOPE_2_KIND_TO_HOOK = {
    "resid_post": "residual", "mlp_out": "mlp", "attn_out": "attention",
    "transcoder": "transcoder", "clt": "transcoder", "crosscoder": "crosscoder",
}
_SPARSIFY_HOOKPOINT = re.compile(r"^(?:[A-Za-z_]\w*\.)*(?:layers|h)\.\d+(?:\.[A-Za-z_]\w*)*$|^embed_tokens$")
_LAYER_IN_HOOK_NAME = re.compile(r"(?:^|[._])(?:blocks|layers|h|layer)[._](\d+)(?:[._]|$)")
_LAYER_IN_PATH = re.compile(r"(?:^|/|_)layer_(\d+)(?:/|_|$)|(?:^|/)layer(\d+)\.")


class RecordedHook(NamedTuple):
    """The hook to store on an ExternalSAE row and where it came from (both None when unknown)."""

    hook_type: Optional[str]
    source: Optional[str]


def _text(value: Any) -> Optional[str]:
    return value.strip() if isinstance(value, str) and value.strip() else None


def hook_name_from_sae_config(cfg: Mapping[str, Any]) -> Optional[str]:
    """The hook an SAE config names, exactly as written, or None when it names none.

    A transcoder (a config ``type`` of transcoder or clt, sparsify's ``transcode``, or an
    input point that differs from the output point) is ``transcoder``; a Gemma Scope 2
    crosscoder is ``crosscoder``.
    """
    # miWorkbench's own Neuronpedia export writes a hook name because SAELens and Neuronpedia
    # both require one, and says HERE whether the SAE actually recorded it. Without this,
    # re-importing an export turned an unrecorded hook into a claimed resid_post -- a NULL
    # laundered into a fact by a round trip through our own artifact (review R3-B, R3B-13).
    if cfg.get("hook_point_recorded") is False:
        return None
    metadata = cfg.get("metadata") if isinstance(cfg.get("metadata"), Mapping) else {}
    trainer = cfg.get("trainer") if isinstance(cfg.get("trainer"), Mapping) else {}
    kind = (_text(cfg.get("type")) or "").lower()
    pairs = [
        (cfg.get("hook_point_in"), cfg.get("hook_point_out")),
        (cfg.get("hf_hook_point_in"), cfg.get("hf_hook_point_out")),
        (cfg.get("hook_name"), cfg.get("hook_name_out")),
        (metadata.get("hook_name"), metadata.get("hook_name_out")),
    ]
    if kind in ("transcoder", "clt") or cfg.get("transcode") is True or any(
        _text(a) and _text(b) and _text(a) != _text(b) for a, b in pairs
    ):
        return "transcoder"
    if kind == "crosscoder":
        return "crosscoder"
    candidates = [
        cfg.get("hook_name"), cfg.get("hook_point"), metadata.get("hook_name"), metadata.get("hook_point"),
        cfg.get("hook_point_out"), cfg.get("hf_hook_point_out"), trainer.get("submodule_name"),
    ]
    for candidate in candidates:
        if _text(candidate):
            return _text(candidate)
    return None


def _config_directory(location: Optional[Path]) -> Optional[Path]:
    if location is None:
        return None
    location = Path(location)
    return location if location.is_dir() else location.parent


def _sae_configs(location: Optional[Path]) -> List[Tuple[str, Mapping[str, Any]]]:
    """Every readable config (file name, contents) in ``location`` or beside it, in authority order."""
    directory = _config_directory(location)
    found: List[Tuple[str, Mapping[str, Any]]] = []
    if directory is None:
        return found
    for filename in SAE_CONFIG_FILENAMES:
        path = directory / filename
        if not path.is_file():
            continue
        try:
            with open(path, "r") as f:
                cfg = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning(f"Could not read the SAE config at {path}: {e}")
            continue
        if isinstance(cfg, Mapping):
            found.append((filename, cfg))
    return found



def read_config_model_dtype(location: Optional[Path]) -> Optional[str]:
    """The base-model precision an SAE's own config records (`model_dtype`, written by miWorkbench's
    exporter since 2026-10-03), normalised — or None. Stored on import as
    `sae_metadata["model_dtype"]`, which the feature-extraction precision gate reads; nothing
    wrote that key before round 3 caught the gate reading it (MED-1)."""
    from ..ml.native_dtype import normalise_dtype_name

    for _filename, cfg in _sae_configs(location):
        found = normalise_dtype_name(cfg.get("model_dtype"))
        if found:
            return found
    return None

def _read_config_hook(location: Optional[Path]) -> Tuple[Optional[str], Optional[str]]:
    for filename, cfg in _sae_configs(location):
        hook = hook_name_from_sae_config(cfg)
        if hook:
            return hook, filename
    return None, None


def read_sae_config_hook(location: Optional[Path]) -> Optional[str]:
    """The hook named by a config (cfg.json, config.json, hyperparams.json) in ``location`` or beside it."""
    return _read_config_hook(location)[0]


def sparsify_hookpoint(location: Optional[Path]) -> Optional[str]:
    """The hookpoint a sparsify SAE's directory is named for, when its cfg.json names no hook.

    sparsify saves each SAE as ``<hookpoint>/cfg.json`` + ``sae.safetensors`` and writes no
    hook into the config, so the directory name is the only record (``layers.0.mlp``).
    """
    directory = _config_directory(location)
    if directory is None or not _SPARSIFY_HOOKPOINT.match(directory.name):
        return None
    for filename, cfg in _sae_configs(location):
        if filename == "cfg.json" and "d_in" in cfg and "k" in cfg and (
            "expansion_factor" in cfg or "num_latents" in cfg
        ):
            return directory.name
    return None


def gemma_scope_hook_kind(origin: Optional[str]) -> Optional[str]:
    """The kind a Gemma Scope set's name gives: residual, mlp, attention, transcoder, crosscoder
    or embedding; None when ``origin`` names no Gemma Scope set.

    Gemma Scope 1 names the kind in the repository (``-res``, ``-mlp``, ``-att``,
    ``-transcoders``); its -res sets also hold ``embedding/`` SAEs. Gemma Scope 2 names it in
    the folder under ``gemma-scope-2-*`` (``mlp_out/``). ``--`` admits a HuggingFace cache path.
    """
    if not origin:
        return None
    segments = str(origin).replace("\\", "/").lower().split("/")

    # Gemma Scope 2: a `gemma-scope-2-<name>` segment, then the RIGHTMOST later segment
    # naming a kind (optionally `_all`).
    for index, segment in enumerate(segments):
        if _gemma_scope_rest(segment, _GEMMA_SCOPE_2_PREFIX):
            for later in reversed(segments[index + 1:]):
                kind = later[: -len("_all")] if later.endswith("_all") else later
                if kind in _GEMMA_SCOPE_2_KIND_TO_HOOK:
                    return _GEMMA_SCOPE_2_KIND_TO_HOOK[kind]
            break

    # Gemma Scope 1: the kind is the repository's suffix (`-res`, optionally `-canonical`).
    for index, segment in enumerate(segments):
        rest = _gemma_scope_rest(segment, _GEMMA_SCOPE_PREFIX)
        kind = _gemma_scope_1_kind(rest) if rest is not None else None
        if kind is None:
            continue
        if kind == "res" and "embedding" in segments[index + 1:]:
            return "embedding"
        return _GEMMA_SCOPE_KIND_TO_HOOK[kind]
    return None


def _gemma_scope_rest(segment: str, prefix: str) -> Optional[str]:
    """What follows ``prefix`` in the leftmost Gemma Scope name in ``segment``, or None.

    The name starts the segment or follows a ``--`` (a HuggingFace cache directory,
    ``models--google--gemma-scope-2b-pt-res``), runs to the segment's end, and holds only
    ``[a-z0-9.-]``. One pass to find the last character outside that set, one scan of the
    ``--`` positions after it, one slice: linear in the segment, whatever it repeats.
    """
    last_bad = -1
    for position, char in enumerate(segment):
        if char not in _GEMMA_SCOPE_NAME_CHARS:
            last_bad = position
    if last_bad < 0 and segment.startswith(prefix):
        return segment[len(prefix):]
    position = segment.find("--", last_bad + 1)
    while position != -1:
        if segment.startswith(prefix, position + 2):
            return segment[position + 2 + len(prefix):]
        position = segment.find("--", position + 1)
    return None


def _gemma_scope_1_kind(rest: str) -> Optional[str]:
    """``res``/``mlp``/``att``/``transcoders`` when ``rest`` is ``<name>-<kind>[-canonical]``."""
    candidates = [rest]
    if rest.endswith("-canonical"):
        candidates.insert(0, rest[: -len("-canonical")])
    for candidate in candidates:
        for kind in _GEMMA_SCOPE_KIND_TO_HOOK:
            suffix = "-" + kind
            if candidate.endswith(suffix) and _GEMMA_SCOPE_NAME_CHARS.issuperset(
                candidate[: -len(suffix)]
            ):
                return kind
    return None


def resolve_sae_hook(location: Optional[Path], *origins: Optional[str]) -> RecordedHook:
    """The hook to record for an SAE at ``location`` known by the names in ``origins``.

    In order: a config's own hook; a sparsify hookpoint directory; a Gemma Scope set's name
    (the origins are read together, since Gemma Scope 2 needs the repository AND the folder).
    """
    hook, filename = _read_config_hook(location)
    if hook:
        return RecordedHook(hook, filename)
    hookpoint = sparsify_hookpoint(location)
    if hookpoint:
        return RecordedHook(hookpoint, HOOK_SOURCE_SPARSIFY_DIRECTORY)
    kind = gemma_scope_hook_kind("/".join(str(origin) for origin in origins if origin))
    if kind:
        return RecordedHook(kind, HOOK_SOURCE_GEMMA_SCOPE_NAME)
    return RecordedHook(None, None)


def _integer(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def resolve_sae_layer(location: Optional[Path], hook_type: Optional[str], *origins: Optional[str]) -> Optional[int]:
    """The decoder layer an SAE reads, or None when nothing records it.

    In order: the layer in the recorded hook's own name (``blocks.25.hook_resid_post``,
    ``model.layers.17.output``, ``layers.10``, ``resid_post_layer_3`` -- the point the
    recorded hook names, so the layer and hook_type cannot disagree); a config's integer
    (SAELens ``hook_point_layer`` / ``hook_layer`` / ``metadata.hook_layer``,
    dictionary_learning ``trainer.layer``); a ``layer_N`` folder in the origins (Gemma Scope).
    A config integer that disagrees with the hook name is logged. A crosscoder reads several
    layers and has no single one (its folder, ``layer_5_9_12_15_width_1m``, would say 5).
    """
    if hook_type == "crosscoder":
        return None
    from_name = None
    match = _LAYER_IN_HOOK_NAME.search(hook_type) if hook_type else None
    if match:
        from_name = int(match.group(1))
    from_config = None
    for _, cfg in _sae_configs(location):
        metadata = cfg.get("metadata") if isinstance(cfg.get("metadata"), Mapping) else {}
        trainer = cfg.get("trainer") if isinstance(cfg.get("trainer"), Mapping) else {}
        for value in (cfg.get("hook_point_layer"), cfg.get("hook_layer"), metadata.get("hook_layer"), trainer.get("layer")):
            if _integer(value) is not None:
                from_config = _integer(value)
                break
        if from_config is not None:
            break
    if from_name is not None:
        if from_config is not None and from_config != from_name:
            logger.warning(
                f"SAE config at {location} gives layer {from_config} but its hook {hook_type!r} names "
                f"layer {from_name}; recording {from_name}"
            )
        return from_name
    if from_config is not None:
        return from_config
    for origin in origins:
        match = _LAYER_IN_PATH.search(str(origin).replace("\\", "/")) if origin else None
        if match:
            return int(match.group(1) or match.group(2))
    return None


def layer_metrics_payload(row) -> Dict[str, Any]:
    """Final training metrics for ONE layer, from that layer's last metrics row.

    `final_metrics_scope: "layer"` says these numbers belong to this SAE alone.
    """
    return {
        "final_loss": row.loss,
        "final_l0_sparsity": row.l0_sparsity,
        "final_l0_mean": row.l0_mean,
        "final_fvu": row.fvu,
        "final_fvu_centred": row.fvu_centred,
        "final_dead_neurons": row.dead_neurons,
        "final_metrics_step": row.step,
        "final_metrics_scope": "layer",
    }


def run_metrics_payload(training) -> Dict[str, Any]:
    """The run-level fallback, LABELLED as run-level.

    `training.current_loss` and `current_l0_sparsity` are averages across every
    SAE the run trained. Copying them onto each imported SAE unlabelled made
    L11, L12 and L13 of one run carry bit-identical `final_l0_sparsity` — a
    physically impossible result that hid exactly the per-layer difference a
    reader would consult it for. Used only when a training predates per-layer
    metric rows; `final_metrics_scope: "run"` says so.
    """
    return {
        "final_loss": training.current_loss,
        "final_l0_sparsity": training.current_l0_sparsity,
        "final_metrics_scope": "run",
    }


async def final_layer_metrics_row(db, training_id: str, layer: int, hook_type: str):
    """The last IN-SAMPLE metrics row for one (layer, hook) of a training.

    Held-out rows are stored at `layer_idx = -1 - layer`, so matching
    `layer_idx == layer` selects the in-sample series only.
    """
    result = await db.execute(
        select(TrainingMetric)
        .where(
            TrainingMetric.training_id == training_id,
            TrainingMetric.layer_idx == layer,
            TrainingMetric.hook_type == hook_type,
        )
        .order_by(TrainingMetric.step.desc())
        .limit(1)
    )
    return result.scalar_one_or_none()


class SAEManagerService:
    """Service class for SAE management operations."""

    @staticmethod
    def generate_sae_id() -> str:
        """
        Generate a unique SAE ID.

        Returns:
            SAE ID in format sae_{uuid_hex[:12]}
        """
        return f"sae_{uuid4().hex[:12]}"

    @staticmethod
    async def get_sae(db: AsyncSession, sae_id: str) -> Optional[ExternalSAE]:
        """
        Get an SAE by ID.

        Args:
            db: Database session
            sae_id: SAE ID

        Returns:
            ExternalSAE if found, None otherwise
        """
        result = await db.execute(
            select(ExternalSAE).options(selectinload(ExternalSAE.model)).where(ExternalSAE.id == sae_id)
        )
        return result.scalar_one_or_none()

    @staticmethod
    async def update_sae(db: AsyncSession, sae_id: str, request: "SAEUpdateRequest") -> Optional[ExternalSAE]:
        """Rename an SAE and/or change its description. Raises ValueError for a contradictory request."""
        if request.use_suggested_name and request.name:
            raise ValueError("Give a name or use_suggested_name, not both")
        if request.name is None and request.description is None and not request.use_suggested_name:
            raise ValueError("Nothing to change: give name, description or use_suggested_name")
        sae = await SAEManagerService.get_sae(db, sae_id)
        if sae is None or sae.status == SAEStatus.DELETED.value:
            return None
        new_name = request.name
        if request.use_suggested_name:
            new_name = default_sae_name(sae, model_repo_id=sae.model.repo_id if sae.model else None)
            if not new_name:
                raise ValueError("This SAE's fields give no suggested name")
        metadata = dict(sae.sae_metadata or {})
        if new_name and new_name != sae.name:
            metadata["previous_name"] = sae.name
            sae.name = new_name
        if new_name:
            metadata["name_source"] = "operator"
        if request.description is not None:
            sae.description = request.description or None
        sae.sae_metadata = metadata
        await db.commit()
        return await SAEManagerService.get_sae(db, sae_id)

    @staticmethod
    async def list_saes(
        db: AsyncSession,
        skip: int = 0,
        limit: int = 50,
        search: Optional[str] = None,
        source: Optional[SAESource] = None,
        status: Optional[SAEStatus] = None,
        model_name: Optional[str] = None,
        sort_by: str = "created_at",
        order: str = "desc"
    ) -> Tuple[List[ExternalSAE], int]:
        """
        List SAEs with filtering, pagination, and sorting.

        Args:
            db: Database session
            skip: Number of records to skip
            limit: Maximum number of records to return
            search: Search query for name or description
            source: Filter by source type
            status: Filter by status
            model_name: Filter by model name
            sort_by: Column to sort by
            order: Sort order (asc or desc)

        Returns:
            Tuple of (list of SAEs, total count)
        """
        # Build base query
        query = select(ExternalSAE).options(selectinload(ExternalSAE.model)).where(
            ExternalSAE.status != SAEStatus.DELETED.value
        )

        # Apply filters
        if search:
            search_filter = or_(
                ExternalSAE.name.ilike(f"%{search}%"),
                ExternalSAE.description.ilike(f"%{search}%"),
                ExternalSAE.hf_repo_id.ilike(f"%{search}%")
            )
            query = query.where(search_filter)

        if source:
            query = query.where(ExternalSAE.source == source.value)

        if status:
            query = query.where(ExternalSAE.status == status.value)

        if model_name:
            query = query.where(ExternalSAE.model_name.ilike(f"%{model_name}%"))

        # Get total count
        count_query = select(func.count()).select_from(query.subquery())
        total_result = await db.execute(count_query)
        total = total_result.scalar_one()

        # Apply sorting
        sort_column = getattr(ExternalSAE, sort_by, ExternalSAE.created_at)
        if order.lower() == "desc":
            query = query.order_by(sort_column.desc())
        else:
            query = query.order_by(sort_column.asc())

        # Apply pagination
        query = query.offset(skip).limit(limit)

        # Execute query
        result = await db.execute(query)
        saes = list(result.scalars().all())

        return saes, total

    @staticmethod
    async def initiate_download(
        db: AsyncSession,
        request: SAEDownloadRequest
    ) -> ExternalSAE:
        """
        Initiate an SAE download from HuggingFace.

        Creates an SAE database record in PENDING state.
        The actual download should be handled by a Celery task.

        Args:
            db: Database session
            request: Download request

        Returns:
            Created ExternalSAE in PENDING state
        """
        sae_id = SAEManagerService.generate_sae_id()

        # No name given: a provisional at-a-glance name from what is known before the download;
        # the download task rebuilds it once the SAE's own files give layer, architecture and width
        # (``name_source: auto`` marks it as ours to replace; a caller's name is never replaced).
        name = request.name
        name_source = "operator" if name else "auto"
        recorded = resolve_sae_hook(None, request.repo_id, request.filepath)
        if not name:
            name = default_sae_name({
                "source": SAESource.HUGGINGFACE.value, "hf_repo_id": request.repo_id,
                "hf_filepath": request.filepath, "model_name": request.model_name,
                "hook_type": recorded.hook_type,
            }) or f"{request.repo_id.split('/')[-1]}/{request.filepath}"

        # Create local storage path
        local_path = HuggingFaceSAEService.get_sae_storage_path(sae_id)

        # Nothing is downloaded yet, so only the repository's name can say (review R2, B5).
        # The download task records the hook again once the SAE's own config is on disk.

        # Create SAE record
        db_sae = ExternalSAE(
            id=sae_id,
            name=name,
            description=request.description,
            source=SAESource.HUGGINGFACE.value,
            status=SAEStatus.PENDING.value,
            hf_repo_id=request.repo_id,
            hf_filepath=request.filepath,
            hf_revision=request.revision,
            model_name=request.model_name,
            model_id=request.model_id,  # Link to local model for steering
            hook_type=recorded.hook_type,
            format=SAEFormat.COMMUNITY_STANDARD.value,
            local_path=str(local_path),
            progress=0.0,
            sae_metadata={"hook_source": recorded.source, "name_source": name_source}
        )

        db.add(db_sae)
        await db.commit()
        await db.refresh(db_sae)

        logger.info(f"Initiated SAE download {sae_id} from {request.repo_id}/{request.filepath}")

        return db_sae

    @staticmethod
    async def get_available_saes_from_training(
        db: AsyncSession,
        training_id: str
    ) -> TrainingAvailableSAEsResponse:
        """
        Get list of available SAEs from a completed training.

        Scans the community_format directory for layer subdirectories
        and extracts layer/hook_type information. Filters out SAEs that
        have already been imported to the SAE repository.

        Directory naming conventions:
        - Single hook: layer_{idx}/
        - Multi-hook: layer_{idx}_{hook_type}/

        Args:
            db: Database session
            training_id: Training job ID

        Returns:
            TrainingAvailableSAEsResponse with list of available SAEs (excluding already imported)
        """
        # Get the training job
        training_result = await db.execute(
            select(Training).where(Training.id == training_id)
        )
        training = training_result.scalar_one_or_none()

        if not training:
            raise ValueError(f"Training job not found: {training_id}")

        if training.status != TrainingStatus.COMPLETED.value:
            raise ValueError(f"Training job is not completed: {training.status}")

        # Get already-imported SAEs for this training
        # These will be shown as greyed out (unselectable) in the UI
        imported_result = await db.execute(
            select(ExternalSAE)
            .where(ExternalSAE.training_id == training_id)
            .where(ExternalSAE.status != SAEStatus.DELETED.value)
        )
        imported_sae_set = set()  # For quick lookup
        imported_sae_list: List[ImportedSAEInfo] = []  # For returning to frontend
        for sae in imported_result.scalars():
            # Create a key for already-imported SAEs
            imported_sae_set.add((sae.layer, sae.hook_type))
            # Add to the list for display
            imported_sae_list.append(ImportedSAEInfo(
                layer=sae.layer,
                hook_type=sae.hook_type,
                sae_id=str(sae.id),
                sae_name=sae.name,
                imported_at=sae.created_at.isoformat() if sae.created_at else None
            ))

        # Check for Community Standard format
        training_base_dir = settings.data_dir / "trainings" / training_id
        community_format_dir = training_base_dir / "community_format"

        available_saes: List[AvailableSAEInfo] = []

        if community_format_dir.exists():
            # Scan for layer directories
            for item in community_format_dir.iterdir():
                if not item.is_dir():
                    continue

                dir_name = item.name

                # Parse directory name: layer_{idx} or layer_{idx}_{hook_type}
                if not dir_name.startswith("layer_"):
                    continue

                parts = dir_name.split("_", 2)  # ["layer", "{idx}", "{hook_type}"] or ["layer", "{idx}"]

                if len(parts) < 2:
                    continue

                try:
                    layer_idx = int(parts[1])
                except ValueError:
                    continue

                # Determine hook_type from directory name or cfg.json
                if len(parts) > 2:
                    # Multi-hook directory naming: layer_{idx}_{hook_type}
                    hook_type = parts[2]
                else:
                    # Legacy single-hook naming: layer_{idx}
                    # Try to read hook_type from cfg.json if available
                    hook_type = "residual"  # Default fallback (matches training config naming)
                    cfg_path = item / "cfg.json"
                    if cfg_path.exists():
                        try:
                            with open(cfg_path, "r") as f:
                                cfg = json.load(f)
                            hook_point = cfg.get("hook_point", "")
                            # Parse hook_point like "blocks.13.hook_resid_post" to training config names
                            # Training config uses: "residual", "mlp", "attention"
                            if "resid" in hook_point:  # hook_resid_pre or hook_resid_post
                                hook_type = "residual"
                            elif "mlp" in hook_point:  # hook_mlp_out
                                hook_type = "mlp"
                            elif "attn" in hook_point:  # hook_attn_out
                                hook_type = "attention"
                            logger.debug(f"Inferred hook_type '{hook_type}' from cfg.json hook_point: {hook_point}")
                        except Exception as e:
                            logger.warning(f"Failed to read cfg.json for {item}: {e}")

                # Skip if this SAE has already been imported
                if (layer_idx, hook_type) in imported_sae_set:
                    logger.debug(f"Skipping already-imported SAE: layer {layer_idx}, hook_type {hook_type}")
                    continue

                # Calculate size
                total_size = sum(f.stat().st_size for f in item.rglob("*") if f.is_file())

                available_saes.append(AvailableSAEInfo(
                    layer=layer_idx,
                    hook_type=hook_type,
                    path=str(item.relative_to(training_base_dir)),
                    size_bytes=total_size
                ))

        # Sort by layer, then hook_type
        available_saes.sort(key=lambda x: (x.layer, x.hook_type))
        imported_sae_list.sort(key=lambda x: (x.layer, x.hook_type))

        return TrainingAvailableSAEsResponse(
            training_id=training_id,
            available_saes=available_saes,
            imported_saes=imported_sae_list,
            total_count=len(available_saes) + len(imported_sae_list)
        )

    @staticmethod
    async def _import_single_sae(
        db: AsyncSession,
        training: Training,
        source_dir: Path,
        layer: int,
        hook_type: str,
        name_prefix: Optional[str],
        description: Optional[str],
        single: bool = False,
    ) -> ExternalSAE:
        """
        Import a single SAE from a source directory.

        Args:
            db: Database session
            training: Training record
            source_dir: Directory containing SAE files
            layer: Layer index
            hook_type: Hook type string
            name_prefix: Optional name prefix
            description: Optional description

        Returns:
            Created ExternalSAE record
        """
        hyperparams = training.hyperparameters or {}

        sae_id = SAEManagerService.generate_sae_id()

        # A caller's name is used as given for a single SAE; for several, each gets its layer and
        # hook suffix so they differ, unless the name already ends with it (an operator who typed
        # the suffix got it twice: "... (L12-residual) (L12-residual)"). No name: the default,
        # built below once the row's fields are known.
        name = None
        if name_prefix:
            suffix = f"(L{layer}-{hook_type})"
            name = name_prefix if (single or name_prefix.endswith(suffix)) else f"{name_prefix} {suffix}"

        # Copy checkpoint to SAE storage
        local_path = HuggingFaceSAEService.get_sae_storage_path(sae_id)
        local_path.mkdir(parents=True, exist_ok=True)

        # Copy the files
        for item in source_dir.iterdir():
            if item.is_file():
                shutil.copy2(item, local_path / item.name)
            elif item.is_dir():
                shutil.copytree(item, local_path / item.name)

        # Calculate total size
        total_size = sum(f.stat().st_size for f in local_path.rglob("*") if f.is_file())

        # Get dataset names from dataset_ids
        dataset_names = []
        dataset_ids = training.dataset_ids or []
        if dataset_ids:
            dataset_result = await db.execute(
                select(Dataset.name).where(Dataset.id.in_(dataset_ids))
            )
            dataset_names = [row[0] for row in dataset_result.fetchall()]

        # Final metrics for THIS layer, not the run's average across layers.
        layer_row = await final_layer_metrics_row(db, training.id, layer, hook_type)
        final_metrics = (
            layer_metrics_payload(layer_row) if layer_row is not None
            else run_metrics_payload(training)
        )

        # Build metadata with training info
        sae_metadata = {
            "training_hyperparameters": hyperparams,
            "training_status": training.status,
            # The precision this SAE's activations were read at, carried with it.
            "model_dtype": training.model_dtype,
            **final_metrics,
            "format_source": "community_format",
            # New fields for SAE tile display
            "training_completed_at": training.completed_at.isoformat() if training.completed_at else None,
            "training_total_steps": training.total_steps,
            "training_steps_completed": training.current_step,
            "training_dataset_names": dataset_names,
        }

        name_source = "operator" if name else "auto"
        if not name:
            model_repo = None
            if training.model_id:
                from ..models.model import Model

                model_repo = (await db.execute(
                    select(Model.repo_id).where(Model.id == training.model_id)
                )).scalar_one_or_none()
            name = default_sae_name({
                "source": SAESource.TRAINED.value, "training_id": training.id, "layer": layer,
                "hook_type": hook_type, "n_features": hyperparams.get("latent_dim"),
                "architecture": hyperparams.get("architecture_type", "standard"), "sae_metadata": sae_metadata,
            }, model_repo_id=model_repo)
        sae_metadata["name_source"] = name_source

        # Create SAE record
        db_sae = ExternalSAE(
            id=sae_id,
            name=name,
            description=description,
            source=SAESource.TRAINED.value,
            status=SAEStatus.READY.value,
            training_id=training.id,
            model_id=training.model_id,
            model_name=None,
            layer=layer,
            hook_type=hook_type,
            n_features=hyperparams.get("latent_dim"),
            d_model=hyperparams.get("hidden_dim"),
            architecture=hyperparams.get("architecture_type", "standard"),
            format=SAEFormat.COMMUNITY_STANDARD.value,
            local_path=str(local_path),
            file_size_bytes=total_size,
            progress=100.0,
            sae_metadata=sae_metadata,
            downloaded_at=utc_now()
        )

        db.add(db_sae)

        logger.info(f"Imported SAE {sae_id} from training {training.id} (L{layer}-{hook_type})")

        return db_sae

    @staticmethod
    async def import_from_training(
        db: AsyncSession,
        request: SAEImportFromTrainingRequest
    ) -> SAEImportFromTrainingResponse:
        """
        Import SAE(s) from a completed training job.

        Supports importing multiple SAEs from multi-layer/multi-hook trainings.
        Uses Community Standard format if available.

        Args:
            db: Database session
            request: Import request with training_id and optional filters

        Returns:
            SAEImportFromTrainingResponse with list of created SAEs
        """
        # Get the training job
        training_result = await db.execute(
            select(Training).where(Training.id == request.training_id)
        )
        training = training_result.scalar_one_or_none()

        if not training:
            raise ValueError(f"Training job not found: {request.training_id}")

        if training.status != TrainingStatus.COMPLETED.value:
            raise ValueError(f"Training job is not completed: {training.status}")

        # Get available SAEs
        available_response = await SAEManagerService.get_available_saes_from_training(
            db, request.training_id
        )
        available_saes = available_response.available_saes

        if not available_saes:
            raise ValueError("No SAEs found in training checkpoint")

        # Filter if not importing all
        if not request.import_all:
            filtered = []
            for sae_info in available_saes:
                # Check layer filter
                if request.layers and sae_info.layer not in request.layers:
                    continue
                # Check hook_type filter
                if request.hook_types and sae_info.hook_type not in request.hook_types:
                    continue
                filtered.append(sae_info)
            available_saes = filtered

        if not available_saes:
            raise ValueError("No SAEs match the specified filters")

        # Import each SAE
        training_base_dir = settings.data_dir / "trainings" / request.training_id
        created_saes: List[ExternalSAE] = []

        for sae_info in available_saes:
            source_dir = training_base_dir / sae_info.path

            db_sae = await SAEManagerService._import_single_sae(
                db=db,
                training=training,
                source_dir=source_dir,
                layer=sae_info.layer,
                hook_type=sae_info.hook_type,
                name_prefix=request.name,
                description=request.description,
                single=len(available_saes) == 1,
            )
            created_saes.append(db_sae)

        # Commit all at once
        await db.commit()

        # Refresh all SAEs
        for sae in created_saes:
            await db.refresh(sae)

        # Build response
        sae_responses = [SAEResponse.model_validate(sae) for sae in created_saes]

        logger.info(
            f"Imported {len(created_saes)} SAE(s) from training {request.training_id}"
        )

        return SAEImportFromTrainingResponse(
            imported_count=len(created_saes),
            sae_ids=[sae.id for sae in created_saes],
            saes=sae_responses,
            training_id=request.training_id,
            message=f"Successfully imported {len(created_saes)} SAE(s)"
        )

    @staticmethod
    async def import_from_file(
        db: AsyncSession,
        request: SAEImportFromFileRequest
    ) -> ExternalSAE:
        """
        Import an SAE from a local file.

        Args:
            db: Database session
            request: Import request with file path

        Returns:
            Created ExternalSAE
        """
        # request.file_path is user-supplied — use the strict resolver that
        # rejects paths escaping the trusted data roots (prevents path injection
        # like ../../../etc/passwd or /etc/shadow).
        #
        # `resolve_user_path` is deliberately string-only, so a symlink INSIDE a root
        # that points outside it passes it — and copytree/copy2 below follow it. The
        # real-path check closes that: the import reads only what lies in the roots.
        source_path = contained_in_any(
            (settings.data_dir, settings.run_dir, settings.hf_cache_dir),
            settings.resolve_user_path(request.file_path),
        )

        if not source_path.exists():
            raise ValueError(f"File not found: {request.file_path}")

        # RESOLVED AND VALIDATED BEFORE ANYTHING IS COPIED. This ran after the copytree, so
        # a refused import left its bytes in SAE storage with no row to find them by.
        #
        # The hook comes from the SAE's cfg.json (in the directory, or beside the file) or a
        # Gemma Scope set's name in the path, else NULL (review R2, B5); a layer the request
        # does not give comes from the SAE's own record (review R3-B).
        recorded = resolve_sae_hook(source_path, str(source_path))
        recorded_layer = resolve_sae_layer(source_path, recorded.hook_type, str(source_path))
        # A REQUESTED layer that contradicts the SAE's own record is REFUSED, not logged
        # (review R3-B, R3B-14). The layer decides where every consumer reads: extraction
        # hooks it, the export and the push publish and key by it, steering steers at it.
        # One of the two values is wrong; a warning in a worker log is read by nobody, and
        # this repo's rule is to refuse rather than pick. Omitting the layer takes the SAE's.
        if request.layer is not None and recorded_layer is not None and request.layer != recorded_layer:
            raise ValueError(
                f"Refusing to import {request.file_path} at layer {request.layer}: the SAE's own "
                f"files record layer {recorded_layer} (hook {recorded.hook_type!r}). Omit the layer "
                f"to import it at {recorded_layer}, or correct the SAE's config if {request.layer} "
                "is the right one."
            )
        layer = request.layer if request.layer is not None else recorded_layer

        # A published layout (dictionary_learning trainer directory, Goodfire .pth) is recognised and
        # its blockers refused BEFORE anything is copied; it is converted in SAE storage below.
        from ..ml import published_sae_formats as published

        if source_path.is_file():
            published_format = published.GOODFIRE if published.goodfire_info(None, source_path.name) else None
        else:
            published_format = published.detect_published(source_path)
        if published_format:
            info = (published.published_info(source_path, published_format) if source_path.is_dir()
                    else published.goodfire_info(None, source_path.name))
            try:
                info.refuse_if_blocked()
            except published.PublishedFormatRefused as refused:
                raise ValueError(f"{refused.code}: {refused}")
            if request.layer is not None and info.layer is not None and request.layer != info.layer:
                raise ValueError(
                    f"Refusing to import {request.file_path} at layer {request.layer}: its own files "
                    f"record layer {info.layer}."
                )

        sae_id = SAEManagerService.generate_sae_id()

        # Copy to SAE storage
        local_path = HuggingFaceSAEService.get_sae_storage_path(sae_id)
        local_path.mkdir(parents=True, exist_ok=True)

        if source_path.is_file():
            shutil.copy2(source_path, local_path / source_path.name)
            total_size = source_path.stat().st_size
        else:
            shutil.copytree(source_path, local_path, dirs_exist_ok=True)
            total_size = sum(f.stat().st_size for f in local_path.rglob("*") if f.is_file())

        published_provenance = None
        if published_format:
            from starlette.concurrency import run_in_threadpool

            try:
                published_provenance = await run_in_threadpool(
                    published.convert_published, local_path, published_format, filepath=str(source_path),
                )
            except published.PublishedFormatRefused as refused:
                shutil.rmtree(local_path, ignore_errors=True)
                raise ValueError(f"{refused.code}: {refused}")
            # The converted cfg.json names the hook and layer exactly as a Hub download records them.
            recorded = resolve_sae_hook(local_path, str(source_path))
            layer = resolve_sae_layer(local_path, recorded.hook_type, str(source_path))
            total_size = sum(f.stat().st_size for f in local_path.rglob("*") if f.is_file())

        sae_metadata = {
            "original_path": str(source_path),
            "hook_source": recorded.source,
            "model_dtype": read_config_model_dtype(source_path),
            **({"published_format": published_provenance} if published_provenance else {}),
            "name_source": "operator" if request.name else "auto",
        }
        name = request.name
        if not name:
            from .sae_converter import SAEConverterService

            try:
                info = SAEConverterService.get_sae_info(str(local_path))
            except Exception:  # an unreadable config leaves the width/architecture out, never fails the import
                info = {}
            name = default_sae_name({
                "source": SAESource.LOCAL.value, "model_name": request.model_name, "layer": layer,
                "hook_type": recorded.hook_type, "n_features": info.get("d_sae"),
                "architecture": info.get("architecture"), "sae_metadata": sae_metadata,
            }) or source_path.name

        # Create SAE record
        db_sae = ExternalSAE(
            id=sae_id,
            name=name,
            description=request.description,
            source=SAESource.LOCAL.value,
            status=SAEStatus.READY.value,
            model_name=request.model_name,
            layer=layer,
            hook_type=recorded.hook_type,
            format="community_standard" if published_format else request.format.value,  # converted on disk
            local_path=str(local_path),
            file_size_bytes=total_size,
            progress=100.0,
            sae_metadata=sae_metadata,
            downloaded_at=utc_now()
        )

        db.add(db_sae)
        await db.commit()
        await db.refresh(db_sae)

        logger.info(f"Imported SAE {sae_id} from {request.file_path}")

        return db_sae

    @staticmethod
    async def update_download_progress(
        db: AsyncSession,
        sae_id: str,
        progress: float,
        status: Optional[SAEStatus] = None,
        error_message: Optional[str] = None,
        metadata_updates: Optional[Dict[str, Any]] = None
    ) -> Optional[ExternalSAE]:
        """
        Update SAE download progress.

        Args:
            db: Database session
            sae_id: SAE ID
            progress: Download progress (0-100)
            status: New status (optional)
            error_message: Error message if failed
            metadata_updates: Additional metadata to merge

        Returns:
            Updated ExternalSAE if found
        """
        sae = await SAEManagerService.get_sae(db, sae_id)
        if not sae:
            return None

        sae.progress = progress

        if status:
            sae.status = status.value

        if error_message:
            sae.error_message = error_message

        if metadata_updates:
            current_metadata = sae.sae_metadata or {}
            current_metadata.update(metadata_updates)
            sae.sae_metadata = current_metadata

        if status == SAEStatus.READY:
            sae.downloaded_at = utc_now()

        await db.commit()
        await db.refresh(sae)

        return sae

    @staticmethod
    async def update_sae_info(
        db: AsyncSession,
        sae_id: str,
        layer: Optional[int] = None,
        n_features: Optional[int] = None,
        d_model: Optional[int] = None,
        architecture: Optional[str] = None,
        model_name: Optional[str] = None,
        file_size_bytes: Optional[int] = None
    ) -> Optional[ExternalSAE]:
        """
        Update SAE architecture info after download/conversion.

        Args:
            db: Database session
            sae_id: SAE ID
            layer: Target layer
            n_features: Number of features
            d_model: Model dimension
            architecture: SAE architecture type
            model_name: Target model name
            file_size_bytes: File size

        Returns:
            Updated ExternalSAE if found
        """
        sae = await SAEManagerService.get_sae(db, sae_id)
        if not sae:
            return None

        if layer is not None:
            sae.layer = layer
        if n_features is not None:
            sae.n_features = n_features
        if d_model is not None:
            sae.d_model = d_model
        if architecture is not None:
            sae.architecture = architecture
        if model_name is not None:
            sae.model_name = model_name
        if file_size_bytes is not None:
            sae.file_size_bytes = file_size_bytes

        await db.commit()
        await db.refresh(sae)

        return sae

    @staticmethod
    async def delete_sae(
        db: AsyncSession,
        sae_id: str,
        delete_files: bool = True
    ) -> bool:
        """
        Delete an SAE.

        Args:
            db: Database session
            sae_id: SAE ID
            delete_files: Whether to delete local files

        Returns:
            True if deleted, False if not found
        """
        sae = await SAEManagerService.get_sae(db, sae_id)
        if not sae:
            return False

        # Delete local files if requested
        if delete_files and sae.local_path:
            try:
                local_path = settings.resolve_deletable_path(sae.local_path)
            except ValueError as e:
                logger.error(f"Refusing to delete SAE local_path: {e}")
                local_path = None
            if local_path is not None and local_path.exists():
                try:
                    if local_path.is_dir():
                        shutil.rmtree(local_path)
                    else:
                        local_path.unlink()
                    logger.info(f"Deleted SAE files at {local_path}")
                except Exception as e:
                    logger.warning(f"Error deleting SAE files: {e}")

        if delete_files:
            # Hard delete: the files are gone, so keeping the row would orphan
            # any Features extracted from this SAE (they reference a live row
            # whose files no longer exist). The features.external_sae_id and
            # extraction_jobs.external_sae_id FKs are ON DELETE CASCADE, so the
            # DATABASE cleans up derived jobs, features and activations. That
            # holds only while those relationships keep passive_deletes=True:
            # without it this line SELECTs every child into the API process
            # first (113 GB on 2026-09-12). test_delete_does_not_load_children.py
            await db.delete(sae)
        else:
            # Metadata-only removal that preserves files → reversible soft delete.
            sae.status = SAEStatus.DELETED.value
        await db.commit()

        logger.info(f"Deleted SAE {sae_id} (hard={delete_files})")

        return True
