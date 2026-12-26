"""The J-Lens handoff export task (ENH-016 051-B, FR-051.8 to FR-051.12; FTID 3.6).

`build_jlens_handoff_task` re-checks the gate (path class `export_miserver`), refuses a lens whose weights identity is
not recorded or does not match, refuses a lens whose latest publication is not of this file, loads the model (the
unembedding for the directions, a forward pass per public prompt for the test vectors), builds the handoff through
`services/jlens_handoff_builder.build`, validates it and writes `handoffs/<id>.json` beside the lens.

A GPU job: the model is loaded on the card the caller chose (or Auto's), released in the `finally`.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import torch

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from . import jlens_progress
from .gpu_job import gpu_job

logger = logging.getLogger(__name__)


class LoadedEngine:
    """The builder's `Engine` over a loaded model: the readout service's unembedding and tokenizer, the lens
    transport, and the residual capture at `layers_module[L]` (the readout's hook)."""

    def __init__(self, service: Any, transport: Any) -> None:
        self._service = service
        self.transport = transport
        self.tokenizer = service.tokenizer

    @property
    def W_U(self) -> torch.Tensor:
        return self._service.W_U

    def capture(self, input_ids: List[int], layers: List[int]) -> Dict[int, torch.Tensor]:
        ids = torch.tensor([list(input_ids)], dtype=torch.long)
        return self._service._capture_residuals(ids, list(layers)).by_layer


def lens_by_id(service: Any, lens_id: str) -> Any:
    """The committed lens whose id (directory name) is `lens_id`, or None."""
    for ref in service.list_artifacts():
        if ref.slug == lens_id:
            return ref
    return None



def _artifact_document_or_refuse(build: Any, service: Any, ref: Any) -> Any:
    """057 FR-057.26: a config without `target_layer` or a position field refuses `recipe_field_missing`."""
    from ..services.jspace_documents import RecipeFieldMissing

    try:
        return build(service, ref)
    except RecipeFieldMissing as exc:
        raise exc.to_refusal() from exc


@celery_app.task(
    name="src.workers.jlens_handoff_tasks.build_jlens_handoff",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_handoff_export")
@jlens_progress.owns_its_failure
def build_jlens_handoff_task(
    self,
    model_id: str,
    lens_id: Optional[str] = None,
    watchlist_ids: Optional[List[str]] = None,
    profile_record_keys: Optional[List[str]] = None,
    acknowledge_unvalidated: Optional[Dict[str, str]] = None,
    positions_scope: Optional[Dict[str, str]] = None,
    #: Demo gap G1: `record_key -> name`, stored beside the handoff and applied by the send to miServer.
    profile_names: Optional[Dict[str, str]] = None,
    test_vector_tolerance: Optional[float] = None,
    gpu_request: str = AUTO,
    #: What the route's gate judged (050 FTDD 6.4): the lens by id and digest; re-checked before any card is claimed.
    gate_ticket: Optional[Dict[str, Any]] = None,
    #: "operator" or "agent:<name>", carried on each acknowledgement.
    requested_by: str = "operator",
) -> Dict[str, Any]:
    from ..core.config import settings
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services import jlens_gate, jlens_handoff_builder as hb, jlens_identity
    from ..services.jlens_artifact_service import JLensArtifactService
    from ..services.jlens_band_service import BAND_REPORT_FILENAME
    from ..services.jlens_gate import PathClass
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout
    from ..services.jlens_readout_service import ReadoutService
    from ..services.jspace_documents import artifact_document, dump_document

    jlens_progress.mark_running(self.request.id, progress=2.0)
    placement = None
    loaded = None
    readout = None
    transport = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            # THE GATE AGAIN, NOW (050 FR-050.8): an export to miServer is a BR-104 path; a stale lens, an
            # unrecorded identity (FR-051.11: `evaluate` refuses it for every EXPORT path class) and a blocking gate
            # without a standing override all refuse here, before anything is read or loaded.
            gate = jlens_gate.worker_recheck(gate_ticket, record, PathClass.EXPORT_MISERVER, uses_lens=True)
            service = JLensArtifactService(settings.jlens_artifacts_dir)
            ref = lens_by_id(service, gate.slug) if gate.applies else None
            if ref is None or (lens_id and ref.slug != lens_id):
                raise ValueError(f"No committed lens {lens_id or gate.slug!r} for model {model_id!r}")
            served_dtype = getattr(jlens_identity.lens_identity(ref), "dtype", None) or "float32"
            required_mb = estimate_weights_mb(record)

        lens_sha256 = jlens_identity.file_digest(ref.lens_path)
        publication = hb.current_publication(ref.directory, lens_sha256, model_id=model_id)
        records = service.intervention_results(ref)
        # Refuse what the records decide BEFORE the model loads (an unknown key, an unacknowledged weak record).
        hb.select_profiles(records, profile_record_keys or [], acknowledge_unvalidated or {})
        watchlists = hb.load_watchlists(watchlist_ids or [], service)
        band_path = ref.directory / BAND_REPORT_FILENAME
        facts = hb.LensFacts(
            slug=ref.slug, lens_sha256=lens_sha256,
            band_report_sha256=jlens_identity.file_digest(band_path) if band_path.exists() else None,
            artifact=dump_document(_artifact_document_or_refuse(artifact_document, service, ref)),
            weights_identity=jlens_identity.lens_identity(ref).model_dump(mode="json"),
            publication=publication,
        )
        jlens_progress.update_row(self.request.id, status="running", progress=10.0)

        placement = jlens_progress.place_on_card(self.request.id, gpu_request, required_mb=required_mb,
                                                 allow_shard=True)
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
        from ..api.v1.endpoints.jlens import _jacobian_transport

        transport = _jacobian_transport(loaded, ref.slug, use="handoff_export")
        readout = ReadoutService(model=loaded.model, tokenizer=loaded.tokenizer, structure=loaded.structure,
                                 unembedding=loaded.unembedding, model_name=loaded.name)
        jlens_progress.update_row(self.request.id, status="running", progress=30.0)

        request = hb.ExportRequest(
            watchlist_ids=list(watchlist_ids or []), profile_record_keys=list(profile_record_keys or []),
            acknowledge_unvalidated=dict(acknowledge_unvalidated or {}), positions_scope=dict(positions_scope or {}),
            test_vector_tolerance=test_vector_tolerance, requested_by=requested_by)
        document = hb.build(
            facts, gate.to_dict(), request, engine=LoadedEngine(readout, transport), records=records,
            watchlists=watchlists, prompts=hb.public_prompts() if watchlists else [], served_dtype=served_dtype,
            progress=lambda f: jlens_progress.update_row(self.request.id, status="running",
                                                         progress=30.0 + 65.0 * f))
        # THE LENS AGAIN: a refit while the model loaded would leave a document describing a file that is gone.
        if jlens_identity.file_digest(ref.lens_path) != lens_sha256:
            raise jlens_gate.JLensRefusal(
                409, "jlens_lens_changed_since_queued",
                f"The lens {ref.slug!r} changed while the handoff was being built; export again.",
                {"slug": ref.slug})
        path = hb.write(ref.directory, document)
        hb.write_profile_names(ref.directory, document["handoff_id"], hb.clean_profile_names(profile_names))
        # 057 FTDD section 3: the handoff's artifact document carries the recorded target and positions.
        from ..services import math_fix_stamps

        math_fix_stamps.stamp_artifact_sync("jlens_handoff", document["handoff_id"], ["057.jlens_document"])
        logger.info("Wrote handoff %s for lens %s (%d watchlists, %d profiles)", document["handoff_id"], ref.slug,
                    len(document["watchlists"]), len(document["profiles"]))
        jlens_progress.complete_as(self.request.id, document["handoff_id"])
        return {"handoff_id": document["handoff_id"], "slug": ref.slug, "path": str(path.name),
                "lens_gate": document["lens_gate"], "watchlists": len(document["watchlists"]),
                "profiles": len(document["profiles"]), "gate": gate.to_dict()}
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        readout = None  # noqa: F841 - holds model=loaded.model independently
        transport = None  # noqa: F841
        jlens_progress.release_card(placement)
