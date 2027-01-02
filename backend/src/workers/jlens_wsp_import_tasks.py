"""Import a miForge-repaired J-Lens as a GPU task (056 FR-3; FTDD §5).

The import itself is `services/jlens_wsp_import.import_lens_candidate`; what needs the model (SEMANTIC on the staged
lens, the band rows of the layers re-measured) is this module's `LoadedMeasurer`, over the model loaded once on the
card the caller chose. The task repeats every check the route ran: a refusal is the task's answer
(`{"refused": code, ...}`, the row failed with it), never a retry.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Sequence

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from . import jlens_progress
from .gpu_job import gpu_job
from .task_heartbeat import beat

logger = logging.getLogger(__name__)


class LoadedMeasurer:
    """`jlens_wsp_import.Measurer` over a loaded model: SEMANTIC through the fit's own acceptance gate
    (`_run_semantic_check`), band rows through `compute_band_report` on the operator's band prompts."""

    def __init__(self, loaded: Any, prompts: Sequence[str]) -> None:
        self.loaded = loaded
        self.prompts = list(prompts)
        self.d_model = int(loaded.d_model)
        self.n_vocab = int(loaded.n_vocab)

    def semantic(self, service: Any, ref: Any, layers: Sequence[int]) -> Any:
        from ..services.jlens_readout_cases import semantic_case
        from .jlens_fit_tasks import _run_semantic_check

        return _run_semantic_check(service=service, ref=ref, loaded=self.loaded,
                                   probe=semantic_case(self.loaded.name).probe(), fitted_layers=sorted(layers))

    def profiles(self, ref: Any, jacobians: Dict[int, Any], layers: Sequence[int], control_seed: int) -> Any:
        from ..services.jlens_band_service import compute_band_report
        from ..services.jlens_readout_service import ReadoutService

        readout = ReadoutService(model=self.loaded.model, tokenizer=self.loaded.tokenizer,
                                 structure=self.loaded.structure, unembedding=self.loaded.unembedding,
                                 model_name=self.loaded.name)
        return compute_band_report(readout_service=readout, prompts=self.prompts, layers=list(layers),
                                   control_seed=int(control_seed), model_id=self.loaded.name,
                                   jacobians={int(k): v for k, v in jacobians.items()})


@celery_app.task(
    name="src.workers.jlens_wsp_import_tasks.import_jlens_wsp_candidate",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_wsp_import")
@jlens_progress.owns_its_failure
def import_jlens_wsp_candidate_task(
    self,
    model_id: str,
    run_document: Dict[str, Any],
    patch_manifest: Dict[str, Any],
    edit_npz_b64: Optional[str],
    band_prompts: List[str],
    acknowledgement: Optional[Dict[str, Any]] = None,
    control_seed: Optional[int] = None,
    gpu_request: str = AUTO,
    decided_by: str = "operator",
    approval_id: Optional[str] = None,
    candidate_id: Optional[str] = None,
    experiment_id: Optional[str] = None,
) -> Dict[str, Any]:
    from ..api.v1.endpoints.jlens import _service
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services import jlens_wsp_import, wsp_import
    from ..services.jlens_model_registry import (
        ModelNotAvailable,
        estimate_weights_mb,
        load_for_readout,
    )

    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            placement = jlens_progress.place_on_card(self.request.id, gpu_request,
                                                     required_mb=estimate_weights_mb(record), allow_shard=True)
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
            self.update_state(state="PROGRESS", meta=beat({"stage": "importing"}))
            try:
                # A dense layer's patch never rides the Celery message: by candidate id it is fetched here, again.
                arrays = (wsp_import.decode_arrays(edit_npz_b64) if candidate_id is None
                          else jlens_wsp_import.candidate_arrays(candidate_id, run_document))
                result = jlens_wsp_import.import_lens_candidate(
                    db, _service(), run_document=run_document, patch_manifest=patch_manifest,
                    edit_npz=arrays, measurer=LoadedMeasurer(loaded, band_prompts),
                    acknowledgement=acknowledgement, control_seed=control_seed, decided_by=decided_by,
                    approval_id=approval_id)
            except wsp_import.ImportRefused as refused:
                logger.warning("J-Lens WSP candidate import refused: %s", refused.code)
                jlens_progress.update_row(self.request.id, status="failed",
                                          error_message=f"refused {refused.code}: {refused.message}"[:2000])
                return {"refused": refused.code, **refused.detail()}
            if experiment_id is not None:
                # The UI's import of a J-Lens experiment: only a completed import moves it to `imported` (a refusal
                # returned above, an exception propagates), naming the new lens (the probe path names its probe).
                from ..services.wsp_experiments import mark_lens_imported

                mark_lens_imported(db, experiment_id, result["slug"])
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)
    jlens_progress.update_row(self.request.id, status="completed", progress=100.0)
    return result
