"""The J-lens against SAE steering comparison as a GPU task (ENH-016 055 FR-4; PD-055-10: one task, one model load).

Loads the model once, the lens's transport (when the request names a lens; the gate's ticket re-checked first), and
the SAE's decoder surface, then runs every arm, strength and control through
`services/jlens_steering_comparison.run_comparison` and writes the record to its `jlens_steering_comparisons` row. A
failure is written to the row with its reason, never an empty result.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from . import jlens_progress
from .gpu_job import gpu_job
from .task_heartbeat import beat

logger = logging.getLogger(__name__)


def _write(comparison_id: str, **fields: Any) -> None:
    from ..core.clock import utc_now
    from ..core.database import get_sync_db
    from ..models.jlens_steering_comparison import JLensSteeringComparison

    with get_sync_db() as db:
        row = db.query(JLensSteeringComparison).filter(JLensSteeringComparison.id == comparison_id).first()
        if row is None:
            return
        for k, v in fields.items():
            setattr(row, k, v)
        if fields.get("status") in ("complete", "failed"):
            row.completed_at = utc_now()
        db.commit()


@celery_app.task(
    name="src.workers.jlens_comparison_tasks.run_jlens_steering_comparison",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_steering_comparison")
@jlens_progress.owns_its_failure
def run_jlens_steering_comparison_task(
    self,
    comparison_id: str,
    model_id: str,
    sae_id: str,
    layer: int,
    prompts: List[str],
    neutral: List[str],
    concepts: List[Dict[str, Any]],
    grid: List[float],
    control_seed: int,
    artifact_id: Optional[str] = None,
    gpu_request: str = AUTO,
    gate_ticket: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    from ..core.database import get_sync_db
    from ..models.external_sae import ExternalSAE
    from ..models.model import Model
    from ..services import jlens_gate
    from ..services.circuit_capture_service import _load_sae_sync
    from ..services.jlens_gate import PathClass
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout

    placement = None
    loaded = None
    try:
        _write(comparison_id, status="running", task_id=self.request.id)
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            gate = jlens_gate.worker_recheck(gate_ticket, record, PathClass.INTERVENTION, uses_lens=bool(artifact_id))
            sae_row = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
            if sae_row is None:
                raise ValueError(f"No SAE {sae_id!r}")
            sae = _load_sae_sync(sae_row, "cpu")
            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            placement = jlens_progress.place_on_card(self.request.id, gpu_request,
                                                     required_mb=estimate_weights_mb(record), allow_shard=True)
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
        result = comparison_run(self, loaded=loaded, sae=sae, artifact_id=artifact_id, layer=layer, prompts=prompts,
                                neutral=neutral, concepts=concepts, grid=grid, control_seed=control_seed)
        lens_sha = gate.lens_sha256 if artifact_id else None
        result["gate"] = gate.to_dict()
        _write(comparison_id, status="complete", results=result, lens_sha256=lens_sha,
               gate_decision=gate.decision, override=gate.override)
    except Exception as exc:  # noqa: BLE001 - the row carries the reason; owns_its_failure records the task's
        _write(comparison_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)

    jlens_progress.update_row(self.request.id, status="completed", progress=100.0)
    return {"comparison_id": comparison_id, "status": "complete"}


def comparison_run(task: Any, *, loaded: Any, sae: Any, artifact_id: Optional[str], layer: int, prompts: List[str],
                   neutral: List[str], concepts: List[Dict[str, Any]], grid: List[float],
                   control_seed: int) -> Dict[str, Any]:
    """The measurement, split out so the task can guarantee the card's release (as `pass_at_k_run`). The J-lens arm's
    transport is the lens's own (`_jacobian_transport`, which runs its publish gate); the SAE arm is the DECODER
    surface (`sae_decoder_of`)."""
    from ..services.jlens_steering_comparison import Concept, run_comparison, sae_decoder_of

    transport = None
    if artifact_id:
        from ..api.v1.endpoints.jlens import _jacobian_transport

        transport = _jacobian_transport(loaded, artifact_id, use="intervention")
    task_id = getattr(getattr(task, "request", None), "id", None)

    def progress(stage: str) -> None:
        task.update_state(state="PROGRESS", meta=beat({"stage": "steering", "arm": stage}))
        jlens_progress.update_row(task_id, status="running", progress=50.0)

    return run_comparison(
        model=loaded.model, layers_module=loaded.structure.layers_module, tokenizer=loaded.tokenizer,
        W_U=loaded.unembedding.to("cpu").float(), transport=transport, sae_decoder=sae_decoder_of(sae),
        layer=int(layer), prompts=prompts, neutral=neutral,
        concepts=[Concept(token=c["token"], feature_index=int(c["feature_index"])) for c in concepts],
        grid=grid, seed=int(control_seed),
        input_device=loaded.model.get_input_embeddings().weight.device,  # the embedding's card on a split
        progress=progress)
