"""The consumer checks against miServer (ENH-016 053, FR-8; D25): a GPU task, because miWorkbench's side of
CROSS_IMPLEMENTATION is its own readout of each case with the model loaded. See `services/jlens_consumer_checks.py`.

THE TASK NAME IS EXPLICIT AND FULLY QUALIFIED, matching the enumerated route in `celery_app.py`.
"""
from __future__ import annotations

import logging
from typing import Any, Dict

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from . import jlens_progress
from .gpu_job import gpu_job
from .task_heartbeat import beat

logger = logging.getLogger(__name__)


@celery_app.task(
    name="src.workers.jlens_consumer_check_tasks.run_jlens_consumer_checks",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_consumer_checks")
@jlens_progress.owns_its_failure
def run_jlens_consumer_checks_task(self, slug: str, model_id: str, gpu_request: str = AUTO) -> Dict[str, Any]:
    """Locate miServer's mounted copy of the lens (no GPU), then load the model, read each case locally, compare
    with miServer's readout, and record both classes in `validation.json`. `not_run` when miServer cannot run them."""
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services import jlens_consumer_checks as checks
    from ..services.jlens_identity import file_digest
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout

    from ..api.v1.endpoints.jlens import _ref_by_slug

    ref = _ref_by_slug(slug)
    lens_sha256 = file_digest(ref.lens_path)
    located = checks.locate(lens_sha256)
    if located["status"] != "located":
        jlens_progress.finish_row(self.request.id)
        return {"slug": slug, "lens_sha256": lens_sha256, **located}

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
            model_repo = record.repo_id
        outcome = consumer_checks_run(self, loaded=loaded, slug=slug, lens=located["lens"], model_repo=model_repo)
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)

    checks.record(ref.directory, lens_sha256, outcome)
    jlens_progress.finish_row(self.request.id)
    return {"slug": slug, "lens_sha256": lens_sha256, **outcome}


def consumer_checks_run(task: Any, *, loaded: Any, slug: str, lens: Dict[str, Any], model_repo: str) -> Dict[str, Any]:
    """The readouts and comparisons, split out so the task can guarantee the card's release."""
    from ..api.v1.endpoints.jlens import _jacobian_transport
    from ..schemas.jlens import LensMetaMessage, LensTokenMessage
    from ..services import jlens_consumer_checks as checks
    from ..services.jlens_readout_service import IdentityTransport, ReadoutService

    transport = _jacobian_transport(loaded, slug, use="readout")
    service = ReadoutService(model=loaded.model, tokenizer=loaded.tokenizer, structure=loaded.structure,
                             unembedding=loaded.unembedding, model_name=loaded.name)
    layers = transport.covers(list(range(int(loaded.structure.num_layers))))

    def local_readout(text: str) -> Dict[str, Any]:
        meta, tokens = None, []
        for message in service.stream(text, [transport, IdentityTransport()], layers=layers, top_n=8):
            if isinstance(message, LensMetaMessage):
                meta = message.model_dump()
            elif isinstance(message, LensTokenMessage):
                tokens.append(message.model_dump())
        return {"meta": meta or {}, "tokens": tokens}

    task.update_state(state="PROGRESS", meta=beat({"stage": "comparing"}))
    return checks.run(lens=lens, prompts=checks.case_prompts(model_repo), layers=layers, local_readout=local_readout)
