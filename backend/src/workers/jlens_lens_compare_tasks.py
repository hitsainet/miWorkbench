"""Compare two lenses' J matrices as a queued CPU task (Part C gap 5, 2026-12-13).

Reads both lens files (weights-only, through the artifact service) and their recorded layer scales, and runs
`services.jlens_lens_compare.compare` on the CPU: no model, no card. Routed to the `processing` queue, so it never
waits behind GPU work. The result is kept by `owns_its_failure` (`task_results`) and read with
`GET /jlens/lens-comparisons/{task_id}` or `get_task_status`.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from . import jlens_progress
from .task_heartbeat import beat

logger = logging.getLogger(__name__)


@celery_app.task(
    name="src.workers.jlens_lens_compare_tasks.compare_jlens_lenses",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@jlens_progress.owns_its_failure
def compare_jlens_lenses(
    self,
    model_id: str,
    repo_id: str,
    lens_a: str,
    lens_b: str,
    layers: Optional[List[int]] = None,
    top_k: int = 16,
) -> Dict[str, Any]:
    from ..api.v1.endpoints.jlens import _service
    from ..services.jlens_artifact_service import lens_key_for
    from ..services.jlens_identity import file_digest
    from ..services.jlens_lens_compare import compare

    self.update_state(state="PROGRESS", meta=beat({"stage": "loading_lenses"}))
    jlens_progress.update_row(self.request.id, status="running", progress=1.0)
    service = _service()
    refs, payloads, scales = {}, {}, {}
    for name, lens in (("a", lens_a), ("b", lens_b)):
        ref = service.find(lens_key_for(repo_id, lens))
        if ref is None:
            raise ValueError(f"No J-lens {lens!r} for {repo_id}")
        payload = service._load_payload(ref)  # noqa: SLF001 - the one deserialisation point
        if not isinstance(payload, dict):
            raise ValueError(f"J-lens {lens!r} could not be read")
        refs[name] = ref
        payloads[name] = {int(k): v for k, v in payload.items()}
        scales[name] = service.layer_scales(ref)
    jlens_progress.update_row(self.request.id, status="running", progress=5.0)

    ticker = jlens_progress.StageTicker(self, "comparing_layers", start=5.0, end=99.0,
                                        total=len(set(payloads["a"]) & set(payloads["b"])))

    def on_layer(index: int, total: int) -> None:
        ticker.step(index)

    with ticker:
        result = compare(payloads["a"], payloads["b"], scales_a=scales["a"], scales_b=scales["b"], layers=layers,
                         top_k=top_k, device="cpu", on_layer=on_layer)
    jlens_progress.update_row(self.request.id, status="completed", progress=100.0)
    return {
        "model_id": model_id,
        "lens_a": {"lens_id": refs["a"].slug, "lens_sha256": file_digest(refs["a"].lens_path)},
        "lens_b": {"lens_id": refs["b"].slug, "lens_sha256": file_digest(refs["b"].lens_path)},
        **result,
    }
