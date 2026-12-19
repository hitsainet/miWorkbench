"""Watchlist calibration as a GPU task (054 FR-4; PD-054-7).

Scores every calibration row through the version's lens with 051's per-position definition, aggregates each row by
the request's `window_aggregation`, cuts thresholds on `threshold_fit` negatives, measures held-out and check 4, then
writes the calibration record and a NEW watchlist version whose thresholds come from that record. Row text is read
here and never stored.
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


@celery_app.task(
    name="src.workers.jlens_watchlist_tasks.calibrate_watchlist",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_watchlist_calibration")
@jlens_progress.owns_its_failure
def calibrate_watchlist_task(
    self,
    calibration_id: str,
    model_id: str,
    rows: List[Dict[str, Any]],
    gpu_request: str = AUTO,
    family_target_fpr: Optional[float] = None,
) -> Dict[str, Any]:
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout

    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            jlens_progress.update_row(self.request.id, status="running", progress=1.0)
            placement = jlens_progress.place_on_card(self.request.id, gpu_request,
                                                     required_mb=estimate_weights_mb(record), allow_shard=True)
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
        result = run_calibration(self, loaded=loaded, calibration_id=calibration_id, rows=rows,
                                 family_target_fpr=family_target_fpr)
    except Exception as exc:
        _fail(calibration_id, str(exc))
        raise
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)
    jlens_progress.update_row(self.request.id, status="completed", progress=100.0)
    return result


def _fail(calibration_id: str, message: str) -> None:
    from ..core.clock import utc_now
    from ..core.database import get_sync_db
    from ..models.jlens_records import JLensWatchlistCalibration

    try:
        with get_sync_db() as db:
            row = db.query(JLensWatchlistCalibration).filter(JLensWatchlistCalibration.id == calibration_id).first()
            if row is not None:
                row.status, row.error, row.completed_at = "failed", message[:2000], utc_now()
                db.commit()
    except Exception:  # noqa: BLE001 - the task's own failure is the one to report
        logger.exception("could not mark calibration %s failed", calibration_id)


def per_position_scores(loaded: Any, transport: Any, texts: Sequence[str], concepts: Sequence[str],
                        controls: Sequence[str], layers: Sequence[int], definition_id: str,
                        masks_out: Optional[List[List[bool]]] = None) -> List[Any]:
    """`[positions, n_concepts]` per row: 051's definition over the version's layers (first piece of each token).
    `masks_out`, when given, receives each row's content mask (`jlens_watchlist_calibration.content_mask`: False at
    special-token positions such as BOS), for the calibration to leave those positions out (F1)."""
    from ..services.jlens_watchlist_calibration import content_mask

    import torch

    from ..services import jlens_scoring_definitions as sd
    from ..services.jlens_readout_service import ReadoutService

    readout = ReadoutService(model=loaded.model, tokenizer=loaded.tokenizer, structure=loaded.structure,
                             unembedding=loaded.unembedding, model_name=loaded.name)
    definition = sd.get(definition_id)
    first = []
    for token in list(concepts) + list(controls):
        ids = loaded.tokenizer.encode(token, add_special_tokens=False)
        if not ids:
            raise ValueError(f"token {token!r} encodes to nothing")
        first.append(int(ids[0]))
    # On the readout's compute device (the placement's card); logits come back to the CPU for scoring.
    rows = loaded.unembedding[first].to(device=readout.compute_device, dtype=torch.float32)
    out = []
    with torch.no_grad():
        for text in texts:
            encoded = readout.tokenizer(text, return_tensors="pt")
            if masks_out is not None:
                masks_out.append(content_mask(encoded["input_ids"][0].tolist(),
                                              getattr(readout.tokenizer, "all_special_ids", None)))
            captured = readout._capture_residuals(encoded["input_ids"].to(readout.capture_device), list(layers))
            logits = {}
            for layer in layers:
                h = captured.by_layer[layer].to(device=readout.compute_device, dtype=torch.float32)
                transported = torch.stack([transport.apply(h[p], layer).to(torch.float32)
                                           for p in range(h.shape[0])])
                logits[layer] = (transported @ rows.T).cpu()
            out.append(definition.score(logits, len(concepts)))
    return out


def run_calibration(task: Any, *, loaded: Any, calibration_id: str, rows: List[Dict[str, Any]],
                    scorer: Any = None, family_target_fpr: Optional[float] = None) -> Dict[str, Any]:
    """Score, cut, measure, record. `scorer` defaults to `per_position_scores` (tests drive a fixture scorer)."""
    from ..api.v1.endpoints.jlens import _jacobian_transport, _service
    from ..core.clock import utc_now
    from ..core.database import get_sync_db
    from ..models.jlens_records import JLensWatchlist, JLensWatchlistCalibration, JLensWatchlistVersion
    from ..services import jlens_watchlist_calibration as cal
    from ..services import jlens_watchlist_store as store
    from ..services.jlens_band_service import load_band_report
    from ..services.jlens_intervention import default_layers_from_band

    with get_sync_db() as db:
        record = db.query(JLensWatchlistCalibration).filter(JLensWatchlistCalibration.id == calibration_id).one()
        version = db.query(JLensWatchlistVersion).filter(JLensWatchlistVersion.id == record.from_version_id).one()
        concepts = [c["token"] for c in version.concepts]
        controls = list(version.control_set)
        layers = version.layers
        lens_slug, definition_id = version.lens_slug, version.scoring_definition
        how, target_fpr, source = record.window_aggregation, record.target_fpr, dict(record.source)

    masks: Optional[List[List[bool]]] = None
    if scorer is None:
        masks = []
        transport = _jacobian_transport(loaded, lens_slug, use="watchlist_calibration")
        if not layers:
            ref, _ = store.current_lens(_service(), lens_slug)
            layers = default_layers_from_band(load_band_report(ref.directory)) if ref is not None else None
            if not layers:
                raise ValueError("the watchlist version names no layers and its lens has no workspace band")
        task.update_state(state="PROGRESS", meta=beat({"stage": "scoring", "rows": len(rows)}))
        per_position = per_position_scores(loaded, transport, [r["text"] for r in rows], concepts, controls,
                                           layers, definition_id, masks_out=masks)
    else:
        per_position = scorer(rows, concepts, controls, layers)

    scores = cal.score_rows(per_position, rows, concepts, how, masks=masks)
    measured = cal.calibrate_version(scores, concepts, target_fpr=target_fpr, source=source,
                                     family_target_fpr=family_target_fpr)
    # 057 FR-057.31 (Q11): each multi-piece concept is named with its piece count; scoring is unchanged.
    caveats = store.multi_piece_caveats(getattr(loaded, "tokenizer", None), concepts)

    with get_sync_db() as db:
        record = db.query(JLensWatchlistCalibration).filter(JLensWatchlistCalibration.id == calibration_id).one()
        version = db.query(JLensWatchlistVersion).filter(JLensWatchlistVersion.id == record.from_version_id).one()
        watchlist = db.query(JLensWatchlist).filter(JLensWatchlist.id == record.watchlist_id).one()
        record.per_concept = measured["per_concept"]
        # 057 FR-057.30: the family rate rides in the check block (no new column), lifted out by `calibration_answer`.
        record.check4 = {**measured["check4"], store.FAMILY_KEY: measured["family_false_alarm"]}
        record.scope = "all"
        record.window_aggregation = how
        new_version = store.add_version(
            db, watchlist, lens_slug=version.lens_slug, lens_sha256=version.lens_sha256,
            scoring_definition=version.scoring_definition,
            concepts=cal.new_concepts(version.concepts, measured["thresholds"], record.id),
            control_set=version.control_set, layers=layers, window_aggregation=how,
            concept_selection=version.concept_selection,
            warnings=store.with_caveats(record.warnings, caveats),
            calibration_id=record.id,
        )
        record.result_version_id = new_version.id
        record.status = "completed"
        record.completed_at = utc_now()
        # 057 FTDD section 3: this calibration reports the family rate.
        from ..services.math_fix_stamps import stamp_sync

        stamp_sync(db, "watchlist_calibration", record.id, ["057.watchlist_family"])
        db.commit()
        answer = store.calibration_answer(record)
    return answer
