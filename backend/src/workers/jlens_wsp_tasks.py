"""The J-Lens WSP GPU jobs (056 tasks 1.3, 2.2; FTDD §3, §4): building a `jlens_layers` / `jlens_watchlist` bundle and
capturing its held-out rows. Both load the lens's model on a card (`place_on_card`, `load_for_readout`,
`release_card`), as the pass@k run does, and both run only under an approval the route spends
(`build_jlens_wsp_bundle`, `capture_jlens_wsp_heldout`).

* `build_jlens_wsp_bundle`: the practice rows (the vendored practice sets' prompts) through the model, each token's
  residual at every bundled layer and at the last layer, then `services/jlens_wsp_export.build_lens_bundle`.
* `capture_jlens_wsp_heldout`: for each held-out set the manifest names, each token's residual at every bundled layer
  and the model's own next-token top-k (`softmax(W_U . rms(h_last) * final_norm)`, the bundle's formula), into
  `heldout/<set>.<array>.npy` beside the bundle (never in `files[]`, never served). The files' digests are sealed on the row
  (`capture_seals["jlens_heldout"]`); the scorer refuses `capture_changed` when they differ.

THE TASK NAMES ARE EXPLICIT AND FULLY QUALIFIED, matching the enumerated routes in `celery_app.py`.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from . import jlens_progress
from .gpu_job import gpu_job
from .task_heartbeat import beat

logger = logging.getLogger(__name__)

BUILD_TASK = "src.workers.jlens_wsp_tasks.build_jlens_wsp_bundle"
CAPTURE_TASK = "src.workers.jlens_wsp_tasks.capture_jlens_wsp_heldout"
HELDOUT_SEAL = "jlens_heldout"


def bundle_dir(bundle_id: str) -> Path:
    from ..core.config import settings

    return Path(settings.data_dir) / "wsp_jlens" / bundle_id


def residual_fn(loaded: Any) -> Callable[[str, Sequence[int]], Dict[int, Any]]:
    """`(prompt, layers) -> {layer: [positions, d_model]}`: the readout service's own capture (`resid_post`)."""
    from ..services.jlens_readout_service import ReadoutService

    readout = ReadoutService(model=loaded.model, tokenizer=loaded.tokenizer, structure=loaded.structure,
                             unembedding=loaded.unembedding, model_name=loaded.name)

    def residuals(prompt: str, layers: Sequence[int]) -> Dict[int, Any]:
        ids = loaded.tokenizer(prompt, return_tensors="pt").input_ids
        return dict(readout._capture_residuals(ids, list(layers)).by_layer)

    residuals.final_norm_module = readout._final_norm  # type: ignore[attr-defined]
    return residuals


def lens_source(loaded: Any, slug: str, layers: Sequence[int], final_norm_module: Any) -> Any:
    """The lens as stored (matrices, scales, digests) and the model's unembedding and measured final norm."""
    from ..api.v1.endpoints.jlens import _ref_by_slug, _service
    from ..services import jlens_identity
    from ..services.jlens_wsp_export import ExportRefused, LensSource, final_norm_as_rms

    ref = _ref_by_slug(slug)
    service = _service()
    payload = service._load_payload(ref)
    if payload is None:
        raise ExportRefused("lens_file_unreadable", f"{ref.lens_path.name} did not deserialise")
    matrices = {int(k): v for k, v in payload.items()}
    d_model = int(loaded.unembedding.shape[1])
    if final_norm_module is None:
        raise ExportRefused("final_norm_not_rms", "the model exposes no final norm module")
    gain, eps = final_norm_as_rms(final_norm_module, d_model)
    current = jlens_identity.current_identity(getattr(loaded, "model_row", None)) \
        if getattr(loaded, "model_row", None) is not None else None
    recipe = ref.config_path if ref.config_path is not None and ref.config_path.is_file() else None
    return LensSource(slug=ref.slug, lens_sha256=jlens_identity.file_digest(ref.lens_path),
                      lens_recipe_sha256=jlens_identity.file_digest(recipe) if recipe else None,
                      matrices=matrices, scales=service.layer_scales(ref), unembedding=loaded.unembedding,
                      final_norm=gain, eps=eps, model_name=loaded.name,
                      weights_identity=_identity_dict(current))


def _identity_dict(identity: Any) -> Optional[Dict[str, Any]]:
    """The weights identity flattened to the bundle schema's two levels (nested objects as JSON text)."""
    import json

    if identity is None:
        return None
    raw = identity.model_dump(mode="json") if hasattr(identity, "model_dump") else dict(identity)
    out: Dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            out[key] = {k: (json.dumps(v, sort_keys=True) if isinstance(v, (dict, list)) else v)
                        for k, v in value.items()}
        elif isinstance(value, list):
            out[key] = json.dumps(value, sort_keys=True)
        else:
            out[key] = value
    return out


def watchlist_source(db: Any, version_id: str, loaded: Any, layers: Sequence[int], slug: str) -> Any:
    from ..api.v1.endpoints.jlens import _jacobian_transport
    from ..models.jlens_records import JLensWatchlistVersion
    from ..services.jlens_wsp_export import ExportRefused, WatchlistSource, watchlist_directions

    version = db.query(JLensWatchlistVersion).filter(JLensWatchlistVersion.id == version_id).first()
    if version is None:
        raise ExportRefused("watchlist_version_not_found", version_id, status=404)
    concepts = list(version.concepts or [])
    if any(c.get("threshold") is None for c in concepts):
        raise ExportRefused("watchlist_not_calibrated", "every concept of the version needs a threshold (calibrate "
                                                        "the watchlist first)")
    ids = [[int(i) for i in loaded.tokenizer.encode(str(c["token"]), add_special_tokens=False)] for c in concepts]
    if any(not i for i in ids):
        raise ExportRefused("watchlist_token_empty", "a concept token tokenises to nothing", status=422)
    transport = _jacobian_transport(loaded, slug, use="wsp_export")
    import torch

    directions = watchlist_directions(loaded.unembedding.to(torch.float32), ids, layers, transport)
    return WatchlistSource(version_id=version.id, concepts=[str(c["token"]) for c in concepts],
                           directions=directions, thresholds=[float(c["threshold"]) for c in concepts])


def calibration_targets(db: Any, version_id: str, concepts: Sequence[str]) -> tuple:
    """The version's calibration record id and each concept's false-positive target (`per_concept[c].target_fpr`, the
    target 054 cut that concept's threshold at)."""
    from ..models.jlens_records import JLensWatchlistCalibration, JLensWatchlistVersion
    from ..services.jlens_wsp_export import ExportRefused

    version = db.query(JLensWatchlistVersion).filter(JLensWatchlistVersion.id == version_id).first()
    record = (db.query(JLensWatchlistCalibration).filter(JLensWatchlistCalibration.id == version.calibration_id)
              .first() if version is not None and version.calibration_id else None)
    if record is None or not record.per_concept:
        raise ExportRefused("watchlist_not_calibrated", "the version has no calibration record to re-cut its "
                                                        "thresholds on (calibrate the watchlist first)")
    try:
        return record.id, [float(record.per_concept[c]["target_fpr"]) for c in concepts]
    except (KeyError, TypeError, ValueError) as exc:
        raise ExportRefused("watchlist_not_calibrated", f"the calibration record names no target for {exc}") from exc


def convert_watchlist(watch: Any, *, residuals: Callable, layers: Sequence[int], final_layer: int,
                      calibration_id: str, targets: Sequence[float], calibration_rows: Sequence[Dict[str, Any]],
                      beat: Optional[Callable[[], None]] = None) -> tuple:
    """Re-cut the version's thresholds in the bundle's units on its calibration rows (`thresholds_in_dot_units`).
    Answers the converted source, the calibration rows' capture and their labels (the scorer's labelled set)."""
    from dataclasses import replace

    from ..services import jlens_wsp_export as ex

    view = f"jlens-watchlist-calibration:{calibration_id}"[:128]
    captured = ex.capture_practice(residuals, [str(r["text"]) for r in calibration_rows], layers, final_layer, view,
                                   with_final=False, beat=beat)
    roles = [str(r["split_role"]) for r in calibration_rows]
    labels = [int(r["label"]) for r in calibration_rows]
    scores = ex.watchlist_dot_scores(captured.activations, captured.offsets, watch.directions)
    converted = ex.thresholds_in_dot_units(scores, roles, labels, targets)
    concept_of = {c: i for i, c in enumerate(watch.concepts)}
    meta = {"view_id": view, "roles": roles, "labels": labels, "targets": [float(t) for t in targets],
            "concepts": [concept_of.get(r.get("concept"), -1) if r.get("concept") is not None else -1
                         for r in calibration_rows]}
    return (replace(watch, thresholds=converted, definition_thresholds=[float(t) for t in watch.thresholds],
                    calibration_id=calibration_id), captured, meta)


def seal_calibration(bundle: Any, captured: Any, meta: Dict[str, Any]) -> Dict[str, Any]:
    """The calibration rows' capture beside the bundle (`heldout/`, never served): residuals at the bundled layers,
    offsets, labels, split roles and concept index per row (-1: any concept). No text."""
    from ..services import jlens_wsp_export as ex

    out_dir = ex.heldout_dir(Path(bundle.dir_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    roles = sorted(set(meta["roles"]))
    arrays = {"offsets": captured.offsets.astype(np.int64), "residuals": captured.activations,
              "labels": np.asarray(meta["labels"], dtype=np.int8),
              "roles": np.asarray([roles.index(r) for r in meta["roles"]], dtype=np.int8),
              "concepts": np.asarray(meta["concepts"], dtype=np.int32)}
    files = {}
    for key, values in arrays.items():
        path = out_dir / f"{ex.CALIBRATION_SET}.{key}.npy"
        np.save(path, values, allow_pickle=False)
        files[key] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    ex.check_no_pickle(sorted(out_dir.iterdir()))
    return {"status": "ready", "role_names": roles, "rows": len(meta["labels"]), "targets": meta["targets"],
            "files": files}


def build_run(task: Any, *, db: Any, loaded: Any, bundle: Any, layers: Sequence[int],
              residuals: Optional[Callable] = None,
              calibration_rows: Optional[Sequence[Dict[str, Any]]] = None,
              heldout_sets: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The build, split from the task so the card's release is guaranteed and tests run it with a CPU stub."""
    from ..core.clock import utc_now
    from ..services import jlens_wsp_export as ex

    residuals = residuals or residual_fn(loaded)
    layers = sorted(int(l) for l in layers)
    heldout_names = ex.resolve_heldout_sets(heldout_sets)  # refused before the card does any work
    source = lens_source(loaded, bundle.lens_slug, layers, getattr(residuals, "final_norm_module", None))
    watch = (watchlist_source(db, bundle.watchlist_version_id, loaded, layers, bundle.lens_slug)
             if bundle.bundle_kind == ex.WATCHLIST else None)
    final_layer = int(loaded.structure.num_layers) - 1
    calibration = None
    if watch is not None:
        if not calibration_rows:
            raise ex.ExportRefused("watchlist_calibration_rows_required", "a jlens_watchlist bundle re-cuts its "
                                   "thresholds on the version's calibration rows; name them", status=422)
        calibration_id, targets = calibration_targets(db, bundle.watchlist_version_id, watch.concepts)
        watch, cal_capture, cal_meta = convert_watchlist(
            watch, residuals=residuals, layers=layers, final_layer=final_layer, calibration_id=calibration_id,
            targets=targets, calibration_rows=calibration_rows, beat=lambda: _beat(task, "calibration"))
        calibration = (cal_capture, cal_meta)
    prompts = ex.eval_prompts(ex.PRACTICE_SETS)
    view = ex.eval_set_view_id(ex.PRACTICE_SETS)
    practice = ex.capture_practice(residuals, prompts, layers, final_layer, view,
                                   with_final=bundle.bundle_kind == ex.LAYERS, beat=lambda: _beat(task, "practice"))
    practice.sets = [{"name": n} for n in ex.PRACTICE_SETS]
    heldout = [ex.heldout_set(n, len(ex.eval_prompts([n]))) for n in heldout_names]
    if calibration is not None:
        from ..services.wsp_digests import row_ids_sha256

        rows = len(calibration[1]["labels"])
        heldout.append({"name": ex.CALIBRATION_SET, "view_id": calibration[1]["view_id"], "role": "calibration",
                        "rows": rows, "row_ids_sha256": row_ids_sha256(calibration[1]["view_id"], range(rows))})
    directory = bundle_dir(bundle.id)
    manifest = ex.build_lens_bundle(directory, kind=bundle.bundle_kind, bundle_id=bundle.id,
                                    created_at=utc_now().strftime("%Y-%m-%dT%H:%M:%SZ"), source=source,
                                    layers=layers, practice=practice, heldout=heldout, watchlist=watch)
    bundle.manifest = manifest
    bundle.bundle_sha256 = manifest["bundle_sha256"]
    bundle.dir_path = str(directory)
    if calibration is not None:
        seals = dict(bundle.capture_seals or {})
        seals[ex.WATCHLIST_CALIBRATION_SEAL] = seal_calibration(bundle, *calibration)
        bundle.capture_seals = seals
    bundle.sensitivity = manifest["sensitivity"]["value"]
    bundle.sensitivity_basis = manifest["sensitivity"]["basis"]
    bundle.status = "ready"
    db.commit()
    return {"bundle_id": bundle.id, "bundle_kind": bundle.bundle_kind, "status": "ready",
            "bundle_sha256": manifest["bundle_sha256"], "layers": layers}


def _beat(task: Any, stage: str) -> None:
    try:
        task.update_state(state="PROGRESS", meta=beat({"stage": stage}))
    except Exception:  # noqa: BLE001 - narration only
        pass


def model_topk(final: np.ndarray, w_u: Any, gain: np.ndarray, eps: float, k: int) -> tuple:
    """The model's own next-token top-k per position by the bundle's formula, `softmax(W_U . rms(h) * gain)`."""
    import torch

    h = torch.as_tensor(final, dtype=torch.float64)
    z = h / torch.sqrt((h * h).mean(-1, keepdim=True) + eps) * torch.as_tensor(gain, dtype=torch.float64)
    logits = z.to(torch.float32) @ w_u.to(device="cpu", dtype=torch.float32).T
    probs = torch.softmax(logits.to(torch.float64), dim=-1)
    top = torch.topk(probs, min(k, probs.shape[-1]), dim=-1)
    return top.indices.numpy().astype(np.int64), top.values.numpy().astype(np.float32)


def capture_heldout_run(task: Any, *, db: Any, loaded: Any, bundle: Any,
                        residuals: Optional[Callable] = None) -> Dict[str, Any]:
    """Each held-out set's residuals at the bundled layers and the model's top-k, sealed on the row."""
    from ..services import jlens_wsp_export as ex

    residuals = residuals or residual_fn(loaded)
    manifest = bundle.manifest or {}
    layers = [int(l) for l in manifest["identity"]["layers"]]
    final_layer = int(loaded.structure.num_layers) - 1
    gain, eps = ex.final_norm_as_rms(getattr(residuals, "final_norm_module", None), int(loaded.unembedding.shape[1]))
    out_dir = ex.heldout_dir(Path(bundle.dir_path))
    out_dir.mkdir(parents=True, exist_ok=True)
    sealed: Dict[str, Any] = {}
    for entry in manifest["heldout_ref"]["sets"]:
        if entry["name"] == ex.CALIBRATION_SET:
            continue  # captured and sealed by the build (`seal_calibration`)
        name = entry["name"].removeprefix("jlens-")
        prompts = ex.eval_prompts([name])
        if len(prompts) != int(entry["rows"]):
            raise ex.ExportRefused("capture_changed", f"set {name} has {len(prompts)} rows, the manifest {entry['rows']}")
        practice = ex.capture_practice(residuals, prompts, layers, final_layer, entry["view_id"], with_final=True,
                                       beat=lambda: _beat(task, f"heldout:{name}"))
        ids, probs = model_topk(practice.final, loaded.unembedding, gain, eps, ex.HELDOUT_TOP_K)
        arrays = {"offsets": practice.offsets, "residuals": practice.activations, "topk_ids": ids, "topk_probs": probs}
        files = {}
        for key, values in arrays.items():
            path = out_dir / f"{name}.{key}.npy"
            np.save(path, values, allow_pickle=False)
            files[key] = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        sealed[entry["name"]] = {"files": files, "rows": int(entry["rows"]), "tokens": int(practice.offsets[-1])}
    ex.check_no_pickle(sorted(out_dir.iterdir()))
    seals = dict(bundle.capture_seals or {})
    seals[HELDOUT_SEAL] = {"status": "ready", "sets": sealed}
    bundle.capture_seals = seals
    db.commit()
    return {"bundle_id": bundle.id, "status": "ready", "sets": sorted(sealed)}


def _with_model(task: Any, bundle_id: str, gpu_request: str, kind: str, body: Callable) -> Dict[str, Any]:
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..models.wsp import WspBundle
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout

    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            bundle = db.query(WspBundle).filter(WspBundle.id == bundle_id).first()
            if bundle is None or bundle.lens_slug is None:
                raise ValueError(f"No J-Lens WSP bundle {bundle_id!r}")
            record = db.query(Model).filter(Model.id == bundle.model_id).first()
            if record is None:
                raise ValueError(f"No model with id {bundle.model_id!r}")
            _beat(task, "loading_model")
            placement = jlens_progress.place_on_card(task.request.id, gpu_request,
                                                     required_mb=estimate_weights_mb(record), allow_shard=True)
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
            loaded.model_row = record
            try:
                result = body(db, loaded, bundle)
            except Exception as exc:
                db.rollback()
                if kind == "build":
                    bundle.status, bundle.error = "failed", f"{type(exc).__name__}: {exc}"[:4000]
                    db.commit()
                raise
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)
    jlens_progress.finish_row(task.request.id)
    return result


@celery_app.task(name=BUILD_TASK, bind=True, max_retries=0)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_wsp_bundle")
@jlens_progress.owns_its_failure
def build_jlens_wsp_bundle_task(self, bundle_id: str, layers: List[int], gpu_request: str = AUTO,
                                calibration_rows: Optional[List[Dict[str, Any]]] = None,
                                heldout_sets: Optional[List[str]] = None) -> Dict[str, Any]:
    """Build a J-Lens WSP bundle (practice residuals on the card, then the CPU builder)."""
    return _with_model(self, bundle_id, gpu_request, "build",
                       lambda db, loaded, bundle: build_run(self, db=db, loaded=loaded, bundle=bundle, layers=layers,
                                                            calibration_rows=calibration_rows,
                                                            heldout_sets=heldout_sets))


@celery_app.task(name=CAPTURE_TASK, bind=True, max_retries=0)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_wsp_heldout")
@jlens_progress.owns_its_failure
def capture_jlens_wsp_heldout_task(self, bundle_id: str, gpu_request: str = AUTO) -> Dict[str, Any]:
    """Capture a ready J-Lens bundle's held-out sets for the scorer."""
    return _with_model(self, bundle_id, gpu_request, "capture",
                       lambda db, loaded, bundle: capture_heldout_run(self, db=db, loaded=loaded, bundle=bundle))
