"""Saved, versioned watchlists (054 FR-3; PD-054-3, PD-054-4, PD-054-9).

A watchlist is a name; its content lives in APPEND-ONLY versions, each bound to the lens it was authored against by
`lens_slug` and `lens_sha256`. `stale` is COMPUTED ON READ (never stored): a version is stale when the lens it names
now has a different file digest, or no longer exists. 051's export calls `watchlist_version_is_stale` and refuses a
stale version.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..models.jlens_records import JLensWatchlist, JLensWatchlistCalibration, JLensWatchlistVersion
from .jlens_row_sources import SourceRefused

WINDOW_AGGREGATIONS = ("mean", "max")

#: 057 FR-057.30: the key the family false-alarm block is stored under inside a calibration's `check4`.
FAMILY_KEY = "family_false_alarm"
#: 057 FR-057.31 (Q11): the caveat code a multi-piece concept is stored under, in a version's `warnings`.
MULTI_PIECE = "multi_piece_concept"
#: 057 FR-057.31: stated in the interface and the MCP answer beside every threshold.
THRESHOLD_SCALE_NOTE = (
    "Scores are raw lens-logit differences with no final norm, so they grow with the residual norm: a threshold "
    "holds only for inputs whose residual norm is like the calibration rows'. Re-calibrate for other traffic.")


def multi_piece_caveats(tokenizer: Any, concepts: Sequence[str]) -> List[Dict[str, Any]]:
    """`[{"code": "multi_piece_concept", "concept", "n_pieces", "message"}]` for each concept that encodes to more
    than one piece (Q11: the score reads the FIRST piece only, `jlens.concept_minus_mean_control_logit/1`). Empty
    when no tokenizer is at hand (nothing is guessed)."""
    if tokenizer is None:
        return []
    out = []
    for concept in concepts:
        n = len(tokenizer.encode(concept, add_special_tokens=False))
        if n > 1:
            out.append({"code": MULTI_PIECE, "concept": concept, "n_pieces": n,
                        "message": f"{concept!r} is {n} tokens; the watchlist scores its FIRST piece only, which may "
                                   "begin other words, so a hit is weaker evidence than a single-token concept"})
    return out


def caveats_for_lens(db: Any, ref: Any, concepts: Sequence[str]) -> List[Dict[str, Any]]:
    """`multi_piece_caveats` with the tokenizer of the model the lens belongs to (no weights are loaded). Empty when
    no model row names the lens or its tokenizer cannot be read: create still succeeds, and calibration (which loads
    the model) records the caveat."""
    from ..models.model import Model
    from .jlens_artifact_service import slug_for
    from .jlens_model_registry import ModelNotAvailable, tokenizer_for

    model_slug = getattr(ref, "model_slug", getattr(ref, "slug", None))
    rows = db.query(Model).filter(Model.repo_id.isnot(None)).all()
    # Several rows can name one repo (a re-download, another quantization, a row whose files are gone). The first in
    # table order used to win, so whether create recorded the caveat depended on which row the query returned first
    # (CI 2026-12-20). Every row of the lens's model is tried, newest first, until one's tokenizer reads.
    matches = sorted((r for r in rows if slug_for(r.repo_id) == model_slug),
                     key=lambda r: str(getattr(r, "created_at", None) or ""), reverse=True)
    for record in matches:
        try:
            tokenizer = tokenizer_for(record)
        except (ModelNotAvailable, OSError, ValueError):
            continue
        return multi_piece_caveats(tokenizer, concepts)
    return []


def with_caveats(warnings: Any, caveats: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """`warnings` with its multi-piece caveats replaced by `caveats` (the concepts may have changed)."""
    return [w for w in (warnings or []) if not (isinstance(w, dict) and w.get("code") == MULTI_PIECE)] + list(caveats)


def caveats_of(warnings: Any) -> List[Dict[str, Any]]:
    return [w for w in (warnings or []) if isinstance(w, dict) and w.get("code") == MULTI_PIECE]


def current_lens(service: Any, lens_ref: str) -> Tuple[Optional[Any], Optional[str]]:
    """(artifact ref, its current file digest) for a lens identifier (slug or repository id), or (None, None)."""
    ref = None
    for candidate in service.list_artifacts():
        if candidate.slug == lens_ref:
            ref = candidate
            break
    if ref is None:
        ref = service.find(lens_ref)
    if ref is None or not ref.lens_path.exists():
        return None, None
    return ref, service._lens_digest(ref.lens_path)


def staleness(version: Any, service: Any) -> Dict[str, Any]:
    """`{"stale": bool, "stale_reason": str|None, "current_lens_sha256": str|None}`, computed now."""
    ref, digest = current_lens(service, version.lens_slug)
    if ref is None:
        return {"stale": True, "stale_reason": "lens_missing", "current_lens_sha256": None}
    if digest != version.lens_sha256:
        return {"stale": True, "stale_reason": "lens_refitted", "current_lens_sha256": digest}
    return {"stale": False, "stale_reason": None, "current_lens_sha256": digest}


def watchlist_version_is_stale(version: Any, artifacts: Any) -> bool:
    """051's hook (FTID §2): True when the version's lens digest is no longer the lens's current digest."""
    return bool(staleness(version, artifacts)["stale"])


def validate_definition(*, name: str, lens_ref: str, scoring_definition: str, concepts: Sequence[Dict[str, Any]],
                        control_set: Sequence[str], window_aggregation: str) -> List[Dict[str, Any]]:
    """The checks today's echo made, kept (BR-025): returns the normalised concepts or raises ValueError."""
    from .jlens_watchlist import WatchedConcept, Watchlist

    if window_aggregation not in WINDOW_AGGREGATIONS:
        raise ValueError(f"window_aggregation must be one of {WINDOW_AGGREGATIONS}, not {window_aggregation!r}")
    normalised = []
    for c in concepts:
        if "token" not in c:
            raise ValueError("each concept needs a token")
        threshold = c.get("threshold")
        normalised.append({"token": str(c["token"]),
                           "threshold": None if threshold is None else float(threshold),
                           "calibration_id": c.get("calibration_id")})
    Watchlist(name=name, concepts=[WatchedConcept(token=c["token"], threshold=c["threshold"] or 0.0)
                                   for c in normalised],
              scoring_definition=scoring_definition, artifact_ref=lens_ref, control_set=list(control_set))
    return normalised


def _next_number(db: Any, watchlist_id: str) -> int:
    from sqlalchemy import func

    top = db.query(func.max(JLensWatchlistVersion.number)).filter(
        JLensWatchlistVersion.watchlist_id == watchlist_id).scalar()
    return int(top or 0) + 1


def add_version(db: Any, watchlist: Any, *, lens_slug: str, lens_sha256: str, scoring_definition: str,
                concepts: List[Dict[str, Any]], control_set: Sequence[str], layers: Optional[Sequence[int]],
                window_aggregation: str, concept_selection: Optional[Dict[str, Any]],
                warnings: Sequence[Dict[str, Any]] = (), calibration_id: Optional[str] = None) -> Any:
    version = JLensWatchlistVersion(
        watchlist_id=watchlist.id, number=_next_number(db, watchlist.id), lens_slug=lens_slug,
        lens_sha256=lens_sha256, scoring_definition=scoring_definition, window_aggregation=window_aggregation,
        concepts=list(concepts), control_set=list(control_set), layers=None if layers is None else list(layers),
        concept_selection=dict(concept_selection or {"kind": "typed_by_hand"}), warnings=list(warnings),
        calibration_id=calibration_id,
    )
    db.add(version)
    db.flush()
    return version


def create(db: Any, *, name: str, **version_fields: Any) -> Tuple[Any, Any]:
    watchlist = JLensWatchlist(name=name)
    db.add(watchlist)
    db.flush()
    return watchlist, add_version(db, watchlist, **version_fields)


def versions_of(db: Any, watchlist_id: str) -> List[Any]:
    return (db.query(JLensWatchlistVersion).filter(JLensWatchlistVersion.watchlist_id == watchlist_id)
            .order_by(JLensWatchlistVersion.number).all())


def version_answer(version: Any, service: Any) -> Dict[str, Any]:
    return {
        "id": version.id,
        "number": version.number,
        "lens_slug": version.lens_slug,
        "lens_sha256": version.lens_sha256,
        "scoring_definition": version.scoring_definition,
        "window_aggregation": version.window_aggregation,
        "concepts": version.concepts,
        "control_set": version.control_set,
        "layers": version.layers,
        "concept_selection": version.concept_selection,
        "warnings": version.warnings,
        # 057 FR-057.31: the multi-piece caveats (also in `warnings`) and the residual-norm sentence.
        "caveats": caveats_of(version.warnings),
        "threshold_note": THRESHOLD_SCALE_NOTE,
        "calibration_id": version.calibration_id,
        "created_at": version.created_at.isoformat() if version.created_at else None,
        **staleness(version, service),
    }


def watchlist_answer(db: Any, watchlist: Any, service: Any, *, with_versions: bool = True) -> Dict[str, Any]:
    versions = versions_of(db, watchlist.id)
    latest = versions[-1] if versions else None
    out = {
        "id": watchlist.id,
        "name": watchlist.name,
        "created_at": watchlist.created_at.isoformat() if watchlist.created_at else None,
        "version_count": len(versions),
        "latest": None if latest is None else version_answer(latest, service),
    }
    if with_versions:
        out["versions"] = [version_answer(v, service) for v in versions]
        calibrations = (db.query(JLensWatchlistCalibration)
                        .filter(JLensWatchlistCalibration.watchlist_id == watchlist.id)
                        .order_by(JLensWatchlistCalibration.created_at).all())
        out["calibrations"] = [calibration_answer(c) for c in calibrations]
    return out


def calibration_answer(c: Any) -> Dict[str, Any]:
    return {
        "id": c.id, "watchlist_id": c.watchlist_id, "from_version_id": c.from_version_id,
        "lens_slug": c.lens_slug, "lens_sha256": c.lens_sha256, "status": c.status, "task_id": c.task_id,
        "source": c.source, "target_fpr": c.target_fpr, "scope": c.scope,
        "window_aggregation": c.window_aggregation, "split_counts": c.split_counts,
        "leakage_check": c.leakage_check, "per_concept": c.per_concept,
        "check4": None if c.check4 is None else {k: v for k, v in c.check4.items() if k != FAMILY_KEY},
        # 057 FR-057.30: null on a calibration made before the family rate was reported (re-run list).
        "family_false_alarm": (c.check4 or {}).get(FAMILY_KEY),
        "warnings": c.warnings, "result_version_id": c.result_version_id, "error": c.error,
        "created_at": c.created_at.isoformat() if c.created_at else None,
        "completed_at": c.completed_at.isoformat() if c.completed_at else None,
    }


def get_or_refuse(db: Any, watchlist_id: str) -> Any:
    row = db.query(JLensWatchlist).filter(JLensWatchlist.id == watchlist_id).first()
    if row is None:
        raise SourceRefused("jlens_watchlist_unknown", f"no watchlist {watchlist_id!r}", watchlist_id=watchlist_id)
    return row


def _handoff_document(version: Any, name: str, service: Any) -> Dict[str, Any]:
    """The portable watchlist document (`watchlist_document` with the lens's recipe), or {} when it cannot be made
    yet (a concept without a calibrated threshold, a lens without its config). The export refuses those versions by
    field in `build_scoring_block`, so the empty document never travels."""
    from .jlens_watchlist import WatchedConcept, Watchlist
    from .jspace_documents import DocumentUnavailable, dump_document, read_config, recipe_from_config, watchlist_document

    if any(c.get("threshold") is None for c in version.concepts or []):
        return {}
    ref, _digest = current_lens(service, version.lens_slug)
    if ref is None:
        return {}
    try:
        watchlist = Watchlist(name=name, concepts=[WatchedConcept(token=c["token"], threshold=float(c["threshold"]))
                                                   for c in version.concepts],
                              scoring_definition=version.scoring_definition, artifact_ref=version.lens_slug,
                              control_set=list(version.control_set or []))
        return dump_document(watchlist_document(watchlist, recipe_from_config(read_config(ref.config_path))))
    except (DocumentUnavailable, ValueError, KeyError, OSError):
        return {}


def handoff_input(watchlist_id: str, artifact_service: Any, db: Any = None) -> Dict[str, Any]:
    """051-B's reader (`jlens_handoff_builder.load_watchlists`): the LATEST version of a saved watchlist as
    `WatchlistInput`'s fields: watchlist_id, document, layers, concepts [{token, threshold}] in concept order,
    control_tokens, control_source, definition_id, calibration (the record the version's thresholds came from, with
    `scope`, `window_aggregation` and `independence_warnings`, or None), stale (computed now). Refuses
    `jlens_watchlist_unknown` for an id no watchlist has."""
    if db is None:
        from ..core.database import get_sync_db

        with get_sync_db() as s:
            return handoff_input(watchlist_id, artifact_service, db=s)
    watchlist = get_or_refuse(db, watchlist_id)
    version = versions_of(db, watchlist_id)[-1]
    calibration = None
    if version.calibration_id:
        record = db.query(JLensWatchlistCalibration).filter(
            JLensWatchlistCalibration.id == version.calibration_id).first()
        if record is not None:
            calibration = calibration_answer(record)
            calibration["independence_warnings"] = [
                str(w.get("code") or w.get("message")) if isinstance(w, dict) else str(w)
                for w in (record.warnings or [])]
    # 054 debt: the control set is always stored inline (`control_set`), so its source is `inline`. A branch here read
    # the CONCEPT selection's kind as the control set's source; nothing writes that kind, and it described the
    # concepts, not the controls.
    control_source: Dict[str, Any] = {"kind": "inline"}
    return {
        "watchlist_id": watchlist.id,
        "document": _handoff_document(version, watchlist.name, artifact_service),
        "layers": [int(layer) for layer in (version.layers or [])],
        "concepts": [{"token": c["token"], "threshold": c.get("threshold")} for c in version.concepts or []],
        "control_tokens": list(version.control_set or []),
        "control_source": control_source,
        "definition_id": version.scoring_definition,
        "calibration": calibration,
        "stale": bool(staleness(version, artifact_service)["stale"]),
    }
