"""Fix stamps and the re-run list (feature 057, FR-057.39; FTDD section 3, FTID section 10).

``stamp`` is called by each producer in the transaction that marks its artifact complete. ``rerun_list`` lists the
artifacts an applicability predicate selects that carry no stamp for the fix; nothing is recomputed (E1).

Predicates: only the kinds whose tables this phase reads are implemented (``training`` for ``057.l1_default`` and
``057.topk_loss``). Every other (fix, kind) pair is reported in ``unchecked_kinds`` rather than silently counted as
zero; later 057 phases add their predicate with their producer (tracked as debt in the 057 controls review).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Awaitable, Callable, Optional, Sequence

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.math_fixes import ARTIFACT_KINDS, FIXES
from ..models.math_fix_stamp import MathFixStamp
from ..models.training import Training, TrainingStatus


class UnknownFixError(ValueError):
    """A stamp named a fix id or artifact kind the registry does not hold, or a kind the fix does not stamp."""


def _validate(kind: str, fixes: Sequence[str]) -> list[str]:
    if kind not in ARTIFACT_KINDS:
        raise UnknownFixError(f"unknown artifact kind {kind!r}")
    out: list[str] = []
    for fix_id in fixes:
        if fix_id not in FIXES:
            raise UnknownFixError(f"unknown fix id {fix_id!r}")
        if kind not in FIXES[fix_id].kinds:
            raise UnknownFixError(f"fix {fix_id!r} does not stamp kind {kind!r}")
        if fix_id not in out:
            out.append(fix_id)
    return out


async def stamp(db: AsyncSession, kind: str, artifact_id: str, fixes: Sequence[str]) -> None:
    """Upsert the artifact's stamp, merging ``fixes`` into any it already has. Flushes; the caller commits."""
    wanted = _validate(kind, fixes)
    existing = await stamps_for(db, kind, artifact_id)
    merged = existing + [f for f in wanted if f not in existing]
    statement = insert(MathFixStamp).values(artifact_kind=kind, artifact_id=str(artifact_id), fixes=merged)
    statement = statement.on_conflict_do_update(
        constraint="uq_math_fix_stamps_artifact", set_={"fixes": statement.excluded.fixes})
    await db.execute(statement)
    await db.flush()


def stamp_sync(db, kind: str, artifact_id: str, fixes: Sequence[str]) -> None:
    """``stamp`` for a producer on a synchronous session (the Celery workers). Flushes; the caller commits."""
    wanted = _validate(kind, fixes)
    row = db.execute(select(MathFixStamp.fixes).where(
        MathFixStamp.artifact_kind == kind, MathFixStamp.artifact_id == str(artifact_id))).scalar()
    existing = list(row or [])
    merged = existing + [f for f in wanted if f not in existing]
    statement = insert(MathFixStamp).values(artifact_kind=kind, artifact_id=str(artifact_id), fixes=merged)
    statement = statement.on_conflict_do_update(
        constraint="uq_math_fix_stamps_artifact", set_={"fixes": statement.excluded.fixes})
    db.execute(statement)
    db.flush()


#: What a training completed by the 057 trainer was computed with (FTDD section 3): the λ default and the TopK loss.
TRAINING_FIXES: tuple[str, ...] = ("057.l1_default", "057.topk_loss")


def stamps_for_sync(db, kind: str, artifact_id: str) -> list[str]:
    """``stamps_for`` on a synchronous session."""
    row = db.execute(select(MathFixStamp.fixes).where(
        MathFixStamp.artifact_kind == kind, MathFixStamp.artifact_id == str(artifact_id))).scalar()
    return list(row or [])


async def stamps_for(db: AsyncSession, kind: str, artifact_id: str) -> list[str]:
    row = await db.scalar(select(MathFixStamp.fixes).where(
        MathFixStamp.artifact_kind == kind, MathFixStamp.artifact_id == str(artifact_id)))
    return list(row or [])


# A predicate returns candidate artifacts: (id, name, created_at, rerun args).
Candidate = tuple[str, str, Optional[datetime], dict]
Predicate = Callable[[AsyncSession], Awaitable[list[Candidate]]]

_TOPK = ("topk", "batchtopk")


async def _trainings(db: AsyncSession) -> list[Training]:
    return list((await db.scalars(select(Training).where(
        Training.status == TrainingStatus.COMPLETED.value).order_by(Training.created_at, Training.id))).all())


def _arch(t: Training) -> str:
    return str((t.hyperparameters or {}).get("architecture_type") or "")


async def _l1_default(db: AsyncSession) -> list[Candidate]:
    out = []
    for t in await _trainings(db):
        hp = t.hyperparameters or {}
        if _arch(t) == "standard_anthropic" and hp.get("l1_alpha") is not None and float(hp["l1_alpha"]) == 5.0:
            out.append((t.id, t.id, t.created_at, {"action": "retrain", "training_id": t.id}))
    return out


async def _topk_loss(db: AsyncSession) -> list[Candidate]:
    return [(t.id, t.id, t.created_at, {}) for t in await _trainings(db) if _arch(t) in _TOPK]


# 057.cluster_alloc (FR-057.24; T2, N8): a profile whose saved budget is the old solo default (B = B_dir = 10.0,
# the N = 1 unknown-frequency answer before the fix). The budget snapshot holds no flags, so B and B_dir identify it.
CLUSTER_ALLOC = "057.cluster_alloc"
LEGACY_SOLO_BUDGET = 10.0


def is_legacy_solo_budget(budget: Optional[dict]) -> bool:
    if not budget:
        return False
    return budget.get("B") == LEGACY_SOLO_BUDGET and budget.get("B_dir") == LEGACY_SOLO_BUDGET


async def _cluster_alloc(db: AsyncSession) -> list[Candidate]:
    from ..models.cluster_profile import ClusterProfile

    rows = (await db.scalars(select(ClusterProfile).where(ClusterProfile.budget.is_not(None)).order_by(
        ClusterProfile.created_at, ClusterProfile.id))).all()
    return [(p.id, p.name, p.created_at, {"sae_id": p.sae_id})
            for p in rows if is_legacy_solo_budget(p.budget)]


async def stamp_cluster_budget(db: AsyncSession, profile_id: str, budget: Optional[dict]) -> bool:
    """Stamp ``057.cluster_alloc`` on a profile saved with a budget the fixed law could have produced."""
    if not budget or is_legacy_solo_budget(budget):
        return False
    await stamp(db, "cluster_profile", profile_id, [CLUSTER_ALLOC])
    return True
# ── Probe runs (057 FTASKS 11.6) ─────────────────────────────────────────────

PROBE_GROUPS = "057.probe_groups"
TEMPLATE_HASH = "057.template_hash"


def probe_run_fixes(row, environment) -> list[str]:
    """What a completed probe run was computed with: the split audit (stored on the row at submit) and the
    template read from the files the model applies (``environment.template_source`` recorded)."""
    fixes = []
    if getattr(row, "split_audit", None) is not None:
        fixes.append(PROBE_GROUPS)
    if (environment or {}).get("template_source"):
        fixes.append(TEMPLATE_HASH)
    return fixes


async def _probe_runs(db: AsyncSession):
    from ..models.probe_monitor import ProbeMonitorRun

    return list((await db.scalars(select(ProbeMonitorRun).where(ProbeMonitorRun.status == "completed").order_by(
        ProbeMonitorRun.created_at, ProbeMonitorRun.id))).all())


def _probe_rerun_args(run) -> dict:
    return {"model_id": run.model_id, "train_dataset_id": run.train_dataset_id,
            "eval_dataset_ids": list(run.eval_dataset_ids or []), "calibration_dataset_id": run.calibration_dataset_id}


async def _probe_groups(db: AsyncSession) -> list[Candidate]:
    """FTDD section 3: any completed run (no split audit; a row interval)."""
    return [(r.id, r.id, r.created_at, _probe_rerun_args(r)) for r in await _probe_runs(db)]


def model_processor_template_differs(model_dir, tokenizer_digest) -> bool:
    """Whether the model directory holds a processor template whose digest differs from ``tokenizer_digest`` (the
    digest the run recorded, which before 057 was always the tokenizer's). Reads files; no weights."""
    import hashlib

    from .probe_monitor_render import _processor_template

    try:
        text, _name = _processor_template(model_dir)
    except (OSError, ValueError, AttributeError):
        return False
    return text is not None and hashlib.sha256(text.encode("utf-8")).hexdigest() != tokenizer_digest


async def _template_hash(db: AsyncSession) -> list[Candidate]:
    """FTDD section 3: completed runs whose model has a processor template differing from the tokenizer's. Read from
    disk lazily, once per (model, recorded digest)."""
    from ..models.model import Model
    from .activation_service import resolve_model_snapshot
    from .probe_monitor_run import resolve_weights_dir

    seen: dict[tuple, bool] = {}
    out: list[Candidate] = []
    for run in await _probe_runs(db):
        digest = (run.environment or {}).get("template_hash")
        key = (run.model_id, digest)
        if key not in seen:
            model = await db.get(Model, run.model_id)
            differs = False
            if model is not None and digest:
                try:
                    model_dir = resolve_model_snapshot(
                        resolve_weights_dir(run.model_id, model.file_path, model.quantized_path))
                    differs = model_processor_template_differs(model_dir, digest)
                except Exception:  # noqa: BLE001 - a model whose files are gone cannot be checked; not a candidate
                    differs = False
            seen[key] = differs
        if seen[key]:
            out.append((run.id, run.id, run.created_at, _probe_rerun_args(run)))
    return out


# ── 057.steering_sign and 057.steering_range (FTASKS 8.6): JSON reads over stored members ──────────────────────


def _has_conflicting_negative(members) -> bool:
    """A member stored as (strength < 0, sign = -1): `sign x strength` read it as a push the other way (N-4)."""
    from .steering_scope import member_pairs

    return any(s < 0 and sg == -1 for s, sg in member_pairs(members))


def _above_bound(members, budget) -> bool:
    from .steering_scope import SteeringRefusal, check_members_range

    try:
        check_members_range(members, budget)
    except SteeringRefusal:
        return True
    return False


async def _profiles(db: AsyncSession):
    from ..models.cluster_profile import ClusterProfile

    return list((await db.scalars(select(ClusterProfile).order_by(ClusterProfile.created_at,
                                                                   ClusterProfile.id))).all())


async def _circuits(db: AsyncSession):
    from ..models.circuit import Circuit

    return list((await db.scalars(select(Circuit).order_by(Circuit.created_at, Circuit.id))).all())


async def _sign_profiles(db: AsyncSession) -> list[Candidate]:
    return [(p.id, p.name, p.created_at, {"action": "update", "profile_id": p.id})
            for p in await _profiles(db) if _has_conflicting_negative(p.members)]


async def _sign_circuits(db: AsyncSession) -> list[Candidate]:
    return [(c.id, c.name, c.created_at, {"circuit_id": c.id})
            for c in await _circuits(db) if _has_conflicting_negative(c.members)]


async def _sign_sample_sets(db: AsyncSession) -> list[Candidate]:
    """Sample sets recorded from a profile or circuit that holds such a member (read through its artifact)."""
    from ..models.validation_manifest import ValidationManifest

    affected_profiles = {p.id for p in await _profiles(db) if _has_conflicting_negative(p.members)}
    affected_circuits = {c.id for c in await _circuits(db) if _has_conflicting_negative(c.members)}
    rows = (await db.scalars(select(ValidationManifest).where(ValidationManifest.kind == "steering_samples")
                             .order_by(ValidationManifest.created_at, ValidationManifest.id))).all()
    out = []
    for m in rows:
        art = (m.payload or {}).get("artifact") or {}
        if art.get("cluster_profile_id") in affected_profiles or art.get("circuit_id") in affected_circuits:
            out.append((m.id, m.id, m.created_at, {"artifact": art}))
    return out


async def _range_profiles(db: AsyncSession) -> list[Candidate]:
    return [(p.id, p.name, p.created_at, {"action": "update", "profile_id": p.id})
            for p in await _profiles(db) if _above_bound(p.members, p.budget)]


async def _range_circuits(db: AsyncSession) -> list[Candidate]:
    return [(c.id, c.name, c.created_at, {"circuit_id": c.id})
            for c in await _circuits(db) if _above_bound(c.members, c.budget)]
# ── J-Lens (057 phase 10, FR-057.25 to .31). The J-Lens artifacts are files beside each lens, so these predicates
# read the artifact directories (JSON and config.yaml only; no tensor is loaded or hashed).


def _lenses() -> list:
    from ..core.config import settings
    from .jlens_artifact_service import JLensArtifactService

    try:
        return list(JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts())
    except Exception:  # noqa: BLE001 - no artifacts directory: nothing to list
        return []


def _no_recorded_target(ref) -> bool:
    from .jspace_documents import read_config

    return not read_config(ref.config_path).get("target_layer")


def _mtime(path) -> Optional[datetime]:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
    except OSError:
        return None


def publication_id(slug: str, entry: dict) -> str:
    return f"{slug}/{entry.get('published_at')}"


async def _jlens_publications(db: AsyncSession) -> list[Candidate]:
    """``057.jlens_document`` on publications: the lens config does not record ``target_layer`` (the document
    stated the old default ``penultimate``)."""
    from . import jlens_publications

    out = []
    for ref in _lenses():
        if not _no_recorded_target(ref):
            continue
        for entry in jlens_publications.list_for(ref.directory):
            out.append((publication_id(ref.slug, entry), ref.slug, None,
                        {"model_lens": ref.slug, "target_layer": "<state it>"}))
    return out


async def _jlens_handoffs(db: AsyncSession) -> list[Candidate]:
    from .jlens_handoff_builder import HANDOFF_DIR

    out = []
    for ref in _lenses():
        if not _no_recorded_target(ref):
            continue
        for path in sorted((ref.directory / HANDOFF_DIR).glob("*.json")):
            out.append((path.stem, ref.slug, _mtime(path), {"lens_id": ref.slug}))
    return out


async def _jlens_gates(db: AsyncSession) -> list[Candidate]:
    """``057.jlens_gate``: every lens with a stored gate verdict (validation acceptance or a pass@k report)."""
    from .jlens_pass_at_k import PASS_AT_K_FILE

    out = []
    for ref in _lenses():
        report = ref.directory / PASS_AT_K_FILE
        validation = ref.directory / "validation.json"
        if report.is_file() or validation.is_file():
            out.append((ref.slug, ref.slug, _mtime(report if report.is_file() else validation), {"slug": ref.slug}))
    return out


async def _jlens_interventions(db: AsyncSession) -> list[Candidate]:
    from .jlens_artifact_service import JLensArtifactService
    from .jlens_handoff_builder import record_key
    from ..core.config import settings

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    out = []
    for ref in _lenses():
        try:
            records = service.intervention_results(ref)
        except Exception:  # noqa: BLE001 - an unreadable file lists nothing
            continue
        for record in records:
            recipe = record.get("steering_recipe") or {}
            out.append((f"{ref.slug}:{record_key(record)}", ref.slug, None,
                        {"artifact_id": ref.slug, "direction_token": recipe.get("direction_token"),
                         "primitive": recipe.get("primitive")}))
    return out


async def _watchlist_calibrations(db: AsyncSession) -> list[Candidate]:
    from ..models.jlens_records import JLensWatchlistCalibration

    rows = (await db.scalars(select(JLensWatchlistCalibration).where(
        JLensWatchlistCalibration.status == "completed").order_by(JLensWatchlistCalibration.created_at))).all()
    return [(r.id, r.watchlist_id, r.created_at, {"watchlist_id": r.watchlist_id}) for r in rows]


#: (fix id, kind) → predicate. A pair missing here is reported in ``unchecked_kinds``.
PREDICATES: dict[tuple[str, str], Predicate] = {
    ("057.l1_default", "training"): _l1_default,
    ("057.topk_loss", "training"): _topk_loss,
    (CLUSTER_ALLOC, "cluster_profile"): _cluster_alloc,
    (PROBE_GROUPS, "probe_run"): _probe_groups,
    (TEMPLATE_HASH, "probe_run"): _template_hash,
    ("057.steering_sign", "cluster_profile"): _sign_profiles,
    ("057.steering_sign", "circuit"): _sign_circuits,
    ("057.steering_sign", "steering_sample_set"): _sign_sample_sets,
    ("057.steering_range", "cluster_profile"): _range_profiles,
    ("057.steering_range", "circuit"): _range_circuits,
    ("057.jlens_document", "jlens_publication"): _jlens_publications,
    ("057.jlens_document", "jlens_handoff"): _jlens_handoffs,
    ("057.jlens_gate", "jlens_gate"): _jlens_gates,
    ("057.jlens_control", "jlens_intervention"): _jlens_interventions,
    ("057.watchlist_family", "watchlist_calibration"): _watchlist_calibrations,
}


def stamp_artifact_sync(kind: str, artifact_id: str, fixes: Sequence[str]) -> bool:
    """Stamp a FILE artifact (J-Lens: publication, handoff, gate, intervention) in its own short transaction, right
    after the file is written. A stamp that cannot be written is logged and reported (False): the artifact itself is
    complete, and the re-run list then lists it, which is the safe direction."""
    import logging

    from ..core.database import get_sync_db

    try:
        with get_sync_db() as db:
            stamp_sync(db, kind, artifact_id, fixes)
            db.commit()
        return True
    except UnknownFixError:
        raise
    except Exception as exc:  # noqa: BLE001 - see the docstring
        logging.getLogger(__name__).warning("could not stamp %s %s with %s: %s", kind, artifact_id, list(fixes), exc)
        return False


async def _stamped(db: AsyncSession, kind: str, fix_id: str) -> set[str]:
    rows = (await db.execute(select(MathFixStamp.artifact_id, MathFixStamp.fixes).where(
        MathFixStamp.artifact_kind == kind))).all()
    return {artifact_id for artifact_id, fixes in rows if fix_id in (fixes or [])}


async def rerun_list(db: AsyncSession, fix_id: Optional[str] = None, *, limit: int = 50, offset: int = 0) -> dict:
    """``{fixes: [{id, findings, label, count, items: [...], unchecked_kinds}], counted_at}``, paged per fix."""
    if fix_id is not None and fix_id not in FIXES:
        raise UnknownFixError(f"unknown fix id {fix_id!r}")
    if limit < 0 or offset < 0:
        raise ValueError("limit and offset must be non-negative")
    chosen = [FIXES[fix_id]] if fix_id else list(FIXES.values())
    answer = []
    for fix in chosen:
        items: list[dict] = []
        unchecked: list[str] = []
        tool = fix.rerun.tools[0] if fix.rerun.tools else None
        for kind in fix.kinds:
            predicate = PREDICATES.get((fix.id, kind))
            if predicate is None:
                unchecked.append(kind)
                continue
            stamped = await _stamped(db, kind, fix.id)
            for artifact_id, name, created_at, args in await predicate(db):
                if artifact_id in stamped:
                    continue
                items.append({"kind": kind, "id": artifact_id, "name": name,
                              "created_at": created_at.isoformat() if created_at else None,
                              "rerun": {"tool": tool, "args": args} if tool else None})
        answer.append({"id": fix.id, "findings": list(fix.findings), "label": fix.label, "count": len(items),
                       "items": items[offset:offset + limit], "unchecked_kinds": unchecked})
    return {"fixes": answer, "counted_at": datetime.now(timezone.utc).isoformat()}


# ── Sync producers and the TopK encode stamp (057 FTASKS 5.4) ────────────────
#
# The extraction, capture, discovery and probe producers run in Celery workers on a sync Session; ``stamp_sync`` is
# ``stamp`` for them (defined above). ``057.topk_encode`` is stamped on an artifact built on a TopK or BatchTopK SAE (FTDD section 3:
# "built on a native TopK SAE"), by the producer, in the transaction that marks it complete.

TOPK_ENCODE = "057.topk_encode"


def _topk_query(sae_ids):
    from ..models.external_sae import ExternalSAE

    ids = sorted({str(i) for i in sae_ids if i})
    return select(ExternalSAE.id).where(ExternalSAE.id.in_(ids), ExternalSAE.architecture.in_(_TOPK)), ids


def stamp_topk_encode_sync(db, kind: str, artifact_id: str, sae_ids) -> bool:
    """Stamp ``057.topk_encode`` when any of ``sae_ids`` is a TopK or BatchTopK SAE. Returns whether it stamped."""
    query, ids = _topk_query(sae_ids)
    if not ids or not list(db.scalars(query)):
        return False
    stamp_sync(db, kind, artifact_id, [TOPK_ENCODE])
    return True


async def stamp_topk_encode(db: AsyncSession, kind: str, artifact_id: str, sae_ids) -> bool:
    """``stamp_topk_encode_sync`` on an AsyncSession."""
    query, ids = _topk_query(sae_ids)
    if not ids or not list(await db.scalars(query)):
        return False
    await stamp(db, kind, artifact_id, [TOPK_ENCODE])
    return True


# ── The "computed before" chip (057 FTASKS 12.2, FTDD section 7) ─────────────


async def computed_before(db: AsyncSession, kind: str, artifact_id: str) -> dict:
    """What one artifact was computed without: ``{kind, id, stamps, missing: [{id, label, findings}]}``.

    A fix is missing when it covers ``kind``, the artifact holds no stamp for it, and the fix's re-run predicate
    lists the artifact (a fix with no predicate for the kind counts every unstamped artifact). Nothing loads weights.
    """
    if kind not in ARTIFACT_KINDS:
        raise ValueError(f"unknown artifact kind {kind!r}")
    stamps = await stamps_for(db, kind, artifact_id)
    missing = []
    for fix in FIXES.values():
        if kind not in fix.kinds or fix.id in stamps:
            continue
        predicate = PREDICATES.get((fix.id, kind))
        if predicate is not None and str(artifact_id) not in {str(c[0]) for c in await predicate(db)}:
            continue
        missing.append({"id": fix.id, "label": fix.label, "findings": list(fix.findings)})
    return {"kind": kind, "id": str(artifact_id), "stamps": stamps, "missing": missing}
