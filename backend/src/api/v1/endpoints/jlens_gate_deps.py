"""The J-Lens gate as a route dependency (050 FR-050.8, FR-050.11; FTDD 6.3, FTID 3.6).

`require_jlens_gate(path_class)` goes FIRST in a BR-104 route's dependencies, before the approval gate: a request the
gate refuses files no approval and consumes none. It reads the body the handler will read (Starlette caches it),
resolves the model row and the lens the request would use, and runs `jlens_gate.evaluate`. The block is left on
`request.state.jlens_gate`; the handler passes `block.ticket()` to the task, and the worker re-checks it.

A body the dependency cannot read (wrong shape, unknown model) is left to the handler, which answers its own 422 or
404 exactly as before: the dependency refuses only what the gate decides.

The dependency carries `is_require_jlens_gate` and `jlens_path_class`, as `require_consumed_approval` carries its own
markers, so `jlens_gated_routes(app)` reads the live router.
"""
from __future__ import annotations

import logging
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from ....core.approval_gate import iter_routes, read_json_body, _flat_dependencies
from ....core.deps import get_db
from ....services import jlens_gate, jlens_overrides
from .mcp_approvals import AGENT_HEADER, requested_by_of
from ....services.jlens_gate import PathClass
from ....services.jlens_model_registry import ModelNotAvailable

logger = logging.getLogger(__name__)

Resolved = Tuple[Any, Any]  # (model row, ArtifactRef or None); (None, None) leaves the request to the handler
Resolver = Callable[[AsyncSession, Dict[str, Any]], Awaitable[Optional[Resolved]]]


def _service():
    from . import jlens as endpoint  # the endpoint's own service, so tests that point it elsewhere point both

    return endpoint._service()


async def _model(db: AsyncSession, model_id: Any) -> Any:
    from ....models.model import Model

    if not isinstance(model_id, str):
        return None
    return (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()


def _lens_of(row: Any, lens_id: Any = None) -> Any:
    """The lens a request would use: `lens_id` (ENH-016 B5: `<model-slug>[@<variant>]`) of this model, or its default
    lens when None. Another model's lens id, or a malformed one, is judged as the model's default lens, as every lens
    id was before B5; the handler/worker then refuses the foreign id with the reason that applies."""
    from ....services.jlens_artifact_service import lens_key_for

    repo_id = getattr(row, "repo_id", None) or getattr(row, "name", None)
    if not repo_id:
        return None
    try:
        key = lens_key_for(repo_id, lens_id if isinstance(lens_id, str) else None)
    except ValueError:
        key = repo_id
    return _service().find(key)


def _named_lens(row: Any, artifact_id: Optional[str]) -> Any:
    """055: the lens a sweep or annotation names (any case), else the model's default. A lens id the request cannot
    name (malformed, another model's, or an unknown variant) is refused HERE, before the gate is judged, so an
    `acknowledge_ungated` on it files no override for a lens nobody will read."""
    from ....services import jlens_next
    from ....services.jlens_artifact_service import lens_dir_name, lens_key_for
    from ....services.jlens_sweep_lens import normalise_lens_id

    lens_id = normalise_lens_id(artifact_id)
    if lens_id is None:
        return _lens_of(row)
    repo_id = getattr(row, "repo_id", None) or getattr(row, "name", None)
    try:
        key = lens_key_for(repo_id, lens_id)
    except ValueError as exc:
        raise jlens_gate.JLensRefusal(400, "jlens_artifact_unknown", str(exc), {"artifact_id": lens_id},
                                      next=[jlens_next.next_list_artifacts()]).to_http() from None
    ref = _service().find(key)
    if ref is None and lens_id != lens_dir_name(repo_id):
        raise jlens_gate.JLensRefusal(404, "jlens_artifact_unknown",
                                      f"No J-lens {lens_id!r} exists for {repo_id}; list_jlens_artifacts names its "
                                      "lenses.", {"artifact_id": lens_id},
                                      next=[jlens_next.next_list_artifacts()]).to_http()
    return ref


async def resolve_by_artifact(db: AsyncSession, raw: Dict[str, Any]) -> Optional[Resolved]:
    """Intervention and decomposition: the lens is used only when the body names `artifact_id` (FR-050.9: a
    lens-less request is stamped, not refused)."""
    row = await _model(db, raw.get("model_id"))
    if row is None:
        return None
    return row, (_lens_of(row, raw.get("artifact_id")) if raw.get("artifact_id") else None)


async def resolve_model_lens(db: AsyncSession, raw: Dict[str, Any]) -> Optional[Resolved]:
    """Publish: the lens named by `lens_id` (ENH-016 B5), else the model's default lens."""
    row = await _model(db, raw.get("model_id"))
    return None if row is None else (row, _lens_of(row, raw.get("lens_id")))


async def resolve_feature(db: AsyncSession, raw: Dict[str, Any]) -> Optional[Resolved]:
    """`POST /annotate`: the feature's model, resolved as the handler resolves it; the lens is that model's
    (`jlens.py` annotate: `find(record.repo_id or record.name)`)."""
    from pydantic import ValidationError

    from .jlens import AnnotateRequest, _resolve_feature_context

    try:
        _, _, model_id, _ = await run_in_threadpool(_resolve_feature_context, AnnotateRequest(**raw))
    except (ValidationError, HTTPException, TypeError):
        return None
    row = await _model(db, model_id)
    # 055 route A: the lens the annotation reads through, judged by the gate.
    artifact_id = raw.get("artifact_id") if isinstance(raw.get("artifact_id"), str) else None
    return None if row is None else (row, _named_lens(row, artifact_id))


async def resolve_sae(db: AsyncSession, raw: Dict[str, Any]) -> Optional[Resolved]:
    """`POST /annotation-sweeps`: the SAE's model and that model's lens, read the way the handler and
    `sweep_annotations` read them (the sync session). An SAE that records no model names no lens: the worker refuses
    it, as before, and the gate stamps it lens-less."""
    from ....core.database import get_sync_db
    from ....models.external_sae import ExternalSAE
    from ....models.model import Model

    sae_id = raw.get("sae_id")
    if not isinstance(sae_id, str):
        return None

    def read() -> Optional[Resolved]:
        with get_sync_db() as session:
            sae = session.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
            if sae is None:
                return None
            model_id = getattr(sae, "model_id", None)
            row = session.query(Model).filter(Model.id == model_id).first() if model_id else None
            if row is None:
                return (None, None)
            # 055 route A: the lens the sweep names (`artifact_id`, any case), else the model's default lens; an
            # unnameable lens id is refused before the gate is judged.
            return row, _named_lens(row, artifact_id)

    artifact_id = raw.get("artifact_id") if isinstance(raw.get("artifact_id"), str) else None
    return await run_in_threadpool(read)


RESOLVERS: Dict[PathClass, Resolver] = {
    PathClass.INTERVENTION: resolve_by_artifact,
    PathClass.DECOMPOSITION: resolve_by_artifact,
    PathClass.ANNOTATION: resolve_feature,
    PathClass.EXPORT_HF: resolve_model_lens,
    PathClass.EXPORT_MISERVER: resolve_model_lens,  # 051-B: the handoff names `model_id` (+ B5's `lens_id`)
}


def require_jlens_gate(path_class: PathClass, *, resolve: Optional[Resolver] = None) -> Any:
    """The dependency for one BR-104 route. `resolve` reads the model row and lens from the body; it defaults to the
    path class's resolver."""
    resolver = resolve or RESOLVERS[path_class]

    async def dependency(request: Request, db: AsyncSession = Depends(get_db)) -> None:
        raw = await read_json_body(request)
        if raw is None and getattr(resolver, "reads_path", False):
            raw = {}
        if isinstance(raw, dict) and getattr(resolver, "reads_path", False):
            # 054: a route whose lens is named by its PATH (a saved demo or watchlist), not by its body.
            raw = {**raw, "__path_params__": dict(request.path_params)}
        resolved = await resolver(db, raw) if isinstance(raw, dict) else None
        if resolved is None:
            return
        row, ref = resolved
        try:
            try:
                block = await run_in_threadpool(
                    jlens_gate.evaluate, row, ref, path_class,
                    acknowledge=bool(raw.get("acknowledge_ungated")), reason=raw.get("override_reason"),
                    standing=jlens_overrides.standing)
            except jlens_gate.OverrideNeeded as need:
                # 050 P4 (FR-050.13, PD-050-4): the operator's acknowledgement grants at once; an agent's files the
                # approval `acknowledge_jlens_ungated` and answers pending, queuing nothing.
                if request.headers.get(AGENT_HEADER) is not None:
                    raise await jlens_overrides.file_request(need, requested_by_of(request)) from None
                await run_in_threadpool(jlens_overrides.grant_operator, need)
                block = await run_in_threadpool(jlens_gate.evaluate, row, ref, path_class,
                                                standing=jlens_overrides.standing)
        except jlens_gate.JLensRefusal as refusal:
            raise refusal.to_http() from refusal
        except ModelNotAvailable as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"The model's weights are not on disk, so the lens's weights identity cannot be checked: {exc}",
            ) from exc
        request.state.jlens_gate = block

    dependency.is_require_jlens_gate = True  # type: ignore[attr-defined]
    dependency.jlens_path_class = path_class.value  # type: ignore[attr-defined]
    return Depends(dependency)


def gate_of(request: Request) -> jlens_gate.GateBlock:
    """The block the dependency left. A handler reached without it (the dependency let an unreadable body through,
    and the handler did not refuse it) is a wiring fault, not a lens-less request: it fails loudly."""
    block = getattr(request.state, "jlens_gate", None)
    if block is None:
        raise RuntimeError(f"{request.url.path} reached its handler without the J-lens gate's block")
    return block


def jlens_gated_routes(app: Any) -> Dict[Tuple[str, str], str]:
    """`{(METHOD, full path template): path class}` for every live route carrying `require_jlens_gate`."""
    out: Dict[Tuple[str, str], str] = {}
    for path, route in iter_routes(app):
        for dep in _flat_dependencies(route.dependant):
            if getattr(dep.call, "is_require_jlens_gate", False):
                for method in sorted(route.methods or ()):
                    out[(method, path)] = dep.call.jlens_path_class
    return out
