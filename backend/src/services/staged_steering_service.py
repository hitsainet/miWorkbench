"""Staged steering setups: resolve, validate and store a Steering-page configuration (operator decision 2026-12-05).

Every name is resolved here and refused clearly when it does not resolve: the SAE (id or display name, ready), the
model (it must be the SAE's), each feature (inside the SAE's width, on its layer), the prompt template (id or name,
with prompts). Nothing is stored that the page could not apply.
"""
from __future__ import annotations

import uuid
from typing import Optional

from fastapi import HTTPException
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..core.clock import utc_now
from ..models.external_sae import ExternalSAE, SAEStatus
from ..models.feature import Feature
from ..models.model import Model
from ..models.prompt_template import PromptTemplate
from ..models.staged_steering_setup import StagedSteeringSetup
from ..schemas.staged_steering import StagedSteeringSetupCreate


from . import steering_scope

def _staged_refusal(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, {"code": code, "message": message})


async def _resolve_sae(db: AsyncSession, ref: str) -> ExternalSAE:
    sae = await db.get(ExternalSAE, ref)
    if sae is None:
        rows = (await db.execute(select(ExternalSAE).where(func.lower(ExternalSAE.name) == ref.strip().lower())
                                 )).scalars().all()
        rows = [r for r in rows if r.status != SAEStatus.DELETED.value]
        if len(rows) > 1:
            raise _staged_refusal(422, "sae_ambiguous", f"{len(rows)} SAEs are named {ref!r}: "
                          f"{sorted(r.id for r in rows)}; name one by id")
        sae = rows[0] if rows else None
    if sae is None or sae.status == SAEStatus.DELETED.value:
        raise _staged_refusal(404, "sae_not_found", f"No SAE has the id or name {ref!r}")
    if sae.status != SAEStatus.READY.value:
        raise _staged_refusal(422, "sae_not_ready", f"SAE {sae.id} ({sae.name}) is {sae.status}, not ready")
    return sae


async def _resolve_model(db: AsyncSession, ref: Optional[str], sae: ExternalSAE) -> str:
    if ref is None:
        if not sae.model_id:
            raise _staged_refusal(422, "sae_records_no_model",
                          f"SAE {sae.id} records no model row; name the model (id, name or repository id)")
        return sae.model_id
    model = await db.get(Model, ref)
    if model is None:
        key = ref.strip().lower()
        rows = (await db.execute(select(Model).where(or_(func.lower(Model.name) == key,
                                                         func.lower(Model.repo_id) == key)))).scalars().all()
        if sae.model_id:  # a name two rows share is settled by the SAE's own model
            rows = [r for r in rows if r.id == sae.model_id] or rows
        if len(rows) > 1:
            raise _staged_refusal(422, "model_ambiguous", f"{len(rows)} models match {ref!r}: {sorted(r.id for r in rows)}")
        model = rows[0] if rows else None
    if model is None:
        raise _staged_refusal(404, "model_not_found", f"No model has the id, name or repository id {ref!r}")
    if sae.model_id and model.id != sae.model_id:
        raise _staged_refusal(422, "sae_model_mismatch",
                      f"SAE {sae.id} ({sae.name}) belongs to model {sae.model_id}, not {model.id} ({model.name})")
    if not sae.model_id and sae.model_name and sae.model_name.lower() not in {
            (model.name or "").lower(), (model.repo_id or "").lower(),
            (model.repo_id or "").split("/")[-1].lower()}:
        raise _staged_refusal(422, "sae_model_mismatch",
                      f"SAE {sae.id} ({sae.name}) was trained on {sae.model_name!r}, not {model.name!r}")
    return model.id


async def _resolve_template(db: AsyncSession, ref: str) -> PromptTemplate:
    template = None
    try:
        template = await db.get(PromptTemplate, uuid.UUID(ref))
    except ValueError:
        pass
    if template is None:
        rows = (await db.execute(select(PromptTemplate).where(
            func.lower(PromptTemplate.name) == ref.strip().lower()))).scalars().all()
        if len(rows) > 1:
            raise _staged_refusal(422, "prompt_template_ambiguous",
                          f"{len(rows)} prompt templates are named {ref!r}: {sorted(str(r.id) for r in rows)}")
        template = rows[0] if rows else None
    if template is None:
        raise _staged_refusal(404, "prompt_template_not_found", f"No prompt template has the id or name {ref!r}")
    return template


async def create_setup(db: AsyncSession, req: StagedSteeringSetupCreate) -> StagedSteeringSetup:
    sae = await _resolve_sae(db, req.sae)
    model_id = await _resolve_model(db, req.model, sae)
    if sae.layer is None:
        raise _staged_refusal(422, "sae_has_no_layer", f"SAE {sae.id} records no layer; it cannot be steered from the page")

    if (req.prompt_template is None) == (req.prompts is None):
        raise _staged_refusal(422, "prompts_required", "Name exactly one of prompt_template or prompts")
    template = None
    if req.prompt_template is not None:
        template = await _resolve_template(db, req.prompt_template)
        prompts = [p for p in (template.prompts or []) if isinstance(p, str) and p.strip()]
    else:
        prompts = [p for p in req.prompts if p.strip()]
    if not prompts:
        raise _staged_refusal(422, "prompts_empty", "The setup has no non-empty prompt")

    if req.combined_mode and any(len(f.strengths) > 1 for f in req.features):
        raise _staged_refusal(422, "blended_takes_one_strength",
                      "Blended mode sums one strength per feature; compare several strengths with combined_mode false")

    # 057 FR-057.17 "staged setups": every strength the page would steer with, against the bound (no dial: hi 1).
    try:
        steering_scope.check_members_range(
            [{"strength": float(x), "sign": 1} for f in req.features for x in f.strengths], None)
    except steering_scope.SteeringRefusal as e:
        raise steering_scope.http_refusal(e)

    features = []
    for f in req.features:
        if sae.n_features is not None and f.feature_idx >= sae.n_features:
            raise _staged_refusal(422, "feature_out_of_range",
                          f"Feature {f.feature_idx} is outside SAE {sae.id}'s width ({sae.n_features})")
        if f.layer is not None and f.layer != sae.layer:
            raise _staged_refusal(422, "feature_layer_mismatch",
                          f"Feature {f.feature_idx} names layer {f.layer}; SAE {sae.id} is at layer {sae.layer}")
        label = f.label
        if label is None:
            label = (await db.execute(select(Feature.name).where(
                Feature.external_sae_id == sae.id, Feature.neuron_index == f.feature_idx).limit(1))).scalar()
        features.append({"feature_idx": f.feature_idx, "layer": sae.layer, "label": label,
                         "strengths": [float(s) for s in f.strengths]})

    setup = StagedSteeringSetup(
        id=uuid.uuid4(), model_id=model_id, sae_id=sae.id, sae_name=sae.name, layer=sae.layer, features=features,
        prompts=prompts, prompt_template_id=str(template.id) if template else None,
        prompt_template_name=template.name if template else None,
        generation_params=req.generation_params.model_dump(), combined_mode=req.combined_mode,
        steering_on=req.steering_on, staged_by=req.staged_by, note=req.note, created_at=utc_now())
    db.add(setup)
    await db.commit()
    await db.refresh(setup)
    return setup


async def latest_unapplied(db: AsyncSession) -> Optional[StagedSteeringSetup]:
    return (await db.execute(select(StagedSteeringSetup).where(StagedSteeringSetup.applied_at.is_(None))
                             .order_by(StagedSteeringSetup.created_at.desc()).limit(1))).scalar_one_or_none()


async def get_setup(db: AsyncSession, setup_id: str) -> StagedSteeringSetup:
    try:
        setup = await db.get(StagedSteeringSetup, uuid.UUID(setup_id))
    except ValueError:
        setup = None
    if setup is None:
        raise _staged_refusal(404, "staged_setup_not_found", f"No staged steering setup {setup_id}")
    return setup


async def mark_applied(db: AsyncSession, setup_id: str) -> StagedSteeringSetup:
    setup = await get_setup(db, setup_id)
    if setup.applied_at is None:
        setup.applied_at = utc_now()
        await db.commit()
        await db.refresh(setup)
    return setup
