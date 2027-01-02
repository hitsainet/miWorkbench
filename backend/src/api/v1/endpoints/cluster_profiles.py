"""
Cluster profile API endpoints (Feature 014, IDL-30).

CRUD for durable cluster profiles plus the portable-definition surface:
export (single definition / bundle) and import with the compatibility matrix.
Exports always serialize the STORED profile (save-then-export); import caps
are enforced here (1 MB body, ≤50 definitions, ≤20 members each — the member
cap rides on the schema).
"""

import json
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.deps import get_db
from src.models.cluster_profile import ClusterProfile
from src.models.external_sae import ExternalSAE
from src.schemas.cluster_profile import (
    BUNDLE_KIND,
    MAX_BUNDLE,
    ClusterProfileCreate,
    ClusterProfileListResponse,
    ClusterProfileOut,
    ClusterProfileUpdate,
    ImportItemResult,
    ImportRequest,
    ImportResponse,
)
from ....schemas import workbench_answers as WA  # 046 FTASKS 8.10: documented answers (decorators only)
from ....schemas import parity_answers as PA  # ENH-014 PW3b: the answers its tools need typed
from ....core.approval_gate import gated_responses, require_consumed_approval
from src.services.cluster_profile_service import (
    ClusterProfileService,
    decide_compatibility,
    parse_import_payload,
    stamp_steering,
)
from src.services import steering_scope
from src.services.math_fix_stamps import stamps_for
from src.schemas import steering_documents as SD
from src.core.runtime_settings import effective

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/cluster-profiles", tags=["cluster-profiles"])

MAX_IMPORT_BYTES = 1_048_576  # 1 MB — a definition is a few KB; anything near this is hostile


async def _get_profile_or_404(db: AsyncSession, profile_id: str) -> ClusterProfile:
    profile = await ClusterProfileService.get(db, profile_id)
    if not profile:
        raise HTTPException(status_code=404, detail=f"Cluster profile {profile_id} not found")
    return profile


async def _local_sae_summaries(db: AsyncSession) -> list:
    # The hook is part of the binding (review R3-B, B8): a multi-hook training's residual and
    # MLP SAEs share a layer and a width.
    rows = (
        await db.execute(
            select(
                ExternalSAE.id, ExternalSAE.n_features, ExternalSAE.layer, ExternalSAE.model_name,
                ExternalSAE.hook_type,
            )
        )
    ).all()
    return [
        {
            "id": r.id, "n_features": r.n_features, "layer": r.layer, "model_name": r.model_name,
            "hook_type": r.hook_type,
        }
        for r in rows
    ]


# ── CRUD ────────────────────────────────────────────────────────────────────

@router.get("", response_model=ClusterProfileListResponse)
async def list_profiles(
    sae_id: Optional[str] = Query(None, description="Filter by bound SAE"),
    search: Optional[str] = Query(None, description="Name/display-token substring"),
    db: AsyncSession = Depends(get_db),
):
    profiles, total = await ClusterProfileService.list(db, sae_id=sae_id, search=search)
    return ClusterProfileListResponse(
        data=[ClusterProfileOut.model_validate(p) for p in profiles], total=total
    )


@router.post("", response_model=ClusterProfileOut, status_code=201)
async def create_profile(data: ClusterProfileCreate, db: AsyncSession = Depends(get_db)):
    try:
        profile = await ClusterProfileService.create(db, data)
    except steering_scope.SteeringRefusal as e:
        raise steering_scope.http_refusal(e)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ClusterProfileOut.model_validate(profile)


@router.get("/{profile_id}", response_model=ClusterProfileOut)
async def get_profile(profile_id: str, db: AsyncSession = Depends(get_db)):
    return ClusterProfileOut.model_validate(await _get_profile_or_404(db, profile_id))


@router.patch("/{profile_id}", response_model=ClusterProfileOut)
async def update_profile(
    profile_id: str, data: ClusterProfileUpdate, db: AsyncSession = Depends(get_db)
):
    profile = await _get_profile_or_404(db, profile_id)
    try:
        profile = await ClusterProfileService.update(db, profile, data)
    except steering_scope.SteeringRefusal as e:
        raise steering_scope.http_refusal(e)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ClusterProfileOut.model_validate(profile)


@router.delete(
    "/{profile_id}",
    # ENH-014 PW3 Q-C2 row 2 (D14 class 2): a profile is the authored source (tuned strengths, IDL-30), which exists
    # elsewhere only if it was exported. EVERY agent's delete waits for the operator, the MCP pod's included (Q-C1 (a),
    # `exempt_agents=frozenset()`); the UI sends no agent header and is unchanged.
    dependencies=[require_consumed_approval("delete_cluster_profile", exempt_agents=frozenset())],
    responses={200: {"model": PA.ClusterProfileDeleted, "description": "The profile, deleted"},
               **gated_responses(None)},
)
async def delete_profile(profile_id: str, db: AsyncSession = Depends(get_db)):
    profile = await _get_profile_or_404(db, profile_id)
    await ClusterProfileService.delete(db, profile)
    return {"message": f"Cluster profile {profile_id} deleted"}


# ── Export ──────────────────────────────────────────────────────────────────

def _slug(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in name.lower())[:60] or "cluster"


@router.get("/{profile_id}/export", responses={200: {
    "description": "The profile as a mistudio.cluster-definition/v1 document",
    "content": {"application/json": {"schema": {"$ref": WA.CLUSTER_DEFINITION_ID}}}}})
async def export_profile(
    profile_id: str,
    version: Optional[str] = Query(None, pattern="^[12]$", description="Document version: 1 or 2. Default: 2 when "
                                   "steering_v2_export_enabled is on, else 1 (057 FR-057.19)"),
    db: AsyncSession = Depends(get_db),
):
    """Export ONE profile as a portable cluster-definition document (v1, or v2 with its steering block).

    057: the range (FR-057.17) is checked; a v1 document cannot carry a scope other than `all`
    (`steering_scope_not_expressible_in_v1`); v1 is built from the v1 model's own fields (trap T6)."""
    profile = await _get_profile_or_404(db, profile_id)
    chosen = version or SD.export_version(effective())
    scope = getattr(profile, "steering_scope", None) or "all"
    try:
        steering_scope.check_scope(scope, version=int(chosen))
        steering_scope.check_members_range(profile.members or [], profile.budget)
    except steering_scope.SteeringRefusal as e:
        raise steering_scope.http_refusal(e)
    definition = await ClusterProfileService.to_definition(db, profile)
    if chosen == "2":
        content = SD.cluster_v2_from_v1(definition, scope=scope,
                                        computed_with=await stamps_for(db, "cluster_profile", profile.id))
    else:
        content = json.loads(definition.model_dump_json(exclude_none=True))
    return JSONResponse(
        content=content,
        headers={
            "Content-Disposition": f'attachment; filename="{_slug(profile.name)}.cluster.json"'
        },
    )


# ── Import ──────────────────────────────────────────────────────────────────

@router.post("/import", response_model=ImportResponse)
async def import_profiles(request: ImportRequest, db: AsyncSession = Depends(get_db)):
    """
    Import a definition or bundle. Per-item results: each definition binds,
    warn-binds, imports unbound, blocks (n_features mismatch), or errors —
    one bad item never poisons the rest of a bundle.
    """
    # This is NOT the transport cap — `core.body_limit` bounds what arrives on
    # the wire for every route (MIS-E2E-036). This bounds what the payload
    # becomes once parsed, which is a different quantity: a compact document
    # can re-serialize far larger. Keep both.
    approx_size = len(json.dumps(request.payload, separators=(",", ":")))
    if approx_size > MAX_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="Import payload exceeds 1 MB")

    if request.payload.get("kind") == BUNDLE_KIND:
        raw_defs = request.payload.get("definitions")
        if isinstance(raw_defs, list) and len(raw_defs) > MAX_BUNDLE:
            raise HTTPException(status_code=400, detail=f"Bundle exceeds {MAX_BUNDLE} definitions")

    # 057 FR-057.19: a v2 document is read through the v2 model (scope, unit and sign refused with their codes),
    # then stored as the v1 shape with its scope.
    imported_scope = "all"
    payload = request.payload
    try:
        if str(payload.get("schema_version")) == SD.V2 and payload.get("kind") != BUNDLE_KIND:
            payload, imported_scope = SD.v1_dict_from_v2(payload)
        definitions = parse_import_payload(payload)
        # 057 FR-057.17 "cluster import": refused before anything is written.
        for definition in definitions:
            steering_scope.check_members_range(definition.members, definition.budget)
    except steering_scope.SteeringRefusal as e:
        raise steering_scope.http_refusal(e)
    except (ValueError, ValidationError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid import payload: {e}")

    local_saes = await _local_sae_summaries(db)
    results: list[ImportItemResult] = []
    imported = blocked = errors = 0

    for definition in definitions:
        try:
            decision = decide_compatibility(definition, local_saes, request.bind_sae_id)
            if decision.action == "block":
                blocked += 1
                results.append(
                    ImportItemResult(
                        name=definition.name, status="blocked", warnings=decision.warnings
                    )
                )
                continue
            bind_id = decision.sae_id if decision.action in ("bind", "warn_bind") else None
            # Member indices must fit the SAE actually being bound — metadata
            # in the definition can lie or be absent (review finding 014-B).
            if bind_id:
                cand = next((s for s in local_saes if s["id"] == bind_id), None)
                if cand and cand.get("n_features"):
                    bad = [
                        m.feature_idx for m in definition.members
                        if m.feature_idx >= cand["n_features"]
                    ]
                    if bad:
                        blocked += 1
                        results.append(
                            ImportItemResult(
                                name=definition.name,
                                status="blocked",
                                warnings=decision.warnings
                                + [f"Member indices out of bounds for {bind_id} "
                                   f"({cand['n_features']} features): {bad}"],
                            )
                        )
                        continue
            profile = ClusterProfileService.from_definition(definition, bind_id)
            profile.steering_scope = imported_scope
            db.add(profile)
            await db.flush()
            await stamp_steering(db, "cluster_profile", profile.id)
            await db.commit()
            await db.refresh(profile)
            imported += 1
            results.append(
                ImportItemResult(
                    name=definition.name,
                    status="imported" if bind_id else "imported_unbound",
                    profile_id=profile.id,
                    warnings=decision.warnings,
                )
            )
        except Exception as e:  # per-item isolation
            await db.rollback()
            logger.exception("Import failed for definition %r", definition.name)
            errors += 1
            # Validation messages help the user fix their file; anything else
            # stays generic (no internals in responses — house security rule).
            detail = str(e) if isinstance(e, (ValueError, ValidationError)) else "internal error"
            results.append(
                ImportItemResult(name=definition.name, status="error", error=detail)
            )

    return ImportResponse(results=results, imported=imported, blocked=blocked, errors=errors)
