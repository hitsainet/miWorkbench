"""ENH-018 fix registry and re-run list (feature 057, FR-057.39; FTDD sections 3 and 5).

``GET /math-fixes`` lists every fix with how many stored artifacts were computed before it; ``GET
/math-fixes/rerun-list`` lists those artifacts with the tool and arguments that re-run each; ``GET /math-fixes/stamps``
answers one artifact's "computed before" chip. CPU reads: no approval, nothing is recomputed (E1).
"""
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from ....core.deps import get_db
from ....core.math_fixes import FIXES
from ....services import math_fix_stamps

router = APIRouter(prefix="/math-fixes", tags=["math-fixes"])


class MathFixSummary(BaseModel):
    id: str = Field(..., description="Fix id, e.g. 057.faithfulness")
    findings: list[str] = Field(..., description="Finding ids the fix closes")
    kinds: list[str] = Field(..., description="Artifact kinds its producers stamp")
    label: str = Field(..., description="The label an artifact computed before the fix carries")
    applies_to: str = Field(..., description="Which stored artifacts the re-run list names")
    count: int = Field(..., description="Stored artifacts computed before the fix that the re-run list names")
    unchecked_kinds: list[str] = Field(..., description="Kinds with no applicability check yet (not counted)")


class MathFixList(BaseModel):
    fixes: list[MathFixSummary]
    counted_at: str


class RerunAction(BaseModel):
    tool: str = Field(..., description="MCP tool that re-runs the artifact")
    args: dict[str, Any] = Field(..., description="Arguments known from the stored artifact")


class RerunItem(BaseModel):
    kind: str
    id: str
    name: Optional[str] = None
    created_at: Optional[str] = None
    rerun: Optional[RerunAction] = Field(None, description="None: label only, nothing to re-run")


class RerunFix(BaseModel):
    id: str
    findings: list[str]
    label: str
    count: int = Field(..., description="Items in total; `items` is one page")
    items: list[RerunItem]
    unchecked_kinds: list[str]


class RerunList(BaseModel):
    fixes: list[RerunFix]
    counted_at: str


class MissingFix(BaseModel):
    id: str
    label: str
    findings: list[str]


class ArtifactStamps(BaseModel):
    kind: str
    id: str
    stamps: list[str] = Field(..., description="Fix ids the artifact was computed with")
    missing: list[MissingFix] = Field(..., description="Fixes it was computed before (the chip's labels)")


@router.get("", response_model=MathFixList)
async def list_math_fixes(db: AsyncSession = Depends(get_db)) -> MathFixList:
    """Every ENH-018 fix with the count of stored artifacts computed before it."""
    listed = await math_fix_stamps.rerun_list(db, limit=0)
    return MathFixList(counted_at=listed["counted_at"], fixes=[
        MathFixSummary(id=f["id"], findings=f["findings"], kinds=list(FIXES[f["id"]].kinds), label=f["label"],
                       applies_to=FIXES[f["id"]].applies_to, count=f["count"], unchecked_kinds=f["unchecked_kinds"])
        for f in listed["fixes"]])


@router.get("/rerun-list", response_model=RerunList)
async def get_rerun_list(
    fix_id: Optional[str] = Query(None, description="One fix id; omit for every fix"),
    limit: int = Query(50, ge=0, le=500, description="Items per fix"),
    offset: int = Query(0, ge=0, description="Items to skip per fix"),
    db: AsyncSession = Depends(get_db),
) -> RerunList:
    """Stored artifacts computed before each fix, with the tool and arguments that re-run each."""
    try:
        return RerunList(**await math_fix_stamps.rerun_list(db, fix_id, limit=limit, offset=offset))
    except (math_fix_stamps.UnknownFixError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/stamps", response_model=ArtifactStamps)
async def get_artifact_stamps(
    kind: str = Query(..., description="Artifact kind, e.g. circuit_run"),
    artifact_id: str = Query(..., description="Artifact id"),
    db: AsyncSession = Depends(get_db),
) -> ArtifactStamps:
    """The fixes one artifact was computed with, and those it was computed before."""
    try:
        return ArtifactStamps(**await math_fix_stamps.computed_before(db, kind, artifact_id))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
