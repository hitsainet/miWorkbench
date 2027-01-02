"""`POST /gpu-starts/preflight`: a GPU start's preconditions, read before submitting (2026-12-21).

The same answer the approval gate refuses with (`services.gpu_start_preflight`), as a 200 the UI shows before its
submit button and the MCP tools return for their `preflight` actions. Reads only; files and starts nothing."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.deps import get_db
from src.services import gpu_start_preflight

router = APIRouter(prefix="/gpu-starts", tags=["gpu-starts"])


class PreflightRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(..., description="The approval action of the GPU start (e.g. extract_features)")
    args: dict[str, Any] = Field(default_factory=dict, description=(
        "The call's arguments, flat: path parameters, query values and the JSON body's keys"))


class PreflightFinding(BaseModel):
    code: str
    message: str
    next: list[dict[str, Any]] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)


class PreflightAnswer(BaseModel):
    action: str
    ok: bool = Field(..., description="No precondition fails: the start may be submitted (an agent's call files "
                                      "its approval)")
    known: bool = Field(..., description="Whether this action has a preflight at all")
    refusals: list[PreflightFinding] = Field(default_factory=list)
    warnings: list[PreflightFinding] = Field(default_factory=list)
    checked: list[str] = Field(default_factory=list)
    actions: Optional[list[str]] = Field(None, description="The actions with a preflight (when `known` is false)")


@router.post("/preflight", response_model=PreflightAnswer)
async def preflight_gpu_start(body: PreflightRequest, db: AsyncSession = Depends(get_db)) -> PreflightAnswer:
    """Read a GPU start's deterministic preconditions (tokenization, model, dataset, SAE, layers, card memory)."""
    result = await gpu_start_preflight.run_preflight(body.action, body.args, db=db)
    if result is None:
        return PreflightAnswer(action=body.action, ok=True, known=False,
                               actions=sorted(gpu_start_preflight.PREFLIGHTS))
    return PreflightAnswer(known=True, **result.to_dict())
