"""λ advice for SAE training (feature 057, FR-057.1): ``GET /api/v1/training/l1-advice``.

Reads ``core/l1_advice`` (the one table the framework default and the validator also read). The Training panel's
λ help and the MCP tool ``get_l1_advice`` read this route.
"""
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ....core.l1_advice import L1_ARCHITECTURES, advice

router = APIRouter(prefix="/training", tags=["trainings"])


class L1AdviceResponse(BaseModel):
    architecture: str = Field(..., description="The L1 architecture the advice is for ('standard' reads as standard_saelens)")
    d_model: int = Field(..., description="Input width")
    latent_dim: int = Field(..., description="SAE width")
    default: float = Field(..., description="The advised λ; a training that omits l1_alpha uses it")
    warn_below: float = Field(..., description="The validator warns below this λ")
    warn_above: float = Field(..., description="The validator warns above this λ")
    formula: str = Field(..., description="How `default` is computed")
    source: str = Field(..., description="Where the rule comes from")


@router.get("/l1-advice", response_model=L1AdviceResponse)
async def get_l1_advice(
    architecture: str = Query(..., description=f"An L1 architecture: {', '.join(L1_ARCHITECTURES)}"),
    d_model: int = Query(..., gt=0, description="Input width (the model's hidden size at the hook)"),
    latent_dim: int = Query(..., gt=0, description="SAE width (number of latents)"),
) -> L1AdviceResponse:
    """The advised λ (``default``), the warning bars and the formula with its source."""
    try:
        return L1AdviceResponse(**advice(architecture, d_model, latent_dim).to_dict())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
