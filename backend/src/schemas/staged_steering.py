"""Requests and answers of the staged steering setup routes (`/steering/staged-setups`).

A staged setup is what the Steering page applies on its next open: the operator's only remaining step is Generate.
The request names things the way a person does (an SAE by id or display name, a model by id, name or repository id,
a prompt template by id or name); the route resolves and validates every name and stores ids.
"""
from __future__ import annotations

from typing import Any, List, Optional

from pydantic import BaseModel, Field, field_validator

from .steering import GenerationParams

#: The page's per-feature limit: one strength plus up to three additional strengths (`SelectedFeature`).
MAX_STRENGTHS_PER_FEATURE = 4
#: The page's feature cap (`MAX_SELECTED_FEATURES`, the compare/combined request's `max_length`).
MAX_FEATURES = 20
STRENGTH_BOUND = 300.0


class StagedSteeringFeature(BaseModel):
    feature_idx: int = Field(..., ge=0, description="Feature INDEX within the SAE (0..n_features-1)")
    layer: Optional[int] = Field(None, ge=0, description="The SAE's layer; omitted means the SAE's own layer")
    label: Optional[str] = Field(None, max_length=500, description="Display label; omitted means the stored label")
    strengths: List[float] = Field(
        ..., min_length=1, max_length=MAX_STRENGTHS_PER_FEATURE,
        description="1-4 strengths to compare for this feature, each against the unsteered baseline (the first is "
                    "the tile's strength, the rest its additional strengths)")

    @field_validator("strengths")
    @classmethod
    def _bounded(cls, v: List[float]) -> List[float]:
        for s in v:
            if not -STRENGTH_BOUND <= s <= STRENGTH_BOUND:
                raise ValueError(f"strength {s} is outside [-{STRENGTH_BOUND:g}, {STRENGTH_BOUND:g}]")
        return v


class StagedSteeringSetupCreate(BaseModel):
    sae: str = Field(..., min_length=1, description="SAE id (sae_...) or its display name")
    model: Optional[str] = Field(
        None, description="Model id, name or Hugging Face repository id; must be the SAE's model. Omitted: the SAE's")
    features: List[StagedSteeringFeature] = Field(..., min_length=1, max_length=MAX_FEATURES)
    prompt_template: Optional[str] = Field(None, description="Stored prompt template, by id or name")
    prompts: Optional[List[str]] = Field(None, description="Prompt texts, when no template is named")
    generation_params: GenerationParams = Field(default_factory=GenerationParams)
    combined_mode: bool = Field(
        False, description="False = Compare (each feature and strength against the baseline); True = Blended")
    steering_on: bool = Field(True, description="The page turns steering mode on when it applies the setup")
    staged_by: str = Field("ui", min_length=1, max_length=32, pattern=r"^[a-z][a-z0-9_-]*$",
                           description="Who staged it, shown on the page's banner (e.g. 'mcp', 'ui')")
    note: Optional[str] = Field(None, max_length=2000)


class StagedSteeringFeatureAnswer(BaseModel):
    feature_idx: int
    layer: int
    label: Optional[str]
    strengths: list[float]


class StagedSteeringSetupAnswer(BaseModel):
    """A staged steering setup (`StagedSteeringSetup.to_dict`)."""

    id: str
    model_id: str
    sae_id: str
    sae_name: str
    layer: int
    features: list[StagedSteeringFeatureAnswer]
    prompts: list[str]
    prompt_template_id: Optional[str]
    prompt_template_name: Optional[str]
    generation_params: dict[str, Any]
    combined_mode: bool
    steering_on: bool
    staged_by: str
    note: Optional[str]
    created_at: Optional[str]
    applied_at: Optional[str]


class LatestStagedSteeringSetupAnswer(BaseModel):
    """`GET /steering/staged-setups/latest`: the newest setup not yet applied, or null."""

    setup: Optional[StagedSteeringSetupAnswer]
