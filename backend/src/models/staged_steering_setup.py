"""A staged steering setup: a full Steering-page configuration written on the server (by an MCP agent or the UI) for
the Steering page to load on its next open, so the operator's only remaining step is Generate (operator decision
2026-12-05, "Yes, auto-apply").

Not a `SteeringExperiment` (that is a saved RESULT of one prompt). A staged setup holds no output: the model, the SAE,
the features with the strengths to compare, the resolved prompts (and the template they came from), the generation
parameters, Blended or Compare, and whether steering mode should be on. `applied_at` is set once the page applied it,
so it is applied once.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy import Boolean, DateTime, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from ..core.database import Base


def _now() -> datetime:
    return datetime.now(timezone.utc)


class StagedSteeringSetup(Base):
    __tablename__ = "staged_steering_setups"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    model_id: Mapped[str] = mapped_column(String(255), nullable=False)
    sae_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    sae_name: Mapped[str] = mapped_column(String(255), nullable=False)
    layer: Mapped[int] = mapped_column(Integer, nullable=False)
    # [{feature_idx, layer, label, strengths: [primary, *additional]}]
    features: Mapped[List[Dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list)
    prompts: Mapped[List[str]] = mapped_column(JSONB, nullable=False, default=list)
    prompt_template_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    prompt_template_name: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    generation_params: Mapped[Dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    combined_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    steering_on: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    staged_by: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_now, index=True)
    applied_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    def to_dict(self) -> Dict[str, Any]:
        """The one serialiser: every route answers with this."""
        return {
            "id": str(self.id),
            "model_id": self.model_id,
            "sae_id": self.sae_id,
            "sae_name": self.sae_name,
            "layer": self.layer,
            "features": self.features,
            "prompts": self.prompts,
            "prompt_template_id": self.prompt_template_id,
            "prompt_template_name": self.prompt_template_name,
            "generation_params": self.generation_params,
            "combined_mode": self.combined_mode,
            "steering_on": self.steering_on,
            "staged_by": self.staged_by,
            "note": self.note,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "applied_at": self.applied_at.isoformat() if self.applied_at else None,
        }
