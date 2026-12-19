"""A J-lens against SAE steering comparison (ENH-016 055 FR-4, BR-125; PD-055-5 to PD-055-8, PD-055-10).

One row per run, written by `run_jlens_steering_comparison` (the GPU task). `results` holds, per concept, each arm's
per-strength effect, control, excess, separation and CE increase, the first separating strength per arm, and the
comparison or `comparison: null` with `reason: "arm_missing:<arm>"`. `status` is queued → running → complete | failed.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB

from ..core.clock import utc_now
from ..core.database import Base


class JLensSteeringComparison(Base):
    __tablename__ = "jlens_steering_comparisons"

    id = Column(String(40), primary_key=True, default=lambda: f"jsc_{uuid.uuid4().hex[:16]}")
    status = Column(String(16), nullable=False, default="queued")
    task_id = Column(String(64), nullable=True)
    model_id = Column(String(64), nullable=False)
    #: The lens by id (`<model-slug>@<variant>` once B5 lands; today the artifact slug) and its file digest.
    lens_id = Column(Text, nullable=True)
    lens_sha256 = Column(String(64), nullable=True)
    #: The gate block the run was queued under (FR-050.10), as the accepted answer showed it.
    gate = Column(JSONB, nullable=True)
    gate_decision = Column(Text, nullable=True)
    override = Column(JSONB, nullable=True)
    sae_id = Column(String(64), nullable=False)
    layer = Column(Integer, nullable=False)
    grid = Column(JSONB, nullable=False)
    prompts_sha256 = Column(String(64), nullable=False)
    neutral_sha256 = Column(String(64), nullable=False)
    neutral_source = Column(JSONB, nullable=True)
    control_seed = Column(Integer, nullable=False)
    concepts = Column(JSONB, nullable=False)
    results = Column(JSONB, nullable=True)
    error = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_jlens_steering_comparisons_created", "created_at"),)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "status": self.status, "task_id": self.task_id, "model_id": self.model_id,
            "lens_id": self.lens_id, "lens_sha256": self.lens_sha256, "gate": self.gate, "gate_decision": self.gate_decision,
            "override": self.override, "sae_id": self.sae_id, "layer": self.layer, "grid": list(self.grid or []),
            "prompts_sha256": self.prompts_sha256, "neutral_sha256": self.neutral_sha256,
            "neutral_source": self.neutral_source, "control_seed": self.control_seed,
            "concepts": list(self.concepts or []), "results": self.results, "error": self.error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }
