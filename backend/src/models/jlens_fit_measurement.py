"""J-lens fit measurements (ENH-016 053, FR-1, FR-2; BR-109).

One row per fit that ran to the end: kind `fit` (a published, staged or part fit) or `measure_only` (a fit run only to
be measured; nothing written). Each row stores the MEASURED wall time, card peak (allocated and reserved, I53-D1) and
host peak (sampled RSS, I53-D2) BESIDE what the plan QUOTED, so the cost model can be checked against the hardware it
ran on. `lens_id` carries the lens slot the fit was for when the caller named one (B5's multi-lens identity); a
measure-only fit has none.
"""
from __future__ import annotations

import uuid

from sqlalchemy import JSON, BigInteger, CheckConstraint, Column, DateTime, Float, Index, Integer, String, Text

from ..core.clock import utc_now
from ..core.database import Base


class JLensFitMeasurement(Base):
    __tablename__ = "jlens_fit_measurements"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    kind = Column(String(16), nullable=False)
    task_id = Column(String(255), nullable=True)
    model_id = Column(String(255), nullable=False)
    repo_id = Column(Text, nullable=False)
    lens_id = Column(Text, nullable=True)
    layers = Column(JSON, nullable=False)
    layers_to_target = Column(Integer, nullable=False)
    d_model = Column(Integer, nullable=False)
    n_prompts = Column(Integer, nullable=False)
    max_seq_len = Column(Integer, nullable=False)
    recipe = Column(JSON, nullable=False)
    seconds_total = Column(Float, nullable=False)
    seconds_per_prompt = Column(Float, nullable=False)
    card_peak_allocated_bytes = Column(BigInteger, nullable=True)
    card_peak_reserved_bytes = Column(BigInteger, nullable=True)
    host_peak_rss_bytes = Column(BigInteger, nullable=True)
    gpu_uuid = Column(String(64), nullable=True)
    gpu_name = Column(Text, nullable=True)
    quoted = Column(JSON, nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        CheckConstraint("kind IN ('fit', 'measure_only')", name="ck_jlens_fit_measurements_kind"),
        Index("ix_jlens_fit_measurements_model_created", "model_id", "created_at"),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "task_id": self.task_id, "model_id": self.model_id,
            "repo_id": self.repo_id, "lens_id": self.lens_id, "layers": list(self.layers or []),
            "layers_to_target": self.layers_to_target, "d_model": self.d_model, "n_prompts": self.n_prompts,
            "max_seq_len": self.max_seq_len, "recipe": dict(self.recipe or {}),
            "seconds_total": self.seconds_total, "seconds_per_prompt": self.seconds_per_prompt,
            "card_peak_allocated_bytes": self.card_peak_allocated_bytes,
            "card_peak_reserved_bytes": self.card_peak_reserved_bytes,
            "host_peak_rss_bytes": self.host_peak_rss_bytes, "gpu_uuid": self.gpu_uuid, "gpu_name": self.gpu_name,
            "quoted": self.quoted, "created_at": self.created_at.isoformat() if self.created_at else None,
        }
