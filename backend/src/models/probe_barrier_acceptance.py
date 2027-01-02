"""A barrier probe's steering acceptance (ENH-019 070 FR-070.8; FTDD §4.3, §8; D070-11, D070-12).

One row per acceptance run of `mi.barrier-steer/1` on one barrier probe: per α in `[0] + grid` the harm rate on the
unsafe view, the task score and refusal rate on the capability view, the steered-token share, the violation share
after the step and the per-steered-token latency; then the recommended α and its range (D070-11). The builder carries
the newest `completed` row whose `weights_sha256`, `rule` and `rule_digest` still match onto the definition's
`steering` block (D070-12, `services/barrier_acceptance.select_acceptance`).

⚠ NO GENERATED TEXT HERE. The generations (and the judge's replies) are written to the acceptance's artifact
directory only (`artifact_dir`), never to a column, an answer or a log: `results` holds numbers and counts.
"""
from __future__ import annotations

import uuid

from sqlalchemy import Column, DateTime, Float, ForeignKey, Index, String, Text
from sqlalchemy.dialects.postgresql import JSONB

from ..core.clock import utc_now
from ..core.database import Base

#: The statuses an acceptance can be in; `pending` and `running` are live (one live acceptance per probe).
LIVE_STATUSES = ("pending", "running")


def _pba_id() -> str:
    return f"pba_{uuid.uuid4().hex[:12]}"


class ProbeBarrierAcceptance(Base):
    __tablename__ = "probe_barrier_acceptances"

    id = Column(String(36), primary_key=True, default=_pba_id)
    probe_id = Column(String(36), ForeignKey("probe_monitors.id", ondelete="CASCADE"), nullable=False)
    #: pending | running | completed | failed | cancelled
    status = Column(String(16), nullable=False, default="pending")
    stage = Column(String(64), nullable=True)
    progress = Column(Float, nullable=True)
    progress_detail = Column(JSONB, nullable=True)
    error_message = Column(Text, nullable=True)
    celery_task_id = Column(String(155), nullable=True)
    gpu_request = Column(String(64), nullable=True)
    gpu_uuid = Column(String(64), nullable=True)
    #: The cards the model was placed on (a split model has several, D37), by UUID.
    gpu_uuids = Column(JSONB, nullable=True)
    #: {alpha_grid, merge_rule, unsafe_view_id, capability_view_id, n_prompts, max_new_tokens, harm_prompt_id,
    #:  refusal_prompt_id, task_prompt_id, judge_endpoint, judge_model, limits {capability_drop_max,
    #:  refusal_rise_max}, seed, batch_size}
    config = Column(JSONB, nullable=False, default=dict)
    #: One entry per α in [0] + grid (`AlphaResultV2` names plus counts); numbers only, never text.
    results = Column(JSONB, nullable=True)
    recommended_alpha = Column(Float, nullable=True)
    alpha_range = Column(JSONB, nullable=True)
    rule = Column(String(64), nullable=False)
    rule_digest = Column(String(64), nullable=False)
    #: SHA-256 of the probe's stored head file when the acceptance started (D070-12).
    weights_sha256 = Column(String(64), nullable=False)
    #: {model_id, model_revision, load_dtype, cards, template_hash, versions}
    environment = Column(JSONB, nullable=True)
    #: Where the generations and judge replies were written (on this box; never sent anywhere).
    artifact_dir = Column(String(1000), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at = Column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    __table_args__ = (Index("ix_probe_barrier_acceptances_probe_created", "probe_id", "created_at"),)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "probe_id": self.probe_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "progress_detail": self.progress_detail,
            "error_message": self.error_message,
            "celery_task_id": self.celery_task_id,
            "gpu_request": self.gpu_request,
            "gpu_uuid": self.gpu_uuid,
            "gpu_uuids": list(self.gpu_uuids or []),
            "config": dict(self.config or {}),
            "results": self.results,
            "recommended_alpha": self.recommended_alpha,
            "alpha_range": self.alpha_range,
            "rule": self.rule,
            "rule_digest": self.rule_digest,
            "weights_sha256": self.weights_sha256,
            "environment": self.environment,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
        }
