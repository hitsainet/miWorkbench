"""The fit-corpus character band of a target model (ENH-016 055 FR-1, D33; PD-055-4).

One row per measurement: on one shared text source, characters per token for a reference tokenizer whose band is known
and for the target tokenizer; the target band is the reference band scaled by their ratio. Both tokenizers' resolved
revisions are REQUIRED (a band without them cannot be reproduced). miDataworks 026 reads these rows from
`GET /jlens/corpus-bands?target_model=` (R6); the answer model is `jlens_answers.CorpusBandList`.
"""
from __future__ import annotations

import uuid

from sqlalchemy import CheckConstraint, Column, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB

from ..core.clock import utc_now
from ..core.database import Base


class JLensCorpusBand(Base):
    __tablename__ = "jlens_corpus_bands"

    id = Column(String(40), primary_key=True, default=lambda: f"jcb_{uuid.uuid4().hex[:16]}")
    reference_model = Column(Text, nullable=False)
    reference_revision = Column(Text, nullable=False)
    reference_band = Column(JSONB, nullable=False)  # [low, high] characters
    target_model = Column(Text, nullable=False)
    target_revision = Column(Text, nullable=False)
    target_band = Column(JSONB, nullable=False)  # [low, high] characters
    source = Column(JSONB, nullable=False)
    n_texts = Column(Integer, nullable=False)
    ratio_reference = Column(Float, nullable=False)
    ratio_target = Column(Float, nullable=False)
    created_at = Column(DateTime(timezone=True), nullable=False, default=utc_now)

    __table_args__ = (
        CheckConstraint("length(btrim(reference_revision)) > 0", name="ck_jlens_corpus_bands_ref_rev"),
        CheckConstraint("length(btrim(target_revision)) > 0", name="ck_jlens_corpus_bands_target_rev"),
        CheckConstraint("n_texts > 0", name="ck_jlens_corpus_bands_n_texts"),
        Index("ix_jlens_corpus_bands_target", "target_model", "created_at"),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id, "target_model": self.target_model, "target_revision": self.target_revision,
            "target_band": list(self.target_band), "reference_model": self.reference_model,
            "reference_revision": self.reference_revision, "reference_band": list(self.reference_band),
            "ratio_reference": self.ratio_reference, "ratio_target": self.ratio_target, "n_texts": self.n_texts,
            "source": dict(self.source or {}),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
