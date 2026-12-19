"""The scale of a feature's steering (057 FR-057.44; FTID section 10a, miAssist W-1, W-2).

* `ResidualNormAccumulator`: the extraction worker adds each sample's hook activations (valid positions only, the
  raw residual before the SAE's normalisation) and stores the mean |h| as `statistics.residual_norm_reference`.
* `steering_scale`: the feature answer's block, `{decoder_norm, residual_norm_reference, residual_norm_layer,
  residual_norm_source, n_positions}`. An extraction made before 057 has no reference: it answers null with
  `residual_norm_source: "not_recorded"`; nothing is back-filled.

The reference covers every encoded position, so it is not the steering result's `h_norm_mean` (the unsteered arm
over the scoped positions, FR-057.20); the two are labelled apart (FTDD 4.5).
"""
from __future__ import annotations

from typing import Any, Optional

SOURCE_EXTRACTION = "extraction_encoded_positions"
SOURCE_NOT_RECORDED = "not_recorded"


class ResidualNormAccumulator:
    def __init__(self) -> None:
        self.total = 0.0
        self.count = 0

    def add(self, activations) -> None:
        """`activations`: [positions, d_model] (one sample's valid positions)."""
        import torch

        if activations is None or activations.numel() == 0:
            return
        norms = activations.detach().to(torch.float64).reshape(-1, activations.shape[-1]).norm(dim=-1)
        self.total += float(norms.sum())
        self.count += int(norms.numel())

    @property
    def mean(self) -> Optional[float]:
        return self.total / self.count if self.count else None

    def statistics(self, layer: Optional[int]) -> dict:
        return {"residual_norm_reference": self.mean, "residual_norm_positions": self.count,
                "residual_norm_layer": layer}


def steering_scale(decoder_norm: Optional[float], statistics: Optional[dict]) -> dict:
    stats = statistics or {}
    ref = stats.get("residual_norm_reference")
    return {
        "decoder_norm": decoder_norm,
        "residual_norm_reference": float(ref) if ref is not None else None,
        "residual_norm_layer": stats.get("residual_norm_layer") if ref is not None else None,
        "residual_norm_source": SOURCE_EXTRACTION if ref is not None else SOURCE_NOT_RECORDED,
        "n_positions": int(stats.get("residual_norm_positions") or 0) if ref is not None else 0,
    }


def decoder_column_norm(sae_model: Any, feature_idx: int) -> Optional[float]:
    """|W_dec[:, i]| from `resolve_decoder_weight` (the same resolver steering uses)."""
    from .steering_service import resolve_decoder_weight

    dec = resolve_decoder_weight(sae_model)
    if dec is None or not 0 <= int(feature_idx) < dec.shape[1]:
        return None
    return float(dec[:, int(feature_idx)].detach().float().norm())


_NORMS_CACHE: dict = {}


def _column_norms_sync(sae_rec) -> Any:
    from .circuit_capture_service import _load_sae_sync
    from .steering_service import resolve_decoder_weight

    dec = resolve_decoder_weight(_load_sae_sync(sae_rec, "cpu"))
    return None if dec is None else dec.detach().float().norm(dim=0)


async def feature_steering_scale(db, feature) -> dict:
    """`steering_scale` of one Feature row: its SAE's decoder column norm (column norms cached per SAE and weights
    file, computed once on the CPU) and its extraction's recorded reference norm."""
    import asyncio

    from sqlalchemy import select

    from ..models.extraction_job import ExtractionJob
    from ..models.external_sae import ExternalSAE

    stats = None
    if getattr(feature, "extraction_job_id", None):
        stats = (await db.execute(select(ExtractionJob.statistics).where(
            ExtractionJob.id == feature.extraction_job_id))).scalar_one_or_none()
    decoder_norm = None
    sae_id = getattr(feature, "external_sae_id", None)
    if sae_id:
        sae_rec = (await db.execute(select(ExternalSAE).where(ExternalSAE.id == sae_id))).scalar_one_or_none()
        if sae_rec is not None:
            key = (sae_rec.id, getattr(sae_rec, "local_path", None))
            norms = _NORMS_CACHE.get(key)
            if norms is None:
                try:
                    norms = await asyncio.to_thread(_column_norms_sync, sae_rec)
                    _NORMS_CACHE[key] = norms
                except Exception as exc:  # weights not on disk: decoder_norm null, the answer still reads
                    import logging
                    logging.getLogger(__name__).warning("steering_scale: no decoder for SAE %s (%s)", sae_id, exc)
                    norms = None
            idx = int(feature.neuron_index)
            if norms is not None and 0 <= idx < norms.shape[0]:
                decoder_norm = float(norms[idx])
    return steering_scale(decoder_norm, stats)
