"""BatchTopK sparse autoencoder math (Bussmann, Leask, Nanda 2024, arXiv:2412.06410).

Pure functions, no module state, so the training SAE (``BatchTopKSAE`` in
``sparse_autoencoder.py``) and any importer of a BatchTopK file share one
definition of each rule. Behaviour follows the reference implementation,
saprmarks/dictionary_learning ``trainers/batch_top_k.py``:

* TRAINING keeps the top ``k * batch_size`` post-ReLU pre-activations across the
  whole batch (``batch_topk_select``), so k holds on average per token, not per
  token exactly.
* A global threshold is tracked from the minimum kept (positive) activation of
  each training batch: initialised to the first minimum, then an exponential
  moving average with ``beta`` (``update_threshold``; reference default 0.999).
* INFERENCE encodes each token on its own: keep a post-ReLU activation iff it is
  strictly greater than the threshold (``threshold_encode``). The answer does not
  depend on what else is in the batch. This is exactly a JumpReLU with one shared
  threshold, which is how SAELens saves a trained BatchTopK SAE for inference
  (architecture ``jumprelu``, ``threshold`` = the global value per latent).
"""

from __future__ import annotations

import torch


def batch_topk_select(post_relu: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the top ``k * batch`` entries of ``post_relu`` [batch, d_sae] across the batch; zero the rest."""
    if post_relu.dim() != 2:
        raise ValueError(f"batch_topk_select expects [batch, d_sae], got shape {tuple(post_relu.shape)}")
    flat = post_relu.flatten()
    n_keep = min(int(k) * post_relu.shape[0], flat.numel())
    top = flat.topk(n_keep, sorted=False, dim=-1)
    return torch.zeros_like(flat).scatter_(-1, top.indices, top.values).reshape(post_relu.shape)


def threshold_encode(post_relu: torch.Tensor, threshold: float | torch.Tensor) -> torch.Tensor:
    """Per-token BatchTopK inference: keep ``post_relu`` where it is strictly above ``threshold``."""
    return post_relu * (post_relu > threshold)


def update_threshold(current: float, selected: torch.Tensor, beta: float) -> float:
    """Return the new global threshold after one training batch.

    ``selected`` is the batch-top-k output. ``current < 0`` means "not yet set": the
    threshold takes the batch's minimum positive activation outright. A batch with
    no positive activation contributes 0.0, as in the reference.
    """
    with torch.no_grad():
        active = selected[selected > 0]
        min_act = float(active.min().float()) if active.numel() else 0.0
    if current < 0:
        return min_act
    return beta * current + (1.0 - beta) * min_act


def trained_as_batchtopk(sae_config) -> bool:
    """True when a loaded SAE config (``CommunityStandardConfig``) is a BatchTopK SAE saved as JumpReLU.

    Its threshold is the LEARNED global value and its sparsity (about ``k / d_sae``
    of activations pass) is by design, so extraction's low-pass-rate threshold
    rescale must not replace it: with ``k / d_sae`` below the 0.1% trigger (e.g.
    k=32 at 32k latents) the rescale would discard the trained threshold for
    per-feature ``0.5 * max z`` values the SAE never trained with.
    """
    meta = getattr(sae_config, "extra_metadata", None) or {}
    return meta.get("trained_architecture") == "batchtopk"


def source_architecture(sae_config, encode_architecture: str) -> str:
    """The architecture an SAE was TRAINED as, for records and display (2026-12-23).

    A BatchTopK SAE (trained here, or a published dictionary_learning ``BatchTopKSAE``) is loaded as
    JumpReLU with its learned threshold: that is its exact inference encode, so the config's
    ``architecture`` (the ENCODE) must stay ``jumprelu``. Reporting that encode as the SAE's
    architecture told readers a BatchTopK SAE was a JumpReLU one. ``encode_architecture`` is returned
    for every other SAE.
    """
    meta = getattr(sae_config, "extra_metadata", None) or {}
    published = (meta.get("published_format") or {}).get("source_architecture")
    if trained_as_batchtopk(sae_config) or published == "BatchTopKSAE":
        return "batchtopk"
    return encode_architecture
