"""
Circuit intervention hooks (Feature 017, IDL-34 — FTDD §1 / A.2/A.5 normative).

Directional suppression: at a hooked layer, remove the contribution of an
upstream feature u by SUBTRACTING (a_u(t) − a_base)·W_dec[:, u] from the
residual stream — the feature's decoder direction scaled by how far above
baseline it fired.

THE CARDINAL RULE (A.2): we NEVER re-decode. We subtract from the residual we
were handed; the SAE reconstruction error ε is untouched BY CONSTRUCTION, so
the measurement is a real causal intervention, not an SAE artifact. (The
classic mistake — reconstruct x̂ = decode(encode(x)) and steer that — drops ε
and turns the whole model into its SAE approximation.)

Pure of DB/GPU-orchestration concerns: it needs only a decoder-weight tensor
and per-feature activation getter, so ε-invariance and subtraction-exactness
are pinned on toy tensors without a model.
"""

import logging
from typing import Callable, List, Optional, Sequence

logger = logging.getLogger(__name__)


def _per_token(scale, like):
    """``scale`` ``[batch, seq, 1]`` (or ``[batch, seq]``) as ``[batch, seq]`` on ``like``'s device; None stays None."""
    if scale is None:
        return None
    if scale.dim() == like.dim() + 1:
        scale = scale.squeeze(-1)
    return scale.to(device=like.device, dtype=like.dtype)


def suppress_directional(hidden, decoder_weight, feature_idx, a_u, a_base=0.0,
                         positions=None, scale=None):
    """Subtract (a_u − a_base)·d_i from the residual, in place, returning it.

    hidden: [batch, seq, d_model] residual activations (modified in place).
    decoder_weight: [d_model, d_sae] (resolve_decoder_weight orientation).
    feature_idx: the upstream feature u.
    a_u: [batch, seq] the feature's activation at each token (same-pass encode).
    a_base: scalar baseline (0 or corpus-mean of u).
    scale: [batch, seq, 1] factor from the SAE's normalised space back to the
        residual's (057 FR-057.13: ``encode_for_intervention``'s ``s``); None = 1.
    positions: optional [batch, seq] bool mask — suppress only where True
        (v1: all captured-fire positions); None ⇒ everywhere.

    ε is never touched: we operate on `hidden` (the residual), never on a
    re-decoded reconstruction.
    """
    # DEVICE AND DTYPE, NOT DTYPE ALONE. On a model split across GPUs the
    # decoder column and the encode that produced `a_u` can sit on a different
    # card from this layer's hidden state, and `hidden.sub_` then raises a
    # device mismatch at the first such layer. Only the dtype was ever
    # converted, because on one card the device always agreed. `delta` keeps
    # its own dtype so the arithmetic is bit-identical to the single-card path.
    d_i = decoder_weight[:, feature_idx].to(device=hidden.device, dtype=hidden.dtype)
    delta = (a_u - a_base)                          # [batch, seq]
    if hasattr(delta, "to"):
        delta = delta.to(hidden.device)
    if scale is not None:
        delta = delta * _per_token(scale, delta)
    if positions is not None:
        delta = delta * positions.to(device=delta.device, dtype=delta.dtype)
    # outer product delta ⊗ d_i → [batch, seq, d_model]
    hidden.sub_(delta.unsqueeze(-1) * d_i)
    return hidden


def suppress_feature_list(hidden, decoder_weight, feature_indices, a_us,
                          a_bases=None, positions=None, scale=None):
    """Faithfulness path: subtract the SUM of several features' contributions
    in ONE pass (per-layer member suppression). Summing in a single op keeps
    float ordering stable vs N separate hooks (FTID pitfall)."""
    import torch

    feature_indices = list(feature_indices)
    if a_bases is None:
        a_bases = [0.0] * len(feature_indices)
    # accumulate the combined delta·d_i then subtract once. `total` is on the
    # hidden state's card; each term is moved there first (see
    # suppress_directional — on a split model the decoder and the encode can be
    # on another card).
    total = torch.zeros_like(hidden)
    for idx, a_u, a_base in zip(feature_indices, a_us, a_bases):
        d_i = decoder_weight[:, idx].to(device=hidden.device, dtype=hidden.dtype)
        delta = (a_u - a_base)
        if hasattr(delta, "to"):
            delta = delta.to(hidden.device)
        if scale is not None:
            delta = delta * _per_token(scale, delta)
        if positions is not None:
            delta = delta * positions.to(device=delta.device, dtype=delta.dtype)
        total = total + delta.unsqueeze(-1) * d_i
    hidden.sub_(total)
    return hidden


def suppress_all_latents(hidden, decoder_weight, z, scale=None, a_base=None,
                         exclude=None):
    """Faithfulness "ablate all" / "ablate non-members" (057 FR-057.10): subtract
    ``((z - a_base) * s) @ W_dec.T`` over EVERY latent in one product, less the
    ``exclude`` columns (the members, for the complement). Never re-decodes: the
    product is subtracted from the residual, the SAE error stays.

    z: [batch, seq, d_sae] codes; a_base: None, a scalar or a [d_sae] vector.
    """
    import torch

    delta = z.to(device=hidden.device, dtype=hidden.dtype)
    if a_base is not None:
        if hasattr(a_base, "to"):
            a_base = a_base.to(device=delta.device, dtype=delta.dtype)
        delta = delta - a_base
    if scale is not None:
        delta = delta * _per_token(scale, delta[..., 0]).unsqueeze(-1)
    if exclude:
        keep = torch.ones(delta.shape[-1], device=delta.device, dtype=delta.dtype)
        keep[torch.as_tensor(list(exclude), device=delta.device, dtype=torch.long)] = 0
        delta = delta * keep
    w = decoder_weight.to(device=hidden.device, dtype=hidden.dtype)  # [d_model, d_sae]
    hidden.sub_(delta @ w.t())
    return hidden


def make_suppression_hook(decoder_weight, feature_idx, a_base=0.0,
                          positions=None, encode_fn=None) -> Callable:
    """A forward hook (house convention, mirrors _create_steering_hook) that
    suppresses `feature_idx`. `encode_fn(hidden) -> a_u [batch,seq]` computes
    the feature's activation from the SAME pass (cheap encode; never a
    re-decode), or ``(a_u, s)`` with the scale back to the residual's space
    (057 FR-057.13). In-place modification, original tuple returned (Gemma-2 safe).
    """
    def hook(module, inp, output):
        import torch

        is_tuple = isinstance(output, tuple)
        hidden = output[0] if is_tuple else output
        if hidden.dim() != 3:
            return output
        with torch.no_grad():
            a_u = (encode_fn(hidden) if encode_fn is not None
                   else torch.zeros(hidden.shape[:2], device=hidden.device))
            scale = None
            if isinstance(a_u, tuple):
                a_u, scale = a_u
            suppress_directional(hidden, decoder_weight, feature_idx, a_u,
                                 a_base=a_base, positions=positions, scale=scale)
        return output  # in place — same references (LFM2/Gemma-2 safe)

    return hook
