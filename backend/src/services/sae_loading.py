"""The one constructor for a loaded SAE (057 FR-057.8; FTID section 3).

`build_loaded_sae` builds an SAE from its community config and state dict with the recorded architecture,
normalisation and k, and loads strictly. A TopK SAE with no recorded k refuses `sae_config_incomplete` instead of
being built with a default k (finding N3: the circuit-capture loader built every TopK SAE with k = 64).

Push 057-A uses it as miWorkbench's encoder for `docs/schemas/sae-encode-cases.json`. Phase B (FTASKS 5.3)
routes the loader call sites through it: circuit capture (and the attribution, faithfulness and intervention
paths that import its `_load_sae_sync`), extraction, steering and training evaluation.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from ..ml.community_format import CommunityStandardConfig, community_top_k, resolve_community_architecture
from ..ml.sparse_autoencoder import create_sae, resolve_loaded_sae_normalization
from .steering_scope import SteeringRefusal


class SaeConfigIncomplete(SteeringRefusal):
    """A config miWorkbench cannot encode (code `sae_config_incomplete`): a field its encode needs is missing, or a
    value it does not implement. `reason` uses miServer 049's names (`sae-encode-cases.json`)."""

    def __init__(self, missing: str, reason: str = "topk_k_missing", value=None):
        super().__init__("sae_config_incomplete", f"the SAE config cannot be encoded: {reason} ({missing})",
                         missing=missing, reason=reason, value=value)


#: Architectures and activations a community cfg may name for miWorkbench's encoder. miWorkbench's own training
#: names are accepted as well (they reach the export as written).
KNOWN_ARCHITECTURES = ("standard", "standard_saelens", "standard_anthropic", "jumprelu", "topk")
KNOWN_ACTIVATIONS = (None, "relu", "jumprelu", "topk")


def check_encodable(cfg: Optional[CommunityStandardConfig], state_dict: dict) -> None:
    """Refuse what miWorkbench's encoder cannot run, before anything is built (057 review M3)."""
    if cfg is None:
        return
    arch = (cfg.architecture or "standard").lower()
    if arch not in KNOWN_ARCHITECTURES:
        raise SaeConfigIncomplete("architecture", "architecture_unknown", cfg.architecture)
    act = cfg.activation_fn_str
    if act not in KNOWN_ACTIVATIONS:
        raise SaeConfigIncomplete("activation_fn_str", "activation_fn_unknown", act)
    try:
        resolve_loaded_sae_normalization(cfg)
    except ValueError:
        raise SaeConfigIncomplete("normalize_activations", "normalization_unknown", cfg.normalize_activations)
    if resolve_community_architecture(cfg) == "jumprelu" and "activation.log_threshold" not in state_dict:
        raise SaeConfigIncomplete("threshold", "threshold_missing")


def build_loaded_sae(cfg: Optional[CommunityStandardConfig], state_dict: dict, *, device: Optional[str] = "cpu",
                     hidden_dim: Optional[int] = None, latent_dim: Optional[int] = None,
                     architecture: Optional[str] = None, top_k: Optional[int] = None,
                     normalize_activations: Optional[str] = None) -> nn.Module:
    """Build and strictly load an SAE (FR-057.8). Every loader calls this for construction (FTASKS 5.3).

    With a community ``cfg`` the architecture, normalisation and k come from the file. A miWorkbench-native
    checkpoint has no cfg: the caller passes what the SAE's row recorded, ``architecture``, ``top_k`` and
    ``normalize_activations`` (see ``recorded_build_args``). A cfg's own k wins over ``top_k``. TopK with no k from
    either source refuses ``sae_config_incomplete`` rather than taking ``create_sae``'s default 64 (finding N3).
    """
    check_encodable(cfg, state_dict)
    if cfg is not None:
        arch = resolve_community_architecture(cfg)
        normalize = resolve_loaded_sae_normalization(cfg)
    else:
        arch = (architecture or "standard").lower()
        normalize = normalize_activations or resolve_loaded_sae_normalization(None)
    kwargs = {"normalize_activations": normalize}
    if arch in ("topk", "batchtopk"):
        k = (community_top_k(cfg) if cfg is not None else None) or top_k
        if not k:
            raise SaeConfigIncomplete("top_k")
        kwargs["top_k"] = int(k)
    d = int(hidden_dim if hidden_dim is not None else cfg.d_in)
    w = int(latent_dim if latent_dim is not None else cfg.d_sae)
    state_dict = {k.removeprefix("model."): v for k, v in state_dict.items()}
    sae = create_sae(architecture_type=arch, hidden_dim=d, latent_dim=w, **kwargs)
    own = sae.state_dict()
    # The community import adds a zero `decoder.bias` beside `decoder_bias` for every Standard SAE; the Standard SAE
    # has no such parameter (its decoder is bias-free), so a strict load refused every Standard import. Drop it only
    # when it is the zero placeholder: a non-zero one would be a real bias the model cannot hold.
    extra = state_dict.get("decoder.bias")
    if extra is not None and "decoder.bias" not in own and not bool(extra.abs().sum()):
        state_dict.pop("decoder.bias")
    sae.load_state_dict(state_dict, strict=True)
    if device is not None:  # None: the caller places it (steering halves it first, then moves it once)
        sae = sae.to(device)
    return sae.eval()


def _decoder_slot(sae: nn.Module) -> Optional[tuple[nn.Module, str]]:
    """(owner, attribute) of the SAE's own decoder matrix; None when it has none (tied weights)."""
    if isinstance(getattr(sae, "W_dec", None), nn.Parameter):
        return sae, "W_dec"
    decoder = getattr(sae, "decoder", None)
    if isinstance(decoder, nn.Linear):
        return decoder, "weight"
    return None


def decoder_matrix(sae: nn.Module) -> Optional[nn.Parameter]:
    """The SAE's own decoder matrix, or None when it has none of its own (tied weights)."""
    slot = _decoder_slot(sae)
    return getattr(*slot) if slot else None


def place_for_encoding(sae: nn.Module, device) -> nn.Module:
    """Move an SAE that will only ENCODE to ``device``, keeping its decoder matrix on the CPU.

    Feature extraction never decodes. The decoder is as large as the encoder, so moving it
    doubled the SAE's card share for nothing (``base_model_budget.encoding_sae_card_mb``
    is the matching estimate). Numerics are unchanged: every encode tensor stays fp32 on
    the card. A tied SAE has no decoder matrix of its own and moves whole.
    """
    slot = _decoder_slot(sae)
    if slot is None:
        return sae.to(device)
    owner, name = slot
    kept = getattr(owner, name)
    # A stand-in while the rest moves, so the conversion never copies the decoder to the card.
    setattr(owner, name, nn.Parameter(torch.empty(0, dtype=kept.dtype), requires_grad=kept.requires_grad))
    sae = sae.to(device)
    setattr(owner, name, kept)
    return sae


@torch.no_grad()
def encode_codes(sae: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """forward()'s codes for raw input `x`: normalise as trained, then the architecture's own encode."""
    x_n, _ = sae.normalize(x)
    z = sae.encode_normalised(x_n)
    return z[0] if isinstance(z, tuple) else z


def recorded_build_args(sae_record) -> dict:
    """What an SAE row recorded about its construction, for a checkpoint with no cfg.json (FR-057.8).

    ``architecture`` from the row; ``top_k`` and ``normalize_activations`` from the training hyperparameters the
    import stored in ``sae_metadata``. A TopK training that set only ``top_k_sparsity`` (a percentage of the width)
    built its k the way ``create_sae`` converts it, so the same conversion recovers it."""
    hp = ((getattr(sae_record, "sae_metadata", None) or {}).get("training_hyperparameters") or {})
    k = hp.get("top_k")
    width = getattr(sae_record, "n_features", None) or hp.get("latent_dim")
    if k is None and hp.get("top_k_sparsity") is not None and width:
        k = max(1, int((float(hp["top_k_sparsity"]) / 100.0) * int(width)))
    return {"architecture": getattr(sae_record, "architecture", None) or hp.get("architecture_type"),
            "top_k": int(k) if k else None,
            "normalize_activations": hp.get("normalize_activations")}
