"""
SAE Training Framework Defaults

Per-framework configuration registry based on published papers.
Each framework has its own optimizer settings, loss formulation,
and recommended hyperparameters.

Used by:
- Training loop (optimizer betas, epsilon, sparsity warmup behavior)
- Validation (framework-specific checks)
- Frontend (display names, descriptions, field visibility)
"""

from typing import Dict, Any


# Sparsity type determines how sparsity is enforced:
# - "l1": L1 penalty on activations (standard, anthropic, skip, transcoder)
# - "l0": L0 penalty via STE (jumprelu)
# - "topk": Structural sparsity via TopK selection (topk)

FRAMEWORK_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "standard_saelens": {
        "display_name": "Standard (SAELens)",
        "paper": "Bricken et al. 2023",
        "description": "Standard SAE with L1 sparsity, ReLU activation, constant_norm_rescale normalization.",
        "optimizer_betas": (0.9, 0.999),
        "adam_epsilon": 1e-8,
        "default_l1_alpha": 5e-4,
        "default_learning_rate": 4e-4,
        "normalize_activations": "constant_norm_rescale",
        "normalize_decoder": True,
        "weight_decay": 0.0,
        "sparsity_type": "l1",
        "sparsity_warmup_steps": 5000,
    },
    "standard_anthropic": {
        "display_name": "Standard (Anthropic)",
        "paper": "Templeton et al. 2024",
        "description": "Standard SAE with a per-input rescale to norm sqrt(d_model). L1 coefficient 5/d_model "
                       "(the paper's 5 on the summed error, over the element-mean MSE).",
        "optimizer_betas": (0.9, 0.999),
        "adam_epsilon": 1e-8,
        # No fixed λ: it depends on d_model (057 FR-057.1). `resolve_training_defaults` reads `core/l1_advice`.
        "default_learning_rate": 4e-4,
        "normalize_activations": "anthropic_rescale",
        "normalize_decoder": True,
        "weight_decay": 0.0,
        "sparsity_type": "l1",
        "sparsity_warmup_steps": 5000,
    },
    "jumprelu": {
        "display_name": "JumpReLU (Gemma Scope)",
        "paper": "Rajamanoharan et al. 2024",
        "description": "JumpReLU activation with learnable thresholds and L0 penalty via STE.",
        "optimizer_betas": (0.0, 0.999),
        "adam_epsilon": 1e-8,
        "default_sparsity_coeff": 1e-3,
        "default_learning_rate": 7e-5,
        "normalize_activations": "constant_norm_rescale",
        "normalize_decoder": True,
        "weight_decay": 0.0,
        "sparsity_type": "l0",
        "sparsity_warmup_steps": 10000,
    },
    "topk": {
        "display_name": "TopK (OpenAI)",
        "paper": "Gao et al. 2024",
        "description": "Structural sparsity via TopK selection. No sparsity penalty — uses auxiliary dead feature loss.",
        "optimizer_betas": (0.9, 0.999),
        "adam_epsilon": 6.25e-10,
        "default_learning_rate": 3e-4,
        "default_top_k": 64,
        "default_aux_loss_alpha": 1.0 / 32,
        "normalize_activations": "constant_norm_rescale",
        "normalize_decoder": False,
        "weight_decay": 0.0,
        "sparsity_type": "topk",
        "sparsity_warmup_steps": 0,  # No sparsity penalty to warm up
    },
    "batchtopk": {
        "display_name": "BatchTopK (Bussmann et al.)",
        "paper": "Bussmann, Leask, Nanda 2024",
        "description": "Keeps the top k x batch activations across the whole batch while training; a learned global threshold encodes each token on its own at inference. Exported as JumpReLU with one shared threshold.",
        "optimizer_betas": (0.9, 0.999),
        "adam_epsilon": 6.25e-10,
        "default_learning_rate": 3e-4,
        "default_top_k": 64,
        "default_aux_loss_alpha": 1.0 / 32,
        "default_threshold_beta": 0.999,
        "default_threshold_start_step": 1000,
        "normalize_activations": "constant_norm_rescale",
        "normalize_decoder": True,  # the reference keeps decoder columns unit-norm every step
        "weight_decay": 0.0,
        "sparsity_type": "topk",
        "sparsity_warmup_steps": 0,
    },
    "skip": {
        "display_name": "Skip",
        "paper": "Community variant",
        "description": "Standard SAE with residual skip connection added to decoder output.",
        "optimizer_betas": (0.9, 0.999),
        "adam_epsilon": 1e-8,
        "default_l1_alpha": 5e-4,
        "default_learning_rate": 4e-4,
        "normalize_activations": "constant_norm_rescale",
        "normalize_decoder": True,
        "weight_decay": 0.0,
        "sparsity_type": "l1",
        "sparsity_warmup_steps": 5000,
    },
    "transcoder": {
        "display_name": "Transcoder",
        "paper": "Dunefsky et al. 2024",
        "description": "Predicts MLP output from MLP input. Uses L1 sparsity on latent features.",
        "optimizer_betas": (0.9, 0.999),
        "adam_epsilon": 1e-8,
        "default_l1_alpha": 5e-4,
        "default_learning_rate": 4e-4,
        "normalize_activations": "constant_norm_rescale",
        "normalize_decoder": True,
        "weight_decay": 0.0,
        "sparsity_type": "l1",
        "sparsity_warmup_steps": 5000,
    },
}


def get_framework_defaults(architecture_type: str) -> Dict[str, Any]:
    """
    Get framework defaults for a given architecture type.

    Falls back to standard_saelens for unknown types (including legacy 'standard').
    """
    # Backward compat
    if architecture_type == "standard":
        architecture_type = "standard_saelens"

    return FRAMEWORK_DEFAULTS.get(architecture_type, FRAMEWORK_DEFAULTS["standard_saelens"])


def default_l1_alpha(architecture_type: str, d_model: int, latent_dim: int) -> float:
    """The framework default λ for an L1 architecture: the advice table's (057 FR-057.1, ``core/l1_advice``)."""
    from .l1_advice import advice

    return advice(architecture_type, d_model, latent_dim).default


def resolve_training_defaults(hyperparameters: Dict[str, Any]) -> Dict[str, Any]:
    """A copy of ``hyperparameters`` with the 057 defaults a training RECORDS (FR-057.1, .2, .4, .5, .6).

    Only absent keys are filled; a value the caller stated is kept (057 FTID T11: a stored ``l1_alpha`` of 5.0 is the
    user's choice and gets the validator's warning, not a silent change). Called by the create path, so the row
    stores what the run uses, and by the worker, so a row written before 057 trains with the same rule.

    * ``l1_alpha`` (L1 architectures): the advice table's default for (``hidden_dim``, ``latent_dim``).
    * ``loss_convention``: ``l1_elementmean_mse`` (L1 family) or ``topk_normalised_mse`` (TopK, BatchTopK).
    * ``aux_k`` (TopK, BatchTopK): ``aux_k_default(hidden_dim, latent_dim)``; ``dead_window_tokens``: 10,000,000.
    * ``centre_input`` (default false): true selects the ``centred_constant_norm_rescale`` normalisation.
    """
    from .l1_advice import L1_ARCHITECTURES
    from .math_names import LOSS_CONVENTIONS

    hp = dict(hyperparameters)
    arch = hp.get("architecture_type") or "standard_saelens"
    arch = getattr(arch, "value", arch)
    if arch == "standard":
        arch = "standard_saelens"
    d_model, latent_dim = hp.get("hidden_dim"), hp.get("latent_dim")
    topk = arch in ("topk", "batchtopk")

    if arch in L1_ARCHITECTURES and hp.get("l1_alpha") is None and d_model and latent_dim:
        hp["l1_alpha"] = default_l1_alpha(arch, int(d_model), int(latent_dim))
    if hp.get("loss_convention") is None:
        if arch in L1_ARCHITECTURES:
            hp["loss_convention"] = LOSS_CONVENTIONS[0]
        elif topk:
            hp["loss_convention"] = LOSS_CONVENTIONS[1]
    if topk:
        from ..ml.sparse_autoencoder import DEFAULT_DEAD_WINDOW_TOKENS, aux_k_default

        if hp.get("aux_k") is None and d_model and latent_dim:
            hp["aux_k"] = aux_k_default(int(d_model), int(latent_dim))
        if hp.get("dead_window_tokens") is None:
            hp["dead_window_tokens"] = DEFAULT_DEAD_WINDOW_TOKENS
    hp["centre_input"] = bool(hp.get("centre_input") or False)
    if hp["centre_input"]:
        hp["normalize_activations"] = "centred_constant_norm_rescale"
    return hp
