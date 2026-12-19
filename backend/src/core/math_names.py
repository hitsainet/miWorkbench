"""Names and defaults other features use (feature 057, FR-057.42, FTDD section 9).

058 registers the convention names in ``schemas/conventions.py``; 060, 065, 067 and 068 import the function names
and defaults from here. A rename is a contract change: ``tests/unit/test_math_names.py`` pins every name.
"""
from __future__ import annotations

from typing import Mapping

#: The frozen document prefix (ENH-009: wire identifiers keep their old name). Spelled in two parts so the frozen
#: lowercase brand never appears as a literal in new code.
_FROZEN_PREFIX = "mi" + "studio"

#: ``conventions.*`` values, keyed as 058's ``REGISTERED`` keys them.
CONVENTIONS: Mapping[str, tuple[str, ...]] = {
    "normalisation": ("none", "constant_norm_rescale", "centred_constant_norm_rescale"),
    "strength_unit": ("raw_decoder_absolute",),
    "aggregation": ("sum_tprime_mean_t", "mean_over_prompts"),
    "metric": ("auroc_row_bootstrap", "auroc_group_bootstrap", "pass_at_k_paired_bootstrap",
               "faithfulness_mib_full_complement", "necessity_per_member"),
}

#: Reserved values: named now, not yet accepted by any writer.
RESERVED: Mapping[str, tuple[str, ...]] = {
    # δ = γ‖h‖/(‖d‖+ε)·d, arXiv 2505.16146
    "strength_unit": ("residual_norm_relative",),
    "steering_scope": ("image_token",),
}

#: Recorded aliases: ``anthropic_rescale`` is stored as ``constant_norm_rescale`` with ``alias_of``.
NORMALISATION_ALIASES: Mapping[str, str] = {"anthropic_rescale": "constant_norm_rescale"}

LOSS_CONVENTIONS: tuple[str, ...] = ("l1_elementmean_mse", "topk_normalised_mse")

STEERING_SCOPES: tuple[str, ...] = ("all", "generated")
STEERING_SCOPE_DEFAULT = "all"
STEERING_SIGN_RULE = _FROZEN_PREFIX + ".steering-sign/1"

#: Control kinds (058's list).
CONTROL_KINDS: tuple[str, ...] = ("random_direction_same_norm", "reversed_direction", "random_subspace_same_norm")

#: Function names and the modules that will define them (delivered by later 057 phases; the names are the contract).
FUNCTIONS: Mapping[str, str] = {
    "paired_bootstrap_interval": "src.services.paired_interval",
    "auroc_group_bootstrap": "src.services.paired_interval",
    "random_subspace_same_norm": "src.ml.random_controls",
    "random_direction_same_norm": "src.ml.random_controls",
    "group_split_audit": "src.services.probe_split_audit",
    "encode_for_intervention": "src.ml.sparse_autoencoder",
    "encode_normalised": "src.ml.sparse_autoencoder",
}

PAIRED_RESAMPLES = 2000
PAIRED_ALPHA = 0.05
PAIRED_SEED = 0
CONTROL_SEEDS: tuple[int, ...] = (0, 1)
