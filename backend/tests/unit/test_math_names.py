"""Names later features use (feature 057, FR-057.42; FTDD section 9). A rename is a contract change.

Control (057 controls review, Phase A): rename a name in core/math_names.py -> this file red.
"""
from __future__ import annotations

from src.core import math_fixes, math_names as n


def test_convention_names():
    assert n.CONVENTIONS == {
        "normalisation": ("none", "constant_norm_rescale", "centred_constant_norm_rescale"),
        "strength_unit": ("raw_decoder_absolute",),
        "aggregation": ("sum_tprime_mean_t", "mean_over_prompts"),
        "metric": ("auroc_row_bootstrap", "auroc_group_bootstrap", "pass_at_k_paired_bootstrap",
                   "faithfulness_mib_full_complement", "necessity_per_member"),
    }
    assert n.RESERVED == {"strength_unit": ("residual_norm_relative",), "steering_scope": ("image_token",)}
    assert n.NORMALISATION_ALIASES == {"anthropic_rescale": "constant_norm_rescale"}


def test_loss_steering_and_control_names():
    assert n.LOSS_CONVENTIONS == ("l1_elementmean_mse", "topk_normalised_mse")
    assert n.STEERING_SCOPES == ("all", "generated") and n.STEERING_SCOPE_DEFAULT == "all"
    assert n.STEERING_SIGN_RULE == "mi" + "studio.steering-sign/1"
    assert n.CONTROL_KINDS == ("random_direction_same_norm", "reversed_direction", "random_subspace_same_norm")


def test_function_names_and_modules():
    assert n.FUNCTIONS == {
        "paired_bootstrap_interval": "src.services.paired_interval",
        "auroc_group_bootstrap": "src.services.paired_interval",
        "random_subspace_same_norm": "src.ml.random_controls",
        "random_direction_same_norm": "src.ml.random_controls",
        "group_split_audit": "src.services.probe_split_audit",
        "encode_for_intervention": "src.ml.sparse_autoencoder",
        "encode_normalised": "src.ml.sparse_autoencoder",
    }


def test_defaults():
    assert (n.PAIRED_RESAMPLES, n.PAIRED_ALPHA, n.PAIRED_SEED, n.CONTROL_SEEDS) == (2000, 0.05, 0, (0, 1))


def test_the_scope_column_default_is_the_named_default():
    from src.models.circuit import Circuit
    from src.models.cluster_profile import ClusterProfile

    for model in (Circuit, ClusterProfile):
        assert model.__table__.c.steering_scope.server_default.arg == n.STEERING_SCOPE_DEFAULT


def test_the_fix_registry_matches_ftdd_section_3():
    f = math_fixes.FIXES
    assert list(f) == ["057.l1_default", "057.topk_loss", "057.topk_encode", "057.faithfulness",
                       "057.suppression_scale", "057.rung2", "057.steering_sign", "057.steering_range",
                       "057.cluster_alloc", "057.jlens_document", "057.jlens_gate", "057.jlens_control",
                       "057.watchlist_family", "057.probe_groups", "057.template_hash", "057.sensing_missing_max"]
    assert f["057.topk_encode"].kinds == ("activation_extraction", "feature_extraction", "circuit_capture",
                                          "circuit_run", "probe_run", "steering_experiment")
    assert f["057.l1_default"].label == "computed before ENH-018 fix 057.l1_default"
    assert f["057.topk_loss"].rerun.tools == ()
    assert all(fx.applies_to and fx.findings and fx.kinds for fx in f.values())
