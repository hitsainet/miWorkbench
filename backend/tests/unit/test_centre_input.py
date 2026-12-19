"""Per-input mean-centring option (feature 057, FR-057.6; finding M3e).

Gao et al. subtract each input's mean over d_model before the unit-norm rescale; miWorkbench did not (per-sample mean
after ``normalize()`` was 0.95). Hyperparameter ``centre_input`` (default false) selects the normalisation
``centred_constant_norm_rescale``; SAEs trained before keep their rule.

Control (FR-057.6 NC): ignore the mode in ``normalize_activations`` (no subtraction); the mean test goes red.
"""
from __future__ import annotations

import pytest
import torch

from src.ml.sparse_autoencoder import TopKSAE, create_sae, normalize_activations

D = 32
CENTRED = "centred_constant_norm_rescale"


def _x(n=8):
    torch.manual_seed(0)
    return torch.randn(n, D) + 3.0  # a large shared offset: the mean the option removes


def test_the_per_sample_mean_is_zero_when_on_and_unchanged_when_off():
    x = _x()
    on, _ = normalize_activations(x, CENTRED, D)
    off, _ = normalize_activations(x, "constant_norm_rescale", D)
    assert on.mean(-1).abs().max().item() < 1e-6
    assert off.mean(-1).abs().min().item() > 0.5  # M3e's number was 0.95
    assert torch.allclose(on.norm(dim=-1), torch.full((x.shape[0],), D ** 0.5), rtol=1e-5)


@pytest.mark.parametrize("arch,extra", [("topk", {"top_k": 4}), ("batchtopk", {"top_k": 4}),
                                        ("standard_saelens", {}), ("jumprelu", {})])
def test_reconstruction_adds_the_mean_back(arch, extra):
    torch.manual_seed(1)
    sae = create_sae(architecture_type=arch, hidden_dim=D, latent_dim=64, normalize_activations=CENTRED, **extra)
    sae.eval()
    x = _x()
    x_n, coeff = sae.normalize(x)
    assert torch.allclose(sae.denormalize(x_n, coeff), x, atol=1e-4)
    with torch.no_grad():
        x_hat, _, losses = sae(x)
    assert torch.isfinite(x_hat).all() and torch.isfinite(losses["loss"]).all()


def test_centre_input_resolves_to_the_centred_normalisation_and_is_recorded():
    from src.core.framework_defaults import resolve_training_defaults

    hp = resolve_training_defaults({"architecture_type": "topk", "hidden_dim": D, "latent_dim": 64, "top_k": 4,
                                    "centre_input": True})
    assert hp["normalize_activations"] == CENTRED and hp["centre_input"] is True
    off = resolve_training_defaults({"architecture_type": "topk", "hidden_dim": D, "latent_dim": 64, "top_k": 4})
    assert off["centre_input"] is False and off.get("normalize_activations") != CENTRED


def test_export_and_reload_keep_the_mode(tmp_path):
    from src.core.framework_defaults import resolve_training_defaults
    from src.ml.community_format import (
        CommunityStandardConfig,
        load_sae_community_format,
        save_sae_community_format,
    )

    hp = resolve_training_defaults({"architecture_type": "topk", "hidden_dim": D, "latent_dim": 64, "top_k": 4,
                                    "centre_input": True})
    torch.manual_seed(2)
    sae = create_sae(architecture_type="topk", hidden_dim=D, latent_dim=64, top_k=4,
                     normalize_activations=hp["normalize_activations"])
    cfg = CommunityStandardConfig.from_training_hyperparams(hp, model_name="tiny", layer=0,
                                                            training_id="train_test0001")
    save_sae_community_format(sae, cfg, tmp_path)
    _, loaded, _ = load_sae_community_format(tmp_path)
    assert loaded.normalize_activations == CENTRED


def test_an_old_checkpoint_keeps_its_old_mode():
    """A loaded config without the new mode (every SAE trained before 057) reads its recorded rule."""
    from types import SimpleNamespace

    from src.ml.sparse_autoencoder import resolve_loaded_sae_normalization

    assert resolve_loaded_sae_normalization(SimpleNamespace(normalize_activations="constant_norm_rescale")) \
        == "constant_norm_rescale"
    assert resolve_loaded_sae_normalization(None) == "constant_norm_rescale"
    assert TopKSAE(hidden_dim=D, latent_dim=64, k=4).normalize_activations == "constant_norm_rescale"
