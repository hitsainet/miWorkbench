"""TopK and BatchTopK losses in one space (feature 057, FR-057.3; findings M3a, M3b).

M3a: the main loss compared the DENORMALISED reconstruction with the raw input, so one direction at norms 8.9 / 89 /
893 cost 1.72 / 171.8 / 17183. M3b: AuxK was already in normalised space, so the main/aux ratio moved with the
activation scale (0.9, 90.7, 9072) and the effective aux weight was (1/32)·D/‖x‖². The main loss is now
``mse(x̂_n, x_n)``, the space of AuxK and of the zero-ablation loss; FVU stays in raw space.

Control (057 FTDD section 12, mutation 3): restore ``F.mse_loss(x_reconstructed, x)``; this module goes red.
"""
from __future__ import annotations

import pytest
import torch

from src.ml.sparse_autoencoder import BatchTopKSAE, TopKSAE

D, L, K = 64, 512, 8


def _sae(cls):
    torch.manual_seed(0)
    sae = cls(hidden_dim=D, latent_dim=L, k=K)
    sae.train()
    return sae


def _direction(n=32):
    torch.manual_seed(1)
    return torch.randn(n, D)


@pytest.mark.parametrize("cls", [TopKSAE, BatchTopKSAE])
def test_one_direction_at_three_norms_costs_the_same_main_loss(cls):
    sae = _sae(cls)
    u = _direction()
    losses = []
    for scale in (1.0, 10.0, 100.0):
        _, _, out = sae(u * scale)
        losses.append(out["loss_reconstruction"].item())
    assert losses[1] == pytest.approx(losses[0], abs=1e-5) and losses[2] == pytest.approx(losses[0], abs=1e-5), losses


@pytest.mark.parametrize("cls", [TopKSAE, BatchTopKSAE])
def test_the_main_over_aux_ratio_does_not_move_with_the_scale(cls):
    sae = _sae(cls)
    # A short window so AuxK has dead latents to train on in one batch.
    sae.dead_tracker.window = 1
    u = _direction()
    ratios = []
    for scale in (1.0, 10.0, 100.0):
        sae.dead_tracker.reset()
        sae(u * scale)  # first pass marks what fired; the second reads a non-empty dead set
        _, _, out = sae(u * scale)
        assert out["aux_loss"].item() > 0
        ratios.append(out["loss_reconstruction"].item() / out["aux_loss"].item())
    assert ratios[1] == pytest.approx(ratios[0], rel=1e-4) and ratios[2] == pytest.approx(ratios[0], rel=1e-4), ratios


def test_the_zero_ablation_loss_is_in_the_main_losss_space():
    sae = _sae(TopKSAE)
    with torch.no_grad():
        sae.decoder.weight.zero_()  # the reconstruction IS b_pre, so the two losses coincide
    _, _, out = sae(_direction() * 37.0)
    assert out["loss_zero"].item() == pytest.approx(out["loss_reconstruction"].item(), rel=1e-6)


def test_fvu_stays_in_raw_space():
    sae = _sae(TopKSAE)
    x = _direction() * 9.0
    x_hat, _, out = sae(x)
    assert torch.allclose(out["fvu"], (x - x_hat).var() / (x.var() + 1e-8), rtol=1e-4)


def test_the_training_records_the_loss_convention_of_its_space():
    from src.core.framework_defaults import resolve_training_defaults

    hp = resolve_training_defaults({"architecture_type": "topk", "hidden_dim": D, "latent_dim": L, "top_k": K})
    assert hp["loss_convention"] == "topk_normalised_mse"
