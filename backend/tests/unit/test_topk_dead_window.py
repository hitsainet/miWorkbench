"""Dead latents over a window of input vectors, and the ``aux_k`` default (feature 057, FR-057.4 and FR-057.5;
findings M3c, M3d).

M3c: AuxK called a latent dead when it was silent in the CURRENT batch: 30.5 of 512 per batch, while none was silent
over 200 batches. Gao et al. (arXiv 2406.04093) call a latent dead when it has not fired in about 10M tokens. The SAE
now owns a ``DeadWindowTracker`` (buffers saved with its state) counted in input vectors across batches.
M3d: ``aux_k`` was ``2k``; the paper's rule is a power of two near d/2 (512 at d = 768).

Controls (057 FTDD section 12, mutations 4 and 5; FR-057.4 and .5 NCs): AuxK reads ``(z == 0).all(dim=0)`` again
(``test_a_latent_silent_in_one_batch_but_active_within_the_window_is_not_dead`` red); the mask always empty
(``test_a_latent_silent_across_the_window_is_dead`` red); ``aux_k`` back to ``min(k * 2, latent_dim)``
(``test_aux_k_default_*`` red).
"""
from __future__ import annotations

import pytest
import torch

from src.ml.sparse_autoencoder import DeadWindowTracker, TopKSAE, aux_k_default

D, L, K = 16, 32, 2


def _sae(window):
    torch.manual_seed(0)
    sae = TopKSAE(hidden_dim=D, latent_dim=L, k=K)
    sae.dead_tracker.window = window
    sae.train()
    return sae


def _fire_only(sae, latents, n=4):
    """A batch whose TopK codes fire exactly ``latents``: encoder rows are one-hot on inputs we control."""
    with torch.no_grad():
        sae.encoder.weight.zero_()
        sae.encoder.bias.fill_(-1.0)
        sae.b_pre.zero_()
        for i, lat in enumerate(latents):
            sae.encoder.weight[lat, i] = 10.0
    x = torch.zeros(n, D)
    x[:, : len(latents)] = 1.0
    return x


def test_the_tracker_counts_vectors_across_batches():
    t = DeadWindowTracker(latent_dim=4, window=10)
    z = torch.tensor([[1.0, 0, 0, 0], [0, 2.0, 0, 0]])
    t.update(z)
    assert int(t.seen) == 2 and t.last_fired.tolist() == [2, 2, 0, 0]
    assert t.dead_mask().tolist() == [False] * 4  # run shorter than the window: nothing dead
    for _ in range(5):
        t.update(torch.tensor([[1.0, 0, 0, 0], [0, 0, 0, 0]]))
    assert int(t.seen) == 12
    # 1 last fired at vector 2, 2 and 3 never: all silent for >= 10 of the 12 vectors
    assert t.dead_mask().tolist() == [False, True, True, True]


def test_signed_codes_count_as_fired():
    t = DeadWindowTracker(latent_dim=2, window=1)
    t.update(torch.tensor([[-1.0, 0.0]]))
    t.update(torch.tensor([[-1.0, 0.0]]))
    assert t.dead_mask().tolist() == [False, True]


def test_a_latent_silent_in_one_batch_but_active_within_the_window_is_not_dead():
    sae = _sae(window=1_000)
    sae(_fire_only(sae, [0, 1]))       # 0 and 1 fire
    x = _fire_only(sae, [2, 3])        # this batch: 0 and 1 silent, still inside the window
    _, z, out = sae(x)
    assert z[:, 0].eq(0).all() and z[:, 1].eq(0).all()
    assert int(out["aux_eligible"]) == 0
    assert out["aux_loss"].item() == 0.0


def test_a_latent_silent_across_the_window_is_dead():
    sae = _sae(window=8)
    for _ in range(3):  # 12 vectors with only 0 and 1 firing: every other latent passes the window
        _, _, out = sae(_fire_only(sae, [0, 1]))
    assert int(out["aux_eligible"]) == L - 2
    assert sae.dead_tracker.dead_mask()[2:].all()


def test_a_run_shorter_than_the_window_reports_zero_eligible():
    sae = _sae(window=10_000_000)
    torch.manual_seed(3)
    for _ in range(5):
        _, _, out = sae(torch.randn(64, D))
    assert int(out["aux_eligible"]) == 0


def test_eval_does_not_advance_the_window():
    sae = _sae(window=8)
    sae.eval()
    with torch.no_grad():
        sae(torch.randn(16, D))
    assert int(sae.dead_tracker.seen) == 0


def test_the_default_window_is_ten_million_vectors():
    assert TopKSAE(hidden_dim=D, latent_dim=L, k=K).dead_tracker.window == 10_000_000


def test_an_old_checkpoint_without_the_tracker_loads_strictly_as_fired_now():
    """T10: a state dict saved before the tracker existed loads with strict=True, and no latent is called dead."""
    sae = _sae(window=8)
    state = {k: v for k, v in sae.state_dict().items() if not k.startswith("dead_tracker.")}
    fresh = TopKSAE(hidden_dim=D, latent_dim=L, k=K)
    fresh.load_state_dict(state, strict=True)
    assert int(fresh.dead_tracker.seen) == 0 and not fresh.dead_tracker.dead_mask().any()


def test_the_tracker_is_saved_with_the_sae():
    sae = _sae(window=8)
    sae(_fire_only(sae, [0, 1]))
    state = sae.state_dict()
    assert "dead_tracker.last_fired" in state and int(state["dead_tracker.seen"]) == 4


# ── aux_k (FR-057.5) ─────────────────────────────────────────────────────────────────────────────────────────────

def test_aux_k_default_is_a_power_of_two_near_half_d():
    assert aux_k_default(768, 24576) == 512  # the value Gao used
    assert aux_k_default(2304, 65536) == 1024


def test_aux_k_default_is_capped_at_the_latent_count():
    assert aux_k_default(768, 300) == 300


def test_aux_k_default_reaches_the_sae_and_an_explicit_value_wins():
    assert TopKSAE(hidden_dim=768, latent_dim=4096, k=32).aux_k == 512
    assert TopKSAE(hidden_dim=768, latent_dim=4096, k=32, aux_k=256).aux_k == 256


def test_the_training_records_aux_k_and_the_window():
    from src.core.framework_defaults import resolve_training_defaults

    hp = resolve_training_defaults({"architecture_type": "topk", "hidden_dim": 768, "latent_dim": 4096, "top_k": 32})
    assert hp["aux_k"] == 512 and hp["dead_window_tokens"] == 10_000_000
    kept = resolve_training_defaults({"architecture_type": "batchtopk", "hidden_dim": 768, "latent_dim": 4096,
                                      "top_k": 32, "aux_k": 256})
    assert kept["aux_k"] == 256


@pytest.mark.parametrize("arch", ["standard_saelens", "jumprelu"])
def test_non_topk_trainings_get_no_aux_k(arch):
    from src.core.framework_defaults import resolve_training_defaults

    hp = resolve_training_defaults({"architecture_type": arch, "hidden_dim": 64, "latent_dim": 256})
    assert "aux_k" not in hp or hp["aux_k"] is None
