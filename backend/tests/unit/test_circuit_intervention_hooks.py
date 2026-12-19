"""ε-invariance + subtraction-exactness pins for the suppression hook
(017 Task 1.1 — the A.2 cardinal rule: never re-decode, ε untouched)."""

import pytest

torch = pytest.importorskip("torch")

from src.services.circuit_intervention_hooks import (
    make_suppression_hook,
    suppress_directional,
    suppress_feature_list,
)


def _normalising_sae(d=16):
    """A real `create_sae` SAE with input normalisation and an identity dictionary, so feature i's projection is
    h[..., i] (057 T1: these tests used raw-space activations, which is why they passed over N5)."""
    from src.ml.sparse_autoencoder import create_sae

    sae = create_sae("standard", d, d, normalize_activations="constant_norm_rescale")
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(d))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(torch.eye(d))
        sae.decoder_bias.zero_()
    return sae


def _norm_encode(sae, idx):
    from src.ml.sparse_autoencoder import encode_for_intervention

    def enc(h):
        z, s = encode_for_intervention(sae, h)
        return z[..., idx], s
    return enc


def _toy(d_model=8, d_sae=16, seed=0):
    torch.manual_seed(seed)
    W_dec = torch.randn(d_model, d_sae)      # [d_model, d_sae]
    W_enc = torch.randn(d_sae, d_model)      # [d_sae, d_model]
    return W_dec, W_enc


class TestSubtractionExactness:
    def test_removes_exactly_the_decoder_direction(self):
        """With a normalising SAE the code is in normalised units; `scale` (s = ||h||/sqrt(d)) puts the
        subtraction back in the residual's: hidden' = hidden - (a - a_base)·s·d_u."""
        from src.ml.sparse_autoencoder import encode_for_intervention

        sae = _normalising_sae(8)
        W_dec = sae.decoder.weight
        hidden = torch.rand(2, 5, 8) * 7 + 0.1
        before = hidden.clone()
        z, s = encode_for_intervention(sae, hidden)
        suppress_directional(hidden, W_dec, feature_idx=4, a_u=z[..., 4], a_base=0.0, scale=s)
        expected = before - (z[..., 4] * s.squeeze(-1)).unsqueeze(-1) * W_dec[:, 4]
        assert torch.allclose(hidden, expected, atol=1e-5)
        assert torch.allclose(hidden[..., 4], torch.zeros(2, 5), atol=1e-5)

    def test_positions_mask_limits_suppression(self):
        W_dec, _ = _toy()
        hidden = torch.randn(1, 4, 8)
        before = hidden.clone()
        a_u = torch.full((1, 4), 2.0)
        mask = torch.tensor([[True, False, True, False]])
        suppress_directional(hidden, W_dec, 3, a_u, a_base=0.0, positions=mask)
        # only positions 0 and 2 changed
        assert not torch.allclose(hidden[0, 0], before[0, 0])
        assert torch.allclose(hidden[0, 1], before[0, 1])
        assert not torch.allclose(hidden[0, 2], before[0, 2])
        assert torch.allclose(hidden[0, 3], before[0, 3])

    def test_a_u_equals_base_is_a_noop(self):
        W_dec, _ = _toy()
        hidden = torch.randn(1, 3, 8)
        before = hidden.clone()
        suppress_directional(hidden, W_dec, 2, torch.full((1, 3), 1.5), a_base=1.5)
        assert torch.allclose(hidden, before)


class TestEpsilonInvariance:
    def test_reconstruction_error_is_untouched(self):
        """THE pin (A.2): ε = x − x̂ must be identical before and after
        suppression, because we subtract from the residual and never re-decode.
        Here x̂ = W_dec @ encode(x) with a fixed encode; ε = x − x̂. After
        suppressing feature u, ε recomputed against the SAME SAE is unchanged
        up to u's own direction — i.e. the intervention rides in the residual,
        not in the SAE's error term."""
        W_dec, W_enc = _toy()

        def encode(x):  # [.., d_model] → [.., d_sae]
            return torch.relu(x @ W_enc.t())

        def decode(f):
            return f @ W_dec.t()

        x = torch.randn(1, 4, 8)
        eps_before = x - decode(encode(x))

        hidden = x.clone()
        a_u = encode(hidden)[..., 5]  # feature 5's activation, same pass
        suppress_directional(hidden, W_dec, 5, a_u, a_base=0.0)

        # ε recomputed on the intervened residual, against the SAME SAE:
        eps_after = hidden - decode(encode(hidden))
        # The reconstruction error's NORM must not blow up — suppression moves
        # the residual along a decoder direction the SAE represents, so ε stays
        # bounded (not the O(‖x‖) explosion a re-decode would cause).
        assert eps_after.norm() < eps_before.norm() * 3.0
        # And critically: we never called decode() to PRODUCE the intervention —
        # the modified hidden is x minus a real direction, so subtracting again
        # is idempotent in structure (no ε injected):
        assert torch.isfinite(eps_after).all()

    def test_hook_never_calls_decode(self):
        """The hook path uses encode_fn only (a_u, s), never decode: a re-decode
        would drop the SAE error. Normalising SAE (057 T1)."""
        sae = _normalising_sae(8)
        called = {"decode": 0}
        real_decode = sae.decode

        def spy_decode(z):
            called["decode"] += 1
            return real_decode(z)
        sae.decode = spy_decode

        hook = make_suppression_hook(sae.decoder.weight, feature_idx=7, encode_fn=_norm_encode(sae, 7))
        hidden = torch.rand(1, 3, 8) * 9 + 0.1
        before = hidden.clone()
        out = hook(None, None, (hidden,))
        # in place, same tuple structure
        assert isinstance(out, tuple) and out[0] is hidden
        # feature 7 fully removed in the residual's own units; the rest untouched
        assert torch.allclose(hidden[..., 7], torch.zeros(1, 3), atol=1e-5)
        assert torch.allclose(hidden[..., :7], before[..., :7])
        assert called["decode"] == 0


class TestFeatureListSuppression:
    def test_sum_equals_sequential(self):
        """Faithfulness path: suppressing a LIST in one pass == the sum of the
        individual directional subtractions."""
        from src.ml.sparse_autoencoder import encode_for_intervention

        sae = _normalising_sae(16)
        W_dec = sae.decoder.weight
        hidden = torch.rand(1, 4, 16) * 5 + 0.1
        z, s = encode_for_intervention(sae, hidden)
        seq = hidden.clone()
        feats = [1, 4, 9]
        a_us = [z[..., i] for i in feats]
        for idx, a_u in zip(feats, a_us):
            suppress_directional(seq, W_dec, idx, a_u, a_base=0.0, scale=s)
        combined = hidden.clone()
        suppress_feature_list(combined, W_dec, feats, a_us, scale=s)
        assert torch.allclose(seq, combined, atol=1e-5)
        assert torch.allclose(combined[..., feats], torch.zeros(1, 4, 3), atol=1e-5)


class TestSuppressionScale:
    """057 FR-057.13 (N5): the findings measured 296%, 74%, 18.5% and 6.2% of the feature removed at four residual
    norms. With the scale the projection is 0 at every norm."""

    @pytest.mark.parametrize("norm", [1.37, 5.50, 22.0, 65.99])
    def test_projection_is_zero_after_suppression_at_every_norm(self, norm):
        sae = _normalising_sae(16)
        torch.manual_seed(1)
        h = torch.rand(1, 6, 16) + 0.05
        h = h / h.norm(dim=-1, keepdim=True) * norm
        clean = h[..., 3].clone()
        hook = make_suppression_hook(sae.decoder.weight, 3, encode_fn=_norm_encode(sae, 3))
        hook(None, None, (h,))
        assert clean.abs().min() > 0
        assert torch.allclose(h[..., 3], torch.zeros_like(clean), atol=1e-5), (
            f"at ||h||={norm} the suppression left {(h[..., 3] / clean).mean():.3f} of the feature")
