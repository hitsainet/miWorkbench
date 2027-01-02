"""BatchTopK SAE training architecture (Bussmann, Leask, Nanda 2024, arXiv:2412.06410).

Parity is against a FAITHFUL COPY of the reference implementation's rules
(saprmarks/dictionary_learning, dictionary_learning/trainers/batch_top_k.py:
BatchTopKSAE.encode with use_threshold False/True, BatchTopKTrainer.update_threshold),
kept verbatim below in `_ref_*` so a drift in ``src/ml/batchtopk.py`` shows as a red.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.ml.batchtopk import batch_topk_select, threshold_encode, update_threshold
from src.ml.sparse_autoencoder import BatchTopKSAE, JumpReLUSAE, TopKSAE, create_sae

SRC = Path(__file__).resolve().parents[2] / "src"


# ---- faithful copy of the reference rules -------------------------------------------------

def _ref_encode(post_relu_feat_acts_BF: torch.Tensor, k: int, threshold: float, use_threshold: bool):
    if use_threshold:
        return post_relu_feat_acts_BF * (post_relu_feat_acts_BF > threshold)
    flattened_acts = post_relu_feat_acts_BF.flatten()
    post_topk = flattened_acts.topk(k * post_relu_feat_acts_BF.size(0), sorted=False, dim=-1)
    return (
        torch.zeros_like(post_relu_feat_acts_BF.flatten())
        .scatter_(-1, post_topk.indices, post_topk.values)
        .reshape(post_relu_feat_acts_BF.shape)
    )


def _ref_update_threshold(threshold: float, f: torch.Tensor, beta: float) -> float:
    active = f[f > 0]
    min_activation = 0.0 if active.size(0) == 0 else active.min().detach().to(dtype=torch.float32)
    if threshold < 0:
        return float(min_activation)
    return float(beta * threshold + (1 - beta) * min_activation)


# ---- parity ---------------------------------------------------------------------------------

class TestParityWithTheReference:
    def test_training_selection_matches(self):
        g = torch.Generator().manual_seed(0)
        z = F.relu(torch.randn(16, 96, generator=g))
        for k in (1, 4, 13):
            assert torch.equal(batch_topk_select(z, k), _ref_encode(z, k, -1.0, use_threshold=False))
            assert int((batch_topk_select(z, k) > 0).sum()) == k * 16

    def test_inference_threshold_matches(self):
        g = torch.Generator().manual_seed(1)
        z = F.relu(torch.randn(16, 96, generator=g))
        for thr in (0.0, 0.3, 1.1):
            assert torch.equal(threshold_encode(z, thr), _ref_encode(z, 4, thr, use_threshold=True))

    def test_threshold_ema_matches(self):
        g = torch.Generator().manual_seed(2)
        ours = ref = -1.0
        for _ in range(20):
            f = batch_topk_select(F.relu(torch.randn(8, 64, generator=g)), 3)
            ours = update_threshold(ours, f, 0.9)
            ref = _ref_update_threshold(ref, f, 0.9)
            assert ours == pytest.approx(ref, rel=1e-6)
        assert update_threshold(0.5, torch.zeros(4, 8), 0.9) == pytest.approx(0.45)

    def test_the_sae_encodes_with_the_reference_rule_in_each_mode(self):
        torch.manual_seed(3)
        sae = BatchTopKSAE(hidden_dim=12, latent_dim=48, k=3, normalize_activations="none")
        x = torch.randn(10, 12)
        z = F.relu(sae.encoder(x))
        sae.train()
        assert torch.equal(sae.encode(x), _ref_encode(z, 3, -1.0, use_threshold=False))
        sae.eval()
        sae.topk_threshold.fill_(0.2)
        assert torch.equal(sae.encode(x), _ref_encode(z, 3, 0.2, use_threshold=True))
        # Per token at inference: a token's code does not depend on its batch (matmul bits may differ by row
        # count, so compare to a tolerance; training-mode batch top-k would change WHICH latents are kept).
        assert torch.allclose(sae.encode(x[:1]), sae.encode(x)[:1], atol=1e-6)

    def test_forward_tracks_the_threshold_only_after_the_start_step(self):
        torch.manual_seed(4)
        sae = BatchTopKSAE(hidden_dim=8, latent_dim=32, k=2, normalize_activations="none",
                           threshold_beta=0.5, threshold_start_step=2)
        sae.train()
        x = torch.randn(6, 8)
        sae(x)
        sae(x)
        assert float(sae.topk_threshold) == -1.0
        _, z, _ = sae(x)
        assert float(sae.topk_threshold) == pytest.approx(float(z.detach()[z.detach() > 0].min()))
        with torch.no_grad():
            sae(x)  # an evaluation forward under no_grad does not move it
        assert int(sae.threshold_steps) == 3


class TestDecoderHandling:
    def test_parallel_gradient_is_removed(self):
        torch.manual_seed(5)
        sae = BatchTopKSAE(hidden_dim=8, latent_dim=16, k=2, normalize_activations="none")
        sae.decoder.weight.grad = torch.randn_like(sae.decoder.weight)
        sae.remove_parallel_decoder_grad()
        w = F.normalize(sae.decoder.weight, dim=0)
        assert (sae.decoder.weight.grad * w).sum(dim=0).abs().max() < 1e-5


class TestFactoryAndRegistry:
    def test_create_sae_builds_batchtopk(self):
        sae = create_sae("batchtopk", hidden_dim=8, latent_dim=32, top_k=5,
                         threshold_beta=0.9, threshold_start_step=7)
        assert type(sae) is BatchTopKSAE and isinstance(sae, TopKSAE)
        assert (sae.k, sae.threshold_beta, sae.threshold_start_step) == (5, 0.9, 7)
        assert type(create_sae("topk", hidden_dim=8, latent_dim=32, top_k=5,
                               threshold_beta=0.9)) is TopKSAE

    def test_framework_defaults_and_schema(self):
        from src.core.framework_defaults import get_framework_defaults
        from src.schemas.training import SAEArchitectureType, TrainingHyperparameters

        fw = get_framework_defaults("batchtopk")
        assert fw["sparsity_type"] == "topk" and fw["default_top_k"] == 64
        assert fw["normalize_decoder"] is True
        assert SAEArchitectureType("batchtopk") is SAEArchitectureType.BATCHTOPK
        assert "threshold_beta" in TrainingHyperparameters.model_fields

    def test_finalize_maps_the_checkpoint_class(self):
        from src.services.training_finalize_service import _CLASS_TO_ARCHITECTURE

        assert _CLASS_TO_ARCHITECTURE["BatchTopKSAE"] == "batchtopk"

    def test_training_worker_wires_batchtopk(self):
        """The worker must pass BatchTopK's knobs to create_sae and strip the decoder's parallel gradient on BOTH
        the mixed-precision and the CPU branch."""
        tree = ast.parse((SRC / "workers" / "training_tasks.py").read_text())
        create_kwargs = [
            {kw.arg for kw in node.keywords}
            for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "create_sae"
        ]
        assert any({"threshold_beta", "threshold_start_step"} <= kws for kws in create_kwargs)
        calls = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "remove_parallel_decoder_grad"
        ]
        assert len(calls) == 2


# ---- export ---------------------------------------------------------------------------------

class TestExportIsSAELensJumpReLU:
    def test_config_and_weights(self):
        from src.ml.community_format import (
            CommunityStandardConfig,
            convert_community_to_miworkbench_weights,
            convert_miworkbench_to_community_weights,
        )

        torch.manual_seed(6)
        sae = BatchTopKSAE(hidden_dim=12, latent_dim=40, k=3, normalize_activations="none")
        sae.b_pre.data = torch.randn(12) * 0.1
        sae.encoder.bias.data = torch.randn(40) * 0.1
        sae.topk_threshold.fill_(0.25)

        cfg = CommunityStandardConfig.from_training_hyperparams(
            {"architecture_type": "batchtopk", "hidden_dim": 12, "latent_dim": 40, "top_k": 3,
             "normalize_activations": "none"},
            model_name="m", layer=0,
        )
        assert cfg.architecture == "jumprelu" and cfg.activation_fn_str == "jumprelu"
        assert cfg.extra_metadata["trained_architecture"] == "batchtopk"

        cw = convert_miworkbench_to_community_weights(sae.state_dict())
        assert torch.equal(cw["threshold"], torch.full((40,), 0.25))

        # Reloaded as a JumpReLU SAE, it encodes exactly as the BatchTopK SAE does at inference.
        jr = JumpReLUSAE(d_model=12, d_sae=40, normalize_activations="none", normalize_decoder=False)
        jr.load_state_dict(convert_community_to_miworkbench_weights(cw), strict=False)
        jr.eval()
        sae.eval()
        x = torch.randn(9, 12)
        assert torch.allclose(jr.encode(x), sae.encode(x - sae.b_pre), atol=1e-6)


# ---- training smoke ---------------------------------------------------------------------------

class TestTrainingSmoke:
    def test_inference_l0_is_about_k(self):
        torch.manual_seed(7)
        d, n_true, latent, k = 16, 32, 64, 4
        dirs = F.normalize(torch.randn(n_true, d), dim=1)

        def batch(n=256):
            codes = torch.zeros(n, n_true)
            idx = torch.randint(0, n_true, (n, k))
            codes.scatter_(1, idx, torch.rand(n, k) + 0.5)
            return codes @ dirs

        sae = create_sae("batchtopk", hidden_dim=d, latent_dim=latent, top_k=k,
                         normalize_activations="none", threshold_beta=0.99, threshold_start_step=50)
        opt = torch.optim.Adam(sae.parameters(), lr=3e-3)
        sae.train()
        for _ in range(600):
            _, _, losses = sae(batch())
            opt.zero_grad()
            losses["loss"].backward()
            sae.remove_parallel_decoder_grad()
            opt.step()
            with torch.no_grad():
                sae.decoder.weight.data = F.normalize(sae.decoder.weight.data, dim=0)
        assert float(sae.topk_threshold) > 0
        sae.eval()
        with torch.no_grad():
            x = batch(2048)
            _, z, _ = sae(x, return_loss=False)
            l0 = (z > 0).float().sum(dim=-1).mean().item()
            fvu = ((sae(x, return_loss=False)[0] - x).pow(2).sum() / (x - x.mean(0)).pow(2).sum()).item()
        assert abs(l0 - k) / k < 0.35, l0
        assert fvu < 0.5, fvu


# ---- extraction keeps the learned threshold (review 2026-12-14) ----------------------------

class TestExtractionKeepsTheLearnedThreshold:
    """A BatchTopK SAE loads in extraction as JumpReLU. Its pass rate is ~k/d_sae by design
    (k=32 at 32k latents is 0.098%), below extraction's 0.1% rescale trigger, which would
    replace the learned global threshold with per-feature 0.5*max z."""

    def _saved_and_loaded(self, tmp_path, hp):
        from src.ml.community_format import load_sae_auto_detect
        from src.services.checkpoint_service import CheckpointService

        torch.manual_seed(1)
        sae = create_sae("batchtopk", hidden_dim=12, latent_dim=40, top_k=3)
        sae.b_pre.data = torch.randn(12) * 0.3
        sae.encoder.bias.data = torch.randn(40) * 0.1
        sae.topk_threshold.fill_(0.2)
        sae.eval()
        written = CheckpointService.save_multilayer_community_checkpoint(
            models={(0, "residual"): sae}, base_output_dir=str(tmp_path), model_name="m",
            layer_hook_combinations=[(0, "residual")], hyperparams=hp,
        )
        sd, cfg, _ = load_sae_auto_detect(next(iter(written.values())), device="cpu")
        return sae, sd, cfg

    def test_round_trip_through_the_extraction_loader_is_exact(self, tmp_path):
        from src.ml.batchtopk import trained_as_batchtopk
        from src.ml.sparse_autoencoder import resolve_loaded_sae_normalization

        hp = {"architecture_type": "batchtopk", "hidden_dim": 12, "latent_dim": 40, "top_k": 3}
        sae, sd, cfg = self._saved_and_loaded(tmp_path, hp)
        assert cfg.architecture == "jumprelu" and trained_as_batchtopk(cfg)
        # The run's effective knobs are recorded even when the user left them unset.
        assert cfg.extra_metadata["threshold_beta"] == 0.999
        assert cfg.extra_metadata["threshold_start_step"] == 1000
        jr = create_sae(architecture_type=cfg.architecture, hidden_dim=12, latent_dim=40, l1_alpha=0.001,
                        initial_threshold=None, normalize_activations=resolve_loaded_sae_normalization(cfg))
        jr.load_state_dict(sd)  # strict
        jr.eval()
        x = torch.randn(50, 12) * 3
        with torch.no_grad():
            assert torch.equal(sae(x, return_loss=False)[1], jr(x, return_loss=False)[1])

    def test_plain_jumprelu_is_not_exempt(self):
        from src.ml.batchtopk import trained_as_batchtopk
        from src.ml.community_format import CommunityStandardConfig

        cfg = CommunityStandardConfig.from_training_hyperparams(
            {"architecture_type": "jumprelu", "hidden_dim": 12, "latent_dim": 40}, model_name="m", layer=0)
        assert not trained_as_batchtopk(cfg)
        assert not trained_as_batchtopk(None)

    def test_extraction_rescale_is_gated_on_the_exemption(self):
        """The `pass_rate < 0.001` rescale branch must also require the SAE NOT be BatchTopK, and the
        exemption must be computed from the loaded config by `learned_threshold_reason` (which covers BatchTopK)."""
        import inspect
        import textwrap

        from src.services import extraction_service

        tree = ast.parse(textwrap.dedent(inspect.getsource(extraction_service.ExtractionService)))
        gates = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.If) and "pass_rate < 0.001" in ast.unparse(n.test)
        ]
        assert len(gates) == 1
        assert ast.unparse(gates[0].test) == "pass_rate < 0.001 and (not learned_threshold)"
        assigns = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "learned_threshold" for t in n.targets)
        ]
        assert [ast.unparse(a.value) for a in assigns] == ["learned_threshold_reason(sae_config)"]
        assert extraction_service.learned_threshold_reason(
            type("C", (), {"extra_metadata": {"trained_architecture": "batchtopk"}})()
        ) == "batchtopk_learned_threshold"
