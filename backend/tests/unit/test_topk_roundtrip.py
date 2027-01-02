"""FR-057.8 / FR-057.9 (findings N3, F-04): a TopK SAE exported in the community format states how it
encodes and reloads strictly.

Before 057 the export wrote ``apply_b_dec_to_input: false`` (the SAE subtracts ``b_pre``), wrote no k,
and a strict reload raised ``RuntimeError`` because the import mapped ``b_dec`` to the Standard keys.
Phase B (5.0) adds the loader spies of this file.
"""

from __future__ import annotations

import types

import pytest
import torch

from src.ml import sparse_autoencoder as sae_module
from src.ml.community_format import (
    CommunityStandardConfig,
    load_sae_community_format,
    save_sae_community_format,
)
from src.ml.sparse_autoencoder import create_sae
from src.services.sae_loading import SaeConfigIncomplete, build_loaded_sae, encode_codes

D, W, K = 8, 16, 3


def _tiny_topk():
    torch.manual_seed(0)
    sae = create_sae("topk", hidden_dim=D, latent_dim=W, top_k=K)
    with torch.no_grad():
        sae.b_pre.copy_(torch.randn(D) * 0.3)
        sae.encoder.bias.copy_(torch.randn(W) * 0.1)
    return sae.eval()


def _export(tmp_path):
    sae = _tiny_topk()
    cfg = CommunityStandardConfig.from_training_hyperparams(
        {"architecture_type": "topk", "hidden_dim": D, "latent_dim": W, "top_k": K,
         "normalize_activations": "constant_norm_rescale"},
        model_name="tiny", layer=0, training_id="train_tiny",
    )
    save_sae_community_format(sae, cfg, tmp_path)
    return sae, tmp_path


def test_topk_export_states_its_encode(tmp_path):
    _, out = _export(tmp_path)
    cfg = CommunityStandardConfig.from_dict(__import__("json").loads((out / "cfg.json").read_text()))
    assert cfg.architecture == "topk"
    assert cfg.activation_fn_str == "topk"
    assert cfg.apply_b_dec_to_input is True
    assert cfg.activation_fn_kwargs == {"k": K}
    assert cfg.normalize_activations == "constant_norm_rescale"


def test_topk_export_reloads_strictly_with_the_same_codes(tmp_path):
    sae, out = _export(tmp_path)
    state, cfg, _ = load_sae_community_format(out)
    again = create_sae("topk", hidden_dim=D, latent_dim=W, top_k=cfg.activation_fn_kwargs["k"])
    again.load_state_dict(state, strict=True)
    again.eval()
    x = torch.randn(5, D)
    with torch.no_grad():
        _, z0, _ = sae(x, return_loss=False)
        _, z1, _ = again(x, return_loss=False)
    assert torch.equal(z0, z1)


# ── Phase B (5.0): every loader builds TopK with the recorded k and loads strictly ──



def _record(out, **over):
    fields = {"id": "sae_tiny", "local_path": str(out), "d_model": D, "n_features": W, "architecture": "topk",
              "layer": 0, "sae_metadata": {}, "hook_type": "hook_resid_post"}
    fields.update(over)
    return types.SimpleNamespace(**fields)


class _Spy:
    """Wraps the real create_sae and records each call's architecture and top_k."""

    def __init__(self):
        self.calls = []
        self._real = sae_module.create_sae

    def __call__(self, *args, **kwargs):
        arch = kwargs.get("architecture_type", args[0] if args else None)
        self.calls.append((arch, kwargs.get("top_k")))
        return self._real(*args, **kwargs)


@pytest.fixture
def spy(monkeypatch):
    s = _Spy()
    # Patch the one module every loader constructs through, and the name sae_loading imported.
    monkeypatch.setattr(sae_module, "create_sae", s)
    import src.services.sae_loading as loading
    monkeypatch.setattr(loading, "create_sae", s)
    return s


def _assert_same_codes(sae, again):
    x = torch.randn(7, D) * 2.0
    torch.testing.assert_close(encode_codes(sae, x), encode_codes(again.float().cpu(), x), atol=0, rtol=0)


def test_circuit_capture_loader_builds_the_recorded_k(tmp_path, spy):
    """N3: `_load_sae_sync` built every TopK with the default k = 64 and loaded with strict=False."""
    from src.services import circuit_capture_service as cc

    sae, out = _export(tmp_path)
    again = cc._load_sae_sync(_record(out), "cpu")  # an absolute local_path resolves to itself
    assert spy.calls == [("topk", K)]
    assert again.k == K
    _assert_same_codes(sae, again)


def test_extraction_loader_builds_the_recorded_k(tmp_path, spy):
    from src.ml.community_format import load_sae_auto_detect
    from src.services.extraction_service import load_external_sae_for_extraction

    sae, out = _export(tmp_path)
    state, cfg, _ = load_sae_auto_detect(out)
    again = load_external_sae_for_extraction(_record(out), state, cfg, "cpu")
    assert spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_steering_loader_builds_the_recorded_k(tmp_path, spy):
    from src.services.steering_service import build_steering_sae

    sae, out = _export(tmp_path)
    again, _cfg, _layer, _d, _w = build_steering_sae(out, layer=0, d_model=D, n_features=W, architecture="topk",
                                             sae_id="sae_tiny")
    assert spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_training_evaluation_loader_builds_the_recorded_k(tmp_path, spy):
    from src.services.training_evaluation import load_exported_sae

    sae, out = _export(tmp_path)
    again = load_exported_sae({"architecture_type": "topk", "top_k": K,
                               "normalize_activations": "constant_norm_rescale"}, out)
    assert spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_a_native_checkpoint_takes_k_from_the_training_hyperparameters(tmp_path, spy):
    """A miWorkbench-native checkpoint has no cfg.json; its k is recorded in the SAE row's training hyperparameters."""
    sae = _tiny_topk()
    again = build_loaded_sae(None, dict(sae.state_dict()), architecture="topk",
                             top_k=K, hidden_dim=D, latent_dim=W)
    assert spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_a_topk_config_without_k_refuses(tmp_path):
    sae, out = _export(tmp_path)
    state, cfg, _ = load_sae_community_format(out)
    cfg.activation_fn_kwargs = None
    cfg.extra_metadata = {}
    with pytest.raises(SaeConfigIncomplete) as err:
        build_loaded_sae(cfg, state)
    assert err.value.code == "sae_config_incomplete"


def test_a_native_topk_without_k_refuses():
    sae = _tiny_topk()
    with pytest.raises(SaeConfigIncomplete):
        build_loaded_sae(None, dict(sae.state_dict()), architecture="topk", hidden_dim=D, latent_dim=W)


def test_the_capture_loader_refuses_a_missing_weight(tmp_path):
    """strict=False left a missing parameter at its random init; the strict load must raise."""
    from safetensors.torch import load_file, save_file

    from src.services import circuit_capture_service as cc

    _, out = _export(tmp_path)
    weights_file = next(out.glob("*.safetensors"))
    weights = load_file(str(weights_file))
    weights.pop("b_enc")
    save_file(weights, str(weights_file))
    with pytest.raises(RuntimeError, match="encoder.bias"):
        cc._load_sae_sync(_record(out), "cpu")


def _native_checkpoint(tmp_path):
    """A miWorkbench-native checkpoint: `checkpoint.safetensors` with `model.*` keys and no cfg.json."""
    from safetensors.torch import save_file

    sae = _tiny_topk()
    save_file({f"model.{k}": v.contiguous() for k, v in sae.state_dict().items()}, str(tmp_path / "checkpoint.safetensors"))
    record = _record(tmp_path, sae_metadata={"training_hyperparameters": {
        "architecture_type": "topk", "top_k": K, "normalize_activations": "constant_norm_rescale"}})
    return sae, record


def test_the_capture_loader_reads_a_native_checkpoints_k_from_its_row(tmp_path, spy):
    """Survivor of the 5.6 sweep: the capture loader dropping the row's recorded build args stayed green."""
    from src.services import circuit_capture_service as cc

    sae, record = _native_checkpoint(tmp_path)
    again = cc._load_sae_sync(record, "cpu")
    assert spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_the_extraction_loader_reads_a_native_checkpoints_k_from_its_row(tmp_path, spy):
    from src.ml.community_format import load_sae_auto_detect
    from src.services.extraction_service import load_external_sae_for_extraction

    sae, record = _native_checkpoint(tmp_path)
    state, cfg, fmt = load_sae_auto_detect(tmp_path)
    assert cfg is None
    again = load_external_sae_for_extraction(record, state, cfg, "cpu")
    assert spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_recorded_build_args_converts_a_sparsity_percentage_like_create_sae():
    from src.services.sae_loading import recorded_build_args

    row = types.SimpleNamespace(architecture="topk", n_features=200,
                                sae_metadata={"training_hyperparameters": {"top_k_sparsity": 5.0}})
    assert recorded_build_args(row) == {"architecture": "topk", "top_k": 10, "normalize_activations": None}


def test_the_steering_builder_forwards_a_native_checkpoints_k(tmp_path, spy):
    from src.services.steering_service import build_steering_sae

    sae, _record_row = _native_checkpoint(tmp_path)
    again, cfg, _layer, _d, _w = build_steering_sae(tmp_path, layer=0, architecture="topk", sae_id="s", top_k=K)
    assert cfg is None and spy.calls == [("topk", K)]
    _assert_same_codes(sae, again)


def test_the_steering_builder_refuses_a_native_topk_with_no_k(tmp_path):
    """Steering's worker arguments carry no k (debt: SaeMeta has no top_k), so a cfg-less TopK refuses there."""
    from src.services.steering_service import build_steering_sae

    _native_checkpoint(tmp_path)
    with pytest.raises(SaeConfigIncomplete):
        build_steering_sae(tmp_path, layer=0, architecture="topk", sae_id="s")
