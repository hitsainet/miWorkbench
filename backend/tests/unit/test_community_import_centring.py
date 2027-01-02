"""057 review H2: a community file written by miWorkbench is centred whatever its flag says.

Before 057 every export wrote `apply_b_dec_to_input: false` while the SAE subtracted b_dec; the HF-upload path wrote
`mistudio_training_id: null`. The import fold must key on the PRESENCE of the training-id key (X117) (`to_dict` always
writes `mistudio_training_id`, even null), or such a file is folded and b_dec is subtracted twice.
"""
import json
from pathlib import Path

import torch

from src.ml.community_format import (
    CommunityStandardConfig,
    fold_uncentred_encoder,
    load_sae_community_format,
    save_sae_community_format,
)
from src.ml.sparse_autoencoder import create_sae
from src.services.sae_loading import build_loaded_sae, encode_codes


def test_a_pre057_upload_export_reimports_with_the_same_codes(tmp_path: Path):
    torch.manual_seed(0)
    sae = create_sae("standard", hidden_dim=8, latent_dim=16, normalize_activations="none")
    with torch.no_grad():
        for p in sae.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    cfg = CommunityStandardConfig.from_training_hyperparams(
        {"architecture_type": "standard", "hidden_dim": 8, "latent_dim": 16, "normalize_activations": "none"},
        model_name="m", layer=3)
    cfg.apply_b_dec_to_input = False  # what the pre-057 upload path wrote
    cfg.mistudio_encode_rule = None
    cfg.activation_basis = None
    save_sae_community_format(sae, cfg, tmp_path)
    written = json.loads((tmp_path / "cfg.json").read_text())
    assert "mi" + "studio_training_id" in written and written["mi" + "studio_training_id"] is None
    state, loaded, _ = load_sae_community_format(tmp_path)
    again = build_loaded_sae(loaded, state)
    x = torch.randn(5, 8)
    assert torch.allclose(encode_codes(sae, x), encode_codes(again, x), atol=1e-6)


def test_a_third_party_uncentred_file_is_folded():
    w = {"W_enc": torch.ones(2, 3), "b_enc": torch.zeros(3), "b_dec": torch.tensor([1.0, 2.0])}
    assert fold_uncentred_encoder({"apply_b_dec_to_input": False}, w)
    assert torch.equal(w["b_enc"], torch.tensor([3.0, 3.0, 3.0]))


def test_the_training_id_key_null_means_no_fold():
    w = {"W_enc": torch.ones(2, 3), "b_enc": torch.zeros(3), "b_dec": torch.tensor([1.0, 2.0])}
    assert not fold_uncentred_encoder({"apply_b_dec_to_input": False, "mi" + "studio_training_id": None}, w)
    assert torch.equal(w["b_enc"], torch.zeros(3))


def test_another_miworkbench_key_alone_does_not_count():
    """X117: only the training-id key marks a miWorkbench file; a checkpoint step alone is folded like a third party's."""
    w = {"W_enc": torch.ones(2, 3), "b_enc": torch.zeros(3), "b_dec": torch.tensor([1.0, 2.0])}
    assert fold_uncentred_encoder({"apply_b_dec_to_input": False, "mi" + "studio_checkpoint_step": 5}, w)
