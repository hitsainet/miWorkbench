"""Feature extraction keeps only an SAE's encoder on its card, and its estimate says so (operator 2026-12-20).

A 131k-latent, 4096-wide SAE beside an 8B bf16 model asked for 24,524 MB: the estimate counted the decoder,
which extraction never uses, and the worker moved it to the card anyway (with a second copy, the file's
tensors read onto the card and kept for the whole job). Real modules and real shapes here, no stubs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from src.services import extraction_service
from src.services.base_model_budget import SAE_WORKING_RESERVE_MB, base_model_mb, encoding_sae_card_mb
from src.services.sae_loading import decoder_matrix, place_for_encoding
from src.ml.sparse_autoencoder import create_sae

MiB = 1024 * 1024


def test_the_estimate_counts_the_encoder_not_the_decoder():
    # The Llama-3.1-8B L19 SAE (d_model 4096, 131072 latents) beside its 8,030,261,248-parameter FP16 model.
    model = base_model_mb(8_030_261_248, "FP16")
    sae = encoding_sae_card_mb(4096, 131072)
    assert sae == pytest.approx((4096 * 131072 + 4096 + 2 * 131072) * 4 / MiB + SAE_WORKING_RESERVE_MB)
    assert model + sae < 23_626, "the extraction no longer fits the 3090's free memory it was refused on"


@pytest.mark.parametrize("arch", ["standard", "jumprelu", "topk"])
def test_the_built_sae_keeps_its_decoder_off_the_encode_device(arch):
    """The real build path: every parameter but the decoder matrix goes to the device it is given."""
    extra = {"top_k": 4} if arch == "topk" else {}
    sae = create_sae(architecture_type=arch, hidden_dim=8, latent_dim=32, **extra)
    record = SimpleNamespace(id="sae_x", d_model=8, n_features=32, architecture=arch,
                             sae_metadata={"training_hyperparameters": extra})
    target = torch.device("meta")  # a device other than the CPU, without a card
    built = extraction_service.load_external_sae_for_extraction(record, sae.state_dict(), None, target)
    dec = decoder_matrix(built)
    assert dec is not None and dec.device.type == "cpu", "the decoder was moved to the encode device"
    others = [(n, p.device.type) for n, p in built.named_parameters() if p is not dec]
    assert others and all(d == "meta" for _, d in others), others


def test_encoding_is_unchanged_with_the_decoder_left_behind():
    torch.manual_seed(0)
    sae = create_sae(architecture_type="jumprelu", hidden_dim=8, latent_dim=32)
    x = torch.randn(5, 8)
    before = sae.encode(x)
    after = place_for_encoding(sae, "cpu").encode(x)
    assert torch.equal(before, after)


def test_the_placement_size_is_the_encoding_estimate():
    """The wiring: the size the worker is placed with uses the encoder-only figure, on the row's real shape."""
    from src.models.external_sae import ExternalSAE
    from src.models.model import Model as ModelRecord

    rows = {
        ExternalSAE: SimpleNamespace(id="sae_1292de78ced3", model_id="m_x", d_model=4096, n_features=131072),
        ModelRecord: SimpleNamespace(id="m_x", params_count=8_030_261_248, quantization="FP16",
                                     architecture_config=None),
    }

    class _Query:
        def __init__(self, model):
            self.row = rows[model]

        def filter(self, *a):
            return self

        def first(self):
            return self.row

    db = SimpleNamespace(query=_Query)
    service = extraction_service.ExtractionService(db)
    required = service._sae_extraction_required_mb("sae_1292de78ced3")
    assert required == pytest.approx(base_model_mb(8_030_261_248, "FP16") + encoding_sae_card_mb(4096, 131072))
    assert required < 23_626
