"""A tiny CPU model, tokenizer and SAE for the 057 steering tests (phase C, FTASKS 8.7, 8.9).

A real `LlamaForCausalLM` (random weights, 2 layers, width 16) behind a character tokenizer, and a `LoadedSAE`
whose decoder columns have chosen norms. `tiny_service` returns a `SteeringService` whose placement and loaders
hand these back, so `generate_comparison`, `generate_strength_sweep` and `generate_combined` run end to end on
the CPU without a database, a GPU or a download.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

D_MODEL = 16
N_LAYERS = 2
N_SAE = 8
VOCAB = 64


def tiny_model():
    from transformers import AutoModelForCausalLM, LlamaConfig

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(LlamaConfig(
        vocab_size=VOCAB, hidden_size=D_MODEL, intermediate_size=32, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256,
        pad_token_id=0, eos_token_id=1, bos_token_id=2))
    model.eval()
    return model


class CharTokenizer:
    """Characters to ids 3..63; no special tokens are added."""

    pad_token_id = 0
    eos_token_id = 1
    model_max_length = 256

    def encode(self, text, add_special_tokens=False):
        return [3 + (ord(c) % (VOCAB - 3)) for c in text]

    def __call__(self, text, return_tensors=None, add_special_tokens=True, truncation=False, max_length=None):
        from transformers import BatchEncoding

        ids = self.encode(text)
        if max_length:
            ids = ids[:max_length]
        return BatchEncoding({"input_ids": torch.tensor([ids], dtype=torch.long),
                              "attention_mask": torch.ones(1, len(ids), dtype=torch.long)})

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97 + (int(i) % 26)) for i in ids if int(i) > 2)


class TinySAE(nn.Module):
    def __init__(self, column_norms: Optional[list[float]] = None, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(D_MODEL, N_SAE, generator=g)
        w = w / w.norm(dim=0, keepdim=True)
        if column_norms is not None:
            w = w * torch.tensor(column_norms, dtype=w.dtype)
        self.decoder = nn.Linear(N_SAE, D_MODEL, bias=False)
        with torch.no_grad():
            self.decoder.weight.copy_(w)


def loaded_sae(layer: int = 1, column_norms=None):
    from src.services.steering_service import LoadedSAE

    return LoadedSAE(model=TinySAE(column_norms), config=None, layer=layer, d_in=D_MODEL, d_sae=N_SAE, device="cpu")


class _Placement:
    uuid = None
    is_shard = False
    all_devices = (torch.device("cpu"),)
    device = torch.device("cpu")

    def gpu_columns(self):
        return {"gpu_uuids": None}


def tiny_service(monkeypatch, *, sae=None, model=None):
    """A SteeringService wired to the tiny model and SAE (placement, loaders, coherence stubbed)."""
    from src.services import steering_service as ss

    svc = ss.SteeringService()
    model = model or tiny_model()
    tok = CharTokenizer()
    sae = sae or loaded_sae()

    async def _load_sae(*a, **k):
        return sae

    async def _load_model(*a, **k):
        return model, tok

    async def _none(*a, **k):
        return None

    monkeypatch.setattr(svc, "place_model", lambda *a, **k: _Placement())
    monkeypatch.setattr(svc, "load_sae", _load_sae)
    monkeypatch.setattr(svc, "load_model", _load_model)
    monkeypatch.setattr(svc, "_calculate_coherence", _none)
    monkeypatch.setattr(svc, "cleanup_gpu", lambda *a, **k: None)
    monkeypatch.setattr(svc, "_ensure_model_on_gpu", lambda *a, **k: None)
    monkeypatch.setattr(ss, "input_device", lambda m: torch.device("cpu"))
    return svc, model, tok, sae


GREEDY = {"max_new_tokens": 4, "temperature": 0.0, "top_p": 1.0, "top_k": 0, "seed": 0}
