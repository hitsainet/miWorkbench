"""The findings' three-layer faithfulness toy (057 FTASKS 6.1; M8a, N4), CPU only.

Residual width D = SAE width, identity dictionaries, so latent i is coordinate i. Layer 0 output carries the upstream
member f3 (no path to the output), 400 heavy non-members and the low-mass driver f450, which layer 1 copies into
f5, the output member read at layer 2. Faithfulness's real `_behavior` and `measure_faithfulness` run on it.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

D = 512
UPSTREAM, DRIVER, OUTPUT = 3, 450, 5
HEAVY = [i for i in range(400) if i not in (UPSTREAM, OUTPUT)]


class _Copy(nn.Module):
    def forward(self, h):
        return h.clone()


class _Drive(nn.Module):
    def forward(self, h):
        out = h.clone()
        out[..., OUTPUT] = out[..., OUTPUT] + torch.relu(h[..., DRIVER])
        return out


class ToyModel(nn.Module):
    def __init__(self, scale: float = 1.0):
        super().__init__()
        v = torch.zeros(D)
        v[HEAVY] = 1.0
        v[UPSTREAM] = 1.0
        v[DRIVER] = 0.5
        self.emb = nn.Embedding(8, D)
        with torch.no_grad():
            self.emb.weight.copy_(v.repeat(8, 1) * scale)
        self.layers_module = nn.ModuleList([_Copy(), _Drive(), _Copy()])

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids=None, attention_mask=None):
        h = self.emb(input_ids)
        for layer in self.layers_module:
            h = layer(h)
        return h


class ToyReader:
    """Captured mass: heavy features and f3 100 each, the driver 5 (rank > 256)."""

    def __init__(self, mass):
        self._mass = mass

    def feature_activation_mass(self):
        return dict(self._mass)

    def feature_events(self, f):
        return np.zeros(0, dtype=[("doc_id", "u4"), ("token_pos", "u2"), ("act", "f4")])


def identity_sae(normalize: str = "none"):
    from src.ml.sparse_autoencoder import create_sae

    sae = create_sae("standard", D, D, normalize_activations=normalize)
    with torch.no_grad():
        sae.encoder.weight.copy_(torch.eye(D))
        sae.encoder.bias.zero_()
        sae.decoder.weight.copy_(torch.eye(D))
        sae.decoder_bias.zero_()
    for p in sae.parameters():
        p.requires_grad_(False)
    return sae


def _pad_batch(batch, tokenizer):
    ids = torch.tensor([batch["input_ids"][0]], dtype=torch.long)
    return ids, torch.ones_like(ids), [ids.shape[1]]


class _Dataset:
    def __init__(self, n_docs=4, n_tok=6):
        self.rows = [[(d + t) % 8 for t in range(n_tok)] for d in range(n_docs)]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, key):
        if isinstance(key, slice):
            return {"input_ids": self.rows[key]}
        return {"input_ids": self.rows[key]}


def behavior_kwargs(model=None, *, normalize="none", n_docs=4):
    from src.services.steering_service import resolve_decoder_weight

    model = model or ToyModel()
    mass = {i: 100.0 for i in HEAVY + [UPSTREAM]}
    mass[DRIVER] = 5.0
    readers = {0: ToyReader(mass), 1: ToyReader({}), 2: ToyReader({OUTPUT: 5.0})}
    structure = type("S", (), {"layers_module": model.layers_module})()
    return dict(
        model=model, structure=structure,
        get_hookable_module=lambda mod, kind, st: mod,
        saes={L: identity_sae(normalize) for L in (0, 1, 2)}, readers=readers,
        dataset=_Dataset(n_docs), tokenizer=None, doc_ids=list(range(n_docs)),
        down_layer=2, down_features=[OUTPUT], device="cpu",
        resolve_decoder_weight=resolve_decoder_weight, cancel_check=None, _pad_batch=_pad_batch)


def measure(by_layer, config=None, **kw):
    from src.services.circuit_faithfulness_service import (CircuitFaithfulnessService,
                                                           measure_faithfulness)

    bk = behavior_kwargs(**kw)
    cfg = CircuitFaithfulnessService.create_config(config or {})
    return measure_faithfulness(
        lambda spec, a_bases=None: CircuitFaithfulnessService._behavior(suppress=spec, a_bases=a_bases, **bk),
        by_layer, bk["readers"], cfg)


class _EventsReader(ToyReader):
    def __init__(self, mass, events):
        super().__init__(mass)
        self._events = events

    def feature_events(self, f):
        return self._events.get(int(f), super().feature_events(f))


def run_through_service(monkeypatch, members, config=None, *, normalize="none", n_docs=4, persisted=None):
    """`CircuitFaithfulnessService.run` on the toy with the DB, loaders and store faked (CPU). Returns
    (result, manifest payload, write-back kwargs)."""
    from types import SimpleNamespace

    import datasets

    import src.ml.layer_discovery as ld
    import src.ml.model_loader as ml
    import src.services.circuit_capture_service as ccs
    import src.services.circuit_capture_store as store
    import src.services.circuit_devices as cd
    import src.services.extraction_service as es
    import src.services.served_quantization as sq
    from src.models.circuit import Circuit
    from src.models.circuit_runs import CircuitCaptureRun, CircuitDiscoveryRun
    from src.models.dataset_tokenization import DatasetTokenization
    from src.models.external_sae import ExternalSAE
    from src.models.model import Model
    from src.services.circuit_faithfulness_service import CircuitFaithfulnessService as S

    bk = behavior_kwargs(normalize=normalize, n_docs=n_docs)
    ev = np.array([(d, t, 0.5) for d in range(n_docs) for t in range(6)],
                  dtype=[("doc_id", "u4"), ("token_pos", "u2"), ("act", "f4")])
    readers = dict(bk["readers"])
    readers[2] = _EventsReader({OUTPUT: 5.0}, {OUTPUT: ev})
    circuit = SimpleNamespace(id="crc_1", members=members, discovery_run_id="cdr_1", version=1,
                              faithfulness_status=None)
    rows = {Circuit: circuit, CircuitDiscoveryRun: SimpleNamespace(id="cdr_1", capture_run_id="ccr_1"),
            CircuitCaptureRun: SimpleNamespace(id="ccr_1", store_path="/x", manifest={
                "layers": [{"layer": L, "sae_id": f"s{L}"} for L in (0, 1, 2)],
                "corpus": {"tokenization_id": "tok"}, "model_id": "m", "n_positions": n_docs * 6}),
            DatasetTokenization: SimpleNamespace(tokenized_path="/x"),
            Model: SimpleNamespace(file_path=None, repo_id="t/m", quantization="FP16", id="m"),
            ExternalSAE: SimpleNamespace()}

    class _Q:
        def __init__(self, row):
            self.row = row

        def filter(self, *a, **k):
            return self

        def first(self):
            return self.row

    db = SimpleNamespace(query=lambda m: _Q(rows[m]), commit=lambda: None)
    monkeypatch.setattr(datasets, "load_from_disk", lambda p: bk["dataset"])
    monkeypatch.setattr(ml, "load_model_from_hf", lambda **k: (bk["model"], None, None, {"model_dtype": "float32"}))
    monkeypatch.setattr(ld, "discover_transformer_structure", lambda m: bk["structure"])
    monkeypatch.setattr(ld, "get_hookable_module", bk["get_hookable_module"])
    monkeypatch.setattr(sq, "refuse_unserved_quantization", lambda q, i: q)
    monkeypatch.setattr(ccs, "_load_sae_sync", lambda r, d: identity_sae(normalize))
    monkeypatch.setattr(ccs, "_pad_batch", _pad_batch)
    monkeypatch.setattr(cd, "model_load_kwargs", lambda *a, **k: {})
    monkeypatch.setattr(cd, "layer_device", lambda *a: "cpu")
    monkeypatch.setattr(cd, "release_model", lambda m: None)
    monkeypatch.setattr(es, "cleanup_gpu_memory", lambda *a, **k: None)
    monkeypatch.setattr(store, "EventReader", lambda d, layer: readers[layer])
    out = {"payload": None, "write": None}
    monkeypatch.setattr(S, "_persist_manifest", staticmethod(lambda db, cid, p: out.update(payload=p) or "vman_1"))
    monkeypatch.setattr(S, "_write_circuit_faithfulness", staticmethod(
        lambda db, cid, scores, cfg, mid, **kw: out.update(write=(scores, cfg, kw))))
    result = S.run(db, "crc_1", config or {}, device="cpu")
    return result, out["payload"], out["write"]
