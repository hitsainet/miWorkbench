"""The local Neuronpedia push names the model from the SAE's RECORDS, never its display name (debt 2026-12-15).

The old fallback parsed "SAE from <model> (L<n>-<hook>)". A trained SAE's default name is
"SAE from train_<hex> (L13-residual)", so it was pushed under a Neuronpedia model named after the training id; a
renamed SAE fell to "unknown-model", which every such SAE shared (the neuron upsert is ON CONFLICT model, layer,
index, so they overwrote each other). Real-shaped names below; the database is a dict of rows by (class, id).
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from src.models.external_sae import ExternalSAE
from src.models.model import Model
from src.models.training import Training
from src.services.neuronpedia_local_service import NeuronpediaLocalPushService


class _Stop(Exception):
    pass


class _Client:
    def __init__(self):
        self.models = []

    async def ensure_admin_user(self, user_id=None):
        return "admin"

    async def create_model(self, **kwargs):
        self.models.append(kwargs)
        raise _Stop("recorded")


class _DB:
    def __init__(self, rows):
        self.rows = rows

    async def get(self, cls, key):
        return self.rows.get((cls, key))


def _sae(**over):
    fields = {"id": "sae_1", "name": "SAE from train_b14d263e (L13-residual)", "model_name": None, "model_id": None,
              "training_id": None, "layer": 13, "n_features": 16384}
    fields.update(over)
    return SimpleNamespace(**fields)


def _push(sae, extra=None):
    service = NeuronpediaLocalPushService()
    client = _Client()
    service._client = client  # noqa: SLF001
    rows = {(ExternalSAE, sae.id): sae, **(extra or {})}
    result = asyncio.run(service.push_sae_to_local(_DB(rows), sae.id))
    return result, client


def test_a_trained_sae_is_pushed_under_its_trainings_model_not_the_training_id():
    sae = _sae(training_id="train_b14d263e")
    result, client = _push(sae, {(Training, "train_b14d263e"): SimpleNamespace(model_id="m_llama"),
                                 (Model, "m_llama"): SimpleNamespace(name="Llama-3.1-8B-Instruct")})
    (created,) = client.models
    assert created["display_name"] == "Llama-3.1-8B-Instruct"
    assert created["model_id"] == "llama-3.1-8b-instruct"
    assert "train" not in created["model_id"]


def test_a_renamed_sae_with_no_model_record_is_refused_not_pushed_as_unknown():
    result, client = _push(_sae(name="Llama L13 residual, 16k (my favourite)"))
    assert client.models == [] and result.success is False
    assert "records no model" in result.error_message


def test_an_sae_named_like_the_old_pattern_is_still_not_parsed():
    """A Hub SAE named "SAE from Phi (v2) (L10-residual)" with no model record must not push as "Phi" or "Phi (v2)"."""
    result, client = _push(_sae(name="SAE from Phi (v2) (L10-residual)"))
    assert client.models == [] and result.success is False


def test_the_saes_own_model_name_and_model_record_win():
    result, client = _push(_sae(model_name="gemma-2-2b"))
    assert client.models[0]["display_name"] == "gemma-2-2b"
    result, client = _push(_sae(model_id="m_phi"), {(Model, "m_phi"): SimpleNamespace(name="Phi-4-mini-instruct")})
    assert client.models[0]["display_name"] == "Phi-4-mini-instruct"


@pytest.mark.parametrize("n, expected", [(16384, "res-16k"), (65536, "res-65k"), (512, "res-512"), (1000, "res-1k")])
def test_the_source_set_name_never_reads_0k(n, expected):
    assert NeuronpediaLocalPushService()._generate_source_set_name(n) == expected  # noqa: SLF001


# 5b (debt 2026-12-15): the source set's hook prefix comes from the SAE's RECORDED hook, not a constant "res".
class _SourceClient(_Client):
    def __init__(self):
        super().__init__()
        self.source_sets = []

    async def create_model(self, **kwargs):
        self.models.append(kwargs)

    async def create_source_set(self, **kwargs):
        self.source_sets.append(kwargs)
        raise _Stop("recorded")


def _push_to_source_set(hook_type):
    service = NeuronpediaLocalPushService()
    client = _SourceClient()
    service._client = client  # noqa: SLF001
    sae = _sae(model_name="gemma-2-2b", hook_type=hook_type)
    result = asyncio.run(service.push_sae_to_local(_DB({(ExternalSAE, sae.id): sae}), sae.id))
    return result, client


@pytest.mark.parametrize("hook_type, source_set", [
    ("residual", "res-16k"),                      # miWorkbench training name
    ("blocks.13.hook_resid_post", "res-16k"),     # TransformerLens / SAELens import
    (None, "res-16k"),                            # unrecorded: read as residual, as every consumer does
    ("mlp", "mlp-16k"),
    ("blocks.13.hook_mlp_out", "mlp-16k"),
    ("attention", "att-16k"),
    ("blocks.13.attn.hook_z", "att-16k"),
    ("blocks.13.hook_resid_pre", "res_pre-16k"),
])
def test_the_pushed_source_set_names_the_saes_recorded_hook(hook_type, source_set):
    result, client = _push_to_source_set(hook_type)
    (sent,) = client.source_sets
    assert sent["name"] == source_set, sent


@pytest.mark.parametrize("hook_type", ["hook_embed", "blocks.13.hook_something_new"])
def test_a_hook_the_push_cannot_name_is_refused_not_labelled_res(hook_type):
    result, client = _push(_sae(model_name="gemma-2-2b", hook_type=hook_type))
    assert client.models == [] and result.success is False
    assert "cannot name the hook" in result.error_message
