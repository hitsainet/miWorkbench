"""057 FR-057.45 (miAssist W-3): `reply_perplexity_unsteered` is the perplexity of the reply tokens only, given the
prompt, with every steering hook removed.

With hooks installed it equals the value on a fresh unhooked copy within 1e-4, and prompt tokens do not enter the
mean. NC: compute it with the hooks still registered; the test fails. Also pins that the real `_generate_text`
begins every scoped hook's positions (trap T5's wiring).
"""
import asyncio
import copy
import math

import pytest
import torch

from src.schemas.steering import GenerationParams
from src.services import steering_scope
from src.services.steering_service import FeatureSteeringConfig, reply_perplexity
from tests.support import steering_tiny as T


def _manual(model, tok, prompt, reply):
    p = tok(prompt)["input_ids"]
    r = tok(reply)["input_ids"]
    ids = torch.cat([p, r], dim=1)
    with torch.no_grad():
        logits = model(input_ids=ids).logits[0]
    lp = torch.log_softmax(logits.float(), -1)
    nll = [-float(lp[t - 1, ids[0, t]]) for t in range(p.shape[1], ids.shape[1])]
    return math.exp(sum(nll) / len(nll))


def test_reply_only_and_hooks_removed(monkeypatch):
    svc, model, tok, sae = T.tiny_service(monkeypatch)
    fresh = copy.deepcopy(model)
    prompt, reply = "the cat", "sat down"
    handles = svc._register_steering_hooks(model, sae, [FeatureSteeringConfig(feature_idx=1, layer=1, strength=50.0)])
    steered = reply_perplexity(model, tok, prompt, reply)
    value = asyncio.run(svc._reply_perplexity_unsteered(model, tok, prompt, reply, handles))
    expected = reply_perplexity(fresh, tok, prompt, reply)
    assert value == pytest.approx(expected, abs=1e-4)
    assert abs(steered - expected) > 1e-3, "the steering hook changes the value, so removing it is what is tested"
    assert value == pytest.approx(_manual(fresh, tok, prompt, reply), rel=1e-4), "reply tokens only"
    assert not any(model.model.layers[1]._forward_hooks)


def test_sweep_metrics_carry_it(monkeypatch):
    from src.schemas.steering import SteeringStrengthSweepRequest

    svc, model, tok, _ = T.tiny_service(monkeypatch)
    req = SteeringStrengthSweepRequest(sae_id="s", prompt="hello", feature_idx=2, layer=1, strength_values=[5, 10],
                                       generation_params=GenerationParams(**T.GREEDY))
    out = asyncio.run(svc.generate_strength_sweep(req, sae_path=None, model_id="m"))
    fresh = T.tiny_model()
    for r in out.results:
        assert r.metrics.reply_perplexity_unsteered == pytest.approx(
            reply_perplexity(fresh, tok, "hello", r.text), abs=1e-4)


def test_generate_text_begins_scoped_hooks(monkeypatch):
    calls = []
    real = steering_scope.begin_scope_trackers
    monkeypatch.setattr(steering_scope, "begin_scope_trackers", lambda m, n: calls.append(n) or real(m, n))
    svc, model, tok, _ = T.tiny_service(monkeypatch)
    asyncio.run(svc._generate_text(model, tok, "hello", GenerationParams(**T.GREEDY)))
    assert calls == [len("hello")]
