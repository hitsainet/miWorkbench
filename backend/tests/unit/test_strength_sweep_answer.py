"""057 FR-057.44 (miAssist W-1, W-2): each strength of a sweep carries relative_push, residual_norm and
decoder_norm, consistent with FR-057.20; the typed `StrengthSweepResponse` refuses a strength without them.

NC: drop `residual_norm` from the sweep answer; the typed-answer test fails.
"""
import asyncio

import pytest
from pydantic import ValidationError

from src.schemas.steering import GenerationParams, StrengthSweepResult, SteeringStrengthSweepRequest
from tests.support import steering_tiny as T


def test_a_sweep_at_5_and_10_reports_the_scale_per_strength(monkeypatch):
    svc, model, tok, sae = T.tiny_service(monkeypatch)
    req = SteeringStrengthSweepRequest(sae_id="s", prompt="hello there", feature_idx=2, layer=1,
                                       strength_values=[5, 10], generation_params=GenerationParams(**T.GREEDY))
    out = asyncio.run(svc.generate_strength_sweep(req, sae_path=None, model_id="m"))
    d = float(sae.model.decoder.weight[:, 2].norm())
    assert [r.strength for r in out.results] == [5, 10]
    for r in out.results:
        assert r.decoder_norm == pytest.approx(d, rel=1e-6)
        assert r.residual_norm is not None and r.residual_norm > 0
        assert r.relative_push == pytest.approx(abs(r.strength) * d / r.residual_norm, rel=1e-6)
    assert out.results[0].residual_norm == out.results[1].residual_norm, "one unsteered arm, one reference"
    assert out.results[1].relative_push == pytest.approx(2 * out.results[0].relative_push, rel=1e-6)
    assert out.scope == "all"


@pytest.mark.parametrize("missing", ["relative_push", "residual_norm", "decoder_norm"])
def test_the_typed_answer_requires_each_field(missing):
    row = {"strength": 5.0, "text": "x", "relative_push": 0.1, "residual_norm": 2.0, "decoder_norm": 1.0}
    row.pop(missing)
    with pytest.raises(ValidationError):
        StrengthSweepResult(**row)


def test_null_residual_is_allowed_but_must_be_stated():
    r = StrengthSweepResult(strength=5.0, text="x", relative_push=None, residual_norm=None, decoder_norm=1.0)
    assert r.residual_norm is None
