"""057 FR-057.23 (X47): unexpected shapes refuse; the service hook never returns unsteered output as steered.

A 2-D hidden state raises `layout_not_supported` in both hooks; width mismatch, a missing decoder and an
out-of-range index raise; an exception inside the service hook propagates (the task fails). NC: restore
`return output` in either hook; its test fails.
"""
import pytest
import torch
from torch import nn

from src.services import steering_scope
from src.services.steering_service import FeatureSteeringConfig, LoadedSAE, SteeringHookError, SteeringService
from tests.unit.test_steering_scope import D, N_SAE, _Decoder, _core_hook, _service_hook, _weight


@pytest.mark.parametrize("make", [_service_hook, _core_hook])
def test_two_d_hidden_state_refuses_layout_not_supported(make):
    hook = make("all", _weight())
    with pytest.raises(steering_scope.SteeringRefusal) as e:
        hook(None, None, (torch.zeros(4, D),))
    assert e.value.code == "layout_not_supported"
    assert str(e.value).startswith("layout_not_supported:"), "a failed task reports the code"


def _svc_hook(sae, idx=0):
    return SteeringService.__new__(SteeringService)._create_steering_hook(
        sae, [FeatureSteeringConfig(feature_idx=idx, layer=0, strength=2.0)])


def test_width_mismatch_fails():
    sae = LoadedSAE(model=_Decoder(_weight()), config=None, layer=0, d_in=D + 1, d_sae=N_SAE, device="cpu")
    with pytest.raises(SteeringHookError, match="does not match"):
        _svc_hook(sae)(None, None, (torch.zeros(1, 2, D),))


def test_missing_decoder_fails():
    sae = LoadedSAE(model=nn.Module(), config=None, layer=0, d_in=D, d_sae=N_SAE, device="cpu")
    with pytest.raises(SteeringHookError, match="no decoder"):
        _svc_hook(sae)(None, None, (torch.zeros(1, 2, D),))


def test_out_of_range_index_fails():
    sae = LoadedSAE(model=_Decoder(_weight()), config=None, layer=0, d_in=D, d_sae=N_SAE, device="cpu")
    with pytest.raises(SteeringHookError, match="out of bounds"):
        _svc_hook(sae, idx=N_SAE)(None, None, (torch.zeros(1, 2, D),))


def test_a_hook_refusal_fails_the_generation_on_a_real_model():
    """Through a real forward: the exception leaves `model(...)`; nothing returns unsteered text."""
    from tests.support import steering_tiny as T

    model = T.tiny_model()
    sae = LoadedSAE(model=_Decoder(_weight()), config=None, layer=1, d_in=T.D_MODEL + 1, d_sae=N_SAE, device="cpu")
    h = model.model.layers[1].register_forward_hook(_svc_hook(sae))
    try:
        with pytest.raises(SteeringHookError):
            model(input_ids=torch.tensor([[3, 4, 5]]))
    finally:
        h.remove()
