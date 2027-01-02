"""One λ advice table (feature 057, FR-057.1; findings M2b, N1).

M2b: the ``standard_anthropic`` default λ = 5.0 is the paper's λ written for a SUMMED squared error; the code's MSE
is element-mean, so the paper-equivalent λ is 5/D. At D = 64, L = 256 the default trained to L0 0.02 of 256 while the
validator warned against 5/D and approved 5.0. N1: the UI help and the validator gave opposite advice for
``standard_saelens``. One table (``core/l1_advice.py``) now feeds the framework default, the validator, the route
``GET /api/v1/training/l1-advice`` and the MCP tool ``get_l1_advice``; the UI help reads the route.

Controls (057 FTDD section 12, mutations 1 and 2; FR-057.1 NC): restore 5.0 as the framework default
(``test_the_default_trains_to_more_than_one_active_latent`` red); restore the validator's 0.5 bar
(``test_the_validator_warns_on_five_and_is_silent_on_five_over_d`` red); delete the tool registration
(``test_057_tools_registered.py`` red).
"""
from __future__ import annotations

import asyncio

import pytest
import torch

from src.core.l1_advice import L1_ARCHITECTURES, advice
from src.services.training_validator import TrainingValidator

WIDTHS = ((64, 256), (768, 6144), (2304, 16384))


def test_the_anthropic_default_is_five_over_d():
    a = advice("standard_anthropic", d_model=64, latent_dim=256)
    assert a.default == pytest.approx(0.078125, rel=1e-12)
    assert a.warn_below == pytest.approx(0.0078125) and a.warn_above == pytest.approx(0.78125)


def test_the_other_l1_architectures_use_the_width_rule():
    for arch in ("standard_saelens", "skip", "transcoder"):
        assert advice(arch, d_model=768, latent_dim=16384).default == pytest.approx(5e-4)
        assert advice(arch, d_model=768, latent_dim=8192).default == pytest.approx(5e-4 * 2 ** 0.5)


def test_a_non_l1_architecture_has_no_advice():
    assert "topk" not in L1_ARCHITECTURES
    with pytest.raises(ValueError):
        advice("topk", d_model=64, latent_dim=256)


def _hp(l1_alpha, d=64, latent=256, arch="standard_anthropic"):
    return {"architecture_type": arch, "hidden_dim": d, "latent_dim": latent, "l1_alpha": l1_alpha}


def test_the_validator_warns_on_five_and_is_silent_on_five_over_d():
    warnings, errors = TrainingValidator.validate_sparsity_config(_hp(5.0))
    assert errors == [] and len(warnings) == 1 and "high" in warnings[0]
    warnings, errors = TrainingValidator.validate_sparsity_config(_hp(5 / 64))
    assert (warnings, errors) == ([], [])
    warnings, _ = TrainingValidator.validate_sparsity_config(_hp(5 / 64 / 20))
    assert len(warnings) == 1 and "low" in warnings[0]


def test_the_saelens_ui_value_of_n1_is_flagged_and_the_table_value_is_not():
    # N1: the UI help recommended 0.01 at width 8192; the table says 5e-4 * sqrt(2).
    _, errors = TrainingValidator.validate_sparsity_config(_hp(0.01, 768, 8192, "standard_saelens"))
    assert errors
    assert TrainingValidator.validate_sparsity_config(_hp(5e-4 * 2 ** 0.5, 768, 8192, "standard_saelens")) == ([], [])


def test_an_explicit_lambda_is_kept_and_an_absent_one_resolves_from_the_table():
    from src.core.framework_defaults import resolve_training_defaults

    assert resolve_training_defaults(_hp(5.0))["l1_alpha"] == 5.0  # T11: the user's choice, warned, not changed
    hp = _hp(None)
    del hp["l1_alpha"]
    assert resolve_training_defaults(hp)["l1_alpha"] == pytest.approx(5 / 64)


async def _aget(path, params):
    import httpx

    from src.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        return await c.get(path, params=params)


def _asgi_get(path, params):
    return asyncio.run(_aget(path, params))


@pytest.mark.parametrize("d_model,latent_dim", WIDTHS)
@pytest.mark.parametrize("arch", ["standard_anthropic", "standard_saelens"])
def test_route_tool_and_validator_agree(monkeypatch, arch, d_model, latent_dim):
    params = {"architecture": arch, "d_model": d_model, "latent_dim": latent_dim}
    r = _asgi_get("/api/v1/training/l1-advice", params)
    assert r.status_code == 200, r.text
    route = r.json()

    from src.mcp_server.server import build_server
    from tests.support.live_registry import deployed_settings

    mcp, client = build_server(deployed_settings(monkeypatch), stdio=True)

    async def get(path, **kw):
        return (await _aget("/api/v1" + path, kw)).json()

    monkeypatch.setattr(client, "get", get)
    tool = asyncio.run(mcp._tool_manager.call_tool("get_l1_advice", params, context=None))  # noqa: SLF001

    validator = TrainingValidator.recommended_l1_alpha(arch, d_model, latent_dim)
    assert route["default"] == tool["default"] == validator == advice(arch, d_model, latent_dim).default


def test_the_route_refuses_a_non_l1_architecture():
    r = _asgi_get("/api/v1/training/l1-advice", {"architecture": "topk", "d_model": 64, "latent_dim": 256})
    assert r.status_code == 422


def _l0_after_training(l1_alpha, steps=2500, d=64, latent=256, seed=0):
    """M2b's reproduction: 2,500 CPU steps on sparse synthetic data, decoder columns renormalised as the trainer
    does. Returns the mean count of active latents per input."""
    from src.ml.sparse_autoencoder import create_sae

    g = torch.Generator().manual_seed(seed)
    dirs = torch.nn.functional.normalize(torch.randn(512, d, generator=g), dim=-1)
    torch.manual_seed(seed)
    sae = create_sae(architecture_type="standard_anthropic", hidden_dim=d, latent_dim=latent, l1_alpha=l1_alpha)
    opt = torch.optim.Adam(sae.parameters(), lr=4e-4)
    x = None
    for _ in range(steps):
        idx = torch.randint(0, 512, (64, 4), generator=g)
        c = torch.rand(64, 4, generator=g)
        x = (c.unsqueeze(-1) * dirs[idx]).sum(1) + 0.05 * torch.randn(64, d, generator=g)
        _, _, losses = sae(x)
        opt.zero_grad()
        losses["loss"].backward()
        opt.step()
        with torch.no_grad():
            sae.decoder.weight.data = torch.nn.functional.normalize(sae.decoder.weight.data, dim=0)
    with torch.no_grad():
        _, z, _ = sae(x)
    return (z != 0).float().sum(-1).mean().item()


def test_the_default_trains_to_more_than_one_active_latent():
    from src.core.framework_defaults import resolve_training_defaults

    hp = {"architecture_type": "standard_anthropic", "hidden_dim": 64, "latent_dim": 256}
    l0 = _l0_after_training(resolve_training_defaults(hp)["l1_alpha"])
    assert l0 > 1.0, f"M2b: the framework default collapsed the SAE (L0 {l0:.3f} of 256)"
