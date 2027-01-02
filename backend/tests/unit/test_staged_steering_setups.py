"""Staged steering setups (operator decision 2026-12-05, "Yes, auto-apply").

An MCP agent stages a whole Steering-page setup; the page applies the newest unapplied one on its next open. These
tests run the real routes over ASGI on `mistudio_test`, and the MCP tools as the DEPLOYED server registers them:  (p9: keep, frozen database or role name (DR-19))

* the operator's motivating request (gemma-2-2b-it, the layer-20 16k residual SAE, features 11859/1555/2292 at
  +10/+40/+80/+120 each, every prompt of `Test_Increasing_Structure`) stages, by names, into the shape the page
  applies: one Compare-mode Generate covers 3 features x 4 strengths vs the baseline over 5 prompts;
* every validation refuses with its code (SAE unknown / not ready / ambiguous, model not the SAE's, feature outside
  the width, layer not the SAE's, template unknown, no prompts, Blended with several strengths, strength bounds);
* `/latest` answers the newest UNAPPLIED setup; `/apply` marks it, idempotently, and `/latest` then answers null;
* the three tools are in the live registry built from `k8s/base/mcp.yaml`, and `stage_steering_setup` sends exactly
  one POST with the payload below (`staged_by: "mcp"`, generation params clamped), end to end through the route.

Controls: 0xcc/reviews/staged_steering_controls_2026-12-05.md.
"""
from __future__ import annotations

import asyncio

import httpx
import pytest

BASE = "/api/v1/steering/staged-setups"
SAE_NAME = "20-gemmascope-res-16k"
PROMPTS = ["One.", "One two.", "One two three.", "One two three four.", "One two three four five."]


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


@pytest.fixture
async def world(async_session):
    """A gemma-2-2b-it model, its ready layer-20 16k SAE, a pending SAE, another model's SAE, and the template."""
    from src.models.external_sae import ExternalSAE
    from src.models.model import Model, ModelStatus
    from src.models.prompt_template import PromptTemplate

    async_session.add_all([
        Model(id="m_gemma_it", name="gemma-2-2b-it", repo_id="google/gemma-2-2b-it", architecture="gemma2",
              params_count=2_000_000_000, status=ModelStatus.READY),
        Model(id="m_other", name="other-model", repo_id="org/other", architecture="llama", params_count=1,
              status=ModelStatus.READY),
    ])
    await async_session.flush()
    async_session.add_all([
        ExternalSAE(id="sae_gemma20", name=SAE_NAME, source="huggingface", status="ready", model_id="m_gemma_it",
                    layer=20, n_features=16384, sae_metadata={}),
        ExternalSAE(id="sae_pending", name="pending-sae", source="huggingface", status="downloading",
                    model_id="m_gemma_it", layer=20, n_features=16384, sae_metadata={}),
        ExternalSAE(id="sae_other", name="other-sae", source="huggingface", status="ready", model_id="m_other",
                    layer=3, n_features=100, sae_metadata={}),
        PromptTemplate(name="Test_Increasing_Structure", prompts=PROMPTS + ["   "]),
    ])
    await async_session.commit()
    return async_session


def _demo(**over):
    body = {
        "sae": SAE_NAME,
        "model": "gemma-2-2b-it",
        "features": [
            {"feature_idx": 11859, "label": "Yelling", "strengths": [10, 40, 80, 120]},
            {"feature_idx": 1555, "label": "humor", "strengths": [10, 40, 80, 120]},
            {"feature_idx": 2292, "label": "British English", "strengths": [10, 40, 80, 120]},
        ],
        "prompt_template": "Test_Increasing_Structure",
        "staged_by": "mcp",
    }
    body.update(over)
    return body


async def _post(body):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as c:
        return await c.post(BASE, json=body)


async def test_the_operators_demo_stages_by_name_in_the_shape_the_page_applies(world):
    made = await _post(_demo())
    assert made.status_code == 201, made.text
    setup = made.json()
    assert setup["sae_id"] == "sae_gemma20" and setup["model_id"] == "m_gemma_it" and setup["layer"] == 20
    assert setup["prompts"] == PROMPTS  # the template's five prompts, the blank one dropped
    assert setup["prompt_template_name"] == "Test_Increasing_Structure" and setup["prompt_template_id"]
    assert [f["feature_idx"] for f in setup["features"]] == [11859, 1555, 2292]
    assert all(f["strengths"] == [10.0, 40.0, 80.0, 120.0] and f["layer"] == 20 for f in setup["features"])
    assert setup["combined_mode"] is False and setup["steering_on"] is True
    assert setup["staged_by"] == "mcp" and setup["applied_at"] is None
    assert setup["generation_params"]["max_new_tokens"] == 100


async def test_latest_answers_the_newest_unapplied_and_apply_marks_it_once(world):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as c:
        assert (await c.get(f"{BASE}/latest")).json() == {"setup": None}
        first = (await c.post(BASE, json=_demo())).json()
        second = (await c.post(BASE, json=_demo(staged_by="ui"))).json()
        assert (await c.get(f"{BASE}/latest")).json()["setup"]["id"] == second["id"]
        applied = await c.post(f"{BASE}/{second['id']}/apply")
        assert applied.status_code == 200 and applied.json()["applied_at"]
        again = (await c.post(f"{BASE}/{second['id']}/apply")).json()
        assert again["applied_at"] == applied.json()["applied_at"], "apply is idempotent"
        assert (await c.get(f"{BASE}/latest")).json()["setup"]["id"] == first["id"]
        await c.post(f"{BASE}/{first['id']}/apply")
        assert (await c.get(f"{BASE}/latest")).json() == {"setup": None}
        assert (await c.get(f"{BASE}/{first['id']}")).json()["id"] == first["id"]
        assert (await c.get(f"{BASE}/not-a-uuid")).status_code == 404
        assert (await c.post(f"{BASE}/00000000-0000-0000-0000-000000000000/apply")).status_code == 404


@pytest.mark.parametrize("over, status, code", [
    ({"sae": "no-such-sae"}, 404, "sae_not_found"),
    ({"sae": "pending-sae"}, 422, "sae_not_ready"),
    ({"model": "other-model"}, 422, "sae_model_mismatch"),
    ({"model": "no-such-model"}, 404, "model_not_found"),
    ({"features": [{"feature_idx": 16384, "strengths": [10]}]}, 422, "feature_out_of_range"),
    ({"features": [{"feature_idx": 1, "layer": 12, "strengths": [10]}]}, 422, "feature_layer_mismatch"),
    ({"prompt_template": "Nope"}, 404, "prompt_template_not_found"),
    ({"prompt_template": None}, 422, "prompts_required"),
    ({"prompt_template": None, "prompts": ["  "]}, 422, "prompts_empty"),
    ({"prompts": ["a"]}, 422, "prompts_required"),
    ({"combined_mode": True}, 422, "blended_takes_one_strength"),
])
async def test_a_setup_the_page_could_not_apply_is_refused(world, over, status, code):
    refused = await _post(_demo(**over))
    assert refused.status_code == status, refused.text
    assert refused.json()["detail"]["code"] == code


@pytest.mark.parametrize("features", [
    [{"feature_idx": 1, "strengths": [301]}],
    [{"feature_idx": 1, "strengths": [1, 2, 3, 4, 5]}],
    [{"feature_idx": 1, "strengths": []}],
    [],
])
async def test_strengths_are_bounded_numbers(world, features):
    assert (await _post(_demo(features=features))).status_code == 422


async def test_the_sae_resolves_by_id_and_the_model_by_repository_id(world):
    made = await _post(_demo(sae="sae_gemma20", model="google/gemma-2-2b-it"))
    assert made.status_code == 201 and made.json()["sae_name"] == SAE_NAME


async def test_a_model_name_two_rows_share_is_settled_by_the_saes_own_model(world):
    """A second download of the same model (another quantization) shares its name: the SAE's model wins."""
    from src.models.model import Model, ModelStatus

    world.add(Model(id="m_gemma_q4", name="gemma-2-2b-it", repo_id="google/gemma-2-2b-it", architecture="gemma2",
                    params_count=2_000_000_000, status=ModelStatus.READY))
    await world.commit()
    made = await _post(_demo())
    assert made.status_code == 201, made.text
    assert made.json()["model_id"] == "m_gemma_it"


# ── MCP: the live registry, the payload, the call count ─────────────────────────────────────────────────────────

TOOLS = {"stage_steering_setup", "get_staged_steering_setup", "mark_staged_steering_setup_applied"}


def test_the_tools_are_in_the_deployed_registry(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert TOOLS <= deployed_tools(monkeypatch)


def _deployed_server(monkeypatch):
    from src.mcp_server.server import build_server
    from tests.support.live_registry import deployed_settings

    mcp, client = build_server(deployed_settings(monkeypatch), stdio=True)
    return mcp, client


def test_stage_sends_one_post_with_the_payload(monkeypatch):
    mcp, client = _deployed_server(monkeypatch)
    calls = []

    async def post(path, json_body=None, **kw):
        calls.append(("POST", path, json_body))
        return {"id": "s1"}

    async def get(path, **kw):
        calls.append(("GET", path, None))
        return {"setup": None}

    monkeypatch.setattr(client, "post", post)
    monkeypatch.setattr(client, "get", get)
    args = {"sae": SAE_NAME, "model": "gemma-2-2b-it", "prompt_template": "Test_Increasing_Structure",
            "features": [{"feature_idx": 11859, "strengths": [10, 40, 80, 120], "label": "Yelling"}],
            "max_new_tokens": 100_000, "seed": 7}
    asyncio.run(mcp.call_tool("stage_steering_setup", args))
    assert calls == [("POST", "/steering/staged-setups", {
        "sae": SAE_NAME, "model": "gemma-2-2b-it",
        "features": [{"feature_idx": 11859, "strengths": [10.0, 40.0, 80.0, 120.0], "label": "Yelling"}],
        "prompt_template": "Test_Increasing_Structure", "prompts": None,
        "generation_params": {"max_new_tokens": 512, "temperature": 0.7, "top_p": 0.9, "top_k": 50, "seed": 7},
        "combined_mode": False, "steering_on": True, "staged_by": "mcp", "note": None,
    })]
    calls.clear()
    asyncio.run(mcp.call_tool("get_staged_steering_setup", {}))
    asyncio.run(mcp.call_tool("get_staged_steering_setup", {"setup_id": "abc"}))
    asyncio.run(mcp.call_tool("mark_staged_steering_setup_applied", {"setup_id": "abc"}))
    assert calls == [("GET", "/steering/staged-setups/latest", None), ("GET", "/steering/staged-setups/abc", None),
                     ("POST", "/steering/staged-setups/abc/apply", None)]


async def test_the_tool_stages_through_the_real_route(world):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.client import AGENT_HEADER, AGENT_NAME, MiWorkbenchClient
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import steering

    client = MiWorkbenchClient("http://t")
    await client.close()
    client._http = httpx.AsyncClient(transport=_asgi(), base_url="http://t/api/v1",  # noqa: SLF001
                                     headers={AGENT_HEADER: AGENT_NAME})
    mcp = MCPServer("t")
    steering.register(mcp, client, MCPSettings(auth_token="x" * 32))
    tools = mcp._tool_manager._tools  # noqa: SLF001
    try:
        body = _demo()
        body.pop("staged_by")
        made = await tools["stage_steering_setup"].fn(
            **{**body, "features": [steering.StagedFeature(**f) for f in body["features"]]})
        assert made["staged_by"] == "mcp" and made["prompts"] == PROMPTS
        latest = await tools["get_staged_steering_setup"].fn()
        assert latest["setup"]["id"] == made["id"]
    finally:
        await client.close()
