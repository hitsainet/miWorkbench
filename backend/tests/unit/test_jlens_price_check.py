"""ENH-016 055 FR-2 (D13; PD-055-1, PD-055-9; I55-D1): no decomposition or template-lens build starts without a price
within its runtime budget, and a refused one queues nothing and spends no approval.

MUTATION CONTROLS (0xcc/reviews/055_implementation_controls_2026-12-12.md):
  1. remove `require_within_budget` from /decompose (or /template-lens) -> the over-budget tests red;
  2. move it after `require_consumed_approval` -> `test_refusal_does_not_consume_the_approval` red;
  3. `>` to `>=` -> `test_boundary_equal_passes` red.
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import httpx
import pytest
from sqlalchemy import func, select

from src.core import runtime_settings
from src.services import jlens_price_check as P
from src.services.jlens_watchlist import OperationClass

#: A large-vocabulary model's shape (the row's architecture_config; nothing here names a model).
SHAPE = {"hidden_size": 2304, "vocab_size": 256000, "num_hidden_layers": 26, "num_attention_heads": 8}


@pytest.fixture(autouse=True)
def _fresh_cache():
    runtime_settings.reset()
    yield
    runtime_settings.reset()


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _model(async_session, arch=SHAPE) -> str:
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name="org/priced", repo_id="org/priced", architecture="llama",
                            params_count=1, quantization=QuantizationFormat.FP16, status=ModelStatus.READY,
                            architecture_config=arch))
    await async_session.commit()
    return model_id


def _decompose_body(model_id, layers=(3,)):
    return {"model_id": model_id, "prompt": "The capital of France is", "layers": list(layers), "k": 8}


def _template_body(model_id):
    return {"model_id": model_id, "vocabulary": {"New York": ["I flew to"] * 4},
            "baseline_contexts": [f"context {i}" for i in range(8)], "layers": [3]}


async def _approvals(async_session) -> int:
    from src.models.agent_approval import AgentApprovalRequest

    return (await async_session.execute(select(func.count()).select_from(AgentApprovalRequest))).scalar_one()


@pytest.mark.asyncio
async def test_over_budget_refused_before_queue(async_session):
    from src.workers import jlens_probe_tasks as T

    model_id = await _model(async_session)
    runtime_settings.apply({"jlens_decomposition_budget_seconds": 1.0, "jlens_template_lens_budget_seconds": 1.0})
    with patch.object(T.compute_decomposition, "delay", return_value=MagicMock(id="t")) as dec, \
            patch.object(T.compute_template_lens, "delay", return_value=MagicMock(id="t")) as tpl:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            d = await client.post("/api/v1/jlens/decompose", json=_decompose_body(model_id))
            t = await client.post("/api/v1/jlens/template-lens", json=_template_body(model_id))
    for response, setting in ((d, "jlens_decomposition_budget_seconds"), (t, "jlens_template_lens_budget_seconds")):
        assert response.status_code == 409, response.text
        detail = response.json()["detail"]
        assert detail["code"] == "jlens_over_budget"
        assert detail["budget_seconds"] == 1.0 and detail["price_seconds"] > 1.0
        assert detail["setting"] == setting
        assert detail["next"] and detail["next"][0]["tool"] == "get_environment_settings"
    assert dec.call_count == 0 and tpl.call_count == 0


@pytest.mark.asyncio
async def test_unpriced_never_started(async_session, monkeypatch):
    from src.services import jlens_model_registry
    from src.workers import jlens_probe_tasks as T

    monkeypatch.setattr(jlens_model_registry, "_dims_from_checkpoint", lambda row: {})
    model_id = await _model(async_session, arch={"hidden_size": 64})  # no vocabulary, no layer count
    with patch.object(T.compute_decomposition, "delay", return_value=MagicMock(id="t")) as dec:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post("/api/v1/jlens/decompose", json=_decompose_body(model_id))
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_unpriced", response.text
    assert dec.call_count == 0


def test_an_estimate_error_is_unpriced_not_swallowed(monkeypatch):
    """`estimate_cost` raising is `jlens_unpriced`, never a pass."""
    monkeypatch.setattr(P, "estimate_cost", MagicMock(side_effect=ValueError("needs n_vocab")))
    row = MagicMock(id="m1", architecture_config=SHAPE)
    with pytest.raises(P.JLensRefusal) as refused:
        P.check_price(OperationClass.DECOMPOSITION, row, _decompose_body("m1"))
    assert refused.value.code == "jlens_unpriced" and "needs n_vocab" in refused.value.details["reason"]


@pytest.mark.asyncio
async def test_within_budget_dispatches_once(async_session):
    from src.workers import jlens_probe_tasks as T

    model_id = await _model(async_session)
    with patch.object(T.compute_decomposition, "delay", return_value=MagicMock(id="t-dec")) as dec, \
            patch.object(T.compute_template_lens, "delay", return_value=MagicMock(id="t-tpl")) as tpl, \
            patch("src.workers.jlens_progress.open_row"):
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            d = await client.post("/api/v1/jlens/decompose", json=_decompose_body(model_id))
            t = await client.post("/api/v1/jlens/template-lens", json=_template_body(model_id))
    assert d.status_code == 202, d.text
    assert t.status_code == 202, t.text
    assert dec.call_count == 1 and dec.call_args.kwargs["layers"] == [3]
    assert tpl.call_count == 1 and tpl.call_args.kwargs["layers"] == [3]


@pytest.mark.asyncio
async def test_refusal_does_not_consume_the_approval(async_session):
    """An agent's over-budget request is refused BEFORE the approval gate: no approval is filed or spent."""
    from src.core.approval_gate import AGENT_HEADER

    model_id = await _model(async_session)
    runtime_settings.apply({"jlens_decomposition_budget_seconds": 1.0})
    before = await _approvals(async_session)
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        response = await client.post("/api/v1/jlens/decompose", json=_decompose_body(model_id),
                                     headers={AGENT_HEADER: "some-other-agent"})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_over_budget", response.text
    assert await _approvals(async_session) == before


def test_boundary_equal_passes():
    row = MagicMock(id="m1", architecture_config=SHAPE)
    body = _decompose_body("m1")
    shape = P.model_shape(row)
    price = P.price_of(OperationClass.DECOMPOSITION, body, shape).price_seconds
    runtime_settings.apply({"jlens_decomposition_budget_seconds": price})
    assert P.check_price(OperationClass.DECOMPOSITION, row, body).price_seconds == price
    runtime_settings.apply({"jlens_decomposition_budget_seconds": price * 0.999})
    with pytest.raises(P.JLensRefusal):
        P.check_price(OperationClass.DECOMPOSITION, row, body)


def test_the_budget_is_the_runtime_setting():
    """Each budget is read through `runtime_settings.effective()` (the reader test of both runtime keys)."""
    runtime_settings.apply({"jlens_decomposition_budget_seconds": 12.5, "jlens_template_lens_budget_seconds": 7.0})
    assert P.budget_for(OperationClass.DECOMPOSITION) == 12.5
    assert P.budget_for(OperationClass.TEMPLATE_LENS_BUILD) == 7.0


def test_a_jacobian_request_is_priced_with_its_atom_norms():
    row = MagicMock(id="m1", architecture_config=SHAPE)
    logit = P.price_of(OperationClass.DECOMPOSITION, _decompose_body("m1"), P.model_shape(row))
    jac = P.price_of(OperationClass.DECOMPOSITION, {**_decompose_body("m1"), "artifact_id": "org--x"},
                     P.model_shape(row))
    assert jac.price_seconds > logit.price_seconds * 5  # the atom norms dominate one cell at this shape


def test_max_iterations_is_priced_not_the_default():
    """Review 055: the price assumed the decomposer's default 4k iterations, so k=1 with max_iterations=512 (128x the
    work) was priced as 4 iterations and passed a budget it exceeds by two orders of magnitude."""
    row = MagicMock(id="m1", architecture_config=SHAPE)
    shape = P.model_shape(row)
    base = {**_decompose_body("m1", layers=range(8)), "k": 1}
    default = P.price_of(OperationClass.DECOMPOSITION, base, shape).price_seconds
    long = P.price_of(OperationClass.DECOMPOSITION, {**base, "max_iterations": 512}, shape).price_seconds
    assert long == pytest.approx(default * 128, rel=1e-6)
    short = P.price_of(OperationClass.DECOMPOSITION, {**base, "k": 8, "max_iterations": 2}, shape).price_seconds
    assert short == P.price_of(OperationClass.DECOMPOSITION, {**base, "k": 8}, shape).price_seconds  # never below


def test_the_shape_is_read_from_a_nested_text_config():
    row = MagicMock(id="m1", architecture_config={"text_config": SHAPE})
    assert P.model_shape(row) == P.ModelShape(d_model=2304, n_vocab=256000, n_layers=26)


def test_both_start_routes_carry_the_check_first():
    """The wiring, from the live app: the price check is the FIRST dependency of each route."""
    from src.core.approval_gate import iter_routes
    from src.main import app

    seen = {}
    for path, route in iter_routes(app):
        if path in ("/api/v1/jlens/decompose", "/api/v1/jlens/template-lens") and "POST" in route.methods:
            first = route.dependant.dependencies[0].call
            seen[path] = getattr(first, "jlens_operation", None)
    assert seen == {"/api/v1/jlens/decompose": "decomposition", "/api/v1/jlens/template-lens": "template_lens_build"}


@pytest.mark.asyncio
async def test_the_price_check_route_answers_without_starting(async_session):
    from src.workers import jlens_probe_tasks as T

    model_id = await _model(async_session)
    runtime_settings.apply({"jlens_decomposition_budget_seconds": 1.0})
    with patch.object(T.compute_decomposition, "delay") as dec:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            over = await client.post("/api/v1/jlens/price-check",
                                     json={"operation": "decomposition", "request": _decompose_body(model_id)})
            ok = await client.post("/api/v1/jlens/price-check",
                                   json={"operation": "template_lens_build", "request": _template_body(model_id)})
    assert over.status_code == 200 and over.json()["within_budget"] is False, over.text
    assert set(over.json()) == {"operation", "price_seconds", "budget_seconds", "setting", "basis", "within_budget"}
    assert ok.status_code == 200 and ok.json()["within_budget"] is True, ok.text
    assert ok.json()["setting"] == "jlens_template_lens_budget_seconds"
    assert dec.call_count == 0


def test_the_price_tool_sends_the_route_payload(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/price-check$", status=200,
                  body={"operation": "decomposition", "price_seconds": 9.0, "budget_seconds": 3600.0,
                        "setting": "jlens_decomposition_budget_seconds", "basis": "b", "within_budget": True})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "jlens_price_check", {"operation": "decomposition",
                                                       "request": {"model_id": "m1", "layers": [1]}})
    assert not result.is_error, result.content
    [call] = router.calls("POST", r"/jlens/")
    assert router.body(call) == {"operation": "decomposition", "request": {"model_id": "m1", "layers": [1]}}
