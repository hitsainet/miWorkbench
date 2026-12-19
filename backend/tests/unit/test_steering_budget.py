"""The steering time budget grows with the work (2026-12-05).

Raising max_new_tokens made Compare fail at a fixed 300 s on the page and at base + 30 s in the
watchdog. These tests pin each layer to ONE budget derived from tokens x generations:
the arithmetic, the route (returns it and scales the Celery limits), and the watchdog (scales
per generation). The page's side is `frontend/src/utils/steeringBudget.test.ts` and the store test.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.api.v1.endpoints import steering as endpoints
from src.core import runtime_settings
from src.schemas.steering import (
    CombinedSteeringRequest,
    SelectedFeature,
    SteeringComparisonRequest,
    SteeringStrengthSweepRequest,
)
from src.services import steering_budget


@pytest.fixture(autouse=True)
def _clean_overrides():
    runtime_settings.reset()
    yield
    runtime_settings.reset()


def _features(n, extra=0):
    return [
        SelectedFeature(feature_idx=i, layer=13, strength=10, additional_strengths=[20.0] * extra or None)
        for i in range(n)
    ]


def _compare(tokens, n=3, extra=0, baseline=True):
    return SteeringComparisonRequest(
        sae_id="sae_A", prompt="hi", selected_features=_features(n, extra),
        generation_params={"max_new_tokens": tokens}, include_unsteered=baseline,
    )


# ── the arithmetic ───────────────────────────────────────────────────────────────────────────


class TestCountGenerations:
    def test_compare_counts_the_baseline_every_feature_and_every_extra_strength(self):
        assert steering_budget.count_generations("compare", _compare(10, n=3).model_dump()) == 4
        assert steering_budget.count_generations("compare", _compare(10, n=3, extra=2).model_dump()) == 10
        assert steering_budget.count_generations("compare", _compare(10, n=3, baseline=False).model_dump()) == 3

    def test_sweep_counts_the_baseline_and_each_strength(self):
        req = SteeringStrengthSweepRequest(sae_id="s", prompt="p", feature_idx=1, layer=1,
                                           strength_values=[0, 5, 10, 20])
        assert steering_budget.count_generations("sweep", req.model_dump()) == 5

    def test_combined_is_the_baseline_plus_one_pass(self):
        req = CombinedSteeringRequest(sae_id="s", prompt="p", selected_features=_features(7))
        assert steering_budget.count_generations("combined", req.model_dump()) == 2
        req = CombinedSteeringRequest(sae_id="s", prompt="p", selected_features=_features(7),
                                      include_baseline=False)
        assert steering_budget.count_generations("combined", req.model_dump()) == 1

    def test_an_unknown_kind_is_refused(self):
        with pytest.raises(ValueError):
            steering_budget.count_generations("other", {})


class TestRequestBudget:
    def test_it_is_base_plus_per_token_times_tokens_times_generations(self):
        runtime_settings.apply({"steering_timeout_seconds": 100, "steering_seconds_per_token": 0.5})
        # 4 generations x 1024 tokens x 0.5 s x (1 + 1024/1024) = 4096 s, + 100 base.
        assert steering_budget.request_budget_seconds("compare", _compare(1024).model_dump()) == 4196

    def test_the_token_term_grows_with_length_for_uncached_generation(self):
        """Review 2026-12-05: Gemma-2 runs WITHOUT the KV cache under hooks, so a generation costs
        O(n^2); a linear per-token figure fell ~30 s short per 2048-token generation (estimate in
        steering_budget.LENGTH_SCALE_TOKENS). Pin the multiplier: x1.1 at 102 tokens, x3 at 2048."""
        assert steering_budget.token_seconds(2048, 0.1) == pytest.approx(0.1 * 2048 * 3)
        assert steering_budget.token_seconds(1024, 0.1) == pytest.approx(0.1 * 1024 * 2)
        assert steering_budget.token_seconds(0, 0.1) == 0
        # Doubling the tokens more than doubles the time (the quadratic term is live).
        assert steering_budget.token_seconds(2048, 0.1) > 2.5 * steering_budget.token_seconds(1024, 0.1)
        # Default settings, one 2048-token generation, must clear the ~235 s estimate with headroom.
        assert steering_budget.request_budget_seconds("combined", {"generation_params": {"max_new_tokens": 2048},
                                                                   "include_baseline": False}) >= 120 + 600

    def test_it_grows_with_max_new_tokens(self):
        short = steering_budget.request_budget_seconds("compare", _compare(100).model_dump())
        long = steering_budget.request_budget_seconds("compare", _compare(2048).model_dump())
        assert long > short
        # The default figures (120 s, 0.1 s/token): 120 + 0.1 x 2048 x 3 x 4.
        assert long == 120 + int(-(-0.1 * 2048 * 3 * 4 // 1))

    def test_num_samples_multiplies_the_work(self):
        req = _compare(1024, n=1).model_dump()
        one = steering_budget.request_budget_seconds("compare", req)
        req["generation_params"]["num_samples"] = 3
        # Whole seconds are rounded up once per request, so allow that one second.
        assert abs((steering_budget.request_budget_seconds("compare", req) - 120) - 3 * (one - 120)) <= 2

    def test_it_reads_both_runtime_settings(self):
        req = _compare(500).model_dump()
        runtime_settings.apply({"steering_seconds_per_token": 0.2})
        a = steering_budget.request_budget_seconds("compare", req)
        runtime_settings.apply({"steering_seconds_per_token": 0.4, "steering_timeout_seconds": 300})
        b = steering_budget.request_budget_seconds("compare", req)
        # 4 generations x 500 tokens x (1 + 500/1024).
        f = 4 * 500 * (1 + 500 / 1024)
        assert (a, b) == (120 + int(-(-0.2 * f // 1)), 300 + int(-(-0.4 * f // 1)))

    def test_the_ceiling_holds(self):
        runtime_settings.apply({"steering_seconds_per_token": 5.0})
        req = _compare(2048, n=20, extra=3).model_dump()
        assert steering_budget.request_budget_seconds("compare", req) == steering_budget.BUDGET_CEILING_SECONDS

    def test_celery_limits_sit_past_the_budget(self):
        assert steering_budget.celery_time_limits(1000) == {"soft_time_limit": 1030, "time_limit": 1060}


# ── the watchdog: per generation, scaled by that generation's tokens ───────────────────────────


def test_the_watchdog_scales_with_the_generations_tokens(monkeypatch):
    from src.services import steering_service

    monkeypatch.setattr(steering_service, "_generation_watchdog", None)
    monkeypatch.setattr(steering_service.GenerationWatchdog, "start", lambda self: None)
    runtime_settings.apply({"steering_timeout_seconds": 120, "steering_seconds_per_token": 0.1})
    watchdog = steering_service.get_generation_watchdog()

    watchdog.start_generation(max_new_tokens=100)
    assert watchdog.hard_timeout == pytest.approx(120 + 0.1 * 100 * (1 + 100 / 1024) + 30)
    watchdog.end_generation()

    watchdog.start_generation(max_new_tokens=2048)
    assert watchdog.hard_timeout == pytest.approx(120 + 0.1 * 2048 * 3 + 30)
    watchdog.end_generation()


# ── the route: returns the budget and scales the Celery limits ──────────────────────────────


@pytest.fixture
def _bypass_gates():
    with patch("src.api.v1.endpoints.steering._rate_limiter") as rl, patch(
        "src.api.v1.endpoints.steering._ensure_steering_worker_running",
        new=AsyncMock(return_value=(True, 123)),
    ):
        rl.is_allowed.return_value = True
        yield


def _sae():
    s = MagicMock()
    s.status = "ready"
    s.local_path = "saes/sae_A"
    s.n_features = 100
    s.layer = 13
    s.d_model = 16
    s.architecture = "jumprelu"
    s.model_id = "m1"
    s.model_name = "m1"
    return s


def _http_request():
    r = MagicMock()
    r.client = MagicMock(host="127.0.0.1")
    r.headers = {}
    return r


def _cases(tokens):
    return [
        ("compare", endpoints.submit_async_steering_comparison, "steering_compare_task",
         SteeringComparisonRequest(sae_id="sae_A", model_id="m1", prompt="hi",
                                   selected_features=_features(3),
                                   generation_params={"max_new_tokens": tokens})),
        ("sweep", endpoints.submit_async_strength_sweep, "steering_sweep_task",
         SteeringStrengthSweepRequest(sae_id="sae_A", model_id="m1", prompt="hi", feature_idx=1, layer=13,
                                      strength_values=[0, 10, 20],
                                      generation_params={"max_new_tokens": tokens})),
        ("combined", endpoints.submit_async_combined_steering, "steering_combined_task",
         CombinedSteeringRequest(sae_id="sae_A", model_id="m1", prompt="hi",
                                 selected_features=_features(3),
                                 generation_params={"max_new_tokens": tokens})),
    ]


async def _submit(submit, task_name, req):
    async def get_sae(db, sid):
        return _sae()

    row = SimpleNamespace(id="m1", quantization=None, file_path="models/m1", repo_id="org/m1", name="m1")
    with patch("src.api.v1.endpoints.steering.SAEManagerService.get_sae", new=get_sae), patch(
        "src.api.v1.endpoints.steering.settings"
    ) as st, patch(
        "src.api.v1.endpoints.steering.ModelService.get_model", new=AsyncMock(return_value=row)
    ), patch("src.api.v1.endpoints.steering.steering_model_quantization", return_value=None), patch(
        f"src.workers.steering_tasks.{task_name}"
    ) as task:
        st.resolve_data_path.return_value = MagicMock(exists=MagicMock(return_value=True))
        task.apply_async.return_value = MagicMock(id="task-1")
        response = await submit(req, _http_request(), db=MagicMock())
    return response, task


@pytest.mark.asyncio
@pytest.mark.parametrize("index", [0, 1, 2], ids=["compare", "sweep", "combined"])
async def test_every_route_returns_the_budget_and_scales_the_task_limits(_bypass_gates, index):
    runtime_settings.apply({"steering_timeout_seconds": 120, "steering_seconds_per_token": 0.1})
    budgets = []
    for tokens in (100, 2048):
        kind, submit, task_name, req = _cases(tokens)[index]
        response, task = await _submit(submit, task_name, req)
        expected = steering_budget.request_budget_seconds(kind, req.model_dump(mode="json"))
        assert response.timeout_budget_seconds == expected
        assert task.apply_async.call_count == 1
        call = task.apply_async.call_args.kwargs
        assert call["soft_time_limit"] == expected + 30
        assert call["time_limit"] == expected + 60
        budgets.append(expected)
    # 2048 tokens must buy more time than 100: the defect was a budget that did not move.
    assert budgets[1] > budgets[0] + 100


@pytest.mark.asyncio
async def test_the_compare_budget_counts_every_generation(_bypass_gates):
    runtime_settings.apply({"steering_timeout_seconds": 120, "steering_seconds_per_token": 0.1})
    _, submit, task_name, req = _cases(1024)[0]
    response, _ = await _submit(submit, task_name, req)
    # baseline + 3 features = 4 generations x 1024 tokens x 0.1 s x 2.
    assert response.timeout_budget_seconds == 120 + int(-(-0.1 * 1024 * 2 * 4 // 1))


async def test_the_status_route_reports_the_per_token_figure(monkeypatch):
    monkeypatch.setattr(endpoints, "get_steering_service",
                        lambda: SimpleNamespace(_loaded_models={}, _loaded_saes={}))
    runtime_settings.apply({"steering_seconds_per_token": 0.25})
    assert (await endpoints.get_steering_status())["seconds_per_token"] == 0.25
