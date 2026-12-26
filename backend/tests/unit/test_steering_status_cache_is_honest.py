"""GET /steering/status says where steering holds models, not a count nothing fills.

The route reported `cache.loaded_models`/`loaded_saes` from the API process's own
SteeringService. Steering never loads there: each task runs in a fresh GPU
worker that loads its model and SAE and exits (workers/steering_tasks.py), so
the counts read zero while a worker held a model. The field now says the
models live in per-task workers and that nothing persists between tasks.

NEGATIVE CONTROL (2026-12-20): with the old cache_info block restored this
test failed (no `held_in`, and the API-process counts were reported);
restored from saved bytes (cp + cmp).
"""

from types import SimpleNamespace

from src.api.v1.endpoints import steering as steering_ep


async def test_the_status_cache_names_the_per_task_worker(monkeypatch):
    # Even if the API process's service held something, the route must not report it as the steering cache.
    monkeypatch.setattr(
        steering_ep, "get_steering_service",
        lambda: SimpleNamespace(_loaded_models={"m_api": object()}, _loaded_saes={"s_api": object()}),
    )

    cache = (await steering_ep.get_steering_status())["cache"]

    assert cache["held_in"] == "per_task_worker"
    assert cache["persistent"] is False
    assert "exits" in cache["note"]
    assert not {"loaded_models", "loaded_saes", "model_ids", "sae_ids"} & set(cache)
