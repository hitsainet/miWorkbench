"""070 FR-070.13: the barrier forecast terms (`probe_run_memory.barrier_forecast`, `probe_run_time_forecast`
`.architecture_key` and `.forecast_acceptance`) and the head-size refusal at K (D070-18, FTID §7 item 9a)."""
from __future__ import annotations

import pytest

from src.ml import probe_architectures as arch

D = 4096
#: FTDD §4.1, the paper's figures at d = 4096.
PER_BARRIER = 11_152_897


def test_paper_head_bytes_at_k():
    for k, data in ((1, 44_644_356), (4, 178_479_120), (14, 624_595_000)):
        assert arch.head_bytes("barrier_mlp", {"k": k}, D) == data
        assert arch.parameter_count("barrier_mlp", {"k": k}, D) == k * PER_BARRIER


def test_k_scales_the_size():
    """The size has the K factor: K × per-barrier bytes + the shared statistics, exactly."""
    from src.services.probe_run_memory import barrier_forecast

    one, four, fourteen = (barrier_forecast({"k": k}, D) for k in (1, 4, 14))
    shared = 2 * 4 * D
    for k, f in ((1, one), (4, four), (14, fourteen)):
        assert f["head_bytes"] == k * 4 * PER_BARRIER + shared
        assert f["parameter_count"] == k * PER_BARRIER
        assert f["definition_bytes_estimate"] == arch.definition_bytes_estimate("barrier_mlp", {"k": k}, D)
    assert fourteen["definition_bytes_estimate"] > 13 * one["head_bytes"]


def test_training_memory_is_sixteen_bytes_per_number_plus_snapshots_and_activations():
    from src.services import probe_monitor_trainer as trainer
    from src.services.probe_run_memory import barrier_forecast

    f = barrier_forecast({"k": 4}, D)
    assert f["training_bytes"] == 16 * 4 * PER_BARRIER          # ≈ 0.7 GB at the default K = 4 (FTDD §4.1)
    assert 0.70e9 < f["training_bytes"] < 0.72e9
    assert f["snapshot_bytes"] == 8 * 4 * PER_BARRIER
    slots = max(512, trainer.slots_for(D))
    assert f["activation_bytes"] == arch.training_activation_bytes("barrier_mlp", {"k": 4}, slots)
    assert f["memory_bytes"] == f["training_bytes"] + f["snapshot_bytes"] + f["activation_bytes"]
    assert 2.4e9 < barrier_forecast({"k": 14}, D)["training_bytes"] < 2.6e9   # ≈ 2.5 GB at K = 14


def test_head_term_reaches_forecast_memory():
    from types import SimpleNamespace

    from src.services.probe_run_memory import barrier_forecast, head_activation_bytes

    context = SimpleNamespace(architecture="barrier_mlp", architecture_params={"k": 2})
    assert head_activation_bytes(context, 64) == barrier_forecast({"k": 2}, 64)["memory_bytes"] > 0


def test_sweep_work_is_fits_times_passes_times_tokens():
    from src.services.probe_run_memory import barrier_forecast

    f = barrier_forecast({"eps_grid": [0.1, 0.5], "lambda_grid": [1, 2, 5], "max_passes": 7}, 64, train_tokens=1000)
    assert (f["fits"], f["passes"], f["token_passes"]) == (6, 42, 42_000)
    assert barrier_forecast({}, 64)["token_passes"] is None


def test_no_borrowed_history_from_other_kinds():
    """The training rate of a barrier run comes only from barrier runs of its scale (`architecture_key`)."""
    from src.services.probe_run_time_forecast import architecture_key, comparable_runs

    def run(i, architecture):
        return {"id": f"r{i}", "model_id": "m", "status": "completed", "completed_at": f"2026-12-0{i}",
                "config": {"scope": "assistant", "architecture": architecture},
                "environment": {"stage_seconds": {"training": 10.0}}}

    barrier = {"type": "barrier_mlp", "params": {"k": 4}}
    history = [run(1, {"type": "linear", "params": {}}),
               run(2, {"type": "mlp", "params": {"hidden_widths": [2048, 1024, 512, 256]}}),
               run(3, {"type": "barrier_mlp", "params": {"k": 14}}),
               run(4, barrier)]
    key = architecture_key({"architecture": barrier})
    assert key[0] == "barrier_mlp" and key != architecture_key({"architecture": {"type": "barrier_mlp",
                                                                                  "params": {"k": 14}}})
    runs, _card = comparable_runs(history, model_id="m", scope="assistant", gpu=None, architecture=key)
    assert [r["id"] for r in runs] == ["r4"]


def test_forecast_acceptance_counts():
    from src.services.probe_run_time_forecast import forecast_acceptance

    f = forecast_acceptance(100, 5, 64)
    assert f["generations"] == 100 * 6 * 2
    assert f["generated_tokens"] == 100 * 6 * 64 * 2
    assert f["steered_tokens_max"] == 100 * 5 * 64 * 2       # α = 0 never steers
    assert f["time"] is None and "never borrowed" in f["time_reason"]
    sized = forecast_acceptance(10, 2, 8, d_model=D, params={"k": 4},
                                seconds_per_generated_token=0.01, seconds_per_steered_token=0.002)
    assert sized["head"]["backward_multiply_adds_per_steered_token"] == 2 * 4 * PER_BARRIER
    assert sized["time"] == {"generation_seconds": round(0.01 * 10 * 3 * 2 * 8, 1),
                             "steering_seconds_max": round(0.002 * 10 * 2 * 2 * 8, 1),
                             "seconds_max": round(0.01 * 480 + 0.002 * 320, 1)}
    with pytest.raises(ValueError):
        forecast_acceptance(0, 5, 64)


# ── the refusal at K, through the routes (FTASKS 5.1; FTID §7 item 9a) ─────────────────────────────────────────────


async def test_k14_refused_under_a_ceiling_that_admits_k1(client, async_session, tmp_path, monkeypatch):
    """A K = 14 paper-shaped request against a model whose weight bytes admit K = 1 is refused `head_too_large`
    (basis `checkpoint_headers`) with zero dispatch and zero rows; the setting raised admits it."""
    from types import SimpleNamespace

    import torch
    from safetensors.torch import save_file
    from sqlalchemy import select

    from src.api.v1.endpoints import probe_monitors as ep
    from src.core import runtime_settings
    from src.core.config import settings
    from src.models.probe_monitor import ProbeMonitorRun
    from src.services import probe_size
    from tests.support.detector_fixtures import model_row
    from tests.unit.test_probe_architecture_routes import _view

    monkeypatch.setattr(settings, "data_dir", tmp_path, raising=False)
    runtime_settings.reset()
    probe_size._MEMO.clear()
    calls = []
    monkeypatch.setattr(ep, "gpu_delay", lambda task, gpu_request=None: (
        lambda **kw: calls.append(kw) or SimpleNamespace(id=f"t_{len(calls)}")))
    d = 8
    one = arch.definition_bytes_estimate("barrier_mlp", {"k": 1}, d)
    fourteen = arch.definition_bytes_estimate("barrier_mlp", {"k": 14}, d)
    floats = one // 4 + 1_000                                     # admits K = 1, not K = 14
    assert one <= floats * 4 < fourteen
    model = await model_row(async_session)
    model.architecture_config = {"hidden_size": d, "num_hidden_layers": 2}
    root = tmp_path / "models" / model.id
    root.mkdir(parents=True)
    save_file({"w": torch.zeros(floats)}, str(root / "model.safetensors"))
    model.file_path = str(root)
    await async_session.commit()
    view = await _view(client, async_session, tmp_path)
    try:
        def body(k):
            return {"model_id": model.id, "train_dataset_id": view["id"],
                    "config": {"architecture": {"type": "barrier_mlp", "params": {"k": k}}}}

        for route in ("/runs/forecast", "/runs"):
            r = await client.post(f"/api/v1/probe-monitors{route}", json=body(14))
            assert r.status_code == 422, r.text
            detail = r.json()["detail"]
            assert (detail["code"], detail["basis"], detail["bytes"]) == ("head_too_large", "checkpoint_headers",
                                                                         fourteen)
        assert calls == [] and (await async_session.execute(select(ProbeMonitorRun))).scalars().all() == []
        r = await client.post("/api/v1/probe-monitors/runs", json=body(1))
        assert r.status_code == 202, r.text
        runtime_settings.apply({"probe_definition_max_bytes": fourteen})
        probe_size._MEMO.clear()
        r = await client.post("/api/v1/probe-monitors/runs/forecast", json=body(14))
        assert r.status_code == 200, r.text
        assert r.json()["head_ceiling"]["basis"] == "override"
    finally:
        runtime_settings.reset()
        probe_size._MEMO.clear()
