"""057 FR-057.8 (review of 057-B, item 3): steering builds a cfg-less SAE from the row's recorded k and normalisation.

The endpoint resolves each referenced SAE row into a SaeMeta dict carrying ``recorded_build_args``' ``top_k`` and
``normalize_activations``; the worker forwards them through ``load_sae`` into ``build_steering_sae`` on every path
(combined, compare, sweep), as capture and extraction do.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch


def _row(sae_id="sae_topk"):
    return SimpleNamespace(
        id=sae_id, status="ready", local_path="saes/" + sae_id, layer=3, hook_type="residual", n_features=16,
        d_model=8, architecture="topk",
        sae_metadata={"training_hyperparameters": {"top_k": 5, "normalize_activations": "none"}})


@pytest.mark.asyncio
async def test_the_resolver_puts_the_rows_recorded_k_and_normalisation_in_the_worker_map():
    from src.api.v1.endpoints import steering

    row = _row()

    async def get_sae(db, sid):
        return row

    request = SimpleNamespace(sae_id=row.id, selected_features=[SimpleNamespace(feature_idx=1, layer=3,
                                                                                 sae_id=row.id)])
    with patch.object(steering.SAEManagerService, "get_sae", new=get_sae), \
            patch.object(steering, "settings") as settings:
        settings.resolve_data_path.return_value = MagicMock(exists=MagicMock(return_value=True))
        meta_map = await steering.resolve_referenced_saes(request, row, db=None)
    assert meta_map[row.id]["top_k"] == 5
    assert meta_map[row.id]["normalize_activations"] == "none"


class _Stop(Exception):
    pass


@pytest.mark.asyncio
async def test_load_sae_forwards_the_recorded_args_to_the_builder(monkeypatch):
    from src.services import steering_service as ss

    calls = []

    def spy(sae_path, **kwargs):
        calls.append(kwargs)
        raise _Stop

    monkeypatch.setattr(ss, "build_steering_sae", spy)
    service = object.__new__(ss.SteeringService)
    service._loaded_saes = {}
    service._device = torch.device("cpu")
    with pytest.raises(_Stop):
        await service.load_sae(Path("/nowhere"), "s", architecture="topk", top_k=5, normalize_activations="none")
    assert len(calls) == 1
    assert calls[0]["top_k"] == 5 and calls[0]["normalize_activations"] == "none"


def test_meta_build_args_reads_dicts_and_saemeta():
    from src.services.steering_service import SaeMeta, meta_build_args

    meta = SaeMeta(sae_id="s", sae_path="/p", top_k=5, normalize_activations="none")
    want = {"top_k": 5, "normalize_activations": "none"}
    assert meta_build_args({"s": meta}, "s") == want
    assert meta_build_args({"s": {"top_k": 5, "normalize_activations": "none"}}, "s") == want
    assert meta_build_args(None, "s") == {}


def _load_sae_calls(func):
    tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "load_sae"]


@pytest.mark.parametrize("name", ["generate_comparison", "generate_strength_sweep"])
def test_the_single_sae_paths_pass_the_recorded_args(name):
    from src.services.steering_service import SteeringService

    calls = _load_sae_calls(getattr(SteeringService, name))
    assert len(calls) == 1, name
    spread = [k.value for k in calls[0].keywords if k.arg is None]
    assert len(spread) == 1 and isinstance(spread[0], ast.Call) and spread[0].func.id == "meta_build_args"
    assert [ast.unparse(a) for a in spread[0].args] == ["sae_meta_map", "request.sae_id"]


def test_the_multi_sae_path_passes_the_metas_recorded_args():
    from src.services.steering_service import SteeringService

    calls = _load_sae_calls(SteeringService.resolve_sae_map)
    kw = {k.arg: ast.unparse(k.value) for c in calls for k in c.keywords if k.arg}
    assert kw.get("top_k") == "meta.top_k" and kw.get("normalize_activations") == "meta.normalize_activations"


def test_the_sweep_task_and_wrapper_forward_the_map():
    from src.services.steering_service import SteeringService
    from src.workers import steering_tasks

    for func, callee in ((steering_tasks.steering_sweep_task, "generate_strength_sweep_sync"),
                         (steering_tasks.steering_compare_task, "generate_comparison_sync"),
                         (SteeringService.generate_strength_sweep_sync, "generate_strength_sweep")):
        src = inspect.getsource(getattr(func, "run", func))
        tree = ast.parse(textwrap.dedent(src))
        call = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == callee]
        assert len(call) == 1, callee
        kw = {k.arg: ast.unparse(k.value) for k in call[0].keywords}
        assert kw.get("sae_meta_map") == "sae_meta_map", callee


def test_build_steering_sae_uses_the_recorded_normalisation_with_no_cfg(tmp_path, monkeypatch):
    from src.services import steering_service as ss

    seen = {}

    def fake_build(config, state_dict, **kwargs):
        seen.update(kwargs)
        raise _Stop

    monkeypatch.setattr("src.services.sae_loading.build_loaded_sae", fake_build)
    from safetensors.torch import save_file

    save_file({"model.encoder.weight": torch.zeros(16, 8), "model.decoder.weight": torch.zeros(8, 16)},
              str(tmp_path / "checkpoint.safetensors"))
    for given, want in (("none", "none"), (None, "constant_norm_rescale")):
        seen.clear()
        with pytest.raises(_Stop):
            ss.build_steering_sae(tmp_path, layer=0, architecture="topk", sae_id="s", top_k=5,
                                  normalize_activations=given)
        assert seen["normalize_activations"] == want and seen["top_k"] == 5
