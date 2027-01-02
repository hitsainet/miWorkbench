"""ENH-019 071: a REAL MLP probe on the tiny pipeline (`wsp_pipeline`), its real held-out captures and a real built
`mlp_probe` bundle, shared by the 071 tests (bundle, baselines, scoring, import).

The run is the linear world's run with `config["architecture"] = {"type": "mlp", ...}` (069's training path), so every
file is written by production code: the probe's safetensors by the trainer, the captures by `capture_one` (parity
included, with the permuted-input control on the MLP head), the bundle by `build_bundle`. `wsp_mlp_enabled` is turned
on through the runtime overlay for the module (the gate is under test elsewhere) and restored after.

Import the fixtures by name, as `wsp_pipeline`'s are imported (`from tests.support.wsp_nonlinear_world import ...`),
together with the `wsp_pipeline` fixtures they depend on.
"""
from __future__ import annotations

import pytest

from tests.support.wsp_pipeline import capture_all, make_world, new_bundle, run_probe

#: The MLP head every 071 test trains: small enough for the tiny model's d_model, two hidden layers so the layout has
#: `layers.0`, `layers.1` and `layers.2`, and few epochs so the fixture stays fast.
MLP_PARAMS = {"hidden_widths": [8, 4], "activation": "relu", "norm": "none", "norm_eps": 1e-5, "dropout": 0.0,
              "lr": 1e-2, "weight_decay": 0.0, "epochs": 60, "patience": 60}


def make_mlp_world(db, practice_arrow, heldout_path, params=None, **kwargs):
    """`make_world` with the run trained as an MLP probe (069: `config.architecture`)."""
    world = make_world(db, practice_arrow, heldout_path, **kwargs)
    run = world["run"]
    run.config = {**run.config, "architecture": {"type": "mlp", "params": dict(params or MLP_PARAMS)}}
    db.commit()
    return world


@pytest.fixture(scope="module")
def mlp_gate_on():
    """`wsp_mlp_enabled` on for the module through the runtime overlay (the production reader); reset after."""
    from src.core import runtime_settings

    runtime_settings.apply({"wsp_mlp_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture(scope="module")
def mlp_world(pipeline_db, arrow_dataset, heldout_arrow):
    return make_mlp_world(pipeline_db, arrow_dataset, heldout_arrow)


@pytest.fixture(scope="module")
def mlp_probe(pipeline_db, mlp_world, tiny_lm, tiny_tokenizer, wsp_data_dir):
    probe = run_probe(pipeline_db, mlp_world, tiny_lm, tiny_tokenizer)
    assert probe.architecture == "mlp", probe.architecture
    return probe


@pytest.fixture(scope="module")
def mlp_captures(pipeline_db, mlp_probe, tiny_lm, tiny_tokenizer):
    return capture_all(pipeline_db, mlp_probe, tiny_lm, tiny_tokenizer)


@pytest.fixture(scope="module")
def mlp_built(pipeline_db, mlp_probe, mlp_captures, tiny_tokenizer, mlp_gate_on):
    """`(bundle row, build result)` for a real `mlp_probe` bundle."""
    from src.services.wsp_bundle import build_bundle

    bundle = new_bundle(pipeline_db, mlp_probe)
    result = build_bundle(pipeline_db, bundle, tokenizer=tiny_tokenizer, max_seconds=120)
    pipeline_db.refresh(bundle)
    return bundle, result
