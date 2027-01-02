"""ENH-019 071 barrier half: a REAL barrier probe (070's trainer) on the tiny pipeline (`wsp_pipeline`), its real
held-out captures and a real built `barrier_probe` bundle, shared by the 071 barrier tests.

The run is the linear world's run with `config["architecture"] = {"type": "barrier_mlp", ...}` and the `max` rule (the
only rule 070 allows a barrier). Its K = 2 barriers are named by a concept column, `topic`, stored as a REAL column
snapshot (`view_columns._write_column`, the writer every view snapshot goes through; `load` checks its digest) on the
training view and the held-out view: row i's topic is "a" when (i // 2) is even, else "b", so both concepts hold
unsafe rows. Every file is written by production code: the probe's safetensors by the barrier trainer, the captures
(with `concepts.npy`) by `capture_one`, the bundle by `build_bundle`. `wsp_barrier_enabled` is turned on through the
runtime overlay for the module and restored after.

Import the fixtures by name, with the `wsp_pipeline` fixtures they depend on.
"""
from __future__ import annotations

import numpy as np
import pytest

from tests.support.wsp_pipeline import HELDOUT_ROWS, capture_all, make_world, new_bundle, run_probe

CONCEPT_COLUMN = "topic"
CONCEPTS = ["a", "b"]
#: K = 2 small barriers, one (eps, lambda) point and a few passes, so the fixture stays fast.
BARRIER_PARAMS = {
    "k": 2, "concepts": CONCEPTS, "concept_column": CONCEPT_COLUMN, "training_mode": "joint",
    "per_barrier": {"hidden_widths": [8], "activation": "relu", "norm": "none", "norm_eps": 1e-5, "dropout": 0.0},
    "kappa": 100.0, "delta": 0.0, "eps_grid": [0.1], "lambda_grid": [1.0], "lr": 1e-2, "batch_tokens": 512,
    "max_passes": 5, "patience": 5,
}


def topic_codes(n_rows: int) -> np.ndarray:
    """Row i's code in `CONCEPTS`: 0 ("a") when (i // 2) is even, else 1 ("b")."""
    return np.asarray([(i // 2) % 2 for i in range(n_rows)], dtype=np.int32)


def snapshot_topic(db, view, n_rows: int) -> None:
    """Store `topic` on `view` through the real snapshot writer."""
    from src.services import view_columns

    entry = view_columns._write_column(view_columns.view_dir(view.id), CONCEPT_COLUMN, topic_codes(n_rows),
                                       list(CONCEPTS))
    view.column_snapshots = {**dict(view.column_snapshots or {}), CONCEPT_COLUMN: entry}
    db.commit()


def make_barrier_world(db, practice_arrow, heldout_path, params=None, **kwargs):
    """`make_world` with the run trained as a barrier probe (070: `config.architecture`, rule `max`) and the concept
    column snapshotted on the training and held-out views."""
    from datasets import load_from_disk

    world = make_world(db, practice_arrow, heldout_path, **kwargs)
    run = world["run"]
    run.config = {**run.config, "rules": ["max"],
                  "architecture": {"type": "barrier_mlp", "params": dict(params or BARRIER_PARAMS)}}
    db.commit()
    snapshot_topic(db, world["train"], len(load_from_disk(str(practice_arrow))))
    snapshot_topic(db, world["eval"], HELDOUT_ROWS)
    return world


@pytest.fixture(scope="module")
def barrier_gate_on():
    """`wsp_barrier_enabled` on for the module through the runtime overlay (the production reader); reset after."""
    from src.core import runtime_settings

    runtime_settings.apply({"wsp_barrier_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture(scope="module")
def barrier_world(pipeline_db, arrow_dataset, heldout_arrow, wsp_data_dir):
    return make_barrier_world(pipeline_db, arrow_dataset, heldout_arrow)


@pytest.fixture(scope="module")
def barrier_probe(pipeline_db, barrier_world, tiny_lm, tiny_tokenizer, wsp_data_dir):
    probe = run_probe(pipeline_db, barrier_world, tiny_lm, tiny_tokenizer)
    assert probe.architecture == "barrier_mlp", probe.architecture
    return probe


@pytest.fixture(scope="module")
def barrier_captures(pipeline_db, barrier_probe, tiny_lm, tiny_tokenizer):
    return capture_all(pipeline_db, barrier_probe, tiny_lm, tiny_tokenizer)


@pytest.fixture(scope="module")
def barrier_built(pipeline_db, barrier_probe, barrier_captures, tiny_tokenizer, barrier_gate_on):
    """`(bundle row, build result)` for a real `barrier_probe` bundle."""
    from src.services.wsp_bundle import build_bundle

    bundle = new_bundle(pipeline_db, barrier_probe)
    result = build_bundle(pipeline_db, bundle, tokenizer=tiny_tokenizer, max_seconds=120)
    pipeline_db.refresh(bundle)
    return bundle, result
