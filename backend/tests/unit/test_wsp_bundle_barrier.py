"""ENH-019 071 FTASKS 7.1, 7.2, 7.3, 1.4a on a REAL barrier probe (`tests.support.wsp_barrier_world`): 070's trainer,
real captures, a real built `barrier_probe` bundle, validated against miForge 034-B's bundle schema as vendored here.

* the bundle: `bundle_kind: "barrier_probe"`, `function.kind: "barrier_probe/v1"`, `function.barrier` as 034-B built
  `BarrierFn` (`barriers` = the concept names in index order, `merge: "lse"`, `score: "max_violation"`, the shared
  `widths`, `kappa`, `delta`, `epsilon` = 070's chosen margin), `linear_probe`/`sae_fn` null; the tensor table is
  `mean`, `std`, then `barrier.0.layers.*` … `barrier.1.layers.*` in index order, every `barrier.*` editable;
* `heldout_ref`: every labelled set's `positives`/`negatives` equal its capture's untruncated label sums; the
  calibration set carries neither;
* the sealed sensitivity is `sensitive` with the `barrier_floor` entry (no source is marked), and the LIVE read
  (`bundle_sensitivity_now`, what miForge reads at push time) applies the same floor;
* the eval capture's `concepts.npy` is each unsafe row's topic, -1 for a safe row; the calibration capture's is all -1;
  a view that loses its snapshot refuses the capture plan `capture_concepts_missing` before any GPU work;
* with `wsp_barrier_enabled` turned off, a queued build refuses `wsp_phase_not_enabled`.

Controls (barrier part of `0xcc/reviews/071_implementation_controls_2026-12-28.md`): delete the gate call → the off
build reads `ready` → red; drop the floor call in `build_bundle` → the sealed test red; drop the live floor →
the live test red; drop the `concepts` array from `write_capture` → the concepts test red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("datasets")

from tests.support.wsp_barrier_world import (  # noqa: E402,F401 (fixtures)
    BARRIER_PARAMS,
    CONCEPTS,
    barrier_built,
    barrier_captures,
    barrier_gate_on,
    barrier_probe,
    barrier_world,
    topic_codes,
)
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    new_bundle,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_data_dir,
)


def test_the_barrier_bundle_is_ready_and_validates(barrier_built):
    from src.services.wsp_bundle import kind_errors, schema_errors

    bundle, result = barrier_built
    assert (bundle.status, result["status"]) == ("ready", "ready"), (bundle.error, result)
    assert bundle.bundle_kind == "barrier_probe" == bundle.manifest["bundle_kind"]
    assert schema_errors(bundle.manifest) == [] and kind_errors(bundle.manifest) == []


def test_the_function_block_is_034Bs_barrier_fn(barrier_built, barrier_probe):
    function = barrier_built[0].manifest["function"]
    assert function["kind"] == "barrier_probe/v1"
    assert function["linear_probe"] is None and function["sae_fn"] is None and "mlp_probe" not in function
    block = function["barrier"]
    per = BARRIER_PARAMS["per_barrier"]
    assert block["barriers"] == CONCEPTS and block["merge"] == "lse" and block["score"] == "max_violation"
    assert block["widths"] == per["hidden_widths"] and block["activation"] == per["activation"]
    assert block["norm"] == per["norm"] and block["kappa"] == BARRIER_PARAMS["kappa"]
    assert block["delta"] == BARRIER_PARAMS["delta"] and block["layer"] == barrier_probe.layer
    assert block["epsilon"] == barrier_probe.architecture_params.get("eps_margin")
    assert "rule" not in block and "params" not in block


def test_the_block_maps_back_to_the_probes_head(pipeline_db, barrier_built, barrier_probe):
    """`architecture_params_of` reads the block back into the registry's declaration: the head built from the bundle's
    `heads.safetensors` through it scores token activations bit for bit as the probe's own stored head does."""
    import torch

    from src.services.probe_monitor_run import load_probe
    from src.services.wsp_score import _parent_arrays, architecture_params_of, to_head

    bundle = barrier_built[0]
    params = architecture_params_of(bundle.manifest)
    assert params["k"] == 2 and params["concepts"] == CONCEPTS
    head = to_head(_parent_arrays(bundle), barrier_probe.layer, bundle.manifest)
    stored, _trained = load_probe(pipeline_db, barrier_probe.id)
    assert head.type == "barrier_mlp" and head.k == stored.k == 2
    x = torch.randn(7, int(head.mean.shape[0]), generator=torch.Generator().manual_seed(5))
    assert torch.equal(head.token_scores(x), stored.token_scores(x))


def test_the_tensor_table_is_barrier_by_barrier(barrier_built):
    names = [t["name"] for t in barrier_built[0].manifest["tensors"]]
    assert names[:2] == ["mean", "std"]
    assert names[2:] == [f"barrier.{k}.layers.{i}.{p}" for k in range(2) for i in range(2) for p in ("weight", "bias")]
    editable = {t["name"]: t["editable"] for t in barrier_built[0].manifest["tensors"]}
    assert editable["mean"] is False and editable["std"] is False
    assert all(editable[n] for n in names[2:])


def test_heldout_sets_carry_untruncated_label_counts(barrier_built, barrier_captures):
    by_id = {c.dataset_id: c for c in barrier_captures}
    for entry in barrier_built[0].manifest["heldout_ref"]["sets"]:
        capture = by_id[entry["view_id"]]
        if capture.role == "calibration":
            assert "positives" not in entry and "negatives" not in entry
            continue
        from pathlib import Path

        labels = np.load(Path(capture.dir_path) / "labels.npy")
        truncated = np.load(Path(capture.dir_path) / "truncated.npy").astype(bool)
        assert entry["positives"] == int((labels[~truncated] == 1).sum())
        assert entry["negatives"] == int((labels[~truncated] == 0).sum())
        assert entry["positives"] > 0 and entry["negatives"] > 0


def test_the_sealed_sensitivity_carries_the_floor(barrier_built, barrier_probe):
    bundle = barrier_built[0]
    assert bundle.sensitivity == "sensitive" == bundle.manifest["sensitivity"]["value"]
    assert {"source": "barrier_floor", "ref": barrier_probe.id, "value": "sensitive"} in bundle.sensitivity_basis


def test_the_live_sensitivity_applies_the_floor(pipeline_db, barrier_built, barrier_probe):
    """miForge reads the LIVE value at push time (P41): it must floor a barrier bundle as the build did; a source
    that no longer resolves raises to `unknown` but never lowers `sensitive` (pre-existing defect, fixed)."""
    from src.api.v1.endpoints.wsp import bundle_sensitivity_now

    bundle = barrier_built[0]
    live = bundle_sensitivity_now(pipeline_db, bundle)
    assert live["value"] == "sensitive"
    assert {"source": "barrier_floor", "ref": barrier_probe.id, "value": "sensitive"} in live["basis"]
    gone = SimpleNamespace(id=bundle.id, probe_id=bundle.probe_id, bundle_kind=bundle.bundle_kind,
                           manifest=bundle.manifest, capture_ids=list(bundle.capture_ids) + ["wac_gone"],
                           lens_slug=None)
    unresolved = bundle_sensitivity_now(pipeline_db, gone)
    assert unresolved["unresolved"] and unresolved["value"] == "sensitive"


def test_captures_write_each_unsafe_rows_concept(barrier_captures):
    from pathlib import Path

    seen = set()
    for capture in barrier_captures:
        directory = Path(capture.dir_path)
        concepts = np.load(directory / "concepts.npy")
        labels = np.load(directory / "labels.npy")
        positions = np.load(directory / "positions.npy")
        assert concepts.dtype == np.int16 and concepts.shape == labels.shape
        assert (concepts[labels == 0] == -1).all()
        if capture.role == "calibration":
            assert (concepts == -1).all()
            continue
        codes = topic_codes(int(positions.max()) + 1)
        assert concepts[labels == 1].tolist() == [int(codes[p]) for p in positions[labels == 1]]
        seen.update(concepts[labels == 1].tolist())
    assert seen == {0, 1}, "both concepts hold unsafe held-out rows"


def test_a_view_without_the_snapshot_refuses_the_plan(pipeline_db, barrier_probe, barrier_captures, barrier_world):
    from src.services.wsp_capture import CaptureRefused, plan_capture

    view = barrier_world["eval"]
    kept = dict(view.column_snapshots)
    try:
        view.column_snapshots = {}
        pipeline_db.commit()
        with pytest.raises(CaptureRefused) as refused:
            plan_capture(pipeline_db, barrier_probe)
        assert refused.value.code == "capture_concepts_missing" and refused.value.status == 409
    finally:
        view.column_snapshots = kept
        pipeline_db.commit()


def test_a_build_refuses_when_the_key_is_turned_off(pipeline_db, barrier_probe, barrier_built, tiny_tokenizer):
    from src.core import runtime_settings
    from src.services.wsp_bundle import build_bundle_row

    runtime_settings.apply({"wsp_barrier_enabled": False})
    try:
        bundle = new_bundle(pipeline_db, barrier_probe)
        result = build_bundle_row(pipeline_db, bundle.id, tokenizer=tiny_tokenizer, max_seconds=120)
    finally:
        runtime_settings.apply({"wsp_barrier_enabled": True})
    assert result["status"] == "failed" and result["refused"]["code"] == "wsp_phase_not_enabled"
    assert result["refused"]["setting"] == "wsp_barrier_enabled"
