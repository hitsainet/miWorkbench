"""ENH-019 071 FTASKS 1.2, 1.5: a REAL `mlp_probe` bundle built end to end from a real MLP probe (069's trainer) and its
real captures (`tests.support.wsp_nonlinear_world`), against miForge's bundle schema as vendored here.

* the row and the manifest say `bundle_kind: "mlp_probe"`; `function.mlp_probe` is the `mlp_probe/v1` block with the
  probe's own activation, widths and norm; `function.linear_probe` and `function.sae_fn` are null;
* the tensor table is the stored file's tensors in the file's order (`mean`, `std` first and never editable), each
  entry's digest that of the file's array;
* the manifest validates against the vendored schema; the same manifest with a `layers.*` tensor relabelled as a
  linear bundle does not (the schema, not this code, ties tensor names to the kind).

Kept apart from `test_wsp_bundle_nonlinear.py`, whose autouse fixture resets the runtime overlay per test: these share
one module-scoped build made with `wsp_mlp_enabled` on.
"""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("datasets")

from tests.support.wsp_nonlinear_world import (  # noqa: E402,F401 (fixtures)
    MLP_PARAMS,
    mlp_built,
    mlp_captures,
    mlp_gate_on,
    mlp_probe,
    mlp_world,
)
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_data_dir,
)


def test_the_mlp_bundle_is_ready_and_validates(mlp_built):
    from src.services.wsp_bundle import schema_errors

    bundle, result = mlp_built
    assert (bundle.status, result["status"]) == ("ready", "ready"), (bundle.error, result)
    assert bundle.bundle_kind == "mlp_probe" == bundle.manifest["bundle_kind"]
    assert schema_errors(bundle.manifest) == []


def test_the_function_block_is_mlp_probe_v1(mlp_built, mlp_probe):
    from src.services.wsp_bundle import function_block

    manifest = mlp_built[0].manifest
    kind, block = function_block(manifest)
    assert kind == "mlp_probe" and manifest["function"]["kind"] == "mlp_probe/v1"
    assert manifest["function"]["linear_probe"] is None and manifest["function"]["sae_fn"] is None
    assert block["activation"] == MLP_PARAMS["activation"] and block["norm"] == MLP_PARAMS["norm"]
    assert list(block["widths"]) == list(MLP_PARAMS["hidden_widths"])
    assert block["layer"] == mlp_probe.layer and block["rule"] == mlp_probe.rule


def test_the_description_says_the_rule_combines_token_scores(mlp_built, mlp_probe):
    """D31 attempt 1 (wsp_7ae34add859c, 2026-12-28): the editor read "rule mean over the standardised token
    activations" as averaging the input features and rewrote layers.0 into a uniform sum. The description says the
    network scores one token and the rule combines token SCORES."""
    text = mlp_built[0].manifest["function"]["description"]
    assert "scores one token at a time" in text
    assert f"the {mlp_probe.rule} of its token scores" in text
    assert "never input features" in text
    assert "over the standardised token activations" not in text


def test_the_tensor_table_is_the_file_in_order(mlp_built, mlp_probe):
    from safetensors import safe_open

    from src.core.config import settings
    from src.services.wsp_patch import tensor_sha256

    entries = mlp_built[0].manifest["tensors"]
    names = [e["name"] for e in entries]
    assert names[:2] == ["mean", "std"]
    assert {"layers.0.weight", "layers.0.bias", "layers.1.weight", "layers.1.bias", "layers.2.weight",
            "layers.2.bias"} <= set(names)
    assert {e["name"]: e["editable"] for e in entries if e["name"] in ("mean", "std")} == {"mean": False,
                                                                                           "std": False}
    assert all(e["editable"] for e in entries if e["name"].startswith("layers."))
    path = str(settings.resolve_data_path(mlp_probe.weights_path))
    with safe_open(path, framework="np") as handle:
        for entry in entries:
            array = handle.get_tensor(entry["name"])
            assert list(array.shape) == entry["shape"] and str(array.dtype) == entry["dtype"]
            assert tensor_sha256(array) == entry["sha256"]


def test_the_kind_check_ties_names_to_the_kind(mlp_built):
    """The vendored schema does not tie tensor names to the bundle kind (a relabelled manifest still validates there),
    so `kind_errors` does, and `build_manifest` refuses on it: a `layers.*` tensor on a linear bundle, a missing
    layer or a reordered table on an MLP bundle, a function kind that is not the bundle kind's."""
    import copy

    from src.services.wsp_bundle import kind_errors, schema_errors

    manifest = mlp_built[0].manifest
    assert kind_errors(manifest) == []
    relabelled = copy.deepcopy(manifest)
    relabelled["bundle_kind"] = "linear_probe"
    relabelled["function"]["kind"] = "linear_probe/v1"
    relabelled["function"]["linear_probe"] = relabelled["function"].pop("mlp_probe")
    assert any("not tensors of a linear head" in e for e in kind_errors(relabelled))
    dropped = copy.deepcopy(manifest)
    dropped["tensors"] = [t for t in dropped["tensors"] if t["name"] != "layers.2.bias"]
    assert kind_errors(dropped) and schema_errors(dropped) == []
    swapped = copy.deepcopy(manifest)
    swapped["tensors"][2], swapped["tensors"][3] = swapped["tensors"][3], swapped["tensors"][2]
    assert kind_errors(swapped)
    wrong_kind = copy.deepcopy(manifest)
    wrong_kind["function"]["kind"] = "linear_probe/v1"
    assert any(e.startswith("function/kind") for e in kind_errors(wrong_kind))


def test_the_build_refuses_on_the_kind_check(pipeline_db, mlp_probe, mlp_built, tiny_tokenizer, monkeypatch):
    """The wiring: a real build whose `kind_errors` reports fails `bundle_schema_invalid` naming it (delete the call in
    `build_manifest` → this builds `ready` → red)."""
    from src.services import wsp_bundle
    from tests.support.wsp_pipeline import new_bundle

    monkeypatch.setattr(wsp_bundle, "kind_errors", lambda manifest: ["tensors: planted"])
    bundle = new_bundle(pipeline_db, mlp_probe)
    result = wsp_bundle.build_bundle_row(pipeline_db, bundle.id, tokenizer=tiny_tokenizer, max_seconds=120)
    assert result["status"] == "failed" and result["refused"]["code"] == "bundle_schema_invalid"
    assert "planted" in result["refused"]["message"]


# ── 071 FTASKS 2.1: the capture's parity and its permuted-input control on an MLP head ─────────────────────────────


def test_every_mlp_capture_passed_parity_with_both_controls_failing(mlp_captures):
    """Each real capture of the MLP probe reproduced the stored evaluation and BOTH controls failed (the permuted-input
    control permutes `layers.0.weight`'s input columns: `permuted_input_control`). Control: make
    `permuted_input_control` return the head unchanged → `permuted_w` false → the capture is unusable → red."""
    assert mlp_captures and all(row.status == "ready" for row in mlp_captures)
    for row in mlp_captures:
        assert row.parity["passed"] is True, row.parity
        assert row.parity["controls"] == {"permuted_w": True, "rolled_rows": True}, row.parity


def test_the_permuted_mlp_head_fails_parity_and_moves_only_the_first_layer(pipeline_db, mlp_probe, mlp_captures):
    from pathlib import Path

    from src.ml.probe_architectures import permuted_input_control
    from src.services.probe_monitor_run import load_probe
    from src.services.wsp_capture import CONTROL_SEED, CapturedSet, check_parity, plan_capture

    head, trained = load_probe(pipeline_db, mlp_probe.id)
    permuted = permuted_input_control(head, CONTROL_SEED)
    first, rest = permuted.layers[0], permuted.layers[1:]
    assert not np.array_equal(first[0].numpy(), head.layers[0][0].numpy())
    assert sorted(first[0].numpy()[0].tolist()) == sorted(head.layers[0][0].numpy()[0].tolist())
    assert all(np.array_equal(a[0].numpy(), b[0].numpy()) for a, b in zip(rest, head.layers[1:]))
    planned = {p.view_id: p for p in plan_capture(pipeline_db, mlp_probe)}
    row = next(r for r in mlp_captures if r.role == "eval")
    directory = Path(row.dir_path)
    captured = CapturedSet(next(directory.glob("tokens.f*")), np.load(directory / "offsets.npy"), row.d_model,
                           row.dtype, np.load(directory / "truncated.npy"))
    plan = planned[row.dataset_id]
    assert check_parity(head, trained, captured, plan, mlp_probe)["passed"] is True
    assert check_parity(permuted, trained, captured, plan, mlp_probe)["passed"] is False


# ── 071 FTASKS 2.3: the parity block of an MLP bundle is the MLP head's arithmetic, from the bundle's own files ─────


def _practice_rows(bundle, rows):
    from pathlib import Path

    directory = Path(bundle.dir_path)
    practice = bundle.manifest["practice"]
    offsets = np.load(directory / "practice_offsets.npy")
    name = next(f["name"] for f in bundle.manifest["files"] if f["role"] == "practice_activations")
    memmap = np.memmap(directory.parents[2] / name, dtype=np.dtype(practice["dtype"]), mode="r",
                       shape=(int(practice["tokens"]), int(practice["d_model"])))
    return [np.asarray(memmap[int(offsets[i]):int(offsets[i + 1])]) for i in rows]


def test_the_parity_block_is_the_mlp_heads_scores(mlp_built):
    """What miForge checks its own evaluator against (P40): the parity rows' float32 scores. Re-computed here from the
    bundle's files alone — `heads.safetensors` through `head_from_tensors` (an `MlpHead`) and the practice token file —
    they are the block's bits through the scorer's path (`_aggregate_rows`), and per row `combine(rule,
    MlpHead.token_scores(x))` lies within the block's own tolerances."""
    import torch

    from src.ml.mlp_head import MlpHead
    from src.ml.probe_monitor_model import combine
    from src.services.probe_monitor_run import _aggregate_rows
    from src.services.wsp_score import _parent_arrays, to_head

    bundle = mlp_built[0]
    manifest = bundle.manifest
    function = manifest["function"]["mlp_probe"]
    parity = manifest["function"]["parity"]
    head = to_head(_parent_arrays(bundle), int(function["layer"]), manifest)
    assert isinstance(head, MlpHead)
    params = {k: v for k, v in function["params"].items() if v is not None}
    rows = _practice_rows(bundle, parity["rows"])
    again = _aggregate_rows(head, function["rule"], params, rows)
    assert np.array_equal(np.asarray(again, dtype=np.float32), np.asarray(parity["scores"], dtype=np.float32))
    for row, want in zip(rows, parity["scores"]):
        x = torch.as_tensor(np.asarray(row, dtype=np.float32)).unsqueeze(0)
        direct = float(combine(function["rule"], head.token_scores(x), mask=torch.ones(x.shape[:2], dtype=torch.bool),
                               **{k: v for k, v in params.items() if k in ("tau", "window")})[0])
        bound = float(parity["tolerance"]) + float(parity.get("relative_tolerance", 0.0)) * abs(want)
        assert abs(direct - want) <= bound, (direct, want)
