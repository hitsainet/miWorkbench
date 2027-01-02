"""ENH-019 071 FTASKS 3.1 – 3.6: baselines per bundle kind, on a REAL `mlp_probe` bundle (`wsp_nonlinear_world`).

* the fitting registry (`wsp_baselines.BASELINE_KINDS`) and the scoring schema's pure-data table
  (`schemas.wsp_scoring.BASELINE_APPLIES_TO`) are one list, checked at import; the linear request's
  `BASELINE_KINDS` is the registry's linear kinds (3.1, 3.6);
* an MLP bundle fits exactly miForge 034's `KIND_SPECS["mlp_probe"].baselines` (as a set), `mlp_refit` included;
  a linear bundle never fits `mlp_refit` (3.1, 3.3; the linear half is `test_wsp_bundle_build.py`);
* `mlp_refit` re-runs the parent's own trainer with the parent's seed and declaration (3.3, 3.4);
* the linear refits of a non-linear parent take the `logistic_regression` refit's length, recorded in `fit`, and a
  baseline's AUROC and bar recall do not move with its length (3.2);
* every architecture's baseline head round-trips through `save_baseline_head` / `load_baseline_head` (3.5).

Controls (071 controls record): delete the `mlp_refit` registration → the import-time agreement check refuses the
module → red; drop the `applies_to` filter in `fit_and_store_baselines` → a linear bundle fits `mlp_refit` → red;
drop the reference-norm hand-off → `test_linear_refits_of_an_mlp_parent_take_the_lr_length` red.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("datasets")

from tests.support.wsp_nonlinear_world import (  # noqa: E402,F401 (fixtures)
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

#: miForge `backend/src/wsp/models.py` `KIND_SPECS["mlp_probe"].baselines` at miForge main `104feb58` (034-M), as a set.
MIFORGE_MLP_BASELINES = {"logistic_regression", "lda", "diff_of_means", "mlp_refit", "threshold_recut",
                         "affine_recalibration"}
LINEAR_FIVE = ("logistic_regression", "lda", "diff_of_means", "threshold_recut", "affine_recalibration")


# ── the registry and the table (3.1, 3.6) ─────────────────────────────────────


def test_registry_agrees_with_the_scoring_table():
    from src.schemas import wsp_scoring
    from src.services import wsp_baselines as wb

    assert wb.registry_disagreements(wb.BASELINE_KINDS, wsp_scoring.BASELINE_APPLIES_TO) == []
    assert tuple(wb.kinds_for("linear_probe")) == wsp_scoring.BASELINE_KINDS == LINEAR_FIVE
    assert set(wb.kinds_for("mlp_probe")) == MIFORGE_MLP_BASELINES
    assert "mlp_refit" not in wb.kinds_for("linear_probe")


def test_a_kind_the_table_does_not_know_fails_the_agreement(monkeypatch):
    from dataclasses import replace

    from src.schemas import wsp_scoring
    from src.services import wsp_baselines as wb

    fake = replace(wb.BASELINE_KINDS["lda"], kind="fake_refit", applies_to=frozenset({"mlp_probe"}))
    monkeypatch.setattr(wb, "BASELINE_KINDS", {**wb.BASELINE_KINDS, "fake_refit": fake})
    with pytest.raises(AssertionError, match="fake_refit"):
        wb._check_registry()
    table = {k: v for k, v in wsp_scoring.BASELINE_APPLIES_TO.items() if k != "mlp_refit"}
    assert wb.registry_disagreements(wb.BASELINE_KINDS, table) != []
    moved = {**wsp_scoring.BASELINE_APPLIES_TO, "lda": ("linear_probe",)}
    assert any("lda" in d for d in wb.registry_disagreements(wb.BASELINE_KINDS, moved))


def test_mlp_baselines_equal_miforges_kind_spec():
    """The producer's own table, read from miForge's source as a Python literal (cross-repo; loud skip without
    miForge, a failure under the require switch)."""
    from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo
    from tests.support.sibling_repos import miforge_repo

    models = miforge_repo() / "backend" / "src" / "wsp" / "models.py"
    if not models.is_file():
        message = (f"miForge's wsp/models.py is not at {models} (set MIFORGE_REPO). Skipping is expected on the "
                   f"public mirror; set {REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    tree = ast.parse(models.read_text())
    found = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "mlp_probe" and isinstance(value, ast.Call):
                    for keyword in value.keywords:
                        if keyword.arg == "baselines":
                            found = set(ast.literal_eval(keyword.value))
    if found is None:
        # A miForge checkout older than 034-M (no MLP kind) has nothing to compare: loud skip, a failure under the
        # require switch (CI checks out miForge main).
        message = (f"miForge at {miforge_repo()} has no KIND_SPECS['mlp_probe'] (a checkout before 034-M); "
                   f"set MIFORGE_REPO to miForge main, or {REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    assert found == MIFORGE_MLP_BASELINES


def test_mlp_refit_is_registered(mlp_built, pipeline_db):
    """The LIVE registry holds `mlp_refit` (its fit is `fit_mlp_refit`, it stores weights, it applies to MLP bundles
    only), and the REAL built bundle fitted and listed every MLP kind."""
    from src.models.wsp import WspBaseline
    from src.services import wsp_baselines as wb

    spec = wb.BASELINE_KINDS["mlp_refit"]
    assert spec.fit is wb.fit_mlp_refit and spec.stores_weights and spec.applies_to == frozenset({"mlp_probe"})
    bundle, result = mlp_built
    rows = {r.kind: r for r in pipeline_db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id).all()}
    assert set(rows) == set(result["baselines"]) == MIFORGE_MLP_BASELINES
    assert result["baselines"]["mlp_refit"] == "fitted", rows["mlp_refit"].fit
    assert set(bundle.manifest["baselines_available"]) == MIFORGE_MLP_BASELINES, result["baselines"]
    assert Path(rows["mlp_refit"].weights_path).is_file()


# ── mlp_refit is the parent's own trainer (3.3, 3.4) ──────────────────────────


def _parent_head(bundle):
    from src.services.wsp_score import _parent_arrays, to_head

    return to_head(_parent_arrays(bundle), int(bundle.manifest["function"]["mlp_probe"]["layer"]), bundle.manifest)


def test_mlp_refit_on_the_parents_rows_is_the_parent(mlp_built, pipeline_db):
    """With no supplement the refit fits exactly the parent's train rows, stops on its validation rows and starts from
    its seed and declaration, so it IS the parent, tensor for tensor (the phase-2 LR finding, 2026-11-27, which is
    why the refits see the supplement too)."""
    from src.models.wsp import WspBaseline
    from src.services.wsp_bundle import load_baseline_head

    bundle, _ = mlp_built
    row = pipeline_db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id,
                                                WspBaseline.kind == "mlp_refit").one()
    refit = load_baseline_head(Path(row.weights_path), int(bundle.manifest["function"]["mlp_probe"]["layer"]))
    parent = _parent_head(bundle)
    assert row.fit["supplement_rows"] == 0 and row.fit["architecture"] == "mlp"
    mine, theirs = refit.to_tensors(), parent.to_tensors()
    assert list(mine) == list(theirs)
    assert all(torch.equal(mine[name], theirs[name]) for name in mine), \
        [n for n in mine if not torch.equal(mine[n], theirs[n])]


# ── the linear refits of a non-linear parent (3.2) ────────────────────────────


def test_linear_refits_of_an_mlp_parent_take_the_lr_length(mlp_built, pipeline_db):
    from src.models.wsp import WspBaseline
    from src.services.wsp_bundle import load_baseline_head

    bundle, _ = mlp_built
    layer = int(bundle.manifest["function"]["mlp_probe"]["layer"])
    rows = {r.kind: r for r in pipeline_db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id).all()}
    lr = load_baseline_head(Path(rows["logistic_regression"].weights_path), layer)
    length = float(torch.linalg.vector_norm(lr.weight.double()))
    for kind in ("lda", "diff_of_means"):
        fit = rows[kind].fit
        assert fit["reference_norm_source"] == "logistic_regression" and fit["reference_norm"] == pytest.approx(length)
        head = load_baseline_head(Path(rows[kind].weights_path), layer)
        assert float(torch.linalg.vector_norm(head.weight.double())) == pytest.approx(length, rel=1e-6)
        assert head.bias == 0.0


def test_without_an_lr_refit_the_length_is_one():
    from src.services.wsp_baselines import reference_norm_of

    mlp_like = type("P", (), {"weight": None})()
    assert reference_norm_of(mlp_like) == {"reference_norm": 1.0, "reference_norm_source": "unit"}
    assert reference_norm_of(mlp_like, 3.5) == {"reference_norm": 3.5, "reference_norm_source": "logistic_regression"}
    linear_like = type("P", (), {"weight": torch.ones(3)})()
    assert reference_norm_of(linear_like, 3.5) is None


def _practice_rows_and_labels(bundle):
    directory = Path(bundle.dir_path)
    practice = bundle.manifest["practice"]
    offsets = np.load(directory / "practice_offsets.npy")
    labels = np.load(directory / "practice_labels.npy")
    name = next(f["name"] for f in bundle.manifest["files"] if f["role"] == "practice_activations")
    memmap = np.memmap(directory.parents[2] / name, dtype=np.dtype(practice["dtype"]), mode="r",
                       shape=(int(practice["tokens"]), int(practice["d_model"])))
    return [np.asarray(memmap[int(offsets[i]):int(offsets[i + 1])]) for i in range(len(labels))], labels


def test_a_baselines_auroc_and_bar_recall_do_not_move_with_its_length(mlp_built, pipeline_db):
    """The scorer cuts every head's bar on that head's own scores, so the length `_rescaled` picks moves no metric:
    exactly so for a power-of-two scale (each score scales exactly), and within float rounding for the LR length
    against unit length."""
    import dataclasses

    from src.models.wsp import WspBaseline
    from src.services.probe_monitor_run import _aggregate_rows_many
    from src.services.wsp_bundle import load_baseline_head
    from src.services.wsp_score import cut_bar, metrics_of

    bundle, _ = mlp_built
    function = bundle.manifest["function"]["mlp_probe"]
    params = {k: v for k, v in function["params"].items() if v is not None}
    row = pipeline_db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id,
                                                WspBaseline.kind == "diff_of_means").one()
    head = load_baseline_head(Path(row.weights_path), int(function["layer"]))
    unit = head.weight / torch.linalg.vector_norm(head.weight)
    heads = [head, dataclasses.replace(head, weight=head.weight * 4.0), dataclasses.replace(head, weight=unit)]
    rows, labels = _practice_rows_and_labels(bundle)
    scores = [np.asarray(s, dtype=np.float32) for s in _aggregate_rows_many(heads, function["rule"], params, rows)]
    figures = []
    for s in scores:
        bar = cut_bar(s[labels == 0], 0.1, "practice")
        figures.append(metrics_of(s, labels, bar["threshold"]))
    assert figures[1] == figures[0], "a power-of-two length moved a metric"
    assert figures[2]["auroc"] == pytest.approx(figures[0]["auroc"], abs=1e-6)
    assert figures[2]["recall_at_bar"] == pytest.approx(figures[0]["recall_at_bar"], abs=1.0 / max(1, labels.sum()))


# ── every architecture's baseline head round-trips (3.5) ──────────────────────


def _random_head(architecture: str, seed: int = 3):
    from src.ml import probe_architectures as arch
    from src.ml.probe_monitor_model import ProbeHead

    generator = torch.Generator().manual_seed(seed)
    d = 12
    if architecture == "linear":
        return ProbeHead(weight=torch.randn(d, generator=generator), bias=0.375, mean=torch.randn(d, generator=generator),
                         std=torch.rand(d, generator=generator) + 0.5, attention_query=torch.randn(d, generator=generator),
                         layer=2)
    params = {"hidden_widths": [5, 3], "activation": "gelu", "norm": "layernorm"}
    if architecture == "barrier_mlp":
        params = {"k": 2, "kappa": 10.0, "per_barrier": params}
    tensors = {t.name: torch.randn(t.shape, generator=generator) for t in arch.tensor_manifest(architecture, params, d)}
    tensors["std"] = tensors["std"].abs() + 0.5
    return arch.head_from_tensors(architecture, params, tensors, 2)


@pytest.mark.parametrize("architecture", ["linear", "mlp", "barrier_mlp"])
def test_every_architectures_baseline_head_round_trips(architecture, tmp_path):
    from src.services.wsp_bundle import load_baseline_head, save_baseline_head

    head = _random_head(architecture)
    path = tmp_path / f"{architecture}.safetensors"
    save_baseline_head(path, head)
    again = load_baseline_head(path, 2)
    assert type(again) is type(head) and again.layer == 2
    x = torch.randn(3, 7, 12, generator=torch.Generator().manual_seed(9))
    assert torch.equal(again.token_scores(x), head.token_scores(x))
    if architecture == "linear":
        assert again.bias == head.bias and torch.equal(again.attention_query, head.attention_query)
    else:
        assert again.params_dict() == head.params_dict()
        mine, theirs = again.to_tensors(), head.to_tensors()
        assert list(mine) == list(theirs) and all(torch.equal(mine[n], theirs[n]) for n in mine)


def test_a_linear_baseline_file_keeps_044s_bytes(tmp_path):
    """The linear writer is unchanged (no `architecture` key): a file written before 071 reads back as linear."""
    from safetensors import safe_open

    from src.services.wsp_bundle import save_baseline_head

    path = tmp_path / "lr.safetensors"
    save_baseline_head(path, _random_head("linear"))
    with safe_open(str(path), framework="pt") as handle:
        assert handle.metadata() == {"bias": repr(0.375)}
        assert sorted(handle.keys()) == ["attention_query", "mean", "std", "weight"]


def test_mlp_refit_refuses_a_parent_that_is_not_an_mlp():
    """A direct call on a linear parent is refused with a code (it used to die on `params_dict`)."""
    import torch

    from src.ml.probe_monitor_model import ProbeHead
    from src.services.wsp_baselines import BaselineRefused, fit_mlp_refit

    parent = ProbeHead(weight=torch.zeros(4), bias=0.0, mean=torch.zeros(4), std=torch.ones(4), layer=1)
    with pytest.raises(BaselineRefused) as refused:
        fit_mlp_refit(parent, None, rule="mean", rule_params={})
    assert refused.value.code == "baseline_not_applicable"
