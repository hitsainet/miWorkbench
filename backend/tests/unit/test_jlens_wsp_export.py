"""056 FR-1 (task 1.2; FTID §2, I56-D1): a lens's layers, and a watchlist version, exported as miForge 025's
`jlens_layers` / `jlens_watchlist` bundles.

A tiny fixture lens (d_model 8, vocabulary 16, three layers; J stored float16, W_U bfloat16) runs the REAL builder
(`services/jlens_wsp_export.build_lens_bundle`) into a temporary directory. The manifest is validated against the
vendored schema and miForge's kind rules (`check_kind_rules`, the restatement of `wsp.models.KIND_SPECS`); when the
miForge checkout is found (`MIFORGE_REPO` or the sibling), miForge's OWN `check_kind` and `check_files` (hashes, raw
practice sizes, row ids, parity with `wsp/weight_ops/lens.py`) run on the written files too.

Controls (FTID §3, 1): write the lens as `.pt` into the bundle → `test_layers_bundle_validates_and_holds_no_pickle` red.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from src.services import jlens_wsp_export as ex
from src.services.wsp_bundle_schema import schema_errors

D, V, LAYERS = 8, 16, (1, 2)


def _lens(seed: int = 0) -> ex.LensSource:
    g = torch.Generator().manual_seed(seed)
    matrices = {l: (torch.eye(D) + 0.3 * torch.randn(D, D, generator=g)).to(torch.float16) for l in range(3)}
    return ex.LensSource(slug="tiny-model", lens_sha256="a" * 64, lens_recipe_sha256="b" * 64, matrices=matrices,
                         scales={1: 2.0, 2: 1.0}, unembedding=torch.randn(V, D, generator=g).to(torch.bfloat16),
                         final_norm=np.linspace(0.5, 1.5, D).astype(np.float32), eps=1e-6, model_name="tiny/model",
                         weights_identity={"repo_id": "tiny/model", "revision": None, "dtype": "float32"})


def _practice(layers=LAYERS, rows: int = 10, seed: int = 1) -> ex.LensPractice:
    rng = np.random.default_rng(seed)
    lengths = [2 + (i % 3) for i in range(rows)]
    tokens = sum(lengths)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return ex.LensPractice(view_id="jlens-eval:association@581d398613e5",
                           activations=rng.standard_normal((tokens, len(layers), D)).astype(np.float32),
                           final=rng.standard_normal((tokens, D)).astype(np.float32), offsets=offsets,
                           positions=np.arange(rows, dtype=np.int64))


def _heldout():
    return [ex.heldout_set("multihop", 93)]


def _build(tmp_path: Path, kind: str = ex.LAYERS, **kwargs):
    return ex.build_lens_bundle(tmp_path / "b", kind=kind, bundle_id="wsb_0123456789ab",
                                created_at="2026-12-20T12:00:00Z", source=kwargs.pop("source", _lens()),
                                layers=list(LAYERS), practice=_practice(), heldout=_heldout(), **kwargs)


def _watchlist(source: ex.LensSource) -> ex.WatchlistSource:
    from src.services.jlens_readout_service import JacobianTransport

    transport = JacobianTransport(source.matrices, scales=source.scales)
    ids = [[3], [5, 6]]
    dirs = ex.watchlist_directions(source.unembedding.to(torch.float32), ids, LAYERS, transport)
    return ex.WatchlistSource(version_id="wlv_0001", concepts=["x", "yz"], directions=dirs, thresholds=[0.5, 1.25],
                              definition_thresholds=[2.0, 3.5], calibration_id="jwc_1")


def _miforge_bundles():
    """miForge's own `wsp.bundles`, or None when no checkout is found (the public mirror)."""
    from tests.support.sibling_repos import miforge_repo

    try:
        src = miforge_repo() / "backend" / "src"
    except Exception:  # noqa: BLE001
        return None
    if not (src / "wsp" / "weight_ops" / "lens.py").is_file():
        return None
    return src


def _miforge_accepts(manifest: dict, directory: Path) -> None:
    src = _miforge_bundles()
    if src is None:
        return
    from tests.support.sibling_env import sibling_modules

    with sibling_modules(src):
        import wsp.bundles as bundles
        import wsp.schemas as schemas

        schemas.validate_bundle(manifest)
        original = bundles.kind_enabled
        bundles.kind_enabled = lambda kind, settings: True
        try:
            # miForge 034-B (FR-034.22): check_kind reads the barrier coverage floor for every kind (a lens kind
            # passes it untouched), so the settings carry that one field.
            from types import SimpleNamespace

            bundles.check_kind(manifest, SimpleNamespace(wsp_min_rows_per_class=1))
        finally:
            bundles.kind_enabled = original
        bundles.check_files(manifest, directory)


def test_layers_bundle_validates_and_holds_no_pickle(tmp_path):
    manifest = _build(tmp_path)
    assert schema_errors(manifest) == []
    assert ex.check_kind_rules(manifest) == []
    assert manifest["bundle_kind"] == "jlens_layers" and manifest["identity"]["layers"] == [1, 2]
    assert manifest["baselines_available"] == ["refit", "logit_lens"]
    roles = {f["role"] for f in manifest["files"]}
    assert {"heads", "practice_activations", "practice_final_residual", "practice_offsets",
            "practice_positions"} <= roles
    written = sorted(p for p in (tmp_path / "b").rglob("*") if p.is_file())
    assert written and all(p.suffix in ex.ALLOWED_SUFFIXES for p in written), written
    ex.check_no_pickle(written)                                  # every file, by suffix AND magic bytes
    names = {f["name"] for f in manifest["files"]}
    assert not any(n.endswith((".pt", ".pth", ".bin", ".pkl", ".ckpt")) for n in names)
    _miforge_accepts(manifest, tmp_path / "b")
    # A renamed pickle passes a suffix check, not the magic-byte check.
    fake = tmp_path / "b" / "practice_positions.npy"
    torch.save({"x": torch.zeros(1)}, fake)
    with pytest.raises(ex.ExportRefused) as refused:
        ex.check_no_pickle([fake])
    assert refused.value.code == "bundle_format_refused"


def test_watchlist_bundle_validates(tmp_path):
    source = _lens()
    manifest = _build(tmp_path, kind=ex.WATCHLIST, source=source, watchlist=_watchlist(source))
    assert schema_errors(manifest) == []
    assert ex.check_kind_rules(manifest) == []
    tensors = {t["name"]: t for t in manifest["tensors"]}
    assert tensors["watchlist_directions"]["shape"] == [2, 2, D] and tensors["watchlist_directions"]["editable"]
    assert tensors["watchlist_thresholds"]["shape"] == [2] and tensors["watchlist_thresholds"]["editable"]
    assert not any(t["editable"] for n, t in tensors.items() if n.startswith("lens_layer."))
    assert manifest["identity"]["artifact_kind"] == "jlens_watchlist"
    assert manifest["baselines_available"] == ["threshold_recut", "diff_of_means"]
    assert "practice_final_residual" not in {f["role"] for f in manifest["files"]}
    _miforge_accepts(manifest, tmp_path / "b")


def test_per_layer_hashes_match_the_artifact(tmp_path):
    source = _lens()
    manifest = _build(tmp_path, source=source)
    tensors = {t["name"]: t for t in manifest["tensors"]}
    for layer in LAYERS:
        entry = tensors[f"lens_layer.{layer}"]
        stored = source.matrices[layer]
        assert entry["dtype"] == "float16"                       # as stored: never dequantised or unscaled
        raw = stored.contiguous().numpy().tobytes()
        import hashlib

        assert entry["sha256"] == hashlib.sha256(raw).hexdigest()
    assert tensors["unembedding"]["dtype"] == "bfloat16"
    assert tensors["unembedding"]["sha256"] == ex.torch_tensor_sha256(source.unembedding)
    # The heads file holds those bytes, and the scales are recorded, not applied.
    from safetensors.torch import load_file

    heads = load_file(str(tmp_path / "b" / ex.HEADS_FILE))
    assert torch.equal(heads["lens_layer.1"], source.matrices[1])
    assert '"1": 2.0' in manifest["function"]["description"]


def test_watchlist_bundle_matches_handoff_vectors(tmp_path):
    from src.api.jlens_handoff_contract import tensor_from_vector
    from src.services.jlens_handoff_builder import build_directions
    from src.services.jlens_readout_service import JacobianTransport

    source = _lens()
    watch = _watchlist(source)
    _build(tmp_path, kind=ex.WATCHLIST, source=source, watchlist=watch)
    from safetensors.torch import load_file

    exported = load_file(str(tmp_path / "b" / ex.HEADS_FILE))["watchlist_directions"]
    engine = SimpleNamespace(W_U=source.unembedding.to(torch.float32),
                             transport=JacobianTransport(source.matrices, scales=source.scales),
                             tokenizer=SimpleNamespace(encode=lambda t, add_special_tokens=False:
                                                       {"x": [3], "yz": [5, 6]}[t]))
    for c, token in enumerate(watch.concepts):
        record = {"steering_recipe": {"direction_basis": "jacobian_pullback", "layers": list(LAYERS),
                                      "direction_token": token, "primitive": "add"}}
        handoff = build_directions(record, engine, "all")[0]
        for i, vector in enumerate(handoff["vectors"]):
            assert torch.equal(exported[c, i], tensor_from_vector(vector)), (token, i)


def test_parity_is_miforges_formula(tmp_path):
    """The parity scores reproduce from the files as written with an independent restatement of miForge's
    `score_lens_rows` (float64, rounded to float32)."""
    manifest = _build(tmp_path)
    from safetensors.torch import load_file

    t = {k: v.to(torch.float64).numpy() for k, v in load_file(str(tmp_path / "b" / ex.HEADS_FILE)).items()}
    acts = np.fromfile(tmp_path / "b" / "practice_activations.f32", dtype="<f4").reshape(-1, 2, D).astype(np.float64)
    final = np.fromfile(tmp_path / "b" / "practice_final_residual.f32", dtype="<f4").reshape(-1, D).astype(np.float64)
    offsets = np.load(tmp_path / "b" / "practice_offsets.npy")
    eps = manifest["function"]["jlens"]["eps"]

    def logp(h, j):
        z = h @ j.T if j is not None else h
        z = z / np.sqrt(np.mean(z * z, -1, keepdims=True) + eps) * t["final_norm"]
        x = z @ t["unembedding"].T
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))

    for r, want in zip(manifest["function"]["parity"]["rows"], manifest["function"]["parity"]["scores"]):
        lo, hi = offsets[r], offsets[r + 1]
        m, q = logp(final[lo:hi], None), logp(acts[lo:hi, 0], t["lens_layer.1"])
        assert float(np.float32(np.mean(np.sum(np.exp(m) * (m - q), -1)))) == pytest.approx(want, abs=1e-6)


def test_final_norm_restated_from_the_module():
    """An RMS norm with a family offset (`1 + w`) is measured as it acts; a LayerNorm is refused."""

    class OffsetRms(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(-0.5, 0.5, D))
            self.eps = 1e-6

        def forward(self, x):
            return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * (1.0 + self.weight)

    gain, eps = ex.final_norm_as_rms(OffsetRms(), D)
    assert eps == 1e-6
    np.testing.assert_allclose(gain, (1.0 + torch.linspace(-0.5, 0.5, D)).numpy(), rtol=1e-5)
    with pytest.raises(ex.ExportRefused) as refused:
        ex.final_norm_as_rms(torch.nn.LayerNorm(D), D)
    assert refused.value.code == "final_norm_not_rms"



# ── watchlist thresholds re-cut in miForge's units (operator decision 2026-12-20) ────────────────────────────────


def test_dot_scores_are_miforges_formula():
    """A row's score is its largest token score, each the largest over layers of `directions[c, l] . h_l`
    (miForge `wsp/weight_ops/lens.py::watchlist_scores`), restated here by hand."""
    rng = np.random.default_rng(3)
    acts = rng.standard_normal((7, 2, D)).astype(np.float32)
    offsets = np.array([0, 3, 7])
    dirs = rng.standard_normal((2, 2, D))
    got = ex.watchlist_dot_scores(acts, offsets, dirs)
    for r, (lo, hi) in enumerate([(0, 3), (3, 7)]):
        for c in range(2):
            want = max(max(float(dirs[c, l] @ acts[t, l].astype(np.float64)) for l in range(2)) for t in range(lo, hi))
            assert got[r, c] == pytest.approx(want, rel=1e-12)


def test_thresholds_are_recut_on_threshold_fit_negatives():
    from src.services.probe_monitor_trainer import calibrate

    scores = np.array([[0.1, 5.0], [0.9, 4.0], [0.5, 3.0], [9.0, 9.0], [0.7, 1.0], [0.2, 2.0]])
    roles = ["threshold_fit"] * 5 + ["held_out"]
    labels = [0, 0, 0, 1, 0, 0]
    got = ex.thresholds_in_dot_units(scores, roles, labels, [0.25, 0.5])
    for c, target in enumerate([0.25, 0.5]):
        neg = [scores[i, c] for i in (0, 1, 2, 4)]                 # held_out and positives never cut the bar
        cut = calibrate(neg, target_fpr=target, source="threshold_fit").threshold
        assert got[c] == (cut if cut is not None else float(np.nextafter(np.float32(max(neg)), np.float32(np.inf))))
    with pytest.raises(ex.ExportRefused) as refused:
        ex.thresholds_in_dot_units(scores, ["held_out"] * 6, labels, [0.25, 0.5])
    assert refused.value.code == "watchlist_calibration_rows_mismatch"


def test_the_builder_refuses_thresholds_in_definition_units(tmp_path):
    source = _lens()
    raw = ex.WatchlistSource(version_id="wlv_0001", concepts=["x"], directions=_watchlist(source).directions[:1],
                             thresholds=[0.5])
    with pytest.raises(ex.ExportRefused) as refused:
        _build(tmp_path, kind=ex.WATCHLIST, source=source, watchlist=raw)
    assert refused.value.code == "watchlist_thresholds_unconverted"
