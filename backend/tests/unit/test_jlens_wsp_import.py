"""056 FR-3 (FTID §2, I56-D2): importing a miForge-repaired J-Lens as a NEW lens, partial re-gate or full gate.

The fixture (I56-D2): a tiny three-layer lens (d_model 4, float32 as stored) with a recorded weights identity, a
band report and a bound gate; one patch editing layer 1 whose bundle hash list matches the parent, and one whose
hash list misstates layer 2. Documents are miForge-shaped and validated against the vendored run and patch schemas
(`tests/support/wsp_candidate.py`). The model-bound parts (SEMANTIC, band rows) come from a recording measurer.

Controls (0xcc/reviews/056_implementation_controls_2026-12-20.md): 2 force `partial` → the three full-gate tests red;
3 drop the identity term → `test_parent_without_identity_runs_full_gate` red; 4 commit under the parent's id →
`test_parent_sha256_unchanged` red.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest
import torch

from src.services import jlens_wsp_import as imp
from src.services.jlens_artifact_service import JLensArtifactService, write_artifact_files
from src.services.jlens_band_report import GateDecision, build_band_report, decide_gate
from src.services.jlens_band_service import (
    BAND_REPORT_FILENAME,
    load_band_report,
    load_gate,
    save_band_report,
    save_gate,
)
from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus
from src.ml.jlens_metrics import LayerProfile
from src.services.wsp_import import ImportRefused, run_sha256_of
from tests.support.jlens_gate_fixtures import hub_identity
from tests.support.wsp_candidate import run_document, sparse_patch

REPO = "org/tiny-model"
SLUG = "tiny-model"
LAYERS = (0, 1, 2)
D = 4


class Measurer:
    """Records every model-bound call (layers asked for), so the per-layer re-run is a call count."""

    d_model = D
    n_vocab = 50

    def __init__(self) -> None:
        self.semantic_calls: List[List[int]] = []
        self.profile_calls: List[List[int]] = []

    def semantic(self, service: Any, ref: Any, layers: Any) -> CheckResult:
        self.semantic_calls.append(list(layers))
        return CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS, "fixture")

    def profiles(self, ref: Any, jacobians: Dict[int, Any], layers: Any, control_seed: int) -> Any:
        self.profile_calls.append(list(layers))
        return build_band_report(model_id=REPO, control_seed=control_seed,
                                 profiles=[LayerProfile(layer=n, kurtosis=10.0 + n) for n in layers])


def _lens(root: Path, *, identity: bool = True) -> Any:
    directory = root / SLUG
    directory.mkdir(parents=True)
    torch.manual_seed(0)
    jacobians = {n: torch.randn(D, D, dtype=torch.float32) for n in LAYERS}
    config = "target_layer: 3\n"
    if identity:
        config += f"weights_identity: {hub_identity(dtype='float32', repo_id=REPO).model_dump_json()}\n"
    write_artifact_files(directory, directory / f"{SLUG}_jacobian_lens.pt", jacobians, config, n_prompts=8)
    service = JLensArtifactService(root)
    ref = service.find(REPO)
    report = build_band_report(model_id=REPO, control_seed=7,
                               profiles=[LayerProfile(layer=n, kurtosis=1.0 + n) for n in LAYERS])
    save_band_report(directory, report)
    record = decide_gate(REPO, report, True, False, "fixture gate", replication_report_id="rr_fixture")
    lens = imp.file_sha256(ref.lens_path)
    save_gate(directory, record, decided_by="operator",
              bound={"lens_sha256": lens, "band_report_sha256": imp.file_sha256(directory / BAND_REPORT_FILENAME),
                     "replication_report_id": "rr_fixture",
                     "identity": hub_identity(dtype="float32", repo_id=REPO).model_dump(mode="json") if identity
                     else None})
    return service, ref


def _bundle(service: Any, ref: Any, *, misstate: int = None) -> Any:
    """The bundle as the EXPORT cuts it (merge 2026-12-21): its identity and its `lens_layer.<n>` entries come from
    `jlens_wsp_export` itself (`LensSource` as the worker builds it, `bundle_tensors`, `_tensor_entry`), so an
    interface drift between the two halves (a tensor name, a hash definition, the lens id) fails here."""
    from src.services import jlens_identity
    from src.services import jlens_wsp_export as ex

    payload = service._load_payload(ref)
    tensors = imp.lens_tensors({int(k): v for k, v in payload.items()})
    source = ex.LensSource(slug=ref.slug, lens_sha256=jlens_identity.file_digest(ref.lens_path),
                           lens_recipe_sha256=None, matrices={int(k): v for k, v in payload.items()}, scales={},
                           unembedding=torch.zeros(50, D), final_norm=np.ones(D, dtype=np.float32), eps=1e-6,
                           model_name=REPO)
    cut = ex.bundle_tensors(ex.LAYERS, source, LAYERS)
    entries = []
    for name, t in cut.items():
        entry = ex._tensor_entry(name, t, ex.editable(ex.LAYERS, name))
        if misstate is not None and name == imp.tensor_name(misstate):
            entry["sha256"] = hashlib.sha256(b"not the parent").hexdigest()
        entries.append(entry)
    sha = hashlib.sha256(json.dumps(entries).encode()).hexdigest()
    manifest = {"identity": {"artifact_id": source.slug, "artifact_kind": "jlens_lens",
                             "lens_sha256": source.lens_sha256, "layers": list(LAYERS)},
                "tensors": entries,
                "heldout_ref": {"sets": [{"name": "eval-a", "role": "eval", "rows": 4}]}}
    return SimpleNamespace(id="wsb_00000000a001", bundle_sha256=sha, status="ready", manifest=manifest,
                           bundle_kind="jlens_layers", lens_slug=ref.slug), tensors


def test_export_entries_are_the_import_base(world):
    """The interface itself: each exported `lens_layer.<n>` hash is the import's base tensor hash, bit for bit."""
    w = world()
    listed = {t["name"]: t["sha256"] for t in w.bundle.manifest["tensors"] if t["name"].startswith("lens_layer.")}
    assert listed == {name: t.sha256 for name, t in w.tensors.items()} and len(listed) == len(LAYERS)


def test_bundle_row_and_manifest_must_name_one_lens(world):
    w = world()
    w.bundle.lens_slug = "some-other-lens"
    with pytest.raises(Exception) as caught:
        _import(w, Measurer())
    assert getattr(caught.value, "code", None) == "jlens_wsp_bundle_unknown"


def test_candidate_arrays_fetched_from_miforge(monkeypatch):
    """A dense layer's patch goes by candidate id: fetched once from miForge's patch-file route, named edit.npz."""
    from src.services import miforge_wsp_client

    calls = []

    class Forge:
        def get_patch(self, candidate_id, name):
            calls.append((candidate_id, name))
            return b"npz-bytes"

        def close(self):
            pass

    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", Forge)
    cid = "wspc_0123456789ab"
    assert imp.candidate_arrays(cid, {"candidate_id": cid}) == b"npz-bytes"
    assert calls == [(cid, "edit.npz")]
    with pytest.raises(Exception) as caught:
        imp.candidate_arrays(cid, {"candidate_id": "wspc_ffffffffffff"})
    assert getattr(caught.value, "code", None) == "run_document_invalid" and len(calls) == 1


def test_route_body_takes_exactly_one_arrays_source():
    from pydantic import ValidationError

    from src.api.v1.endpoints.jlens_wsp_import import LensCandidateImportRequest as Body

    base = {"run_document": {}, "patch_manifest": {}, "band_prompts": ["p"]}
    assert Body(**base, candidate_id="wspc_0123456789ab").edit_npz_b64 is None
    assert Body(**base, edit_npz_b64="YWI=").candidate_id is None
    for bad in ({}, {"candidate_id": "wspc_0123456789ab", "edit_npz_b64": "YWI="}):
        with pytest.raises(ValidationError):
            Body(**base, **bad)


def _candidate(bundle: Any, tensors: Dict[str, Any], *, layer: int = 1, target: Any = None) -> Dict[str, Any]:
    manifest, npz, _ = sparse_patch(bundle, tensors, entries=[0, 5], tensor=imp.tensor_name(layer),
                                    run_id="wsp_0000000a0001")
    run = run_document(bundle, manifest, run_id="wsp_0000000a0001")
    if target is not None:
        run["request"]["target_weights_identity"] = target
        run["run_sha256"] = None
        run["run_sha256"] = run_sha256_of(run)
    return {"run_document": run, "patch_manifest": manifest, "edit_npz": npz}


@pytest.fixture()
def world(tmp_path, monkeypatch):
    def build(*, identity: bool = True, misstate: int = None):
        service, ref = _lens(tmp_path / "lenses", identity=identity)
        bundle, tensors = _bundle(service, ref, misstate=misstate)
        monkeypatch.setattr(imp, "lens_bundle", lambda db, r: bundle if r["bundle_id"] == bundle.id else None)
        return SimpleNamespace(service=service, ref=ref, bundle=bundle, tensors=tensors)
    return build


def _import(w: Any, measurer: Measurer, **candidate_kwargs: Any) -> Dict[str, Any]:
    return imp.import_lens_candidate(None, w.service, measurer=measurer,
                                     **_candidate(w.bundle, w.tensors, **candidate_kwargs))


def test_parent_sha256_unchanged(world):
    w = world()
    before = imp.file_sha256(w.ref.lens_path)
    answer = _import(w, Measurer())
    assert imp.file_sha256(w.ref.lens_path) == before
    assert answer["parent_lens_sha256"] == before
    assert answer["slug"] != w.ref.slug and answer["lens_sha256"] != before
    # The parent is still the live lens in its own slot (not archived to .superseded by a commit over it).
    assert w.service.find(REPO).lens_path == w.ref.lens_path
    assert not (w.ref.directory.parent / f"{SLUG}.superseded").exists()


def test_derived_from_recorded(world):
    w = world()
    candidate = _candidate(w.bundle, w.tensors)
    answer = imp.import_lens_candidate(None, w.service, measurer=Measurer(), **candidate)
    patch = candidate["patch_manifest"]["patch_sha256"]
    assert answer["slug"] == f"{SLUG}@wsp-{patch[:8]}"            # I56-D3
    derived = w.service.find(f"{SLUG}@wsp-{patch[:8]}")
    stored = json.loads((derived.directory / imp.DERIVED_FROM_FILE).read_text())
    assert stored["parent_slug"] == SLUG and stored["patch_sha256"] == patch
    assert stored["parent_lens_sha256"] == imp.file_sha256(w.ref.lens_path)
    assert stored["verdict"]["value"] == "improved" and stored["provider"] == "miwsp_engine"
    assert stored["edited_layers"] == [1]
    # The artifact list reads the same record (5.1 badge); the parent reads none.
    assert imp.read_derived_from(derived) == stored and imp.read_derived_from(w.ref) is None
    # The same patch again: the derived id is taken, refused before anything is staged.
    with pytest.raises(ImportRefused) as again:
        imp.import_lens_candidate(None, w.service, measurer=Measurer(), **candidate)
    assert again.value.code == "jlens_wsp_derived_id_taken"


def test_one_layer_edit_reruns_that_layer_only(world, monkeypatch):
    from src.services import jlens_validation

    w = world()
    calls: Dict[str, List[Any]] = {"structural": [], "envelope": []}
    real_structural, real_envelope = jlens_validation.check_structural, jlens_validation.check_envelope

    def structural(payload, d_model, expected_layers):
        calls["structural"].append(sorted(expected_layers))
        return real_structural(payload, d_model, expected_layers)

    def envelope(size_bytes, **kwargs):
        calls["envelope"].append(kwargs["n_layers"])
        return real_envelope(size_bytes, **kwargs)

    monkeypatch.setattr(jlens_validation, "check_structural", structural)
    monkeypatch.setattr(jlens_validation, "check_envelope", envelope)
    measurer = Measurer()
    answer = _import(w, measurer)
    assert answer["gate_path"] == "partial", answer["full_gate_reasons"]
    assert calls == {"structural": [[1]], "envelope": [1]}          # once each, on the edited layer only
    assert measurer.profile_calls == [[1]]                          # band rows re-measured for layer 1 only
    assert measurer.semantic_calls == [list(LAYERS)]                # SEMANTIC runs whole, and the record says so
    assert answer["validation"]["scope"]["whole"] == ["naming", "semantic", "cross_implementation", "round_trip"]
    derived = w.service.find(f"{SLUG}@wsp-{answer['derived_from']['patch_sha256'][:8]}")
    band = load_band_report(derived.directory)
    parent_band = imp.file_sha256(w.ref.directory / BAND_REPORT_FILENAME)
    assert {p["layer"]: p["carried_from"] for p in band["profiles"]} == {0: parent_band, 1: None, 2: parent_band}
    assert {p["layer"]: p["kurtosis"] for p in band["profiles"]} == {0: 1.0, 1: 11.0, 2: 3.0}
    gate = load_gate(derived.directory)
    assert gate["decided_in"] == "wsp_partial_regate" and gate["carried"]["layers"] == [0, 2]
    assert gate["decision"] == GateDecision.GO.value and gate["legacy_unbound"] is False
    assert gate["bound"]["lens_sha256"] == imp.file_sha256(derived.lens_path)


def test_hash_list_disagreement_runs_full_gate(world):
    w = world(misstate=2)
    measurer = Measurer()
    answer = _import(w, measurer)
    assert answer["gate_path"] == "full"
    assert {"reason": "hash_list_disagrees", "layers": [2]} in answer["full_gate_reasons"]
    assert measurer.profile_calls == [list(LAYERS)] and answer["gate"] is None


def test_new_weights_runs_full_gate(world):
    w = world()
    other = hub_identity(dtype="float32", repo_id=REPO, revision="b" * 40).model_dump(mode="json")
    measurer = Measurer()
    answer = _import(w, measurer, target=other)
    assert answer["gate_path"] == "full"
    assert answer["full_gate_reasons"] == [{"reason": "new_weights", "changed": ["revision"]}]
    assert measurer.profile_calls == [list(LAYERS)] and answer["gate"] is None
    assert answer["derived_from"]["weights_identity"] == other


def test_parent_without_identity_runs_full_gate(world):
    w = world(identity=False)
    measurer = Measurer()
    answer = _import(w, measurer)
    assert answer["gate_path"] == "full"
    assert {"reason": "parent_identity_unrecorded"} in answer["full_gate_reasons"]
    assert measurer.profile_calls == [list(LAYERS)] and answer["gate"] is None
