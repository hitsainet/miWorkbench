"""ENH-016 053 (operator decision 2026-12-10): merge J-lens parts fitted on disjoint layer groups of the same model.

Covers: the merged tensors equal each part's per layer; a refusal naming the field for every recipe mismatch and for
overlapping layers; provenance and a fresh SHA-256; the merge is STAGED (never served) and its gate starts at `none`;
parts are not discovered; the fit keeps a part instead of publishing; the cost estimate prices groups per group; the
REST routes and MCP tools are in the live registries and send one request with the payload.

Controls are recorded in 0xcc/reviews/053_merge_controls_2026-12-10.md.
"""
from __future__ import annotations

import asyncio
import json
import types

import pytest
import torch

from src.services import jlens_merge
from src.services.jlens_artifact_service import (
    PARTS_SUFFIX,
    ArtifactConflict,
    JLensArtifactService,
    slug_for,
    with_variant,
    write_artifact_files,
)
from src.services.jlens_identity import file_digest
from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus, ValidationReport

REPO = "org/Tiny-LM"
D = 8
IDENTITY = {"repo_id": REPO, "revision": "a" * 40, "quantization": "BF16", "dtype": "bfloat16", "origin": "hub",
            "weights_sha256": None, "base": None, "commits_since_load": None, "unrecorded": {}}
LIBS = {"python": "3.13.0", "torch": "2.9.0", "transformers": "4.57.0", "mistudio": "1.2.3"}


def _config(layers, **over):
    fields = {
        "model": REPO, "d_model": str(D), "n_layers": "6", "n_vocab": "50", "dtype": "bfloat16",
        "weights_identity": json.dumps(IDENTITY), "library_versions": json.dumps(LIBS, sort_keys=True),
        "target_layer": "penultimate", "attention_gradients_requested": "full",
        "norm_statistics": "differentiated", "fitted_layers": str(list(layers)), "degenerate_layers": "[]",
        "corpus": "wiki-1200docs", "n_prompts": "1200", "converged": "true", "convergence_delta": "0.001",
        "seq_len": "128.0",
    }
    fields.update(over)
    lines = [f"{k}: {v}" for k, v in fields.items()]
    lines.append("layer_scales:")
    lines += [f"  {layer}: {1.0 + layer / 10!r}" for layer in layers]
    lines += ["per_layer_applicability:", "  - layer: 0", "    has_attention: true"]
    return "\n".join(lines) + "\n"


def _mats(layers, seed):
    g = torch.Generator().manual_seed(seed)
    return {layer: torch.randn(D, D, generator=g).to(torch.float16) for layer in layers}


def _part(service, label, layers, *, seed=0, mats=None, **over):
    directory = service.root / f"{slug_for(REPO)}{PARTS_SUFFIX}" / label
    directory.mkdir(parents=True)
    mats = mats if mats is not None else _mats(layers, seed)
    write_artifact_files(directory, directory / f"{slug_for(REPO)}_jacobian_lens.pt", mats, _config(layers, **over),
                         int(over.get("n_prompts", 1200)))
    return mats


@pytest.fixture
def service(tmp_path):
    return JLensArtifactService(tmp_path)


def test_a_merge_of_two_parts_equals_each_parts_tensors_per_layer(service):
    a = _part(service, "g0", [0, 1, 2], seed=1)
    b = _part(service, "g1", [3, 4], seed=2)
    out = jlens_merge.merge_parts(service, REPO, ["g1", "g0"])

    assert out.layers == [0, 1, 2, 3, 4]
    staged = service._load_payload(out.ref)
    assert sorted(staged) == [0, 1, 2, 3, 4]
    for layer, expected in {**a, **b}.items():
        assert staged[layer].dtype == expected.dtype
        assert torch.equal(staged[layer], expected), layer
    raw = torch.load(out.ref.lens_path, weights_only=True)
    assert raw["source_layers"] == [0, 1, 2, 3, 4] and raw["d_model"] == D and raw["n_prompts"] == 1200
    # STAGED, never served.
    assert out.ref.directory == service.staging_dir(REPO)
    assert service.list_artifacts() == []


def test_the_merged_config_unions_per_layer_facts_and_records_each_parts_provenance(service):
    _part(service, "g0", [0, 1], seed=1, n_prompts="1200")
    _part(service, "g1", [2, 3], seed=2, n_prompts="1100", converged="false")
    out = jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    text = out.ref.config_path.read_text()
    flat = jlens_merge._flat(jlens_merge._blocks(text))
    assert flat["fitted_layers"] == "[0, 1, 2, 3]"
    assert flat["n_prompts"] == "1100" and flat["converged"] == "false"
    assert service.layer_scales(out.ref) == {0: 1.0, 1: 1.1, 2: 1.2, 3: 1.3}
    merged_from = json.loads(flat["merged_from"])
    parts_dir = service.root / f"{slug_for(REPO)}{PARTS_SUFFIX}"
    assert [p["label"] for p in merged_from] == ["g0", "g1"]
    for p in merged_from:
        lens = next((parts_dir / p["label"]).glob("*_jacobian_lens.pt"))
        assert p["lens_sha256"] == file_digest(lens)
        assert p["corpus"] == "wiki-1200docs" and p["lens_written_at"].endswith("Z")
    assert out.lens_sha256 == file_digest(out.ref.lens_path)
    assert out.lens_sha256 not in {p["lens_sha256"] for p in merged_from}
    assert flat["weights_identity"] == json.dumps(IDENTITY)
    report = {r.check: r.status for r in out.report.results}
    assert report[CheckClass.STRUCTURAL] is CheckStatus.PASS and report[CheckClass.ENVELOPE] is CheckStatus.PASS
    assert report[CheckClass.SEMANTIC] is CheckStatus.NOT_RUN


MISMATCHES = [
    ("model", {"model": "org/Other-LM"}),
    ("weights_identity", {"weights_identity": json.dumps({**IDENTITY, "revision": "b" * 40})}),
    ("d_model", {"d_model": "16"}),
    ("target_layer", {"target_layer": "final"}),
    ("attention_gradients_requested", {"attention_gradients_requested": "frozen_qk"}),
    ("norm_statistics", {"norm_statistics": "frozen"}),
    ("library_versions", {"library_versions": json.dumps({**LIBS, "torch": "2.8.0"})}),
    ("corpus", {"corpus": "other-corpus"}),
    ("convergence_delta", {"convergence_delta": "0.01"}),
    ("dtype", {"dtype": "float16"}),
    # ENH-016 B4: the reference recipe's positions, token cap and stop rule.
    ("skip_first_positions", {"skip_first_positions": "0"}),
    ("max_seq_len", {"max_seq_len": "256"}),
    ("stop_rule", {"stop_rule": "fixed_count"}),
    ("stop_window", {"stop_window": "5"}),
    ("convergence_criterion", {"convergence_criterion": "split_half_agreement"}),
    # ENH-016 B4 Part B: a part extended by a segment the other lacks is refused, naming the segment.
    ("corpus_chain[1]", {"corpus_chain": json.dumps([{"corpus_name": "wiki-1200docs"}, {"corpus_name": "more"}])}),
]


@pytest.mark.parametrize("field, over", MISMATCHES, ids=[m[0] for m in MISMATCHES])
def test_a_merge_refuses_parts_that_disagree_naming_the_field(service, field, over):
    _part(service, "g0", [0, 1], seed=1)
    _part(service, "g1", [2, 3], seed=2, **over)
    with pytest.raises(jlens_merge.MergeMismatch) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == field
    assert set(exc.value.values) == {"g0", "g1"}
    assert field in str(exc.value)
    assert not service.staging_dir(REPO).exists()


def test_a_merge_refuses_overlapping_layers(service):
    _part(service, "g0", [0, 1, 2], seed=1)
    _part(service, "g1", [2, 3], seed=2)
    with pytest.raises(jlens_merge.MergeMismatch) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == "layers" and "layer 2" in str(exc.value)


def test_a_merge_refuses_a_stored_width_or_storage_dtype_mismatch(service):
    _part(service, "g0", [0], seed=1)
    _part(service, "g1", [1], mats={1: torch.zeros(D, D, dtype=torch.float32)})
    with pytest.raises(jlens_merge.MergeMismatch) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == "storage_dtype"


@pytest.mark.parametrize("missing", ["weights_identity", "library_versions"])
def test_a_merge_refuses_a_part_that_records_no_identity_or_versions(service, missing):
    _part(service, "g0", [0], seed=1)
    _part(service, "g1", [1], seed=2, **{missing: ""})
    with pytest.raises(jlens_merge.MergeRefused) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == missing


@pytest.mark.parametrize("missing", ["weights_identity", "library_versions", "corpus"])
def test_a_merge_refuses_when_every_part_lacks_a_required_field(service, missing):
    """Parts that AGREE by all lacking a recipe field prove nothing (review 2026-12-11: the mismatch check alone let
    them through). The refusal is the required-field one, not a mismatch."""
    _part(service, "g0", [0], seed=1, **{missing: ""})
    _part(service, "g1", [1], seed=2, **{missing: ""})
    with pytest.raises(jlens_merge.MergeRefused) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert type(exc.value) is jlens_merge.MergeRefused and exc.value.field == missing


def test_a_merge_refuses_parts_whose_corpus_is_unspecified_even_when_they_agree(service):
    _part(service, "g0", [0], seed=1, corpus="unspecified")
    _part(service, "g1", [1], seed=2, corpus="unspecified")
    with pytest.raises(jlens_merge.MergeRefused, match="unspecified") as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == "corpus"


def test_a_merge_needs_two_named_existing_parts(service):
    _part(service, "g0", [0], seed=1)
    with pytest.raises(jlens_merge.MergeRefused, match="at least two"):
        jlens_merge.merge_parts(service, REPO, ["g0"])
    with pytest.raises(jlens_merge.MergeRefused, match="no part"):
        jlens_merge.merge_parts(service, REPO, ["g0", "nope"])
    with pytest.raises(jlens_merge.MergeRefused, match="not a part label"):
        jlens_merge.merge_parts(service, REPO, ["g0", "../x"])


def test_a_merge_never_clobbers_a_staged_fit_unless_asked(service):
    _part(service, "g0", [0], seed=1)
    _part(service, "g1", [1], seed=2)
    staged = service.write_staged(REPO, _mats([5], 9), _config([5]))
    before = file_digest(staged.lens_path)
    with pytest.raises(ArtifactConflict):
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert file_digest(staged.lens_path) == before
    assert not (service.root / f"{slug_for(REPO)}{PARTS_SUFFIX}" / ".merge-scratch").exists()
    out = jlens_merge.merge_parts(service, REPO, ["g0", "g1"], replace_staged=True)
    assert out.layers == [0, 1]


def test_a_merge_that_fails_validation_stages_nothing(service, monkeypatch):
    _part(service, "g0", [0], seed=1)
    _part(service, "g1", [1], seed=2)
    failing = ValidationReport([CheckResult(CheckClass.STRUCTURAL, CheckStatus.FAIL, "bad")])
    monkeypatch.setattr(JLensArtifactService, "validate", lambda self, *a, **k: failing)
    with pytest.raises(jlens_merge.MergeInvalid):
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert not service.staging_dir(REPO).exists()


def test_the_merged_lens_publishes_with_gate_none_whatever_the_old_gate(service, monkeypatch):
    """The served lens had a gate; the merged one, once committed, has NONE: parts' and predecessors' gates never
    carry over, and its own must be recorded."""
    from src.services import jlens_gate
    from src.services.jlens_band_service import GATE_FILENAME, GATE_SCHEMA

    old_sha = file_digest(service.write_staged(REPO, _mats([0, 1], 7), _config([0, 1])).lens_path)
    passing = ValidationReport([CheckResult(c, CheckStatus.PASS, "ok") for c in CheckClass])
    service.commit(REPO, passing)
    served = service.find(REPO)
    (served.directory / GATE_FILENAME).write_text(json.dumps({
        "schema": GATE_SCHEMA, "model_id": "m_1", "decision": "go", "rationale": "r",
        "bound": {"lens_sha256": file_digest(served.lens_path), "band_report_sha256": None, "identity": IDENTITY,
                  "replication_report_id": None}}))
    check = types.SimpleNamespace(result="match", lens=IDENTITY)
    assert jlens_gate.assess(served, check).state == "go"  # the fixture discriminates
    _part(service, "g0", [0, 1, 2], seed=1)
    _part(service, "g1", [3], seed=2)
    jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    service.commit(REPO, passing)
    merged = service.find(REPO)
    block = jlens_gate.assess(merged, check)
    assert block.state == "none"
    assert block.lens_sha256 == file_digest(merged.lens_path) != old_sha
    assert not (merged.directory / GATE_FILENAME).exists()


def test_parts_are_not_discovered_and_are_listed_per_model(service):
    _part(service, "g0", [0, 1], seed=1)
    _part(service, "g1", [2], seed=2)
    assert service.list_artifacts() == []
    listed = jlens_merge.list_parts(service, REPO)
    assert [(p.label, p.layers) for p in listed] == [("g0", [0, 1]), ("g1", [2])]


def test_a_part_fit_keeps_its_own_directory_and_refuses_an_existing_label(service):
    jlens_merge.write_part_fit(service, REPO, "g0", _mats([0], 1), _config([0]), n_prompts=1200)
    ref = jlens_merge.keep_part_fit(service, REPO, "g0")
    assert ref.slug == "g0" and not service.staging_dir(REPO).exists()
    jlens_merge.write_part_fit(service, REPO, "g0", _mats([0], 2), _config([0]), n_prompts=1200)
    with pytest.raises(ArtifactConflict):
        jlens_merge.keep_part_fit(service, REPO, "g0")
    with pytest.raises(ArtifactConflict):
        jlens_merge.refuse_existing_part(service, REPO, "g0")
    jlens_merge.refuse_existing_part(service, REPO, "g0", replace=True)
    jlens_merge.keep_part_fit(service, REPO, "g0", replace=True)
    assert [p.label for p in jlens_merge.list_parts(service, REPO)] == ["g0"]


# ── the fit keeps a part (the task's `part_label` path) ──────────────────────────────────────────────────────────


def test_a_fit_with_a_part_label_keeps_a_part_and_publishes_nothing(service, monkeypatch):
    from src.workers import jlens_fit_tasks

    ref = jlens_merge.write_part_fit(service, REPO, "g0", _mats([0, 1], 3), _config([0, 1]), n_prompts=1200)
    rows = []
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "update_row", lambda *a, **k: rows.append(k))
    commits = []
    monkeypatch.setattr(JLensArtifactService, "commit", lambda self, *a, **k: commits.append(a))
    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t1"))
    result = types.SimpleNamespace(jacobians={0: None, 1: None}, prompts_seen=1200, converged=True,
                                   convergence_criterion="c", convergence_delta=0.001, size_bytes=lambda: 1)
    loaded = types.SimpleNamespace(d_model=D, n_vocab=50)
    out = jlens_fit_tasks._keep_as_part(task, service=service, ref=ref,
                                        loaded=loaded, model_id="m_1", repo_id=REPO, result=result,
                                        semantic_probe=None, part_label="g0", replace_part=False)
    assert out["published"] is False and out["part_label"] == "g0" and out["layers"] == [0, 1]
    assert commits == []
    assert [p.label for p in jlens_merge.list_parts(service, REPO)] == ["g0"]


@pytest.mark.parametrize("part_label", ["g0", None])
def test_the_fit_task_keeps_a_part_only_when_a_label_is_given(tmp_path, monkeypatch, part_label):
    """Wiring, by behaviour: `_fit_and_publish` with `part_label` keeps the fit as that part and never commits; without
    one it validates and commits as before (and keeps no part). The fitter is a stand-in; the rest is the real path."""
    from src.ml import jlens_fitter
    from src.workers import jlens_fit_tasks

    service = JLensArtifactService(tmp_path)
    mats = _mats([0, 1], 4)
    # A STAGED fit already waiting (a merge, or a fit a gate refused): a part fit must leave it byte for byte.
    staged = service.write_staged(REPO, _mats([0, 1, 2, 3], 9), _config([0, 1, 2, 3]))
    staged_bytes = staged.lens_path.read_bytes()

    class FakeFitter:
        convergence_delta = 0.001

        def __init__(self, *a, **k):
            pass

        def fit(self, prompts, layers=None, on_progress=None, **_kw):
            return types.SimpleNamespace(jacobians=mats, prompts_seen=100, converged=True, convergence_criterion="c",
                                         convergence_delta=0.001, size_bytes=lambda: 1)

    monkeypatch.setattr(jlens_fitter, "JacobianFitter", FakeFitter)
    monkeypatch.setattr(jlens_fit_tasks, "_config_yaml", lambda *a, **k: _config([0, 1]))
    monkeypatch.setattr(type(jlens_fit_tasks.settings), "jlens_artifacts_dir", property(lambda self: tmp_path))
    for name in ("mark_running", "update_row"):
        monkeypatch.setattr(jlens_fit_tasks.jlens_progress, name, lambda *a, **k: True)
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "cancel_checker", lambda *a, **k: (lambda: False))
    commits = []
    monkeypatch.setattr(jlens_fit_tasks, "_validate_and_commit",
                        lambda **k: commits.append(k) or (True, None, ValidationReport([]), None))
    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t1"), update_state=lambda **k: None)
    loaded = types.SimpleNamespace(model=None, tokenizer=None, structure=None, d_model=D, n_vocab=50)
    out = jlens_fit_tasks._fit_and_publish(
        task, loaded=loaded, model_id="m_1", repo_id=REPO, prompts=["p"] * 100, layers=[0, 1], freeze_qk=False,
        corpus_name="wiki", semantic_probe=None, allow_coverage_loss=False, allow_quality_regression=False,
        freeze_norms=False, target_layer="penultimate", convergence_delta=None, identity=None, part_label=part_label)
    parts = [p.label for p in jlens_merge.list_parts(service, REPO)]
    if part_label:
        assert (out["part_label"], out["published"], commits, parts) == ("g0", False, [], ["g0"])
        assert staged.lens_path.read_bytes() == staged_bytes
    else:
        assert len(commits) == 1 and parts == [] and "part_label" not in out


def test_the_fit_task_forwards_its_part_label_to_the_fit():
    """The Celery task hands `part_label` and `replace_part` to `_fit_and_publish` (the call, by AST, with the values
    bound to the task's own parameters; the behaviour beyond it is the test above)."""
    import ast
    import inspect

    from src.workers import jlens_fit_tasks

    tree = ast.parse(inspect.getsource(jlens_fit_tasks.fit_jlens_artifact.run))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_fit_and_publish"]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert (sent.get("part_label"), sent.get("replace_part")) == ("part_label", "replace_part")


# ── the cost estimate, per group ─────────────────────────────────────────────────────────────────────────────────


def test_the_fit_estimate_prices_layer_groups_per_group():
    from src.services.jlens_watchlist import OperationClass, estimate_cost

    shape = {"d_model": 4096, "n_positions": 128, "n_prompts": 1000, "weights_bytes": 16 * 1024 ** 3,
             "n_vocab": 128256, "layers_to_target": 31, "intermediate": 14336, "heads": 32}
    whole = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=32, **shape)
    one_group = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=8, **shape)
    grouped = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=32, group_layers=8, **shape)
    assert grouped.order_of_magnitude_peak_bytes == one_group.order_of_magnitude_peak_bytes
    assert grouped.order_of_magnitude_peak_bytes < whole.order_of_magnitude_peak_bytes
    assert grouped.order_of_magnitude_seconds == pytest.approx(4 * one_group.order_of_magnitude_seconds)
    assert "LAYER GROUPS" in grouped.basis and "[8, 8, 8, 8]" in grouped.basis
    uneven = estimate_cost(OperationClass.ARTIFACT_CONSTRUCTION, n_layers=10, group_layers=4, **shape)
    assert "[4, 4, 2]" in uneven.basis


# ── the routes ───────────────────────────────────────────────────────────────────────────────────────────────────


def _route_env(monkeypatch, service):
    from src.api.v1.endpoints import jlens

    monkeypatch.setattr(jlens, "_service", lambda: service)

    async def row(db, model_id):
        if model_id != "m_1":
            raise jlens.HTTPException(status_code=404, detail="no model")
        return types.SimpleNamespace(id="m_1", repo_id=REPO)

    monkeypatch.setattr(jlens, "_model_row_or_lens_id", row)

    async def no_writers(db, model_id, labels):
        return {}

    monkeypatch.setattr(jlens, "_part_writers", no_writers)
    return jlens


def test_the_merge_route_stages_the_merge_and_answers_gate_none(service, monkeypatch):
    jlens = _route_env(monkeypatch, service)
    _part(service, "g0", [0, 1], seed=1)
    _part(service, "g1", [2, 3], seed=2)
    listed = asyncio.run(jlens.list_fit_parts("m_1", db=None))
    assert [p.label for p in listed.parts] == ["g0", "g1"]
    answer = asyncio.run(jlens.merge_fit_parts(jlens.MergePartsRequest(model_id="m_1"), db=None))
    assert answer.staged is True and answer.gate_state == "none" and answer.layers == [0, 1, 2, 3]
    assert answer.lens_sha256 == file_digest(service._ref_for(service.staging_dir(REPO)).lens_path)
    assert [p.label for p in answer.parts] == ["g0", "g1"]


def test_the_merge_route_refuses_with_the_code_and_field(service, monkeypatch):
    jlens = _route_env(monkeypatch, service)
    _part(service, "g0", [0, 1], seed=1)
    _part(service, "g1", [2, 3], seed=2, target_layer="final")
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.merge_fit_parts(jlens.MergePartsRequest(model_id="m_1", parts=["g0", "g1"]), db=None))
    assert exc.value.status_code == 409
    assert exc.value.detail["code"] == "jlens_merge_mismatch"
    assert exc.value.detail["field"] == "target_layer"
    assert exc.value.detail["values"] == {"g0": "penultimate", "g1": "final"}


def test_the_fit_route_forwards_the_part_label():
    """The fit route sends `part_label` and `replace_part` to the task (by AST over the dispatch call)."""
    import ast
    import inspect

    from src.api.v1.endpoints import jlens

    tree = ast.parse(inspect.getsource(jlens.fit))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Call)
             and getattr(n.func.func, "id", None) == "gpu_delay"]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert sent["part_label"] == "request.part_label" and sent["replace_part"] == "request.replace_part"


def test_the_fit_route_refuses_a_kept_part_label_before_queueing(service, monkeypatch):
    """A part label already kept is refused at the route (409 `jlens_part_exists`), before the GPU runs, unless
    `replace_part`; nothing is queued."""
    from src.api.v1.endpoints import jlens

    monkeypatch.setattr(jlens, "_service", lambda: service)
    _part(service, "g0", [0, 1], seed=1)
    queued = []
    monkeypatch.setattr(jlens, "gpu_delay", lambda task: (lambda **k: queued.append(k) or types.SimpleNamespace(id="t")))
    monkeypatch.setattr(jlens, "resolve_gpu_request", lambda *a, **k: "auto")

    class DB:
        async def execute(self, *a, **k):
            return types.SimpleNamespace(scalar_one_or_none=lambda: types.SimpleNamespace(id="m_1", repo_id=REPO))

    request = jlens.FitRequest(model_id="m_1", prompts=["p"] * 100, corpus_name="wiki", part_label="g0")
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(request, db=DB()))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_part_exists"
    assert queued == []


@pytest.mark.parametrize("method, path", [("get", "/api/v1/jlens/parts"), ("post", "/api/v1/jlens/parts/merge")])
def test_the_routes_are_mounted(method, path):
    from src.main import app

    assert method in app.openapi()["paths"][path]


# ── the MCP tools ────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_tools_are_in_the_live_registry_and_send_one_request_each(monkeypatch):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    names = {t.name for t in asyncio.run(built.list_tools())}
    assert {"merge_jlens_parts", "list_jlens_fit_parts"} <= names

    mcp = MCPServer("test")
    client, _backend = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("merge_jlens_parts", {"model_id": "m_1", "parts": ["g0", "g1"]}))
    assert client.post.await_count == 1
    assert client.post.await_args.args[0] == "/jlens/parts/merge"
    assert client.post.await_args.kwargs["json_body"] == {"model_id": "m_1", "replace_staged": False,
                                                          "parts": ["g0", "g1"]}
    asyncio.run(mcp.call_tool("list_jlens_fit_parts", {"model_id": "m_1"}))
    assert client.get.await_count == 1
    assert client.get.await_args.args[0] == "/jlens/parts"
    assert client.get.await_args.kwargs == {"model_id": "m_1"}

    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "prompts": ["p"] * 100, "layers": [0, 1],
                                                     "part_label": "g0"}))
    body = client.post.await_args.kwargs["json_body"]
    assert (body["layers"], body["part_label"], body["replace_part"]) == ([0, 1], "g0", False)
    asyncio.run(mcp.call_tool("jlens_cost_estimate", {"operation": "artifact_construction", "d_model": 8,
                                                      "n_layers": 4, "group_layers": 2}))
    assert client.get.await_args.kwargs["group_layers"] == 2


# ── ENH-016: staging ONE part as a variant lens (a full-layer part measured at each prompt-count step) ──


def _keep_state(service, label):
    """Give a part a saved fit state, as a part_label fit keeps, through the real `_resume_setup` provenance."""
    from src.ml.jlens_fitter import FitState
    from src.services import jlens_fit_state as fs
    from src.workers import jlens_fit_tasks as t

    setup = t._resume_setup(service_root=service.root, repo_id=REPO, part_label=label, resume_from_part=None,
                            replace_part=False, identity=None, checkpoint_every=None, corpus_construction="chunks")
    path = jlens_merge.parts_dir(service, REPO) / label / fs.STATE_FILE
    fs.save_state(path, FitState(recipe={}, layers=[0, 1, 2]), setup.provenance)
    return path


def _tree_digests(directory):
    return {p.name: file_digest(p) for p in sorted(directory.iterdir()) if p.is_file()}


def test_one_part_is_staged_as_a_variant_and_the_part_stays_resumable(service):
    from src.services import jlens_fit_state as fs
    from src.workers import jlens_fit_tasks as t

    mats = _part(service, "pc-step", [0, 1, 2], seed=4)
    state_path = _keep_state(service, "pc-step")
    part_dir = state_path.parent
    before = _tree_digests(part_dir)

    out = jlens_merge.merge_parts(service, REPO, ["pc-step"], variant="merge-20261214")
    staged = service.staging_dir(with_variant(REPO, "merge-20261214"))
    assert out.ref.directory == staged and out.layers == [0, 1, 2]
    loaded = service._load_payload(out.ref)
    for layer, m in mats.items():
        assert torch.equal(loaded[layer], m)
    config = staged.joinpath("config.yaml").read_text()
    merged_from = json.loads(next(line for line in config.splitlines() if line.startswith("merged_from:"))
                             .split(":", 1)[1])
    assert [m["label"] for m in merged_from] == ["pc-step"]
    assert not service.staging_dir(REPO).exists()  # the default slot is untouched

    # The part: byte-identical, still listed as resumable, and its state still continues a fit.
    assert _tree_digests(part_dir) == before
    assert [p.resumable for p in jlens_merge.list_parts(service, REPO)] == [True]
    fs.load_state(state_path)
    resumed = t._resume_setup(service_root=service.root, repo_id=REPO, part_label="pc-step",
                              resume_from_part="pc-step", replace_part=False, identity=None, checkpoint_every=None,
                              corpus_construction="chunks")
    assert resumed.state is not None and resumed.state.layers == [0, 1, 2]


def test_one_part_without_a_variant_is_refused_naming_why(service):
    _part(service, "pc-step", [0, 1, 2], seed=4)
    with pytest.raises(jlens_merge.MergeRefused, match="as_variant") as exc:
        jlens_merge.merge_parts(service, REPO, ["pc-step"])
    assert exc.value.field == "parts"
    assert not service.staging_dir(REPO).exists()
    with pytest.raises(jlens_merge.MergeRefused, match="at least one"):
        jlens_merge.merge_parts(service, REPO, [], variant="merge-20261214")


def test_the_route_stages_one_part_only_as_a_variant(service, monkeypatch):
    jlens = _route_env(monkeypatch, service)
    monkeypatch.setattr(jlens, "_derived_variant",
                        lambda as_variant, kind, repo_id, **_: f"{kind}-20261214" if as_variant else None)
    _part(service, "pc-step", [0, 1], seed=1)
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.merge_fit_parts(jlens.MergePartsRequest(model_id="m_1", parts=["pc-step"]), db=None))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_merge_refused"
    answer = asyncio.run(jlens.merge_fit_parts(
        jlens.MergePartsRequest(model_id="m_1", parts=["pc-step"], as_variant=True), db=None))
    assert answer.lens_id is not None and answer.lens_id.endswith("@merge-20261214")
    assert service.staging_dir(with_variant(REPO, "merge-20261214")).is_dir()
    assert [p.label for p in answer.parts] == ["pc-step"] and answer.layers == [0, 1]


def test_the_tool_sends_one_part_with_as_variant(monkeypatch):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    mcp = MCPServer("test")
    client, _backend = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("merge_jlens_parts", {"model_id": "m_1", "parts": ["pc-step"], "as_variant": True}))
    assert client.post.await_count == 1
    assert client.post.await_args.kwargs["json_body"] == {"model_id": "m_1", "replace_staged": False,
                                                          "as_variant": True, "parts": ["pc-step"]}


# ── debt 2026-12-15: the build key is not compared; the fitter's source digest is ─────────────────────────────────


def _libs_with_build(build):
    from src.services.jlens_fit_state import BUILD_KEY

    return json.dumps({**{k: v for k, v in LIBS.items() if k != BUILD_KEY}, BUILD_KEY: build}, sort_keys=True)


def test_parts_fitted_across_a_deploy_merge(service):
    """Two parts whose library_versions differ ONLY in the build key (a push between the two fits) merge, as a
    resume across a push continues (`jlens_fit_state.check_provenance`)."""
    _part(service, "g0", [0, 1], seed=1, library_versions=_libs_with_build("1.2.3"), fitter_code="f" * 64)
    _part(service, "g1", [2, 3], seed=2, library_versions=_libs_with_build("1.2.4"), fitter_code="f" * 64)
    assert jlens_merge.merge_parts(service, REPO, ["g0", "g1"]).layers == [0, 1, 2, 3]


def test_parts_with_different_fitter_code_are_refused_naming_it(service):
    _part(service, "g0", [0, 1], seed=1, fitter_code="a" * 64)
    _part(service, "g1", [2, 3], seed=2, fitter_code="b" * 64)
    with pytest.raises(jlens_merge.MergeMismatch) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == "fitter_code" and exc.value.values == {"g0": "a" * 64, "g1": "b" * 64}


def test_a_part_without_a_digest_is_admitted_on_its_libraries(service):
    _part(service, "g0", [0, 1], seed=1, fitter_code="a" * 64)
    _part(service, "g1", [2, 3], seed=2)
    assert jlens_merge.merge_parts(service, REPO, ["g0", "g1"]).layers == [0, 1, 2, 3]


def test_the_digest_is_read_from_a_parts_saved_state(service):
    """A part whose config.yaml predates the line but whose fit state recorded the digest is compared on it."""
    from src.services.jlens_fit_state import STATE_FILE, summary_path

    _part(service, "g0", [0, 1], seed=1, fitter_code="a" * 64)
    _part(service, "g1", [2, 3], seed=2)
    state = service.root / f"{slug_for(REPO)}{PARTS_SUFFIX}" / "g1" / STATE_FILE
    state.write_bytes(b"x")
    summary_path(state).write_text(json.dumps({"provenance": {"fitter_code": "b" * 64}}))
    with pytest.raises(jlens_merge.MergeMismatch) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == "fitter_code"


def test_a_fit_records_its_fitter_code_for_a_later_merge():
    """The writer records the digest a merge compares (without it every new part would be admitted unchecked)."""
    from src.services.jlens_fit_state import fitter_code_digest
    from src.workers.jlens_fit_tasks import _config_yaml
    from tests.support.jlens_gate_fixtures import hub_identity
    from tests.unit.test_jlens_fitter import _RecipeLoaded, _RecipeResult

    text = _config_yaml(_RecipeLoaded(), _RecipeResult(), False, "corpus", identity=hub_identity())
    assert f"fitter_code: {fitter_code_digest()}" in text.splitlines()


# ── debt 2026-12-15 (O1): a merge refuses a part a queued or running fit writes or continues ──────────────────────


@pytest.mark.asyncio
async def test_the_merge_refuses_a_part_a_live_fit_writes(async_session, service, monkeypatch):
    import uuid

    from src.api.v1.endpoints import jlens
    from src.models.task_queue import TaskQueue
    from src.workers import jlens_progress

    monkeypatch.setattr(jlens, "_service", lambda: service)

    async def row(db, model_id):
        return types.SimpleNamespace(id="m_1", repo_id=REPO)

    monkeypatch.setattr(jlens, "_model_row_or_lens_id", row)
    _part(service, "g0", [0, 1], seed=1)
    _part(service, "g1", [2, 3], seed=2)

    def add(task_id, status, params, entity="m_1", kind=jlens_progress.FIT):
        async_session.add(TaskQueue(id=f"tq_{uuid.uuid4().hex[:12]}", task_id=task_id, task_type=kind,
                                    entity_id=entity, entity_type="model", status=status, retry_params=params))

    add("t-done", "completed", {"part_label": "g0"})
    add("t-other-model", "running", {"part_label": "g0"}, entity="m_2")
    add("t-band", "running", {"part_label": "g0"}, kind="jlens_band_report")
    add("t-plain", "running", {"gpu": "auto", "part_label": None, "resume_from_part": None})
    await async_session.commit()
    assert await jlens._part_writers(async_session, "m_1", ["g0", "g1"]) == {}
    answer = await jlens.merge_fit_parts(jlens.MergePartsRequest(model_id="m_1", parts=["g0", "g1"]),
                                         db=async_session)
    assert answer.layers == [0, 1, 2, 3]

    add("t-resume", "queued", {"part_label": "g1-next", "resume_from_part": "g1"})  # continues g1
    add("t-write", "running", {"part_label": "g0", "resume_from_part": None})  # replaces g0
    await async_session.commit()
    with pytest.raises(jlens.HTTPException) as exc:
        await jlens.merge_fit_parts(jlens.MergePartsRequest(model_id="m_1", parts=["g0", "g1"], replace_staged=True),
                                    db=async_session)
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_part_being_written"
    assert exc.value.detail["parts"] == {"g0": "t-write", "g1": "t-resume"}
    assert exc.value.detail["task_ids"] == ["t-resume", "t-write"]
    assert "'g1' (task t-resume)" in exc.value.detail["message"]


def test_the_fit_route_records_the_part_it_writes_on_its_row(service, monkeypatch):
    """The merge's check reads `part_label` / `resume_from_part` from the fit's row: the route must write them."""
    from src.api.v1.endpoints import jlens
    from src.workers import jlens_progress

    monkeypatch.setattr(jlens, "_service", lambda: service)
    monkeypatch.setattr(jlens, "gpu_delay", lambda task: (lambda **k: types.SimpleNamespace(id="t-fit")))
    monkeypatch.setattr(jlens, "resolve_gpu_request", lambda *a, **k: "auto")
    opened = []
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: opened.append((a, k)))

    class DB:
        async def execute(self, *a, **k):
            return types.SimpleNamespace(scalar_one_or_none=lambda: types.SimpleNamespace(id="m_1", repo_id=REPO))

    request = jlens.FitRequest(model_id="m_1", prompts=["p"] * 100, corpus_name="wiki", part_label="g7")
    asyncio.run(jlens.fit(request, db=DB()))
    (args, kwargs), = opened
    assert args[2] == "t-fit" and kwargs["retry_params"]["part_label"] == "g7"
    assert kwargs["retry_params"].get("resume_from_part") is None  # recorded only when set (a plain fit's row stays {"gpu"})
