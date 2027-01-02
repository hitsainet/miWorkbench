"""052 independent review (2026-12-12): the controls the builder's suite let survive.

Each test names the mutation it kills (0xcc/reviews/052_review_2026-12-12.md):

* M7   the sampler cuts a version's rows (`text[:max_chars - 1]`): a row exactly `max_chars` long must reach the fit
       whole. The builder's rows were 55 characters under a 200-character cap, so no cut could show.
* M11  a version with two `replication_eval` splits accepted as an evaluation set.
* M11b a version marked for another evaluation set accepted under this set's name.
* NEEDV with miDataworks connected, a plain `dataset_id` evaluation set accepted (D52 says name a version).
* M12  a version-named set accepted with miDataworks absent (it must refuse `midataworks_not_connected`).
* RECHK the worker's run-time overlap re-check skipped when the route had a queued check id.
* MERGE the merged lens loses the union of its parts' fitting-row hashes.
* M14  the reader imported at module load by a `jlens*` module (standalone, FR-052.12).
* MCP  `fit_jlens_artifact` silently chose one corpus source when the caller named two (prompts beat a version, a
       version beat a dataset); it now sends every named source so the backend refuses the ambiguity.
* URL  a version id carrying `/` or `..` was interpolated raw into miDataworks' path; it is now one quoted segment.
"""
from __future__ import annotations

import ast
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.services import jlens_overlap as O
from tests.support import jlens_manifest_fixtures as F
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_fit_from_version import _body, _download, _post, dw, model_id  # noqa: F401 (fixtures)
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)
from tests.unit.test_jlens_overlap_routes import _first_prompt, _run

SRC = Path(__file__).resolve().parents[2] / "src"


# ── M7: a version is read whole, uncut ──────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_row_exactly_max_chars_long_reaches_the_fit_uncut(async_session, tmp_path, model_id, dw):  # noqa: F811
    dw["manifest"] = F.fit_corpus_manifest(rows=120, n=120, min_chars=10, max_chars=200)
    texts = [f"{i:04d}" + "x" * 196 for i in range(120)]
    assert {len(t) for t in texts} == {200}
    await _download(async_session, tmp_path, texts)
    response, delay, _ = await _post(_body(model_id))
    assert response.status_code == 202, response.text
    assert delay.call_args.kwargs["prompts"] == texts


# ── M11, M11b, NEEDV, M12: evaluation sets named by a version ───────────────────────────────────────────────────


@pytest.fixture
def dw_eval(monkeypatch):
    from src.core.config import settings
    from src.services import midataworks_reader

    state = {"manifest": F.replication_eval_manifest(eval_set="multihop")}
    monkeypatch.setattr(settings, "midataworks_api_url", "http://dw.test")

    async def get_manifest(version_id, *, transport=None):
        return state["manifest"]

    monkeypatch.setattr(midataworks_reader, "get_manifest", get_manifest)
    return state


async def _lens(async_session, registry, repo):  # noqa: F811
    ref = make_artifact(registry, repo, fit_rows=["a row no evaluation set holds"])
    await _model(async_session, repo)
    return ref


@pytest.mark.asyncio
async def test_a_version_with_two_marked_splits_is_not_an_evaluation_set(async_session, registry, dw_eval):  # noqa: F811
    doc = dw_eval["manifest"]
    doc["content"]["splits"][0]["jlens"] = dict(doc["content"]["splits"][1]["jlens"])
    ref = await _lens(async_session, registry, "org/two-marked")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop", "version_id": "dv_eval_1"}]})
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "jlens_eval_set_unmarked" and delay.call_count == 0


@pytest.mark.asyncio
async def test_a_version_marked_for_another_set_is_refused(async_session, registry, dw_eval):  # noqa: F811
    dw_eval["manifest"] = F.replication_eval_manifest(eval_set="typo")
    ref = await _lens(async_session, registry, "org/other-set")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop", "version_id": "dv_eval_1"}]})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_eval_set_unmarked" and detail["eval_set"] == "typo" and delay.call_count == 0


@pytest.mark.asyncio
async def test_with_midataworks_connected_a_plain_dataset_set_is_refused(async_session, registry, dw_eval):  # noqa: F811
    ref = await _lens(async_session, registry, "org/plain")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop", "dataset_id": "ds-1"}]})
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["code"] == "jlens_eval_set_needs_version" and delay.call_count == 0


@pytest.mark.asyncio
async def test_without_midataworks_a_version_set_is_refused_not_connected(async_session, registry, monkeypatch):  # noqa: F811
    from src.core.config import settings
    from src.services import midataworks_reader

    monkeypatch.setattr(settings, "midataworks_api_url", None)
    reads = MagicMock()
    monkeypatch.setattr(midataworks_reader, "get_manifest", reads)
    ref = await _lens(async_session, registry, "org/absent")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop", "version_id": "dv_eval_1"}]})
    assert response.status_code == 503, response.text
    assert response.json()["detail"]["code"] == "midataworks_not_connected"
    assert delay.call_count == 0 and reads.call_count == 0


# ── RECHK: the worker checks again, whatever the route queued ───────────────────────────────────────────────────


def test_the_worker_rechecks_overlap_before_measuring_even_with_a_queued_check(registry):  # noqa: F811
    from src.api.v1.endpoints import jlens as endpoints
    from src.workers import jlens_replication_tasks as W

    ref = make_artifact(registry, "org/recheck", fit_rows=[_first_prompt()])
    service = MagicMock()
    service.find.return_value = ref
    loaded = MagicMock()
    loaded.name = "org/recheck"
    with patch.object(endpoints, "_service", return_value=service), \
            patch.object(endpoints, "_jacobian_transport", side_effect=AssertionError("measured")) as measure:
        with pytest.raises(O.JLensEvalOverlap):
            W.replicate(MagicMock(), loaded=loaded, slug=ref.slug, sets=[{"name": "multihop", "source": "vendored"}],
                        reference_commit="a" * 40, k_max=5, overlap_check_id="ov_20261212T000000Z_deadbeef")
    assert measure.call_count == 0


# ── MERGE: a merged lens carries every part's rows ──────────────────────────────────────────────────────────────


def test_merge_parts_writes_the_union_of_the_parts_hashes():
    tree = ast.parse((SRC / "services" / "jlens_merge.py").read_text())
    merge = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "merge_parts")
    calls = {ast.unparse(c.func): c for c in ast.walk(merge) if isinstance(c, ast.Call)}
    assert "jlens_overlap.union_hash_files" in calls
    write = calls["jlens_overlap.write_fit_hashes"]
    assert ast.unparse(write.args[0]) == "scratch"
    assert {k.arg: ast.unparse(k.value) for k in write.keywords} == {"previous": "joined"}
    guards = [n for n in ast.walk(merge) if isinstance(n, ast.If) and write in list(ast.walk(n))]
    assert [ast.unparse(g.test) for g in guards] == ["joined is not None"]


def test_union_is_none_when_any_part_has_no_hashes(tmp_path):
    a, b, c = (tmp_path / x for x in "abc")
    O.write_fit_hashes(a, ["one", "two"])
    O.write_fit_hashes(b, ["two", "three"])
    c.mkdir()
    assert O.union_hash_files([a, b]) == O.row_hashes(["one", "two", "three"])
    assert O.union_hash_files([a, c]) is None


# ── M14: standalone, the reader is never imported at module load ────────────────────────────────────────────────


def test_no_jlens_module_imports_the_midataworks_reader_at_load():
    files = sorted((SRC / "services").glob("jlens*.py")) + [SRC / "api" / "v1" / "endpoints" / "jlens.py"]
    offenders = []
    for path in files:
        for node in ast.parse(path.read_text()).body:  # module level only
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
                if any("midataworks_reader" in n for n in names):
                    offenders.append(path.name)
    assert len(files) > 5 and offenders == []


# ── MCP: two named corpus sources reach the backend, which refuses them ─────────────────────────────────────────


@pytest.mark.parametrize("extra", [
    {"prompts": ["p"] * 100, "dataset_version_id": "dv_fit_1"},
    {"dataset_id": "ds-1", "dataset_version_id": "dv_fit_1"},
])
def test_fit_tool_sends_every_named_source(monkeypatch, extra):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/fit$", status=202,
                  body={"task_id": "t", "model_id": "m", "queue": "extraction"})
        mcp = drive.build("read,jlens")
        drive.call(mcp, "fit_jlens_artifact", {"model_id": "m", **extra})
    [posted] = router.calls("POST", r"/jlens/fit$")
    body = router.body(posted)
    assert ("prompts" in body) == ("prompts" in extra)
    assert ("dataset_id" in body) == ("dataset_id" in extra)
    assert body["dataset_version"] == {"version_id": "dv_fit_1", "split": "fit"}


def test_fit_tool_sends_a_version_with_its_named_sampling(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/fit$", status=202,
                  body={"task_id": "t", "model_id": "m", "queue": "extraction"})
        mcp = drive.build("read,jlens")
        drive.call(mcp, "fit_jlens_artifact", {"model_id": "m", "dataset_version_id": "dv_fit_1", "n_prompts": 150})
    [posted] = router.calls("POST", r"/jlens/fit$")
    body = router.body(posted)
    assert body["dataset_version"] == {"version_id": "dv_fit_1", "split": "fit"} and body["n_prompts"] == 150
    assert not {"prompts", "dataset_id", "min_chars", "max_chars", "sample_seed", "corpus_offset"} & set(body)


# ── URL: a version id is one path segment ───────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_version_id_is_quoted_into_one_path_segment(monkeypatch):
    from src.core.config import settings
    from src.services import midataworks_reader as R

    monkeypatch.setattr(settings, "midataworks_api_url", "http://dw.test")
    seen = []

    def handler(request):
        seen.append(request.url.raw_path.decode())
        return httpx.Response(200, json={})

    transport = httpx.MockTransport(handler)
    await R.get_manifest("../../admin", transport=transport)
    await R.get_jlens_set("a/b", transport=transport)
    assert seen == ["/api/v1/versions/..%2F..%2Fadmin/handoff-manifest", "/api/v1/jlens/sets/a%2Fb"]


# ── CFG: the recipe's corpus_source line is what the overlap path reads back ────────────────────────────────────


def test_the_recipe_corpus_source_line_round_trips_to_the_overlap_reader(tmp_path):
    from src.services import jlens_overlap_run
    from src.workers.jlens_fit_tasks import _config_yaml
    from tests.support.jlens_gate_fixtures import hub_identity
    from tests.unit.test_jlens_fitter import _RecipeLoaded, _RecipeResult

    record = {"kind": "midataworks_version", "version_id": "dv_fit_1", "commit": "c" * 40, "n": 120}
    (tmp_path / "config.yaml").write_text(_config_yaml(_RecipeLoaded(), _RecipeResult(), False, "corpus",
                                                       identity=hub_identity(), corpus_record=record))
    assert jlens_overlap_run.corpus_facts(tmp_path)["corpus_source"] == record


# ── M6: the plain dataset path names its split instead of taking the first ──────────────────────────────────────


@pytest.mark.asyncio
async def test_a_dataset_with_two_splits_and_no_split_named_is_ambiguous(async_session, tmp_path, model_id):  # noqa: F811
    import uuid

    from datasets import Dataset as HFDataset, DatasetDict

    from src.models.dataset import Dataset, DatasetStatus

    texts = [f"a plain dataset row number {i:04d} with enough characters" for i in range(150)]
    path = tmp_path / "two-splits"
    DatasetDict({"train": HFDataset.from_dict({"text": texts}),
                 "test": HFDataset.from_dict({"text": texts})}).save_to_disk(str(path))
    row = Dataset(id=uuid.uuid4(), name="two-splits", source="HuggingFace", hf_repo_id="org/two",
                  status=DatasetStatus.READY, revision="d" * 40, raw_path=str(path), num_samples=300)
    async_session.add(row)
    await async_session.commit()
    body = {"model_id": model_id, "dataset_id": str(row.id), "n_prompts": 100, "min_chars": 10,
            "corpus_construction": "records",
            "semantic_probe": {"prompt": "The capital of France is", "expected_intermediate": " Paris"}}
    response, delay, _ = await _post(body)
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_dataset_ambiguous" and detail["splits"] == ["train", "test"]
    assert delay.call_count == 0
    response, delay, _ = await _post({**body, "split": "test"})
    assert response.status_code == 202, response.text
    assert delay.call_args.kwargs["corpus_record"]["split"] == "test"
