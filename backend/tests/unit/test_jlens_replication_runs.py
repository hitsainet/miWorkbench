"""050 P5 tasks 5.4 to 5.6 (FR-050.24 to .29): a replication run, its routes and its tools.

* The worker reads each item at the reference's position (the last token; poetry's newline), ranks every intermediate
  under each lens through the SAME readout as a streamed readout (`W_U . norm(J . h)`), takes the min over layers and
  single-token forms, and counts an intermediate with no single-token form as a miss (never dropped).
* One stored report per run, whatever its figures; a set that fails is kept with its reason.
* `POST /jlens/replication-runs` refuses an unknown or unpinned set BEFORE the approval gate files anything, and a
  missing or malformed reference commit with a 422; the operator's call queues ONE task with the pinned sets and opens
  its progress row. The list and by-id reads serve stored reports unfiltered.
* The three tools sit on the deployed server and send the routes' payloads.

Wiring controls (050 controls file, P5): M14 the report write removed; M15 the Celery include, the task route, a tool
registration and the approval dependency removed.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
import torch

from src.services import jlens_replication as R
from src.services.jlens_readout_service import IdentityTransport, JacobianTransport, ReadoutService
from src.services.jlens_replication_run import pass_at_k_auc
from src.workers import jlens_replication_tasks as W
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)
from tests.unit.test_jlens_model_agnostic import FakeModel, make_structure

AGENT = {"X-MiStudio-Agent": "claude-desktop"}
POD = {"X-MiStudio-Agent": "mcp"}
RUNS = "/api/v1/jlens/replication-runs"
COMMIT = "581d3986"

# ── a tiny model whose ranks are known by construction ──────────────────────────────────────────────────────────
#
# The embedding is the identity and every block multiplies by a positive scale, so the residual at a position is a
# positive multiple of that token's one-hot vector at EVERY layer; with no final norm the readout is a positive rescale
# (RMS), so the logits are a positive multiple of W_U's column for the token read. The Jacobian lens here is a fixed
# permutation that sends "is" to "via", whose column ranks the intermediates differently.

VOCAB = ["<unk>", "the", "capital", "of", "france", "is", "paris", "via", "\n", "roses", "violets", "blue", "red"]
IDS = {w: i for i, w in enumerate(VOCAB)}
V = len(VOCAB)
N_LAYERS = 3


class WordTokenizer:
    def _ids(self, text):
        return [IDS.get(w, 0) for w in text.replace("\n", " \n ").split(" ") if w != ""]

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([self._ids(text)])}

    def encode(self, text, add_special_tokens=False):
        words = [w for w in text.replace("\n", " \n ").split(" ") if w != ""]
        return [IDS[w] for w in words] if all(w in IDS for w in words) else [0, 0]  # an unknown word splits

    def decode(self, ids):
        return "".join(VOCAB[int(i)] for i in ids)


def _w_u():
    w = torch.zeros(V, V)
    w[IDS["paris"], IDS["is"]], w[IDS["france"], IDS["is"]] = 10.0, 5.0      # read at "is": paris 1, france 2
    w[IDS["france"], IDS["via"]], w[IDS["paris"], IDS["via"]] = 10.0, 5.0    # read at "via": france 1, paris 2
    w[IDS["blue"], IDS["\n"]] = 10.0                                          # read at the newline: blue 1
    w[IDS["red"], IDS["violets"]] = 10.0                                      # read at the last token: blue ties 2
    return w


def _readout():
    model = FakeModel(V, N_LAYERS, V)
    with torch.no_grad():
        model.embed.weight.copy_(torch.eye(V))
    return ReadoutService(model=model, tokenizer=WordTokenizer(), structure=make_structure(model), unembedding=_w_u(),
                          model_name="org/tiny")


def _jlens():
    perm = torch.eye(V)
    perm[:, [IDS["is"], IDS["via"]]] = perm[:, [IDS["via"], IDS["is"]]]
    return JacobianTransport({layer: perm.clone() for layer in range(N_LAYERS)})


MULTIHOP = [{"prompt": "the capital of france is", "intermediates": ["paris", "france", "zzz"]}]
POETRY = [{"prompt": "roses red\nviolets", "intermediates": ["blue"]}]


def test_each_intermediate_is_ranked_per_lens_with_a_miss_for_no_single_token_form():
    ranks = W.measure_set(_readout(), [IdentityTransport(), _jlens()], list(range(N_LAYERS)), "multihop", MULTIHOP)
    assert ranks == {"logit": [[1, 2, V + 1]], "jlens": [[2, 1, V + 1]]}


def test_poetry_is_read_at_the_newline_not_the_last_token():
    readout = _readout()
    assert W.measure_set(readout, [IdentityTransport()], [0], "poetry", POETRY) == {"logit": [[1]]}
    # The same item read as any other set is read at its last token, where `blue` ties below `red`.
    assert W.measure_set(readout, [IdentityTransport()], [0], "typo", POETRY) == {"logit": [[2]]}


def test_order_ops_reads_a_number_under_its_word_too():
    assert W.synonyms("order_ops", "7") == ("7", "seven") and W.synonyms("multihop", "7") == ("7",)


# ── the run: one stored report, a failed set kept ───────────────────────────────────────────────────────────────


def _loaded():
    readout = _readout()
    return SimpleNamespace(model=readout.model, tokenizer=readout.tokenizer, structure=readout.structure,
                           unembedding=_w_u(), name="org/tiny", identity={"repo_id": "org/tiny"})


def _task():
    return SimpleNamespace(request=SimpleNamespace(id="task-r1"), update_state=MagicMock())


def _sets():
    return [R.EvalSetRecord(name="multihop", source="dataset", commit="a" * 40, dataset_id="d-multihop").to_dict(),
            R.EvalSetRecord(name="poetry", source="dataset", commit="b" * 40, dataset_id="d-poetry").to_dict()]


def _items(fail_poetry):
    def load(dataset_id):
        if dataset_id == "d-poetry" and fail_poetry:
            raise ValueError("dataset d-poetry has no readable rows")
        return {"d-multihop": MULTIHOP, "d-poetry": POETRY}[dataset_id]
    return load


def _replicate(registry, monkeypatch, *, fail_poetry=False, acknowledge=None):
    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_progress

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: _jlens())
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(W, "load_set_items", _items(fail_poetry))
    result = W.replicate(_task(), loaded=_loaded(), slug=ref.slug, sets=_sets(), reference_commit=COMMIT, k_max=4,
                         gpu={"uuid": "GPU-x"}, overlap_acknowledgement=acknowledge)
    return ref, result


def test_a_run_writes_one_stored_report_with_both_lenses_figures(registry, monkeypatch):
    from src.services.jlens_identity import file_digest

    ref, result = _replicate(registry, monkeypatch)
    [stored] = R.list_reports(ref.directory)
    assert result["report_id"] == stored["report_id"] and result["slug"] == ref.slug
    assert stored["reference_commit"] == COMMIT and stored["lens_sha256"] == file_digest(ref.lens_path)
    assert (stored["task_id"], stored["gpu"], stored["identity"]) == ("task-r1", {"uuid": "GPU-x"},
                                                                     {"repo_id": "org/tiny"})
    figures = {r["lens"]: r["pass_at_k_auc"] for r in stored["results"]}
    assert figures["logit"]["multihop"] == pytest.approx(pass_at_k_auc([[1, 2, V + 1]], 4))
    assert figures["jlens"]["multihop"] == pytest.approx(pass_at_k_auc([[2, 1, V + 1]], 4))
    assert figures["logit"]["poetry"] == pytest.approx(pass_at_k_auc([[1]], 4))
    assert [(s["name"], s["status"], s["rows"], s["commit"]) for s in stored["sets"]] == [
        ("multihop", "measured", 1, "a" * 40), ("poetry", "measured", 1, "b" * 40)]
    assert "ablation_kl" in stored["notes"]  # not measured, and the report says so


def test_a_set_unreadable_at_run_time_refuses_the_run_before_anything_is_measured(registry, monkeypatch):
    """Accepted debt 8 (2026-12-19): the run-time overlap re-check fails closed. A set that cannot be read was not
    checked, so the run is refused (nothing measured, no report) unless the overlap was acknowledged with a reason."""
    from src.services import jlens_overlap
    from src.services.jlens_artifact_service import slug_for

    with pytest.raises(jlens_overlap.JLensEvalOverlap, match="d-poetry has no readable rows"):
        _replicate(registry, monkeypatch, fail_poetry=True)
    assert R.list_reports(registry / slug_for("org/tiny")) == []


def test_a_failed_set_is_recorded_with_its_reason_and_the_report_still_written(registry, monkeypatch):
    # Acknowledged (debt 8): the run goes on, and the set that cannot be read is measured as failed, with its reason.
    ref, result = _replicate(registry, monkeypatch, fail_poetry=True,
                             acknowledge={"reason": "poetry is re-downloading", "by": "operator"})
    [stored] = R.list_reports(ref.directory)
    poetry = next(s for s in stored["sets"] if s["name"] == "poetry")
    assert poetry["status"] == "failed" and "d-poetry has no readable rows" in poetry["reason"]
    assert stored["complete"] is False and "poetry" in stored["missing"]["jlens"]
    assert next(s for s in result["sets"] if s["name"] == "poetry")["status"] == "failed"


def test_a_report_is_written_even_when_the_run_dies_mid_way(registry, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_progress

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: _jlens())
    monkeypatch.setattr(W, "load_set_items", _items(False))
    calls = []

    def dies_on_second(*a, **k):
        calls.append(a)
        if len(calls) == 2:
            raise RuntimeError("the progress row went away")
    monkeypatch.setattr(jlens_progress, "update_row", dies_on_second)
    with pytest.raises(RuntimeError):
        W.replicate(_task(), loaded=_loaded(), slug=ref.slug, sets=_sets(), reference_commit=COMMIT, k_max=4)
    [stored] = R.list_reports(ref.directory)
    assert stored["results"][0]["pass_at_k_auc"].get("multihop") is not None


def test_the_task_is_registered_routed_and_autodiscovered():
    import fnmatch

    from src.core.celery_app import celery_app
    from tests.support.celery_introspection import assert_autodiscovered

    assert celery_app.tasks["src.workers.jlens_replication_tasks.run_replication"].name == W.run_replication_task.name
    assert_autodiscovered("src.workers.jlens_replication_tasks")
    queues = [config.get("queue") for pattern, config in (celery_app.conf.task_routes or {}).items()
              if fnmatch.fnmatch(W.run_replication_task.name, pattern)]
    assert queues == ["extraction"]  # the GPU queue; the default queue has no card


# ── the routes ─────────────────────────────────────────────────────────────────────────────────────────────────


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _dataset(async_session, revision="c" * 40):
    from src.models.dataset import Dataset, DatasetStatus

    row = Dataset(name="eval", source="HuggingFace", hf_repo_id="org/eval", status=DatasetStatus.READY,
                  revision=revision, num_samples=93)
    async_session.add(row)
    await async_session.commit()
    return str(row.id)


async def _post(body, headers=None):
    from src.workers import jlens_progress

    # The fixture dataset rows record no files: their rows read as one evaluation prompt, so the overlap check (which
    # fails closed on an unreadable set, debt 8) checks them instead of refusing.
    with patch.object(W.run_replication_task, "delay", return_value=MagicMock(id="t-rep")) as delay, \
            patch.object(jlens_progress, "open_row") as open_row, \
            patch.object(W, "load_set_items", return_value=[{"prompt": "an evaluation row", "answer": "a"}]):
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post(RUNS, json=body, headers=headers or {})
    return response, delay, open_row


async def _approvals():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest))).scalars().all()


@pytest.mark.asyncio
async def test_the_operators_run_queues_once_with_the_pinned_sets(async_session, registry):
    ref = make_artifact(registry, "org/run")
    model_id = await _model(async_session, "org/run")
    dataset_id = await _dataset(async_session)
    body = {"slug": ref.slug, "sets": [{"name": "multihop", "dataset_id": dataset_id}], "reference_commit": COMMIT,
            "k_max": 50}
    response, delay, open_row = await _post(body)
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    kwargs = delay.call_args.kwargs
    assert (kwargs["slug"], kwargs["model_id"], kwargs["reference_commit"], kwargs["k_max"]) == (
        ref.slug, model_id, COMMIT, 50)
    assert kwargs["sets"] == [{"name": "multihop", "source": "dataset", "dataset_id": dataset_id, "version_id": None,
                               "commit": "c" * 40, "sha256": None, "rows": 93, "status": "measured", "reason": None}]
    assert open_row.call_count == 1 and open_row.call_args.args[:3] == ("jlens_replication", model_id, "t-rep")
    assert response.json()["task_id"] == "t-rep" and response.json()["sets"] == kwargs["sets"]


@pytest.mark.asyncio
async def test_an_unpinned_set_is_refused_naming_it_and_nothing_is_queued(async_session, registry):
    ref = make_artifact(registry, "org/unpinned")
    await _model(async_session, "org/unpinned")
    unpinned = await _dataset(async_session, None)
    body = {"slug": ref.slug, "sets": [{"name": "poetry", "dataset_id": unpinned}], "reference_commit": COMMIT}
    response, delay, open_row = await _post(body)
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_replication_set_unpinned" and detail["set"] == "poetry"
    assert delay.call_count == 0 and open_row.call_count == 0


@pytest.mark.asyncio
async def test_an_agents_approved_run_of_an_unpinned_set_is_refused_and_queues_nothing(async_session, registry):
    """The refusals run after the approval gate, as on every GPU route: the approval is spent (`failed`) and nothing
    is queued."""
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    ref = make_artifact(registry, "org/agent-unpinned")
    await _model(async_session, "org/agent-unpinned")
    unpinned = await _dataset(async_session, None)
    body = {"slug": ref.slug, "sets": [{"name": "poetry", "dataset_id": unpinned}], "reference_commit": COMMIT}
    filed, _, _ = await _post(body, AGENT)
    rid = filed.json()["approval_request_id"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
    response, delay, open_row = await _post(body, {**AGENT, APPROVAL_REQUEST_HEADER: rid})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_replication_set_unpinned"
    assert delay.call_count == 0 and open_row.call_count == 0
    (row,) = await _approvals()
    assert row.status in ("failed", "consumed")


@pytest.mark.asyncio
# ENH-016 B3: an OMITTED commit now defaults to the vendored sets' commit (test_jlens_pass_at_k.py,
# `test_the_replication_route_runs_all_six_vendored_with_only_a_slug`); a malformed one is still refused.
@pytest.mark.parametrize("commit", ["", "not-hex!", "abc"], ids=["empty", "not-hex", "short"])
async def test_a_run_without_its_reference_commit_is_refused(async_session, registry, commit):
    ref = make_artifact(registry, "org/nocommit")
    await _model(async_session, "org/nocommit")
    dataset_id = await _dataset(async_session)
    body = {"slug": ref.slug, "sets": [{"name": "multihop", "dataset_id": dataset_id}]}
    if commit is not None:
        body["reference_commit"] = commit
    response, delay, _ = await _post(body)
    assert response.status_code == 422, response.text
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_an_agent_files_one_approval_and_queues_nothing(async_session, registry):
    ref = make_artifact(registry, "org/agent")
    await _model(async_session, "org/agent")
    dataset_id = await _dataset(async_session)
    body = {"slug": ref.slug, "sets": [{"name": "multihop", "dataset_id": dataset_id}], "reference_commit": COMMIT}
    response, delay, _ = await _post(body, AGENT)
    assert response.status_code == 202 and response.headers["X-MiStudio-Approval"] == "pending", response.text
    (row,) = await _approvals()
    assert (row.tool_name, row.status) == ("start_jlens_replication_run", "pending")
    assert delay.call_count == 0


def test_the_live_run_route_spends_its_approval():
    from src.api.v1.endpoints.mcp_approvals import REST_GATED_ACTIONS
    from src.core.approval_gate import _flat_dependencies, iter_routes
    from src.main import app

    found = [dep.call for path, route in iter_routes(app) if path == RUNS and "POST" in route.methods
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    assert [f.approval_action for f in found] == ["start_jlens_replication_run"]
    assert "start_jlens_replication_run" in REST_GATED_ACTIONS


def _store(ref, *, when):
    from datetime import datetime, timezone

    report = R.ReplicationReport(model_id="org/x", reference_commit=COMMIT,
                                 results=[R.LensResult(lens="jlens", pass_at_k_auc={"multihop": 0.1})])
    _, report_id = R.save_report(ref.directory, report, slug=ref.slug, lens_sha256="s", identity=None,
                                 sets=[], now=datetime(2026, 12, when, tzinfo=timezone.utc))
    return report_id


@pytest.mark.asyncio
async def test_the_reads_list_newest_first_and_serve_one_by_id(registry):
    ref = make_artifact(registry, "org/reads")
    old, new = _store(ref, when=1), _store(ref, when=2)
    R.save_replication_report(ref.directory, R.ReplicationReport(model_id="org/x", reference_commit=COMMIT,
                                                                 results=[]))  # a pre-050 report, as 046 wrote it
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        listed = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/replication-reports")
        newest = await client.get("/api/v1/jlens/reports/replication", params={"slug": ref.slug})
        by_id = await client.get("/api/v1/jlens/reports/replication", params={"slug": ref.slug, "report_id": old})
        legacy = await client.get("/api/v1/jlens/reports/replication",
                                  params={"slug": ref.slug, "report_id": R.LEGACY_REPORT_ID})
        unknown = await client.get("/api/v1/jlens/reports/replication",
                                   params={"slug": ref.slug, "report_id": "rr_20260101T000000_deadbeef"})
    assert listed.status_code == 200, listed.text
    assert [r["report_id"] for r in listed.json()["reports"]] == [new, old, R.LEGACY_REPORT_ID]
    assert newest.json()["report_id"] == new
    assert by_id.json()["report_id"] == old
    assert legacy.json()["report_id"] == R.LEGACY_REPORT_ID
    assert unknown.status_code == 404


# ── the tools ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_three_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert {"start_jlens_replication_run", "list_jlens_replication_reports",
            "get_jlens_replication_report"} <= deployed_tools(monkeypatch)


def test_the_live_tools_send_the_routes_payloads(monkeypatch):
    from tests.support import result_language_drive as drive

    sets = [{"name": "multihop", "dataset_id": "d1"}]
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/replication-runs$", status=202,
                  body={"task_id": "t1", "slug": "org--run", "model_id": "m1", "sets": [], "queue": "extraction"})
        router.on("GET", r"/api/v1/jlens/artifacts/org--run/replication-reports$", status=200, body={"reports": []})
        router.on("GET", r"/api/v1/jlens/reports/replication$", status=200, body={
            "model_id": "org/x", "reference_commit": COMMIT, "complete": False, "missing": {}, "evaluation_sets": [],
            "notes": "", "results": [], "report_id": "rr_x"})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "start_jlens_replication_run", {"slug": "org--run", "sets": sets,
                                                            "reference_commit": COMMIT}),
            drive.call(mcp, "list_jlens_replication_reports", {"slug": "org--run"}),
            drive.call(mcp, "get_jlens_replication_report", {"slug": "org--run", "report_id": "rr_x"}),
            drive.call(mcp, "get_jlens_replication_report", {"slug": "org--run"}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    [run] = router.calls("POST", r"/jlens/")
    assert run.url.path == "/api/v1/jlens/replication-runs"
    assert router.body(run) == {"slug": "org--run", "sets": sets, "reference_commit": COMMIT, "k_max": 100,
                                "gpu": "auto"}
    reads = router.calls("GET", r"/jlens/")
    assert [(r.url.path, dict(r.url.params)) for r in reads] == [
        ("/api/v1/jlens/artifacts/org--run/replication-reports", {}),
        ("/api/v1/jlens/reports/replication", {"slug": "org--run", "report_id": "rr_x"}),
        ("/api/v1/jlens/reports/replication", {"slug": "org--run"}),
    ]


# ── 050-2 review: lines no test above caught (mutations M17, M21, M32, M35) ───────────────────────────────────────


def test_a_form_that_is_one_token_only_after_a_space_is_read_under_its_spaced_id():
    """M17: a word mid-sentence is usually the spaced form; dropping it counted every such intermediate a miss."""

    class SpacedTokenizer:
        def encode(self, text, add_special_tokens=False):
            return {" seven": [41], "seven": [7, 8], "7": [9]}.get(text, [0, 0])

    assert W.single_token_ids(SpacedTokenizer(), ("7", "seven")) == [9, 41]


def test_a_run_whose_slug_is_not_the_loaded_models_lens_writes_nothing(registry, monkeypatch):
    """M21: the report is stored beside the lens it measured; a slug naming another lens is refused, not filed under
    the loaded model's lens with the wrong slug."""
    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_progress

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: _jlens())
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(W, "load_set_items", _items(False))
    with pytest.raises(ValueError, match="stored beside the lens it measured"):
        W.replicate(_task(), loaded=_loaded(), slug="some-other-lens", sets=_sets(), reference_commit=COMMIT, k_max=4)
    assert R.list_reports(ref.directory) == []


def test_the_task_marks_its_row_completed_and_releases_the_card():
    """M32, M33: the progress row ends `completed` (the UI's poll stops on it) and the card is released."""
    from tests.unit.test_jlens_gpu_placement import RTX_UUID, _worker

    task = W.run_replication_task
    with _worker(task, load=lambda: SimpleNamespace(name="org/tiny")) as run, \
            patch.object(W, "replicate", return_value={"report_id": "rr_x"}) as replicate:
        assert task.run(slug="s", model_id="m_1", sets=[], reference_commit=COMMIT, gpu_request=RTX_UUID) == {
            "report_id": "rr_x"}
    assert replicate.call_count == 1
    assert run.events[-1] == ("release",)
    completed = [c for c in run.rows.call_args_list if c.kwargs.get("status") == "completed"]
    assert len(completed) == 1 and completed[0].args == ("t-gpu",)


@pytest.mark.asyncio
async def test_the_run_takes_the_callers_card_to_its_task_and_its_retry(async_session, registry):
    """M35: the request's `gpu` is resolved and reaches the task and the progress row's retry parameters."""
    from src.api.v1.endpoints import jlens as endpoint

    ref = make_artifact(registry, "org/card")
    await _model(async_session, "org/card")
    dataset_id = await _dataset(async_session)
    body = {"slug": ref.slug, "sets": [{"name": "multihop", "dataset_id": dataset_id}], "reference_commit": COMMIT,
            "gpu": "auto"}
    with patch.object(endpoint, "resolve_gpu_request", return_value="GPU-sentinel") as resolve:
        response, delay, open_row = await _post(body)
    assert response.status_code == 202, response.text
    assert resolve.call_count == 1 and resolve.call_args.kwargs == {"can_split": True}
    assert delay.call_args.kwargs["gpu_request"] == "GPU-sentinel"
    assert open_row.call_count == 1
    assert open_row.call_args.kwargs["retry_params"] == {"gpu": "GPU-sentinel"}
