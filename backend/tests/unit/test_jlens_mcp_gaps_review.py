"""Independent review of fix/jlens-mcp-gaps (2026-12-13): regressions for what the review found.

* Retention: kept task results are bounded in age and count (`task_results.prune`, run on every write).
* A stale Redis worker-context record (a worker killed without shutting down) is never attributed: only a record whose
  Celery node answers a ping now counts, and a dead one is removed.
* `validate_jlens_document` reads back the `jlens-artifact/v2` kind this build writes.
* Mutation survivors: the publish answer's `lens_id` (M5) and the lens-comparison poll reading a kept result after
  Celery's expiry (M16).

Negative controls (each turns this file red; recorded in the review notes): drop `prune(path.parent)` from `write`;
make `read_contexts` keep every record regardless of `alive`; remove the v2 entry from `DOCUMENT_MODELS`; drop
`lens_id=ref.slug` from the publish answer; make the comparison poll skip the kept result.
"""
from __future__ import annotations

import asyncio
import json
import os
from types import SimpleNamespace

import pytest

from tests.unit.test_gpu_worker_context import CARD, WORKER_PID, FakeRedis, _raw_card
from tests.unit.test_jlens_mcp_gaps_readout_gate import REPO, _Db, two_lenses  # noqa: F401


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "data_dir", tmp_path, raising=False)
    return tmp_path


# ── retention ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_write_prunes_by_count(data_dir, monkeypatch):
    from src.services import task_results

    import time

    monkeypatch.setattr(task_results, "MAX_FILES", 3)
    base = time.time() - 600
    for i in range(6):
        assert task_results.write(f"t-{i}", {"i": i})
        p = task_results.results_dir() / f"t-{i}.json"
        os.utime(p, (base + i, base + i))
    names = sorted(p.name for p in task_results.results_dir().iterdir())
    # The newest three are kept (t-5 was written last and is the newest by mtime too).
    assert names == ["t-3.json", "t-4.json", "t-5.json"]


def test_write_prunes_by_age_and_leaves_foreign_files(data_dir):
    import time

    from src.services import task_results

    root = task_results.results_dir()
    root.mkdir(parents=True)
    old = root / "old.json"
    old.write_text("{}")
    os.utime(old, (time.time() - task_results.MAX_AGE_SECONDS - 60,) * 2)
    foreign = root / "notes.txt"
    foreign.write_text("keep me")
    assert task_results.write("new", {"ok": True})
    assert not old.exists() and foreign.exists() and (root / "new.json").exists()


# ── stale worker context ───────────────────────────────────────────────────────────────────────────────────────────

def _record(fake, nodename):
    from src.workers import gpu_worker_context as ctx

    ctx.publish_contexts(fake, uuids=[CARD.lower()], hostname="celery-gpu-0", nodename=nodename)


def test_a_live_workers_record_is_attributed():
    from src.services.gpu_status import assemble
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    _record(fake, "gpu@celery-gpu-0")
    pings = []
    contexts = ctx.read_contexts(fake, ping=lambda names: pings.append(list(names)) or {"gpu@celery-gpu-0"})
    assert pings == [["gpu@celery-gpu-0"]]
    (card,) = assemble([_raw_card([WORKER_PID])], {}, [], contexts)
    assert card["in_use"] is False and card["informational"]


def test_a_dead_workers_record_is_not_attributed_and_is_removed():
    from src.services.gpu_status import assemble
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    _record(fake, "gpu@celery-gpu-0")
    contexts = ctx.read_contexts(fake, ping=lambda names: set())
    assert contexts == {}
    assert fake.h.get(ctx.HASH_KEY, {}) == {}
    (card,) = assemble([_raw_card([WORKER_PID])], {}, [], contexts)
    assert card["in_use"] is True and card["informational"] == []


def test_a_record_without_a_node_name_is_never_attributed():
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    fake.hset(ctx.HASH_KEY, mapping={CARD.lower(): json.dumps({"hostname": "celery-gpu-0", "recorded_at": 1.0})})
    assert ctx.read_contexts(fake, ping=lambda names: {"anything"}) == {}


def test_postrun_records_the_tasks_node(monkeypatch):
    from src.workers import gpu_worker_context as ctx

    fake = FakeRedis()
    monkeypatch.setattr(ctx, "_redis", lambda: fake)
    monkeypatch.setattr(ctx, "held_context_uuids", lambda: [CARD.lower()])
    ctx._postrun_receiver(sender=SimpleNamespace(request=SimpleNamespace(hostname="gpu@celery-gpu-0")))
    assert json.loads(fake.h[ctx.HASH_KEY][CARD.lower()])["nodename"] == "gpu@celery-gpu-0"


# ── v2 documents validate ──────────────────────────────────────────────────────────────────────────────────────────

V2 = {"kind": "mistudio.jlens-artifact/v2", "slug": "llama@neuronpedia", "d_model": 8, "n_layers": 2, "n_vocab": 16,
      "layers": [0, 1], "size_bytes": 10,
      "recipe": {"model_id": "meta-llama/x", "target_layer": "penultimate", "attention_gradients": "full",
                 "aggregation": "mean", "dtype": "fp16", "corpus": None, "n_prompts": None, "seq_len": None,
                 "unrecorded": ["corpus", "n_prompts", "seq_len"]},
      "acquired_from": {"repo": "org/lens", "path": "x", "revision": "abc"}}


def test_the_v2_route_reads_a_v2_document_and_the_v1_route_points_at_it():
    """Train 3 fix A: `POST /jlens/documents/validate` answered a v2 document its answer contract does not list. It
    now refuses v2 with `jlens_document_wrong_route` naming the additive `POST /jlens/documents/validate-v2`, which
    reads v2 and refuses every other kind the same way. Through the live app, so the routes' registration counts."""
    from fastapi.testclient import TestClient

    from src.main import app

    client = TestClient(app)
    answer = client.post("/api/v1/jlens/documents/validate-v2", json=dict(V2))
    assert answer.status_code == 200, answer.text
    assert answer.json()["kind"] == "mistudio.jlens-artifact/v2"
    assert answer.json()["document"]["recipe"]["unrecorded"] == ["corpus", "n_prompts", "seq_len"]

    refused = client.post("/api/v1/jlens/documents/validate", json=dict(V2))
    assert refused.status_code == 422
    assert refused.json()["detail"]["code"] == "jlens_document_wrong_route"
    assert refused.json()["detail"]["route"] == "/api/v1/jlens/documents/validate-v2"

    v1 = {**V2, "kind": "mistudio.jlens-artifact/v1"}
    back = client.post("/api/v1/jlens/documents/validate-v2", json=v1)
    assert back.status_code == 422
    assert back.json()["detail"] == {**back.json()["detail"], "code": "jlens_document_wrong_route",
                                     "route": "/api/v1/jlens/documents/validate"}


def test_validate_jlens_document_sends_each_kind_to_its_route():
    """The tool dispatches by kind: v2 to the v2 route, everything else (unknown kinds included) to the v1 route.
    Payload and count, through the live server's tool manager."""
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as tools
    from tests.support.fake_clients import workbench_over

    class Rec:
        def __init__(self):
            self.calls = []

        async def post(self, path, json_body=None, **kw):
            from src.api.v1.endpoints import jlens as routes

            self.calls.append((path, json_body))
            read = routes.validate_document_v2 if path.endswith("-v2") else routes.validate_document
            return await read(dict(json_body))  # the route's own answer, so the contract fake holds

    rec = Rec()
    mcp = MCPServer("t")
    tools.register(mcp, workbench_over(rec), MCPSettings(auth_token="x" * 32, _env_file=None))
    v1 = {"kind": "mistudio.jlens-artifact/v1", "slug": "s", "d_model": 8, "n_layers": 2, "n_vocab": 10,
          "layers": [1], "size_bytes": 9, "recipe": {
              "model_id": "m", "corpus": "c", "n_prompts": 1, "seq_len": 8, "target_layer": "final",
              # 057 FR-057.25: the five position fields every v1 recipe now records.
              "target_position_scope": "all_subsequent", "source_position_aggregation": "mean_over_valid_positions",
              "skip_first_positions": 0, "skip_last_position": False, "position_aggregation": "sum_tprime_mean_t"}}
    for doc in (dict(V2), v1):
        asyncio.run(mcp._tool_manager.call_tool("validate_jlens_document", {"document": doc}, context=None))  # noqa: SLF001
    assert rec.calls == [("/jlens/documents/validate-v2", V2), ("/jlens/documents/validate", v1)]


# ── mutation survivors ─────────────────────────────────────────────────────────────────────────────────────────────

def test_the_publish_answer_names_the_lens_it_uploads(two_lenses, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes
    from src.services import huggingface_sae_service, jlens_artifact_service, probe_dataset_lifecycle
    from src.workers import jlens_progress

    default, variant = two_lenses
    service = routes._service()
    monkeypatch.setattr(service, "stored_report", lambda ref: {"results": []})
    monkeypatch.setattr(jlens_artifact_service, "JLensArtifactService", lambda *_a, **_k: service)
    monkeypatch.setattr(huggingface_sae_service, "resolve_hf_token", lambda token: "hf_x")
    monkeypatch.setattr(probe_dataset_lifecycle, "actor_of", lambda request: "tester")
    monkeypatch.setattr(routes, "gate_of", lambda request: SimpleNamespace(ticket=lambda: None))
    sent = []
    monkeypatch.setattr(routes, "_queue_without_leaking_token",
                        lambda task, **kw: sent.append(kw) or SimpleNamespace(id="t-pub"))
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: None)
    req = routes.PublishRequest(model_id="m_1", target_repo="org/repo", access_token="hf_x", lens_id=variant.slug)
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    answer = asyncio.run(routes.publish_artifact_endpoint(req, SimpleNamespace(), db))
    assert len(sent) == 1 and sent[0]["lens_id"] == variant.slug
    assert answer.lens_id == variant.slug


def test_the_comparison_poll_answers_a_kept_result_after_celery_forgot(data_dir, monkeypatch):
    from src.api.v1.endpoints import jlens as routes
    from src.core.celery_app import celery_app
    from src.services import task_results

    kept = {"model_id": "m_1", "layers": [{"layer": 0, "cosine": 0.5}], "mean": {"cosine": 0.5}}
    assert task_results.write("cmp-1", kept)
    monkeypatch.setattr(celery_app, "AsyncResult", lambda task_id: SimpleNamespace(state="PENDING", info=None))
    owned = _Db("tq_cmp-1")  # the comparison's own task_queue row (train 3 fix B)
    answer = asyncio.run(routes.lens_comparison_result("cmp-1", owned))
    assert answer.status == "SUCCESS" and answer.result == kept


def test_a_band_report_on_a_model_with_no_lens_names_none(two_lenses, monkeypatch):  # noqa: F811
    """The answer names the lens the report profiles through; a model with no lens profiles through none (the
    branch named the default slot's id though no lens exists there)."""
    from src.api.v1.endpoints import jlens as routes
    from tests.unit.test_jlens_mcp_gaps_readout_gate import _dispatch

    calls = _dispatch(monkeypatch, routes)
    db = _Db(SimpleNamespace(id="m_2", repo_id="org/no-lens-model", name="org/no-lens-model"))
    req = routes.BandReportRequest(model_id="m_2", prompts=["p"], control_seed=1, use_artifact=True)
    answer = asyncio.run(routes.compute_band_report(req, db))
    assert len(calls) == 1 and answer.lens_id is None


def test_write_never_raises_when_the_directory_cannot_be_resolved(monkeypatch):
    """The branch resolved the directory outside its guard: a stubbed `settings` turned twelve publish-worker
    successes into AttributeErrors. `write` must answer False and leave the task's success alone."""
    from src.services import task_results

    def boom():
        raise AttributeError("no data_dir")

    monkeypatch.setattr(task_results, "results_dir", boom)
    assert task_results.write("t-1", {"ok": True}) is False
