"""ENH-016 B4 Part B wiring: the task keeps a part's state and continues it; the route, the MCP tool and the parts
listing reach it. Payload and call count asserted; the task test runs the REAL fitter, part store and merge checks.
"""

from __future__ import annotations

import asyncio
import json
import types

import pytest
import torch

from tests.support.jlens_gate_fixtures import hub_identity
from tests.unit.test_jlens_resumable_fit import MODEL, PROMPTS, _Structure, _Tok

REPO = "org/tiny"


@pytest.fixture
def env(tmp_path, monkeypatch):
    from src.workers import jlens_fit_tasks

    monkeypatch.setattr(type(jlens_fit_tasks.settings), "jlens_artifacts_dir", property(lambda self: tmp_path))
    for name in ("mark_running", "update_row"):
        monkeypatch.setattr(jlens_fit_tasks.jlens_progress, name, lambda *a, **k: True)
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "cancel_checker", lambda *a, **k: (lambda: False))
    # The fixed recipe of these tests (the toy needs short positions); everything else is the real path.
    from src.ml import jlens_fitter

    real = jlens_fitter.JacobianFitter

    def fitter(*a, **k):
        k.update(skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=2)
        return real(*a, **k)

    monkeypatch.setattr(jlens_fitter, "JacobianFitter", fitter)
    return tmp_path


def _loaded():
    return types.SimpleNamespace(model=MODEL, tokenizer=_Tok(), structure=_Structure(MODEL), d_model=5, n_vocab=200,
                                 n_layers=4, name=REPO)


def _run(prompts, *, corpus, **kw):
    from src.workers import jlens_fit_tasks

    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t"), update_state=lambda **k: None)
    return jlens_fit_tasks._fit_and_publish(
        task, loaded=_loaded(), model_id="m", repo_id=REPO, prompts=prompts, layers=[0, 1], freeze_qk=False,
        corpus_name=corpus, semantic_probe=None, allow_coverage_loss=False, allow_quality_regression=False,
        freeze_norms=False, target_layer="penultimate", convergence_delta=None, identity=hub_identity(),
        stop_rule="fixed_count", **kw)


def _lens(tmp, label):
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_merge import _payload, part_ref

    service = JLensArtifactService(tmp)
    return _payload(service, part_ref(service, REPO, label))


def test_a_part_keeps_its_state_and_a_continuation_equals_one_run(env):
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_merge import list_parts

    _run(PROMPTS, corpus="all", part_label="whole")
    first = _run(PROMPTS[:11], corpus="seg1", part_label="g0")
    assert first["prompts_seen"] == 11
    listed = {p.label: p for p in list_parts(JLensArtifactService(env), REPO)}
    assert listed["g0"].resumable and listed["g0"].prompts_total == 11 and listed["g0"].state_bytes > 0

    out = _run(PROMPTS[11:], corpus="seg2", resume_from_part="g0")
    assert (out["part_label"], out["prompts_seen"], out["prompts_this_run"], out["resumed_from_part"]) == (
        "g0", 24, 13, "g0")
    whole, cont = _lens(env, "whole"), _lens(env, "g0")
    for layer in whole:
        assert torch.equal(whole[layer], cont[layer])
    text = next(env.glob("*.parts")).joinpath("g0", "config.yaml").read_text()
    chain = json.loads(next(l for l in text.splitlines() if l.startswith("corpus_chain: "))[len("corpus_chain: "):])
    assert [s["corpus_name"] for s in chain] == ["seg1", "seg2"] and "corpus: seg1 + seg2" in text
    assert "delta_trajectory: " in text
    assert not list(next(env.glob("*.parts")).glob(".checkpoint-*"))  # removed once the part is kept


def test_a_continuation_reusing_a_prompt_is_refused(env):
    from src.ml.jlens_fitter import ReusedPrompt

    _run(PROMPTS[:6], corpus="a", part_label="g0")
    with pytest.raises(ReusedPrompt):
        _run(PROMPTS[5:10], corpus="b", resume_from_part="g0")


def test_a_continuation_on_other_weights_is_refused_naming_the_field(env, monkeypatch):
    from src.ml.jlens_fitter import FitStateMismatch
    from src.workers import jlens_fit_tasks

    _run(PROMPTS[:6], corpus="a", part_label="g0")
    monkeypatch.setattr(jlens_fit_tasks, "fit_library_versions", lambda: {"torch": "0.0"})
    with pytest.raises(FitStateMismatch) as err:
        _run(PROMPTS[6:10], corpus="b", resume_from_part="g0")
    assert err.value.field == "library_versions"


def test_a_killed_part_fit_recovers_from_its_checkpoint_on_rerun(env, monkeypatch):
    from src.services.jlens_fit_state import read_summary
    from src.workers import jlens_fit_tasks

    _run(PROMPTS, corpus="c", part_label="whole")
    calls = {"n": 0}

    def dies(*a, **k):
        calls["n"] += 1
        if calls["n"] == 10:
            raise RuntimeError("worker killed")
        return True

    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "update_row", dies)
    with pytest.raises(RuntimeError):
        _run(PROMPTS, corpus="c", part_label="g0", checkpoint_every=4)
    ckpt = next(env.glob("*.parts")) / ".checkpoint-g0.pt"
    assert read_summary(ckpt)["prompts_total"] == 8
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "update_row", lambda *a, **k: True)
    out = _run(PROMPTS, corpus="c", part_label="g0", checkpoint_every=4)
    assert out["recovered_from_checkpoint"] is True and out["prompts_seen"] == 24
    whole, rec = _lens(env, "whole"), _lens(env, "g0")
    for layer in whole:
        assert torch.equal(whole[layer], rec[layer])


def test_merge_compares_chains_naming_the_segment(env):
    from src.services.jlens_merge import MergeMismatch, _check_chains

    a = {"corpus_chain": json.dumps([{"corpus_name": "s1"}, {"corpus_name": "s2"}])}
    b = {"corpus_chain": json.dumps([{"corpus_name": "s1"}, {"corpus_name": "s2"}])}
    c = {"corpus_chain": json.dumps([{"corpus_name": "s1"}, {"corpus_name": "other"}])}
    _check_chains([("g0", a, {}), ("g1", b, {})])
    with pytest.raises(MergeMismatch) as err:
        _check_chains([("g0", a, {}), ("g1", c, {})])
    assert err.value.field == "corpus_chain[1]"


# ── the route ───────────────────────────────────────────────────────────────────────────────────────────────


class _DB:
    async def execute(self, *a, **k):
        return types.SimpleNamespace(scalar_one_or_none=lambda: types.SimpleNamespace(id="m_1", repo_id=REPO))


def _route(monkeypatch, tmp_path):
    from src.api.v1.endpoints import jlens
    from src.services.jlens_artifact_service import JLensArtifactService

    queued = []
    monkeypatch.setattr(jlens, "gpu_delay", lambda task: (lambda **k: queued.append(k) or types.SimpleNamespace(id="t")))
    monkeypatch.setattr(jlens, "resolve_gpu_request", lambda *a, **k: "auto")
    monkeypatch.setattr(jlens, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: None)
    return jlens, queued


def test_the_route_forwards_resume_and_continues_the_default_stream(env, monkeypatch):
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    jlens, queued = _route(monkeypatch, env)
    request = jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200, max_prompts=200,
                               checkpoint_every=25)
    asyncio.run(jlens.fit(request, db=_DB()))
    assert len(queued) == 1
    sent = queued[0]
    assert (sent["resume_from_part"], sent["checkpoint_every"], sent["layers"]) == ("g0", 25, [0, 1])
    assert sent["corpus_source"]["offset"] == 6  # after the records the part consumed


def test_the_route_refuses_a_part_without_state_before_queueing(env, monkeypatch):
    jlens, queued = _route(monkeypatch, env)
    request = jlens.FitRequest(model_id="m_1", resume_from_part="g9", prompts=["p"] * 100)
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(request, db=_DB()))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_part_not_resumable"
    assert queued == []


def test_the_task_forwards_resume_to_the_fit():
    """The Celery task hands resume_from_part and checkpoint_every to `_fit_and_publish` (the call, by AST)."""
    import ast
    import inspect

    from src.workers import jlens_fit_tasks

    tree = ast.parse(inspect.getsource(jlens_fit_tasks.fit_jlens_artifact.run))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_fit_and_publish"]
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert (sent.get("resume_from_part"), sent.get("checkpoint_every")) == ("resume_from_part", "checkpoint_every")


# ── the MCP tool, in the live registry ───────────────────────────────────────────────────────────────────────


def test_the_mcp_tool_sends_resume_in_one_request(monkeypatch):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    tools = {t.name: t for t in asyncio.run(built.list_tools())}
    assert "resume_from_part" in json.dumps(tools["fit_jlens_artifact"].input_schema)

    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "resume_from_part": "g0",
                                                     "max_prompts": 200, "checkpoint_every": 25}))
    assert client.post.await_count == 1
    body = client.post.await_args.kwargs["json_body"]
    assert (body["resume_from_part"], body["max_prompts"], body["checkpoint_every"]) == ("g0", 200, 25)
    assert "corpus_offset" not in body  # the route continues the stream


def test_the_parts_listing_carries_the_state_fields(env, monkeypatch):
    from src.api.v1.endpoints import jlens

    _run(PROMPTS[:6], corpus="a", part_label="g0")
    _, _ = _route(monkeypatch, env)
    route = getattr(jlens, "list_fit_parts", None) or next(
        getattr(jlens, n) for n in dir(jlens) if n.startswith("list") and "part" in n)
    answer = asyncio.run(route(model_id="m_1", db=_DB()))
    part = answer.parts[0]
    assert (part.resumable, part.prompts_total) == (True, 6) and part.state_bytes > 0


def test_a_continued_parts_heartbeat_counts_against_the_cumulative_target(env):
    """The live counter pairs `prompts_seen` (every prompt of the part, earlier runs included) with `total_prompts`.
    A 6-prompt part continued by 5 must read x/11, never x/5: "461/300" was shown live on 2026-12-15."""
    from src.workers import jlens_fit_tasks

    _run(PROMPTS[:6], corpus="a", part_label="g0")
    beats = []
    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t"),
                                 update_state=lambda **k: beats.append(k.get("meta") or {}))
    jlens_fit_tasks._fit_and_publish(
        task, loaded=_loaded(), model_id="m", repo_id=REPO, prompts=PROMPTS[6:], layers=[0, 1], freeze_qk=False,
        corpus_name="b", semantic_probe=None, allow_coverage_loss=False, allow_quality_regression=False,
        freeze_norms=False, target_layer="penultimate", convergence_delta=None, identity=hub_identity(),
        stop_rule="fixed_count", resume_from_part="g0", max_prompts=5)
    fitting = [b for b in beats if b.get("stage") == "fitting" and "total_prompts" in b]
    assert fitting, "no fitting heartbeat carried total_prompts"
    assert {b["total_prompts"] for b in fitting} == {11}
    assert fitting[-1]["prompts_seen"] == 11 and fitting[-1]["prompts_this_run"] == 5
