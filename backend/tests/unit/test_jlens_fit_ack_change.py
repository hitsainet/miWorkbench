"""An ACKNOWLEDGED continuation across a fitter code change (2026-12-15).

A change to the fitter's own source changes `fitter_code`, and a saved part fitted before it was unresumable (the
500-prompt Llama part `pc-step`). `acknowledge_fitter_change` admits that one field and nothing else, and the part
records both digests in order with the prompts each produced (`fitter_code_chain`). The task tests run the REAL
fitter, part store and merge; the route and MCP tests assert payload and call count.
"""

from __future__ import annotations

import asyncio
import json
import types

import pytest

from tests.support.jlens_gate_fixtures import hub_identity
from tests.unit.test_jlens_resumable_fit import PROMPTS
from tests.unit.test_jlens_resumable_fit_wiring import _DB, REPO, _loaded, _route, env  # noqa: F401

OLD, NEW, NEWER = "a" * 64, "b" * 64, "c" * 64


def _digest(monkeypatch, value):
    from src.services import jlens_fit_state

    monkeypatch.setattr(jlens_fit_state, "fitter_code_digest", lambda: value)


def _run(prompts, *, corpus, layers=(0, 1), **kw):
    from src.workers import jlens_fit_tasks

    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t"), update_state=lambda **k: None)
    return jlens_fit_tasks._fit_and_publish(
        task, loaded=_loaded(), model_id="m", repo_id=REPO, prompts=prompts, layers=list(layers), freeze_qk=False,
        corpus_name=corpus, semantic_probe=None, allow_coverage_loss=False, allow_quality_regression=False,
        freeze_norms=False, target_layer="penultimate", convergence_delta=None, identity=hub_identity(),
        stop_rule="fixed_count", **kw)


def _part(tmp, label):
    from src.services.jlens_fit_state import STATE_FILE, read_summary

    directory = next(tmp.glob("*.parts")) / label
    config = (directory / "config.yaml").read_text()
    line = next((x for x in config.splitlines() if x.startswith("fitter_code_chain: ")), None)
    return (read_summary(directory / STATE_FILE)["provenance"], config,
            json.loads(line[len("fitter_code_chain: "):]) if line else None)


def test_a_fitter_change_is_refused_without_the_flag_naming_fitter_code_and_the_flag(env, monkeypatch):
    from src.ml.jlens_fitter import FitStateMismatch

    _digest(monkeypatch, OLD)
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    _digest(monkeypatch, NEW)
    with pytest.raises(FitStateMismatch) as err:
        _run(PROMPTS[6:10], corpus="b", resume_from_part="g0")
    assert err.value.field == "fitter_code"
    assert "acknowledge_fitter_change" in str(err.value) and "fitter_code_chain" in str(err.value)
    provenance, _, chain = _part(env, "g0")  # the part is untouched
    assert provenance["fitter_code"] == OLD and chain is None


def test_with_the_flag_the_part_continues_and_records_both_digests_in_order(env, monkeypatch):
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_merge import list_parts

    _digest(monkeypatch, OLD)
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    assert not list_parts(JLensArtifactService(env), REPO)[0].spans_fitter_versions
    _digest(monkeypatch, NEW)
    out = _run(PROMPTS[6:10], corpus="b", resume_from_part="g0", acknowledge_fitter_change=True)
    assert out["prompts_seen"] == 10
    want = [{"fitter_code": OLD, "prompts": 6}, {"fitter_code": NEW, "prompts": 4}]
    provenance, config, chain = _part(env, "g0")
    assert provenance["fitter_code"] == NEW and provenance["fitter_code_chain"] == want and chain == want
    assert f"fitter_code: {NEW}" in config
    listed = list_parts(JLensArtifactService(env), REPO)[0]
    assert listed.spans_fitter_versions is True and listed.fitter_code_chain == want

    # A further step under the same new fitter needs no flag and extends the last entry.
    _run(PROMPTS[10:14], corpus="c", resume_from_part="g0")
    assert _part(env, "g0")[2] == [{"fitter_code": OLD, "prompts": 6}, {"fitter_code": NEW, "prompts": 8}]
    # A third fitter appends.
    _digest(monkeypatch, NEWER)
    _run(PROMPTS[14:16], corpus="d", resume_from_part="g0", acknowledge_fitter_change=True)
    assert [(e["fitter_code"], e["prompts"]) for e in _part(env, "g0")[2]] == [(OLD, 6), (NEW, 8), (NEWER, 2)]


def test_the_flag_admits_fitter_code_only(env, monkeypatch):
    from src.ml.jlens_fitter import FitStateMismatch
    from src.services.jlens_fit_state import check_provenance
    from src.workers import jlens_fit_tasks

    _digest(monkeypatch, OLD)
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    _digest(monkeypatch, NEW)
    monkeypatch.setattr(jlens_fit_tasks, "fit_library_versions", lambda: {"torch": "0.0"})
    with pytest.raises(FitStateMismatch) as err:
        _run(PROMPTS[6:10], corpus="b", resume_from_part="g0", acknowledge_fitter_change=True)
    assert err.value.field == "library_versions"
    base = {"weights_identity": "w", "dtype": "bf16", "library_versions": "{}", "fitter_code": OLD,
            "corpus_construction": "chunks"}
    for key, other in (("weights_identity", "w2"), ("dtype", "fp16"), ("corpus_construction", "records")):
        with pytest.raises(FitStateMismatch) as err:
            check_provenance(base, {**base, key: other, "fitter_code": NEW}, acknowledge_fitter_change=True)
        assert err.value.field == key
    check_provenance(base, {**base, "fitter_code": NEW}, acknowledge_fitter_change=True)


def test_merge_carries_a_shared_chain_and_refuses_a_chain_against_a_single_digest(env, monkeypatch):
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_merge import MergeMismatch, _check_fitter_code, merge_parts

    _digest(monkeypatch, OLD)
    _run(PROMPTS[:6], corpus="a", part_label="g0", layers=(0,))
    _run(PROMPTS[:6], corpus="a", part_label="g1", layers=(1,))
    _digest(monkeypatch, NEW)
    for label, layers in (("g0", (0,)), ("g1", (1,))):
        _run(PROMPTS[6:10], corpus="b", resume_from_part=label, layers=layers, acknowledge_fitter_change=True)
    outcome = merge_parts(JLensArtifactService(env), REPO, ["g0", "g1"], variant="merge-x")
    merged = outcome.ref.config_path.read_text()
    assert f'fitter_code_chain: {json.dumps([{"fitter_code": OLD, "prompts": 6}, {"fitter_code": NEW, "prompts": 4}])}' \
        in merged

    chain = json.dumps([{"fitter_code": OLD, "prompts": 6}, {"fitter_code": NEW, "prompts": 4}])
    with pytest.raises(MergeMismatch) as err:
        _check_fitter_code([("g0", {"fitter_code": NEW, "fitter_code_chain": chain}, {}),
                            ("g2", {"fitter_code": NEW}, {})])
    assert err.value.field == "fitter_code_chain"


# ── the route, the task and the MCP tool ───────────────────────────────────────────────────────────────────────


def test_the_route_refuses_before_queueing_and_names_the_flag(env, monkeypatch):
    _digest(monkeypatch, OLD)
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    _digest(monkeypatch, NEW)
    jlens, queued = _route(monkeypatch, env)
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200), db=_DB()))
    detail = exc.value.detail
    assert exc.value.status_code == 409 and detail["code"] == "jlens_fit_state_mismatch"
    assert detail["field"] == "fitter_code" if "field" in detail else detail["facts"]["field"] == "fitter_code"
    assert "acknowledge_fitter_change" in detail["message"]
    assert detail["next"][0]["arguments"] == {"model_id": "m_1", "resume_from_part": "g0",
                                              "acknowledge_fitter_change": True}
    assert queued == []


def test_the_route_forwards_the_flag_once(env, monkeypatch):
    _digest(monkeypatch, OLD)
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    _digest(monkeypatch, NEW)
    jlens, queued = _route(monkeypatch, env)
    asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200,
                                           acknowledge_fitter_change=True), db=_DB()))
    assert len(queued) == 1
    assert (queued[0]["resume_from_part"], queued[0]["acknowledge_fitter_change"]) == ("g0", True)


def test_the_flag_needs_a_continuation():
    from pydantic import ValidationError

    from src.api.v1.endpoints import jlens

    with pytest.raises(ValidationError):
        jlens.FitRequest(model_id="m_1", acknowledge_fitter_change=True)


def test_the_task_forwards_the_flag_to_the_fit():
    import ast
    import inspect

    from src.workers import jlens_fit_tasks

    tree = ast.parse(inspect.getsource(jlens_fit_tasks.fit_jlens_artifact.run))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_fit_and_publish"]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert sent.get("acknowledge_fitter_change") == "acknowledge_fitter_change"


def test_the_mcp_tool_sends_the_flag_in_one_request(monkeypatch):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    tools = {t.name: t for t in asyncio.run(built.list_tools())}
    assert "acknowledge_fitter_change" in tools["fit_jlens_artifact"].input_schema["properties"]

    for flag, want in ((True, True), (False, None)):
        mcp = MCPServer("test")
        client, _ = recorded_workbench()
        jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
        asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "resume_from_part": "pc-step",
                                                         "acknowledge_fitter_change": flag}))
        assert client.post.await_count == 1
        assert client.post.await_args.kwargs["json_body"].get("acknowledge_fitter_change") == want
