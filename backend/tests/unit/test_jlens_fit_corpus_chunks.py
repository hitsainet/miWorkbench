"""The standard J-lens fit recipe's corpus construction (`corpus_construction=chunks`, the default), its
`window_mean` stop rule, and the publisher's own stop rule for acquired lenses.

The chunk builder must reproduce the published prompt loader the standard recipe follows byte for byte (copied
below as a test oracle); a continuation must draw the chunks after those consumed; a resume must refuse a different
construction; and the route, the task and the MCP tool must carry it (payload and call count).
"""

from __future__ import annotations

import asyncio
import json

import pytest

from tests.unit.test_jlens_resumable_fit import PROMPTS
from tests.unit.test_jlens_resumable_fit_wiring import _DB, _route, _run, env  # noqa: F401 - fixture


def _reference_load_prompts(stream, text_field, n_prompts, max_chars, min_chars=200):
    """The published prompt loader (`load_prompts`) the standard recipe's chunks follow, its loop verbatim."""
    prompts = []
    buffer = ""
    for record in stream:
        text = str(record.get(text_field, "")).strip()
        if not text or text.startswith("="):
            continue
        buffer += " " + text
        while len(buffer) > max_chars:
            prompts.append(buffer[:max_chars].strip())
            buffer = buffer[max_chars:]
            if len(prompts) >= n_prompts:
                return prompts
    if buffer.strip() and len(buffer.strip()) >= min_chars and len(prompts) < n_prompts:
        prompts.append(buffer.strip())
    return prompts


def _fixture():
    """WikiText-shaped rows: headers, blank rows, short and long paragraphs that cross chunk boundaries."""
    rows = [{"text": ""}, {"text": " = Valkyria Chronicles III = \n"}, {"text": ""}]
    for i in range(40):
        rows.append({"text": f" Paragraph {i} " + ("lorem ipsum dolor sit amet , " * (i % 7 + 1)) + "\n"})
        if i % 5 == 0:
            rows.append({"text": f" = = Section {i} = = \n"})
        if i % 3 == 0:
            rows.append({"text": "   \n"})
    rows.append({"text": "x" * 250 + "\n"})  # the leftover buffer
    return rows


@pytest.mark.parametrize("n,max_chars", [(3, 120), (10, 300), (1000, 300), (1000, 97), (5, 50)])
def test_pack_chunks_reproduces_the_reference_byte_for_byte(n, max_chars):
    from src.services.jlens_fit_corpus import pack_chunks

    expected = _reference_load_prompts(iter(_fixture()), "text", n, max_chars)
    got = pack_chunks(iter(_fixture()), n_prompts=n, max_chars=max_chars)
    assert got == expected
    assert [p.encode() for p in got] == [p.encode() for p in expected]
    assert any(" Paragraph" in p.strip()[1:] for p in got)  # some chunk crosses a record boundary


def test_the_tail_is_kept_only_when_the_stream_ends_with_enough_characters():
    from src.services.jlens_fit_corpus import pack_chunks

    rows = _fixture()
    whole = pack_chunks(iter(rows), n_prompts=10_000, max_chars=300)
    assert whole == _reference_load_prompts(iter(rows), "text", 10_000, 300)
    assert whole[-1].endswith("x" * 50)
    short = rows[:-1] + [{"text": "tail"}]
    assert pack_chunks(iter(short), n_prompts=10_000, max_chars=300) == \
        _reference_load_prompts(iter(short), "text", 10_000, 300)


def test_another_text_field_is_read():
    from src.services.jlens_fit_corpus import pack_chunks

    rows = [{"body": r["text"]} for r in _fixture()]
    assert pack_chunks(iter(rows), n_prompts=8, max_chars=120, text_field="body") == \
        _reference_load_prompts(iter(_fixture()), "text", 8, 120)


@pytest.mark.parametrize("first,second", [(3, 4), (1, 9), (7, 1000)])
def test_a_continuation_draws_the_chunks_after_those_consumed(first, second):
    from src.services.jlens_fit_corpus import pack_chunks

    whole = pack_chunks(iter(_fixture()), n_prompts=first + second, max_chars=120)
    a = pack_chunks(iter(_fixture()), n_prompts=first, max_chars=120)
    b = pack_chunks(iter(_fixture()), n_prompts=second, max_chars=120, offset=first)
    assert a + b == whole and not set(a) & set(b)


def test_draw_hf_corpus_packs_and_names_the_construction():
    from src.services.jlens_fit_corpus import draw_hf_corpus

    source = {"construction": "chunks", "n_prompts": 4, "max_chars": 120, "offset": 2}
    prompts, name = draw_hf_corpus(source, load=lambda *a: iter(_fixture()))
    assert prompts == _reference_load_prompts(iter(_fixture()), "text", 6, 120)[2:]
    assert ":packed120chars:offset2:n4" in name
    records, rname = draw_hf_corpus({"construction": "records", "n_prompts": 2, "min_chars": 10},
                                    load=lambda *a: iter(_fixture()))
    default, _ = draw_hf_corpus({"n_prompts": 4, "max_chars": 120, "offset": 2}, load=lambda *a: iter(_fixture()))
    assert default == prompts  # chunks is the default construction
    assert "packed" not in rname and records != prompts[:2]
    with pytest.raises(ValueError):
        draw_hf_corpus({"construction": "nope"}, load=lambda *a: iter(_fixture()))


def test_the_fit_request_defaults_are_the_standard_recipe():
    from src.api.v1.endpoints.jlens import FitRequest

    request = FitRequest(model_id="m", max_chars=1500)
    packed = request.default_corpus_source()
    assert (packed["construction"], packed["max_chars"], packed["n_prompts"]) == ("chunks", 1500, 1000)
    assert (request.stop_rule, request.stop_window, request.target_layer) == ("window_mean", 10, "final")
    assert FitRequest(model_id="m", corpus_construction="records").default_corpus_source()["construction"] == "records"
    assert FitRequest(model_id="m", prompts=["p"] * 100).effective_construction() == "as_given"
    with pytest.raises(ValueError):
        FitRequest(model_id="m", corpus_construction="records", prompts=["p"] * 100)


def test_check_provenance_refuses_another_construction():
    from src.ml.jlens_fitter import FitStateMismatch
    from src.services.jlens_fit_state import check_provenance

    check_provenance({}, {"corpus_construction": "records"})  # a state from before the field drew records
    with pytest.raises(FitStateMismatch):
        check_provenance({"corpus_construction": "chunks"}, {"corpus_construction": "records"})
    with pytest.raises(FitStateMismatch):
        check_provenance({}, {"corpus_construction": "chunks"})
    check_provenance({"corpus_construction": "as_given"}, {"corpus_construction": "chunks"})


# ── wiring: route, task and MCP tool ─────────────────────────────────────────────────────────────────────────


def test_a_packed_part_resumes_after_its_chunks_and_records_the_construction(env, monkeypatch):  # noqa: F811
    _run(PROMPTS[:6], corpus="a", part_label="g0", corpus_construction="chunks")
    config = (env / next(p for p in env.iterdir() if p.name.endswith(".parts")).name / "g0" / "config.yaml")
    assert "corpus_construction: chunks" in config.read_text()
    jlens, queued = _route(monkeypatch, env)
    request = jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200)
    asyncio.run(jlens.fit(request, db=_DB()))
    assert len(queued) == 1
    sent = queued[0]
    assert sent["corpus_construction"] == "chunks"
    assert (sent["corpus_source"]["construction"], sent["corpus_source"]["offset"]) == ("chunks", 6)


def test_a_resume_with_another_construction_is_refused_before_queueing(env, monkeypatch):  # noqa: F811
    _run(PROMPTS[:6], corpus="a", part_label="g0", corpus_construction="chunks")
    jlens, queued = _route(monkeypatch, env)
    request = jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200, corpus_construction="records")
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(request, db=_DB()))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_fit_state_mismatch"
    assert queued == []


def test_the_worker_refuses_a_continuation_drawn_another_way(env):  # noqa: F811
    from src.ml.jlens_fitter import FitStateMismatch

    _run(PROMPTS[:6], corpus="a", part_label="g0", corpus_construction="chunks")
    with pytest.raises(FitStateMismatch):
        _run(PROMPTS[6:12], corpus="b", resume_from_part="g0", corpus_construction="records")


def test_the_parts_listing_names_the_construction(env, monkeypatch):  # noqa: F811
    from src.api.v1.endpoints import jlens

    _run(PROMPTS[:6], corpus="a", part_label="g0", corpus_construction="chunks")
    _route(monkeypatch, env)
    answer = asyncio.run(jlens.list_fit_parts(model_id="m_1", db=_DB()))
    assert answer.parts[0].corpus_construction == "chunks"


def test_the_task_forwards_the_construction_to_the_fit():
    import ast
    import inspect

    from src.workers import jlens_fit_tasks

    tree = ast.parse(inspect.getsource(jlens_fit_tasks.fit_jlens_artifact.run))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_fit_and_publish"]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert sent.get("corpus_construction") == "corpus_construction"


def test_the_mcp_tool_sends_the_construction(monkeypatch):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    monkeypatch.setenv("MISERVER_API_URL", "http://millm.test")
    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    tools = {t.name: t for t in asyncio.run(built.list_tools())}
    assert "corpus_construction" in json.dumps(tools["fit_jlens_artifact"].input_schema)

    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "dataset_id": "ds_1",
                                                     "corpus_construction": "records", "corpus_offset": 40}))
    assert client.post.await_count == 1
    body = client.post.await_args.kwargs["json_body"]
    assert (body["corpus_construction"], body["dataset_id"]) == ("records", "ds_1")
    assert "corpus_offset" not in body  # an offset counts dataset chunks only
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "dataset_id": "ds_1", "corpus_offset": 40}))
    assert client.post.await_args.kwargs["json_body"]["corpus_offset"] == 40
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1"}))
    assert "corpus_construction" not in client.post.await_args.kwargs["json_body"]


# ── acquired lenses: the publisher's own window-mean stop rule ─────────────────────────────────────────────────────

LLAMA = {"fit": {"stop_at_delta": 0.002, "stop_window": 10, "min_prompts": 100},
         "results": {"final_mean_rel_change": 0.00200132}}


def _csv(values, start=100):
    rows = ["n_done,identity_distance,mean_rel_change"]
    rows += [f"{start + i},0.5,{v}" for i, v in enumerate(values)]
    return "\n".join(rows) + "\n"


def test_the_window_mean_decides_when_the_trace_ships():
    from src.services.jlens_acquire_service import config_yaml_for_acquired, derive_convergence

    trace = _csv([0.01, 0.009] + [0.00198] * 9 + [0.00200132])  # last-10 mean ~0.00199 < 0.002
    assert derive_convergence(LLAMA, trace) == (True, "window_mean_csv")
    assert derive_convergence(LLAMA, None) == (False, "final_step")  # the one step says not converged
    assert derive_convergence(LLAMA, _csv([0.003] * 12)) == (False, "window_mean_csv")
    # too short a trace, or one that ends before min_prompts, falls back to the final step
    assert derive_convergence(LLAMA, _csv([0.001] * 5))[1] == "final_step"
    assert derive_convergence(LLAMA, _csv([0.001] * 12, start=1))[1] == "final_step"
    assert derive_convergence({}, trace) == (None, None)


def test_the_acquired_recipe_records_the_basis():
    from src.services.jlens_acquire_service import config_yaml_for_acquired, inspect_layers
    from tests.unit.test_jlens_acquire_provenance import D_MODEL, N_LAYERS, _payload

    verdict = inspect_layers(_payload(), n_layers=N_LAYERS, d_model=D_MODEL)
    trace = _csv([0.00198] * 9 + [0.00200132])
    text = config_yaml_for_acquired(repo_id="org/m", layers=verdict, n_vocab=256, n_layers=N_LAYERS, dtype="fp16",
                                    upstream_config=LLAMA, convergence_csv=trace)
    assert "converged: true\nconverged_basis: window_mean_csv\n" in text
    text = config_yaml_for_acquired(repo_id="org/m", layers=verdict, n_vocab=256, n_layers=N_LAYERS, dtype="fp16",
                                    upstream_config=LLAMA)
    assert "converged: false\nconverged_basis: final_step\n" in text


def test_the_acquire_worker_passes_the_trace_to_the_recipe():
    import ast
    import inspect

    from src.workers import jlens_acquire_tasks

    tree = ast.parse(inspect.getsource(jlens_acquire_tasks))
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "config_yaml_for_acquired"]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert "convergence_file.read_text" in sent.get("convergence_csv", "")


# ── the standard stop rule: the mean of the last W per-prompt changes ────────────────────────────────────────


def test_window_mean_stops_on_the_mean_of_the_last_w_per_prompt_changes():
    """The fitter's `window_mean` must agree with a direct computation over its own per-prompt trace."""
    from src.ml import jlens_fitter
    from tests.unit.test_jlens_resumable_fit import MODEL, _Structure, _Tok

    fitter = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="penultimate",
                                         skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=2,
                                         stop_window=3, convergence_delta=10.0)
    assert fitter.stop_rule == "window_mean"
    result = fitter.fit(PROMPTS[:12], layers=[0, 1])
    deltas = result.deltas
    # one change per prompt after the first; the stop fires at the first prompt >= min_prompts whose window mean of
    # the last 3 is under the threshold (10.0: as soon as 3 changes exist)
    assert len(deltas) == 3 and result.prompts_seen == 4 and result.converged
    assert result.final_running_mean_change == pytest.approx(sum(deltas) / 3)
    strict = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="penultimate",
                                         skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=2,
                                         stop_window=3, convergence_delta=1e-12).fit(PROMPTS[:12], layers=[0, 1])
    assert not strict.converged and strict.prompts_seen == 12 and len(strict.deltas) == 11


def test_per_prompt_change_is_relative_to_the_new_mean():
    import torch

    from src.ml.jlens_fitter import per_prompt_change

    # the reference's mean_rel_change divides by the NEW mean: ||1.5 - 1|| / ||1.5|| = 1/3 (was 0.5, the old mean)
    prev, cur = {0: torch.ones(2, 2)}, {0: torch.ones(2, 2) * 1.5}
    assert per_prompt_change(prev, cur) == pytest.approx(1 / 3)


def test_automatic_layer_groups_run_fixed_count(monkeypatch):
    """A stop rule read over one group's layers would stop groups at different counts; every group runs fixed_count."""
    import ast
    import inspect

    from src.api.v1.endpoints import jlens

    tree = ast.parse(inspect.getsource(jlens._dispatch_groups))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and any(k.arg == "auto_group" for k in n.keywords)]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    assert sent["stop_rule"] == "'fixed_count'"


# ── review 2026-12-14: the window survives a resume; a continuation inherits its part's recipe ─────────────────


@pytest.mark.parametrize("split", [2, 5, 10])
def test_window_mean_continues_identically_through_a_saved_state(tmp_path, split):
    """N then M resumed equals N+M in one pass under `window_mean`: the per-prompt deltas (and so the window) are
    saved with the state, and the first resumed prompt's change is measured against the saved mean."""
    import torch  # noqa: F401

    from src.services import jlens_fit_state as fs
    from tests.unit.test_jlens_resumable_fit import _assert_same, _fitter

    kw = dict(stop_rule="window_mean", stop_window=3, convergence_delta=1e-12)
    whole = _fitter(**kw).fit(PROMPTS, layers=[0, 1])
    first = _fitter(**kw).fit(PROMPTS[:split], layers=[0, 1])
    fs.save_state(tmp_path / "s.pt", first.state, {})
    state, _ = fs.load_state(tmp_path / "s.pt")
    resumed = _fitter(**kw).fit(PROMPTS[split:], layers=[0, 1], state=state)
    _assert_same(whole, resumed)
    assert len(resumed.deltas) == len(PROMPTS) - 1


def test_window_mean_stops_at_the_same_prompt_after_a_resume(tmp_path):
    from src.services import jlens_fit_state as fs
    from tests.unit.test_jlens_resumable_fit import _fitter

    probe = _fitter(stop_rule="window_mean", stop_window=3, convergence_delta=1e-12).fit(PROMPTS, layers=[0, 1])
    # a threshold between the window means, so the one-pass fit stops part-way, after the resume point
    means = [sum(probe.deltas[i - 3:i]) / 3 for i in range(3, len(probe.deltas) + 1)]
    delta = sorted(means)[len(means) // 2] * 1.0001
    kw = dict(stop_rule="window_mean", stop_window=3, convergence_delta=delta)
    whole = _fitter(**kw).fit(PROMPTS, layers=[0, 1])
    assert whole.converged and 4 < whole.prompts_seen < len(PROMPTS)
    first = _fitter(stop_rule="window_mean", stop_window=3, convergence_delta=delta).fit(PROMPTS[:3], layers=[0, 1])
    fs.save_state(tmp_path / "s.pt", first.state, {})
    state, _ = fs.load_state(tmp_path / "s.pt")
    resumed = _fitter(**kw).fit(PROMPTS[3:], layers=[0, 1], state=state)
    assert (resumed.prompts_seen, resumed.deltas) == (whole.prompts_seen, whole.deltas)


def test_a_continuation_inherits_the_parts_stop_rule_and_construction(env, monkeypatch):  # noqa: F811
    """A group part (fixed_count) or a part from before the new defaults, continued with the defaults (as the UI's
    Continue button and a bare MCP resume do), takes the part's recipe instead of being refused by the worker."""
    _run(PROMPTS[:6], corpus="a", part_label="g0", corpus_construction="records")  # _run fits fixed_count
    jlens, queued = _route(monkeypatch, env)
    asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200), db=_DB()))
    assert len(queued) == 1
    sent = queued[0]
    assert (sent["stop_rule"], sent["stop_window"]) == ("fixed_count", 10)
    assert sent["corpus_construction"] == "records" and sent["corpus_source"]["construction"] == "records"
    assert sent["corpus_source"]["offset"] == 6


def test_a_continuation_naming_another_stop_rule_is_refused_before_queueing(env, monkeypatch):  # noqa: F811
    _run(PROMPTS[:6], corpus="a", part_label="g0", corpus_construction="chunks")
    jlens, queued = _route(monkeypatch, env)
    request = jlens.FitRequest(model_id="m_1", resume_from_part="g0", n_prompts=200, stop_rule="window_mean")
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.fit(request, db=_DB()))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "jlens_fit_state_mismatch"
    assert "stop_rule" in json.dumps(exc.value.detail)
    assert queued == []



def test_the_mcp_tool_leaves_the_stop_rule_to_the_part_on_a_resume():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "resume_from_part": "g0"}))
    body = client.post.await_args.kwargs["json_body"]
    assert "stop_rule" not in body and "stop_window" not in body
    asyncio.run(mcp.call_tool("fit_jlens_artifact", {"model_id": "m_1", "stop_rule": "fixed_count", "stop_window": 3}))
    body = client.post.await_args.kwargs["json_body"]
    assert (body["stop_rule"], body["stop_window"]) == ("fixed_count", 3)
    assert client.post.await_count == 2


def test_min_chars_is_refused_with_chunks_not_silently_ignored():
    from src.api.v1.endpoints.jlens import FitRequest

    with pytest.raises(ValueError, match="min_chars does not apply"):
        FitRequest(model_id="m", min_chars=300)
    with pytest.raises(ValueError, match="min_chars does not apply"):
        FitRequest(model_id="m", dataset_id="ds", min_chars=300)
    FitRequest(model_id="m", min_chars=300, corpus_construction="records")
    FitRequest(model_id="m", min_chars=600)
    FitRequest(model_id="m", prompts=["p"] * 100, min_chars=300)


def test_window_mean_never_stops_before_min_prompts():
    from src.ml import jlens_fitter
    from tests.unit.test_jlens_resumable_fit import MODEL, _Structure, _Tok

    result = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="penultimate",
                                         skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=9,
                                         stop_window=3, convergence_delta=10.0).fit(PROMPTS[:12], layers=[0, 1])
    assert result.converged and result.prompts_seen == 9
