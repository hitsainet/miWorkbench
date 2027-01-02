"""ENH-016 053 FR-8 (D25), RE-SCOPED against miServer B2 (`49299e99`): the consumer checks CROSS_IMPLEMENTATION and
ROUND_TRIP now have production callers. Replaces `test_jlens_deferrable_checks_are_unwired_on_purpose.py`, as that
file's header asked ("WHEN A CONSUMER EXISTS, replace this file with the reachability assertions").

miServer validates a lens at mount itself (pass@10 ACCEPTANCE, its own ROUND_TRIP); what remains here is our reader
against theirs. The checks stay DEFERRABLE: a lens never needs miServer to publish. Controls in
0xcc/reviews/053_implementation_controls_2026-12-12.md.
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import json
import os
import subprocess
import sys
import types

import httpx
import pytest

from src.services import jlens_consumer_checks as checks
from src.services import miserver_jlens_readout as miserver
from src.services import miserver_read
from src.services.jlens_validation import DEFERRABLE, CheckClass

LENS = {"id": "jl_0123456789ab", "mounted": True, "lens_sha256": "f" * 64,
        "validation": {"ACCEPTANCE": {"status": "pass"}, "ROUND_TRIP": {"status": "pass"}}}


def _wire(types_tokens, layers=(3, 4), key="positions"):
    """A readout in the shared wire format: one position, `types_tokens[type][i]` the tokens at layers[i]."""
    return {"meta": {"layers_by_type": {t: list(layers) for t in types_tokens}},
            key: [{"results": [{"type": t, "top_tokens": toks} for t, toks in types_tokens.items()]}]}


OURS = _wire({"JACOBIAN_LENS": [["a", "b"], ["c", "d"]], "LOGIT_LENS": [["e"], ["f"]]}, key="tokens")
THEIRS_SAME = _wire({"jacobian": [["a", "b"], ["c", "d"]], "logit": [["e"], ["f"]]})
THEIRS_DIFFERENT = _wire({"jacobian": [["a", "b"], ["c", "X"]], "logit": [["e"], ["f"]]})


@pytest.fixture
def stub_miserver(monkeypatch):
    calls = []

    def readout(lens_id, text, *, layers=None, top_n=8, types=("jacobian", "logit")):
        calls.append({"lens_id": lens_id, "text": text, "layers": layers, "types": tuple(types)})
        return THEIRS_SAME

    monkeypatch.setattr(miserver, "readout", readout)
    monkeypatch.setattr(miserver, "version", lambda: "1.41.0")
    return calls


def _spy(monkeypatch, name):
    real = getattr(checks, name)
    seen = []
    monkeypatch.setattr(checks, name, lambda *a, **k: seen.append((a, k)) or real(*a, **k))
    return seen


def test_both_classes_called_once_each_with_the_case_payload(monkeypatch, stub_miserver):
    cross = _spy(monkeypatch, "check_cross_implementation")
    trip = _spy(monkeypatch, "check_round_trip")
    ours_calls = []
    out = checks.run(lens=LENS, prompts=["case one"], layers=[3, 4],
                     local_readout=lambda text: ours_calls.append(text) or OURS)
    assert ours_calls == ["case one"]
    assert stub_miserver == [{"lens_id": LENS["id"], "text": "case one", "layers": [3, 4],
                              "types": ("jacobian", "logit")}]
    # One comparison per (type, layer), each with OUR tokens and THEIRS for the same layer.
    assert [(a[0], a[1]) for a, _k in cross] == [(["a", "b"], ["a", "b"]), (["c", "d"], ["c", "d"]),
                                                 (["e"], ["e"]), (["f"], ["f"])]
    assert len(trip) == 1 and trip[0][0][0] == ["a", "b", "c", "d", "e", "f"]
    assert out["results"] == {"cross_implementation": "pass", "round_trip": "pass"}
    assert out["miserver_version"] == "1.41.0" and out["miserver_validation"]["ACCEPTANCE"] == {"status": "pass"}


def test_disagreeing_stub_fails_cross_implementation(monkeypatch):
    monkeypatch.setattr(miserver, "readout", lambda *a, **k: THEIRS_DIFFERENT)
    monkeypatch.setattr(miserver, "version", lambda: None)
    out = checks.run(lens=LENS, prompts=["case"], layers=[3, 4], local_readout=lambda t: OURS)
    assert out["results"]["cross_implementation"] == "fail", "a mismatch must FAIL, never PASS"
    assert "1 of 4" in out["details"]["cross_implementation"]


def test_a_consumer_failing_mid_run_is_not_run_never_pass(monkeypatch):
    monkeypatch.setattr(miserver, "readout", lambda *a, **k: miserver_read.Unknown("gone"))
    out = checks.run(lens=LENS, prompts=["case"], layers=[3], local_readout=lambda t: OURS)
    assert out["status"] == "not_run" and out["results"]["cross_implementation"] == "deferred"


@pytest.mark.parametrize("found, next_tool", [
    (miserver_read.NotConfigured("not connected"), "miserver_status"),
    (miserver_read.Unknown("unreachable"), "miserver_status"),
    (None, "miserver_import_jlens_lens"),
    ({**LENS, "mounted": False}, "miserver_mount_jlens_lens"),
])
def test_miserver_absent_reads_not_run_and_stays_deferred(monkeypatch, tmp_path, found, next_tool):
    monkeypatch.setattr(miserver, "find_lens", lambda sha: found)
    answer = checks.locate("f" * 64)
    assert answer["status"] == "not_run" and answer["next"][0]["tool"] == next_tool
    stored = {"sha256": "f" * 64, "results": [{"check": "round_trip", "status": "deferred", "detail": "d"}]}
    (tmp_path / "validation.json").write_text(json.dumps(stored))
    checks.record(tmp_path, "f" * 64, answer)
    assert json.loads((tmp_path / "validation.json").read_text()) == stored, "a not_run rewrote validation.json"


def test_a_run_rewrites_the_two_classes_bound_to_the_digest(tmp_path):
    results = [{"check": c.value, "status": "pass" if c not in DEFERRABLE else "deferred", "detail": "x"}
               for c in CheckClass]
    (tmp_path / "validation.json").write_text(json.dumps({"sha256": "f" * 64, "passed": False, "results": results}))
    outcome = {"status": "ran", "results": {"cross_implementation": "fail", "round_trip": "pass"},
               "details": {"cross_implementation": "1 of 4 disagree", "round_trip": "served 6"},
               "miserver_version": "1.41.0", "miserver_lens_id": LENS["id"], "texts": 2}
    checks.record(tmp_path, "f" * 64, outcome)
    stored = json.loads((tmp_path / "validation.json").read_text())
    by = {r["check"]: r["status"] for r in stored["results"]}
    assert by["cross_implementation"] == "fail" and by["round_trip"] == "pass" and by["naming"] == "pass"
    assert stored["passed"] is False and stored["consumer_checks"]["miserver_version"] == "1.41.0"
    with pytest.raises(ValueError):
        checks.record(tmp_path, "0" * 64, outcome)


def test_the_cases_are_the_published_files():
    from src.services.jlens_readout_cases import semantic_case

    case = semantic_case("some/model")
    assert checks.case_prompts("some/model") == [case.prompt, case.control_prompt]


# ── the HTTP client, through the real client code ──────────────────────────────────────────────────────────────


def test_find_lens_matches_the_bytes_and_unwraps_the_answer(monkeypatch):
    monkeypatch.setattr("src.core.config.settings.miserver_api_url", "http://miserver.test")
    seen = []

    def handler(request):
        seen.append((request.method, request.url.path))
        return httpx.Response(200, json={"success": True, "data": {"lenses": [
            {"id": "jl_other", "lens_sha256": "0" * 64}, {"id": "jl_1", "lens_sha256": "a" * 64,
                                                         "workbench_lens_sha256": "f" * 64, "mounted": True}]}})

    monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(handler))
    assert miserver.find_lens("f" * 64)["id"] == "jl_1"
    assert miserver.find_lens("9" * 64) is None
    assert seen == [("GET", miserver.LENSES_ROUTE)] * 2
    monkeypatch.setattr("src.core.config.settings.miserver_api_url", "")
    assert isinstance(miserver.find_lens("f" * 64), miserver_read.NotConfigured)


def test_readout_posts_the_case_to_the_pinned_route(monkeypatch):
    monkeypatch.setattr("src.core.config.settings.miserver_api_url", "http://miserver.test")
    sent = []

    def handler(request):
        sent.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"success": True, "data": THEIRS_SAME})

    monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(handler))
    answer = miserver.readout("jl_1", "hello", layers=[3, 4], top_n=8)
    assert miserver.last_position_tops(answer) == {"jacobian": {3: ["a", "b"], 4: ["c", "d"]},
                                                   "logit": {3: ["e"], 4: ["f"]}}
    assert sent == [("/api/jlens/readout", {"lens_id": "jl_1", "text": "hello", "top_n": 8,
                                            "types": ["jacobian", "logit"], "layers": [3, 4]})]


# ── production callers (replaces the "unwired on purpose" file) ────────────────────────────────────────────────


def _called(func_or_module) -> list:
    names = []
    for node in ast.walk(ast.parse(inspect.getsource(func_or_module))):
        if isinstance(node, ast.Call):
            fn = node.func
            names.append(fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", None))
    return names


def test_production_callers_exist_by_ast():
    from src.api.v1.endpoints import jlens
    from src.workers import jlens_consumer_check_tasks as task

    called = _called(checks.run)
    assert called.count("check_cross_implementation") == 1 and called.count("check_round_trip") == 1
    assert "run" in _called(task.consumer_checks_run) and "record" in _called(task.run_jlens_consumer_checks_task.run)
    assert "locate" in _called(task.run_jlens_consumer_checks_task.run)
    route_src = ast.parse(inspect.getsource(jlens.run_consumer_checks))
    referenced = {n.attr for n in ast.walk(route_src) if isinstance(n, ast.Attribute)}
    assert "locate" in referenced and "gpu_delay" in _called(jlens.run_consumer_checks)


def test_they_stay_deferrable():
    assert DEFERRABLE == frozenset({CheckClass.CROSS_IMPLEMENTATION, CheckClass.ROUND_TRIP})


# ── the route, the approval class, the tool, the Celery route ───────────────────────────────────────────────────


def test_the_route_answers_not_run_and_queues_nothing_when_miserver_is_absent(monkeypatch, tmp_path):
    from src.api.v1.endpoints import jlens

    lens = tmp_path / "lens.pt"
    lens.write_bytes(b"x")
    monkeypatch.setattr(jlens, "_ref_by_slug", lambda slug: types.SimpleNamespace(slug=slug, lens_path=lens))
    monkeypatch.setattr(miserver, "find_lens", lambda sha: miserver_read.NotConfigured("not connected"))
    queued = []
    monkeypatch.setattr(jlens, "gpu_delay", lambda t: (lambda **k: queued.append(k)))
    answer = asyncio.run(jlens.run_consumer_checks("org--m", None, db=None))
    assert answer.status == "not_run" and answer.reason == "not connected" and queued == []


def test_the_route_queues_one_task_when_miserver_mounts_the_bytes(monkeypatch, tmp_path):
    from src.api.v1.endpoints import jlens

    lens = tmp_path / "lens.pt"
    lens.write_bytes(b"x")
    monkeypatch.setattr(jlens, "_ref_by_slug", lambda slug: types.SimpleNamespace(slug=slug, lens_path=lens))
    monkeypatch.setattr(miserver, "find_lens", lambda sha: LENS)

    async def model_for_lens(db, ref):
        return types.SimpleNamespace(id="m_1")

    monkeypatch.setattr(jlens, "_model_for_lens", model_for_lens)
    monkeypatch.setattr(jlens, "resolve_gpu_request", lambda *a, **k: "auto")
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: None)
    queued = []
    monkeypatch.setattr(jlens, "gpu_delay", lambda t: (lambda **k: queued.append(k) or types.SimpleNamespace(id="t9")))
    answer = asyncio.run(jlens.run_consumer_checks("org--m", None, db=None))
    assert answer.status == "queued" and answer.task_id == "t9" and answer.miserver_lens_id == LENS["id"]
    assert queued == [{"slug": "org--m", "model_id": "m_1", "gpu_request": "auto"}]


def test_the_approval_class_is_registered():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS, Execution

    assert "run_jlens_consumer_checks" in REST_GATED_ACTIONS
    assert APPROVABLE_TOOLS["run_jlens_consumer_checks"] == (Execution.CALLER, None)
    from src.api.v1.endpoints import jlens

    tree = ast.parse(inspect.getsource(jlens))
    fn = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef) and n.name == "run_consumer_checks")
    assert "require_consumed_approval('run_jlens_consumer_checks')" in ast.unparse(fn.decorator_list[0])


def test_the_route_is_mounted_and_the_task_is_routed():
    from src.core.celery_app import celery_app
    from src.main import app

    assert "post" in app.openapi()["paths"]["/api/v1/jlens/artifacts/{slug}/consumer-checks"]
    assert "src.workers.jlens_consumer_check_tasks.run_jlens_consumer_checks" in celery_app.tasks
    route = celery_app.amqp.router.route({}, "src.workers.jlens_consumer_check_tasks.run_jlens_consumer_checks")
    assert route["queue"].name == "extraction"


def test_the_worker_autodiscovers_the_task_module():
    """The GPU worker imports task modules only through autodiscover; the route's import is the API process's."""
    from tests.support.celery_introspection import assert_autodiscovered

    assert_autodiscovered("src.workers.jlens_consumer_check_tasks")


def test_the_tool_is_live_and_sends_one_request():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    assert "run_jlens_consumer_checks" in {t.name for t in asyncio.run(built.list_tools())}
    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("run_jlens_consumer_checks", {"slug": "org--m"}))
    assert client.post.await_count == 1
    assert client.post.await_args.args[0] == "/jlens/artifacts/org--m/consumer-checks"
    assert client.post.await_args.kwargs["json_body"] == {"gpu": "auto"}


# ── the route names are miServer's (cross-repo) ────────────────────────────────────────────────────────────────


def test_readout_route_pinned_against_miserver_openapi():
    from tests.support.cross_repo import require_cross_repo
    from tests.support.sibling_repos import miserver_package, miserver_python, miserver_repo

    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        message = f"miServer is not checked out at {repo} (set MISERVER_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    code = (f"import json; from {pkg}.main import create_app; app = create_app(); "
            "print(json.dumps({p: sorted(v) for p, v in app.openapi()['paths'].items()}))")
    python = miserver_python(repo)
    out = subprocess.run([str(python) if python.is_file() else sys.executable, "-c", code], cwd=repo,
                         capture_output=True, text=True, timeout=180, env={**os.environ})
    if out.returncode != 0:
        message = f"miServer's app could not be imported here ({out.stderr.strip()[-300:]})"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    paths = json.loads(out.stdout.splitlines()[-1])
    missing = [f"{m} {p}" for m, p in (("post", miserver.READOUT_ROUTE), ("get", miserver.LENSES_ROUTE))
               if m not in paths.get(p, [])]
    if missing and not require_cross_repo():
        pytest.skip(f"miServer at {repo} does not serve {missing} (a checkout before 046)")
    assert not missing, missing
