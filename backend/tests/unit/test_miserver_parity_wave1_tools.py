"""ENH-014 PW1's `miserver_*` relays (train PW1r; miServer MCP contract v1.35, its train PW1-S; FPRD
`specs/ENH-014-ui-mcp-parity/PW1_FPRD_miServer.md` v1.0, the clarifying round accepted as recommended).

Ten new tools, four of them family tools with an `action` (decision D17): `miserver_steering`, `miserver_monitoring`,
`miserver_sae`, `miserver_profile`, `miserver_set_environment`, `miserver_reset_breaker`, `miserver_test_hf_token`
(category `miserver_runtime`), `miserver_model_lock` (`miserver_models`), `miserver_delete_probe_session`
(`miserver_probes`) and `miserver_delete_batch_file` (`miserver_inference`). Changed: `miserver_set_intensity`
(+`cluster_id`), `miserver_attach_sae` and `miserver_detach_sae` (+`acknowledge_live_change`, D14b; their own test
file), `miserver_download_model` and `miserver_preview_model_repo` (−`hf_token`, D1).

The relay rule (FPRD §3, BR-4), through the LIVE registry: each tool is on its category's built server's `tools/list`
and on the full registry; each action, called through the SDK client (which validates the answer against the tool's
advertised output schema) over the real `MiServerClient` and a per-route fake, sends the exact method, path and body,
makes exactly ONE miServer call, and its structured answer equals the `data` the route sent. The answers are
miServer's recorded ones (`miserver_answers_recorded_044.json`) where the recording holds the route, else complete
samples of the route's definition in the vendored answers contract.

D14's gates: a class-3 action refuses without its acknowledgement and sends nothing; a class-2 tool reads miServer's
approval queue first (fail closed) and relays the pending answer with `decide_in: "miserver"`.

Controls: `0xcc/reviews/train_pw1r_2026-11-30.md`.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest

from tests.support import mcp_drive
from tests.support.miserver_fakes import approval_actions, envelope, pending_data

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "miserver_answers_recorded_044.json"
CONTRACT = Path(__file__).resolve().parents[2] / "src" / "mcp_server" / "vendored" / "miserver-answers-v1.json"

TOOLS = {
    "miserver_steering": "miserver_runtime",
    "miserver_monitoring": "miserver_runtime",
    "miserver_sae": "miserver_runtime",
    "miserver_profile": "miserver_runtime",
    "miserver_set_environment": "miserver_runtime",
    "miserver_reset_breaker": "miserver_runtime",
    "miserver_test_hf_token": "miserver_runtime",
    "miserver_model_lock": "miserver_models",
    "miserver_delete_probe_session": "miserver_probes",
    "miserver_delete_batch_file": "miserver_inference",
}
CHANGED = {
    "miserver_set_intensity": "miserver_runtime",
    "miserver_download_model": "miserver_models",
    "miserver_preview_model_repo": "miserver_models",
}


@functools.lru_cache(maxsize=1)
def _recorded() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["answers"]


@functools.lru_cache(maxsize=1)
def _contract() -> dict[str, Any]:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def _answer(key: str) -> tuple[int, Any]:
    """(status, body) of route `key` ("<METHOD> <contract path>"): miServer's recording, else a complete sample."""
    if key in _recorded():
        entry = _recorded()[key]
        return int(entry["status"]), entry["body"]
    from tests.support.answer_samples import sample

    contract = _contract()
    entry = contract["responses"][key]
    status = (sorted(s for s in entry if s.isdigit() and s != "202") or ["202"])[0]  # the download's own 202
    target = contract["$defs"][entry[status]["$ref"].split("/")[-1]]
    if {"success", "data"} <= set(target.get("properties", {})):
        data = target["properties"]["data"]
        options = [a for a in data.get("anyOf", [data]) if a.get("type") != "null"]
        return int(status), envelope(sample(options[0], contract))
    return int(status), sample(entry[status], contract)


def _data(key: str) -> Any:
    _status, body = _answer(key)
    return body["data"] if isinstance(body, dict) and "success" in body else body


@pytest.fixture(scope="module")
def world():
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.RouteBackend()
        with mcp_drive.patched_routes(mp, backend):
            servers = {c: mcp_drive.build_category(c) for c in sorted({*TOOLS.values(), *CHANGED.values()})}
            yield backend, servers
            backend.unmapped.clear()


def _category(tool: str) -> str:
    return TOOLS.get(tool) or CHANGED[tool]


def _miserver_calls(backend: mcp_drive.RouteBackend) -> list[tuple[str, str, Any]]:
    return [(m, p, body) for m, p, body in backend.calls if not p.endswith("/health")]


def _call(world, tool: str, args: dict, *, routes: tuple[tuple[str, str], ...] = (), actions: Any = None):
    """Call `tool` on its category's built server; `routes` = the (METHOD, contract path) it may reach. With
    `actions`, miServer's approval queue lists them, and the server is built afresh: `ApprovalQueueCheck` keeps a
    definite answer for the health gate's window, so a module-wide server would remember an earlier test's list."""
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear(), backend.requests.clear()
    mcp = servers[_category(tool)]
    if actions is not None:
        backend.answer("GET", "/api/approvals/actions", envelope(approval_actions(actions)))
        mcp = mcp_drive.build_category(_category(tool))
    for method, path in routes:
        status, body = _answer(f"{method} {path}")
        backend.answer(method, path, body, status=status)
    result = mcp_drive.call(mcp, tool, args)
    assert not backend.unmapped, sorted(backend.unmapped)
    return result, _miserver_calls(backend)


def _structured(result) -> dict:
    assert not result.is_error, result.content[0].text[:500]
    return {k: v for k, v in result.structured_content.items() if k not in ("next_steps", "approval")}


def _wire(world) -> dict:
    _backend, servers = world
    return {t.name: t for mcp in servers.values() for t in mcp_drive.wire_tools(mcp)}


# ── the live registry ────────────────────────────────────────────────────────────────────────────────────────


def test_the_ten_tools_are_on_their_categorys_built_tools_list(world):
    _backend, servers = world
    listed = {name: category for category, mcp in servers.items() for name in (t.name for t in mcp_drive.wire_tools(mcp))}
    for tool, category in TOOLS.items():
        assert listed.get(tool) == category, (tool, listed.get(tool))


def test_the_ten_tools_are_on_the_full_registry():
    """Integration (train W-ENH014): W-7 split the old `registered_tools` into the registry read (`every_category_tools`)
    and the coverage read (`deployed_tools`, D11a); the ten are on both."""
    from tests.support.live_registry import deployed_tools, every_category_tools

    mp = pytest.MonkeyPatch()
    try:
        assert set(TOOLS) <= every_category_tools(mp)
    finally:
        mp.undo()
    mp = pytest.MonkeyPatch()
    try:
        assert set(TOOLS) <= deployed_tools(mp)
    finally:
        mp.undo()


#: Every route PW1's relays newly call, and the ONE registered tool that calls each (the walker joined to the live
#: registry; FPRD §11's risk "a family hides a route").
PW1_ROUTES = {
    ("GET", "/api/saes/steering"): ["miserver_steering"],
    ("POST", "/api/saes/steering"): ["miserver_steering"],
    ("POST", "/api/saes/steering/batch"): ["miserver_steering"],
    ("DELETE", "/api/saes/steering/{}"): ["miserver_steering"],
    ("DELETE", "/api/saes/steering"): ["miserver_steering"],
    ("POST", "/api/saes/steering/enable"): ["miserver_steering"],
    ("POST", "/api/saes/steering/disable"): ["miserver_steering"],
    ("GET", "/api/monitoring"): ["miserver_monitoring"],
    ("POST", "/api/monitoring/configure"): ["miserver_monitoring"],
    ("POST", "/api/monitoring/enable"): ["miserver_monitoring"],
    ("DELETE", "/api/monitoring/history"): ["miserver_monitoring"],
    ("DELETE", "/api/monitoring/statistics"): ["miserver_monitoring"],
    ("POST", "/api/monitoring/statistics/top"): ["miserver_monitoring"],
    ("POST", "/api/saes/download"): ["miserver_sae"],
    ("POST", "/api/saes/preview"): ["miserver_sae"],
    ("POST", "/api/saes/{}/cancel"): ["miserver_sae"],
    ("DELETE", "/api/saes/{}"): ["miserver_sae"],
    ("POST", "/api/profiles"): ["miserver_profile"],
    ("POST", "/api/profiles/save-current"): ["miserver_profile"],
    ("POST", "/api/profiles/import"): ["miserver_profile"],
    ("GET", "/api/profiles/{}/export"): ["miserver_profile"],
    ("POST", "/api/health/circuits/{}/reset"): ["miserver_reset_breaker"],
    ("POST", "/api/settings/hf-token/test"): ["miserver_test_hf_token"],
    ("POST", "/api/models/{}/lock"): ["miserver_model_lock"],
    ("POST", "/api/models/{}/unlock"): ["miserver_model_lock"],
    ("DELETE", "/api/probes/sessions/{}"): ["miserver_delete_probe_session"],
    ("DELETE", "/v1/files/{}"): ["miserver_delete_batch_file"],
    ("PUT", "/api/clusters/{}/intensity"): ["miserver_set_intensity"],
    ("PUT", "/api/environment"): ["miserver_set_environment", "miserver_set_telemetry"],
}


def test_each_pw1_route_is_called_by_exactly_its_tool():
    # A prohibition (no OTHER tool calls these routes), so the registry read of every category (W-7 review F2).
    from tests.support.live_registry import called_routes, every_category_tools

    mp = pytest.MonkeyPatch()
    try:
        covered = called_routes(every_category_tools(mp), "miserver")
    finally:
        mp.undo()
    got = {k: sorted(covered.get(k, ())) for k in PW1_ROUTES}
    assert got == {k: sorted(v) for k, v in PW1_ROUTES.items()}, got


# ── each action: method, path, exact body, ONE call, the answer through the output schema ─────────────────────

ACK = {"acknowledge_live_change": True}
PERM = {"acknowledge_permanent": True}

#: (tool, arguments, the contract key it answers, the (METHOD, path, body) it must send)
CASES = [
    ("miserver_steering", {"action": "get"}, "GET /api/saes/steering", ("GET", "/api/saes/steering", None)),
    ("miserver_steering", {"action": "set", "features": {"12": 3.5}, **ACK}, "POST /api/saes/steering",
     ("POST", "/api/saes/steering", {"feature_idx": 12, "value": 3.5})),
    ("miserver_steering", {"action": "set", "features": {"12": 3.5, "40": -200.0}, **ACK},
     "POST /api/saes/steering/batch", ("POST", "/api/saes/steering/batch", {"steering": {"12": 3.5, "40": -200.0}})),
    ("miserver_steering", {"action": "remove", "feature_idx": 12, **ACK}, "DELETE /api/saes/steering/{feature_idx}",
     ("DELETE", "/api/saes/steering/12", None)),
    ("miserver_steering", {"action": "clear", **ACK}, "DELETE /api/saes/steering",
     ("DELETE", "/api/saes/steering", None)),
    ("miserver_steering", {"action": "enable", **ACK}, "POST /api/saes/steering/enable",
     ("POST", "/api/saes/steering/enable", None)),
    ("miserver_steering", {"action": "disable", **ACK}, "POST /api/saes/steering/disable",
     ("POST", "/api/saes/steering/disable", None)),
    ("miserver_monitoring", {"action": "get"}, "GET /api/monitoring", ("GET", "/api/monitoring", None)),
    # FPRD FR-8 AC: `configure` with only top_k sends a body with exactly the key top_k (DEF-1)
    ("miserver_monitoring", {"action": "configure", "top_k": 25, **ACK}, "POST /api/monitoring/configure",
     ("POST", "/api/monitoring/configure", {"top_k": 25})),
    ("miserver_monitoring", {"action": "configure", "features": [1, 2], **ACK}, "POST /api/monitoring/configure",
     ("POST", "/api/monitoring/configure", {"features": [1, 2]})),
    ("miserver_monitoring", {"action": "configure", "features": "all", "history_size": 500, **ACK},
     "POST /api/monitoring/configure", ("POST", "/api/monitoring/configure", {"features": None, "history_size": 500})),
    ("miserver_monitoring", {"action": "enable", **ACK}, "POST /api/monitoring/enable",
     ("POST", "/api/monitoring/enable", {"enabled": True})),
    ("miserver_monitoring", {"action": "disable", **ACK}, "POST /api/monitoring/enable",
     ("POST", "/api/monitoring/enable", {"enabled": False})),
    ("miserver_monitoring", {"action": "clear_history", **PERM}, "DELETE /api/monitoring/history",
     ("DELETE", "/api/monitoring/history", None)),
    ("miserver_monitoring", {"action": "reset_statistics", **PERM}, "DELETE /api/monitoring/statistics",
     ("DELETE", "/api/monitoring/statistics", None)),
    ("miserver_monitoring", {"action": "top_features"}, "POST /api/monitoring/statistics/top",
     ("POST", "/api/monitoring/statistics/top", {"k": 10, "metric": "mean"})),
    ("miserver_monitoring", {"action": "top_features", "k": 100, "metric": "max"}, "POST /api/monitoring/statistics/top",
     ("POST", "/api/monitoring/statistics/top", {"k": 100, "metric": "max"})),
    ("miserver_sae", {"action": "download", "repository_id": "google/gemma-scope-2b-pt-res"}, "POST /api/saes/download",
     ("POST", "/api/saes/download", {"repository_id": "google/gemma-scope-2b-pt-res"})),
    ("miserver_sae", {"action": "download", "repository_id": "o/r", "revision": "v1", "file_path": "layer_12/p.npz"},
     "POST /api/saes/download",
     ("POST", "/api/saes/download", {"repository_id": "o/r", "revision": "v1", "file_path": "layer_12/p.npz"})),
    ("miserver_sae", {"action": "preview", "repository_id": "o/r", "revision": "main"}, "POST /api/saes/preview",
     ("POST", "/api/saes/preview", {"repository_id": "o/r", "revision": "main"})),
    ("miserver_sae", {"action": "cancel_download", "sae_id": "sae_x"}, "POST /api/saes/{sae_id}/cancel",
     ("POST", "/api/saes/sae_x/cancel", None)),
    ("miserver_sae", {"action": "delete", "sae_id": "sae_x", **PERM}, "DELETE /api/saes/{sae_id}",
     ("DELETE", "/api/saes/sae_x", None)),
    ("miserver_profile", {"action": "create", "name": "calm", "steering": {"5": 2.0}, "sae_id": "sae_x", "layer": 12},
     "POST /api/profiles",
     ("POST", "/api/profiles", {"name": "calm", "steering": {"5": 2.0}, "sae_id": "sae_x", "layer": 12})),
    ("miserver_profile", {"action": "save_current", "name": "now", "description": "d"}, "POST /api/profiles/save-current",
     ("POST", "/api/profiles/save-current", {"name": "now", "description": "d"})),
    ("miserver_profile", {"action": "import", "document": {"version": "1.0", "name": "p", "steering": {"3": 1.0}}},
     "POST /api/profiles/import",
     ("POST", "/api/profiles/import", {"version": "1.0", "name": "p", "steering": {"3": 1.0}})),
    ("miserver_profile", {"action": "export", "profile_id": "prof_m1"}, "GET /api/profiles/{profile_id}/export",
     ("GET", "/api/profiles/prof_m1/export", None)),
    ("miserver_set_environment", {"values": {"LOG_LEVEL": "DEBUG"}, "reset": ["MAX_PENDING_REQUESTS"],
                                  "reason": "triage", **ACK}, "PUT /api/environment",
     ("PUT", "/api/environment", {"values": {"LOG_LEVEL": "DEBUG"}, "reset": ["MAX_PENDING_REQUESTS"],
                                  "reason": "triage"})),
    ("miserver_reset_breaker", {"name": "huggingface"}, "POST /api/health/circuits/{name}/reset",
     ("POST", "/api/health/circuits/huggingface/reset", None)),
    # FR-20 AC: no request body, so miServer checks its stored token
    ("miserver_test_hf_token", {}, "POST /api/settings/hf-token/test", ("POST", "/api/settings/hf-token/test", None)),
    ("miserver_model_lock", {"model_id": 7, "action": "lock", **ACK}, "POST /api/models/{model_id}/lock",
     ("POST", "/api/models/7/lock", None)),
    ("miserver_model_lock", {"model_id": 7, "action": "unlock", **ACK}, "POST /api/models/{model_id}/unlock",
     ("POST", "/api/models/7/unlock", None)),
    # FR-4: per-cluster intensity, and without `cluster_id` the active dial as before
    ("miserver_set_intensity", {"intensity": 0.5, "cluster_id": "prof_c1"}, "PUT /api/clusters/{cluster_id}/intensity",
     ("PUT", "/api/clusters/prof_c1/intensity", {"intensity": 0.5, "reapply": True})),
    ("miserver_set_intensity", {"intensity": 0.5, "reapply": False}, "PUT /api/clusters/active/intensity",
     ("PUT", "/api/clusters/active/intensity", {"intensity": 0.5, "reapply": False})),
    # FR-21: the model tools send no token
    ("miserver_preview_model_repo", {"repo_id": "o/r"}, "POST /api/models/preview",
     ("POST", "/api/models/preview", {"repo_id": "o/r"})),
]


def _case_id(case) -> str:
    tool, args = case[0], case[1]
    return f"{tool}-{args.get('action', '')}-{len(args)}"


@pytest.mark.parametrize("tool,args,key,sent", CASES, ids=[_case_id(c) for c in CASES])
def test_each_action_sends_its_route_once_and_answers_its_data(world, tool, args, key, sent):
    method, path = key.split(" ", 1)
    result, calls = _call(world, tool, args, routes=((method, path),))
    assert calls == [sent], calls
    assert _structured(result) == _data(key)


#: miServer v1.36 (DEF-8, operator decision ENH015-DEF8): the steering target. (action extra args, contract key,
#: where the target travels: "body" for the two POST writes, "query" for every other route.)
TARGET = {"sae_id": "sae_b", "layer": 3}
TARGET_CASES = [
    ({"action": "get"}, "GET /api/saes/steering", "query"),
    ({"action": "set", "features": {"12": 3.5}, **ACK}, "POST /api/saes/steering", "body"),
    ({"action": "set", "features": {"12": 3.5, "40": -2.0}, **ACK}, "POST /api/saes/steering/batch", "body"),
    ({"action": "remove", "feature_idx": 12, **ACK}, "DELETE /api/saes/steering/{feature_idx}", "query"),
    ({"action": "clear", **ACK}, "DELETE /api/saes/steering", "query"),
    ({"action": "enable", **ACK}, "POST /api/saes/steering/enable", "query"),
    ({"action": "disable", **ACK}, "POST /api/saes/steering/disable", "query"),
]


@pytest.mark.parametrize("args,key,where", TARGET_CASES, ids=[f"{a['action']}-{len(a)}" for a, _k, _w in TARGET_CASES])
def test_the_steering_target_reaches_miserver_where_its_route_reads_it(world, args, key, where):
    """DEF-8: `sae_id` and `layer` are sent once, in the body of the two POST writes and as query parameters of every
    other route; without them nothing is added (the untargeted call is byte-identical to before)."""
    import json as _json

    backend = world[0]
    method, path = key.split(" ", 1)
    for target in (TARGET, {}):
        _result, calls = _call(world, "miserver_steering", {**args, **target}, routes=((method, path),))
        assert len(calls) == 1, calls
        sent = [r for r in backend.requests if not r.url.path.endswith("/health")]
        assert len(sent) == 1, sent
        query = dict(sent[0].url.params)
        body = _json.loads(sent[0].content) if sent[0].content else None
        if not target:
            assert query == {}, query
            assert not (isinstance(body, dict) and {"sae_id", "layer"} & set(body)), body
        elif where == "body":
            assert query == {}, query
            assert {k: body[k] for k in ("sae_id", "layer")} == TARGET, body
        else:
            assert query == {"sae_id": "sae_b", "layer": "3"}, query
            assert body is None, body


def test_the_single_and_batch_set_reach_different_routes(world):
    """FR-7 AC: one entry → `{feature_idx, value}` on `/steering`; two → `{steering}` on `/steering/batch`."""
    routes = (("POST", "/api/saes/steering"), ("POST", "/api/saes/steering/batch"))
    _r, one = _call(world, "miserver_steering", {"action": "set", "features": {"7": 1.0}, **ACK}, routes=routes)
    _r, two = _call(world, "miserver_steering", {"action": "set", "features": {"7": 1.0, "8": 2.0}, **ACK},
                    routes=routes)
    assert one == [("POST", "/api/saes/steering", {"feature_idx": 7, "value": 1.0})]
    assert two == [("POST", "/api/saes/steering/batch", {"steering": {"7": 1.0, "8": 2.0}})]


def test_download_model_sends_no_token(world):
    _r, calls = _call(world, "miserver_download_model", {"repo_id": "o/r"}, routes=(("POST", "/api/models"),))
    assert len(calls) == 1 and calls[0][:2] == ("POST", "/api/models")
    assert not any("token" in k for k in calls[0][2]), calls[0][2]


# ── refusals before anything is sent ─────────────────────────────────────────────────────────────────────────

REFUSALS = [
    # class 3 without the acknowledgement (FR-5, FR-7, FR-8, FR-18, FR-23, FR-25)
    ("miserver_steering", {"action": "set", "features": {"1": 1.0}}, "refused", "live_change_not_acknowledged"),
    ("miserver_steering", {"action": "remove", "feature_idx": 1}, "refused", "live_change_not_acknowledged"),
    ("miserver_steering", {"action": "clear"}, "refused", "live_change_not_acknowledged"),
    ("miserver_steering", {"action": "enable"}, "refused", "live_change_not_acknowledged"),
    ("miserver_steering", {"action": "disable"}, "refused", "live_change_not_acknowledged"),
    ("miserver_monitoring", {"action": "configure", "top_k": 5}, "refused", "live_change_not_acknowledged"),
    ("miserver_monitoring", {"action": "enable"}, "refused", "live_change_not_acknowledged"),
    ("miserver_monitoring", {"action": "disable"}, "refused", "live_change_not_acknowledged"),
    ("miserver_monitoring", {"action": "clear_history"}, "refused", "delete_not_acknowledged"),
    ("miserver_monitoring", {"action": "reset_statistics"}, "refused", "delete_not_acknowledged"),
    # the other flag does not stand in for the right one
    ("miserver_monitoring", {"action": "clear_history", **ACK}, "refused", "delete_not_acknowledged"),
    ("miserver_monitoring", {"action": "enable", **PERM}, "refused", "live_change_not_acknowledged"),
    ("miserver_sae", {"action": "delete", "sae_id": "sae_x"}, "refused", "delete_not_acknowledged"),
    ("miserver_model_lock", {"model_id": 7, "action": "lock"}, "refused", "live_change_not_acknowledged"),
    ("miserver_model_lock", {"model_id": 7, "action": "unlock"}, "refused", "live_change_not_acknowledged"),
    ("miserver_set_environment", {"values": {"LOG_LEVEL": "DEBUG"}}, "refused", "live_change_not_acknowledged"),
    ("miserver_delete_batch_file", {"file_id": "file-1"}, "refused", "delete_not_acknowledged"),
    # argument rules of the families (each names the argument and what the action accepts)
    ("miserver_steering", {"action": "set", **ACK}, "error", None),
    ("miserver_steering", {"action": "remove", **ACK}, "error", None),
    ("miserver_steering", {"action": "get", "feature_idx": 1}, "error", None),
    ("miserver_steering", {"action": "clear", "features": {"1": 1.0}, **ACK}, "error", None),
    ("miserver_monitoring", {"action": "configure", **ACK}, "refused", "nothing_to_change"),
    ("miserver_monitoring", {"action": "get", "top_k": 5}, "error", None),
    ("miserver_monitoring", {"action": "top_features", "top_k": 5}, "error", None),
    ("miserver_sae", {"action": "download"}, "error", None),
    ("miserver_sae", {"action": "preview", "repository_id": "o/r", "file_path": "x"}, "error", None),
    ("miserver_sae", {"action": "cancel_download"}, "error", None),
    ("miserver_sae", {"action": "delete", "repository_id": "o/r", **PERM}, "error", None),
    ("miserver_profile", {"action": "create"}, "error", None),
    ("miserver_profile", {"action": "create", "name": "n", "sae_id": "  "}, "error", None),  # W-6's blank rule
    ("miserver_profile", {"action": "save_current", "name": "n", "steering": {"1": 1.0}}, "error", None),
    ("miserver_profile", {"action": "import"}, "error", None),
    ("miserver_profile", {"action": "export"}, "error", None),
    # environment: telemetry keys belong to miserver_set_telemetry; nothing named; reason too long
    ("miserver_set_environment", {"values": {"TELEMETRY_TRACES_ENABLED": True}, **ACK}, "refused", "telemetry_setting"),
    ("miserver_set_environment", {"reset": ["OTEL_SDK_DISABLED"], **ACK}, "refused", "telemetry_setting"),
    ("miserver_set_environment", {"values": {"LOG_LEVEL": "DEBUG", "TELEMETRY_ENDPOINT": "x"}, **ACK}, "refused",
     "telemetry_setting"),
    ("miserver_set_environment", {**ACK}, "refused", "nothing_to_change"),
    ("miserver_set_environment", {"values": {"LOG_LEVEL": "DEBUG"}, "reason": "x" * 501, **ACK}, "refused",
     "reason_too_long"),
]


@pytest.mark.parametrize("tool,args,key,value", REFUSALS, ids=[f"{r[0]}-{i}" for i, r in enumerate(REFUSALS)])
def test_a_refusal_sends_nothing(world, tool, args, key, value):
    result, calls = _call(world, tool, args)
    assert calls == [], calls
    answer = _structured(result)
    assert key in answer, answer
    if value is not None:
        assert answer[key] == value
    assert "Nothing was sent" in json.dumps(answer)
    if key == "error" and "is empty" not in answer["error"]:  # a family's argument rule names what it accepts
        assert answer["action"] == args.get("action") and isinstance(answer["accepts"], list), answer


def test_a_telemetry_key_names_the_telemetry_tool(world):
    result, _calls = _call(world, "miserver_set_environment", {"values": {"TELEMETRY_SAMPLE_RATE": 0.5}, **ACK})
    assert _structured(result)["next"] == "miserver_set_telemetry"


@pytest.mark.parametrize("args", [
    {"action": "set", "features": {"1": 200.5}, **ACK},
    {"action": "set", "features": {"1": -201}, **ACK},
    {"action": "set", "features": {"x1": 1.0}, **ACK},
    {"action": "set", "features": {}, **ACK},
])
def test_a_steering_value_out_of_range_is_refused_by_the_schema(world, args):
    """FR-7 AC: a value outside [-200, 200] (or a key that is not a feature index) never reaches miServer."""
    backend, servers = world
    backend.routes.clear(), backend.calls.clear()
    with pytest.raises(Exception):
        result = mcp_drive.call(servers["miserver_runtime"], "miserver_steering", args)
        assert not result.is_error, result  # a validation error answer counts as refused too
    assert _miserver_calls(backend) == []


# ── the cluster pass-through (FR-1 AC: one call, the refusal names the cluster tool) ──────────────────────────


@pytest.mark.parametrize("args,path,code,refused,tool", [
    ({"action": "import", "document": {"kind": "mistudio.cluster-definition/v1", "name": "c"}},
     ("POST", "/api/profiles/import"), "IS_CLUSTER_DOCUMENT", "is_cluster_document", "miserver_import_cluster"),
    ({"action": "export", "profile_id": "prof_c1"}, ("GET", "/api/profiles/{profile_id}/export"), "IS_CLUSTER",
     "is_cluster", "miserver_export_cluster"),
])
def test_a_cluster_on_the_flat_routes_names_the_cluster_tool(world, args, path, code, refused, tool):
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    backend.answer(path[0], path[1], {"success": False, "data": None,
                                      "error": {"code": code, "message": "This is a cluster", "details": {}}},
                   status=200)
    result = mcp_drive.call(servers["miserver_runtime"], "miserver_profile", args)
    calls = _miserver_calls(backend)
    assert len(calls) == 1 and calls[0][0] == path[0], calls
    answer = _structured(result)
    assert answer["refused"] == refused and answer["next"] == tool, answer


def test_a_miserver_refusal_on_the_settings_save_is_structured(world):
    """FR-23: miServer's 403 for an operator-only key comes back as `millm_refused` with its code (one call)."""
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    backend.answer("PUT", "/api/environment", {"success": False, "data": None,
                                               "error": {"code": "settings_operator_only",
                                                         "message": "PROBE_TRANSCRIPTS is the operator's",
                                                         "details": {"key": "PROBE_TRANSCRIPTS"}}}, status=403)
    result = mcp_drive.call(servers["miserver_runtime"], "miserver_set_environment",
                            {"values": {"PROBE_TRANSCRIPTS": True}, **ACK})
    assert len(_miserver_calls(backend)) == 1
    answer = _structured(result)
    assert (answer["refused"], answer["status_code"], answer["code"]) == ("millm_refused", 403, "settings_operator_only")


def test_an_unknown_breaker_is_miservers_404(world):
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    backend.answer("POST", "/api/health/circuits/{name}/reset", {"detail": "Circuit breaker 'x' not found"},
                   status=404)
    result = mcp_drive.call(servers["miserver_runtime"], "miserver_reset_breaker", {"name": "x"})
    assert len(_miserver_calls(backend)) == 1
    answer = _structured(result)
    assert (answer["refused"], answer["status_code"]) == ("millm_refused", 404)
    assert "not found" in answer["message"]


# ── class 2: miServer's queue first, then ONE call, its pending answer relayed ─────────────────────────────────

CLASS2 = [
    ("miserver_delete_probe_session", {"session_id": "ps_1", "events": "delete"}, "DELETE",
     "/api/probes/sessions/{session_id}", "/api/probes/sessions/ps_1", "probe_session_delete"),
    ("miserver_delete_batch_file", {"file_id": "file-1", **PERM}, "DELETE", "/v1/files/{file_id}", "/v1/files/file-1",
     "batch_output_delete"),
]


@pytest.mark.parametrize("tool,args,method,path,sent,action", CLASS2, ids=[c[0] for c in CLASS2])
def test_a_class2_delete_relays_miservers_pending_answer(world, tool, args, method, path, sent, action):
    from src.mcp_server.tools.miserver_approvals import RELAYED_ACTIONS

    assert RELAYED_ACTIONS[tool] == action  # FR-28
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear(), backend.requests.clear()
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions([action])))
    pending = pending_data(action=action, approval_id="apr_" + "a" * 32)
    backend.answer(method, path, envelope(pending), status=202, headers={"X-miLLM-Approval": "pending"})
    result = mcp_drive.call(mcp_drive.build_category(TOOLS[tool]), tool, args)
    assert _miserver_calls(backend) == [("GET", "/api/approvals/actions", None), (method, sent, None)]
    answer = _structured(result)
    assert answer["approval_id"] == pending["approval_id"] and answer["decide_in"] == "miserver", answer
    if tool == "miserver_delete_probe_session":
        assert backend.requests[-1].url.params["events"] == "delete"


@pytest.mark.parametrize("tool,args,method,path,sent,action", CLASS2, ids=[c[0] for c in CLASS2])
def test_a_class2_delete_runs_once_when_miserver_runs_it(world, tool, args, method, path, sent, action):
    """The operator's own path (and an input file): miServer answers 200 and the tool answers its data."""
    result, calls = _call(world, tool, args, routes=((method, path),), actions=[action])
    assert calls == [("GET", "/api/approvals/actions", None), (method, sent, None)], calls
    assert _structured(result) == _data(f"{method} {path}")


@pytest.mark.parametrize("tool,args,method,path,sent,action", CLASS2, ids=[c[0] for c in CLASS2])
def test_a_miserver_without_the_action_is_refused_and_nothing_is_deleted(world, tool, args, method, path, sent, action):
    """FPRD §7 fail closed: a queue that does not list the action answers `millm_has_no_approval_queue`."""
    result, calls = _call(world, tool, args, actions=["model_load"])
    assert calls == [("GET", "/api/approvals/actions", None)], calls
    answer = _structured(result)
    assert answer["refused"] == "millm_has_no_approval_queue" and answer["action"] == action, answer


def test_the_probe_session_delete_keeps_events_by_default(world):
    _call(world, "miserver_delete_probe_session", {"session_id": "ps_1"},
          routes=(("DELETE", "/api/probes/sessions/{session_id}"),), actions=["probe_session_delete"])
    backend, _servers = world
    assert backend.requests[-1].url.params["events"] == "keep"


def test_a_batch_file_in_use_is_miservers_refusal(world):
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions(["batch_output_delete"])))
    backend.answer("DELETE", "/v1/files/{file_id}",
                   {"error": {"message": "File file-1 is in use by batch batch_1", "type": "invalid_request_error",
                              "code": "file_in_use", "param": "file_id"}}, status=409)
    result = mcp_drive.call(mcp_drive.build_category("miserver_inference"), "miserver_delete_batch_file",
                            {"file_id": "file-1", **PERM})
    answer = _structured(result)
    assert (answer["refused"], answer["status_code"]) == ("millm_refused", 409), answer
    assert "batch_1" in answer["message"]


# ── the schemas (FR-5, FR-20, FR-21, FR-28) ────────────────────────────────────────────────────────────────────


def test_no_new_or_changed_tool_takes_a_token(world):
    wire = _wire(world)
    for tool in [*TOOLS, *CHANGED]:
        props = wire[tool].input_schema.get("properties", {})
        assert not [p for p in props if "token" in p.lower()], (tool, sorted(props))


def test_the_hf_token_check_takes_no_arguments(world):
    assert _wire(world)["miserver_test_hf_token"].input_schema.get("properties", {}) == {}


#: FR-28: each class-3 tool's acknowledgement argument and its default.
ACKNOWLEDGEMENTS = {
    "miserver_steering": ["acknowledge_live_change"],
    "miserver_monitoring": ["acknowledge_live_change", "acknowledge_permanent"],
    "miserver_sae": ["acknowledge_permanent"],
    "miserver_model_lock": ["acknowledge_live_change"],
    "miserver_set_environment": ["acknowledge_live_change"],
    "miserver_delete_batch_file": ["acknowledge_permanent"],
    "miserver_attach_sae": ["acknowledge_live_change"],
    "miserver_detach_sae": ["acknowledge_live_change"],
}


def test_each_class3_acknowledgement_is_a_false_by_default_boolean(world):
    from src.mcp_server.tools import miserver_runtime  # noqa: F401  (the module that declares the shared words)

    _backend, servers = world
    wire = {**_wire(world)}
    for tool, flags in ACKNOWLEDGEMENTS.items():
        props = wire[tool].input_schema["properties"]
        for flag in flags:
            assert props[flag]["type"] == "boolean" and props[flag]["default"] is False, (tool, flag, props[flag])
        assert not set(wire[tool].input_schema.get("required", [])) & set(flags), tool


def test_each_class2_tool_has_its_relayed_action():
    from src.mcp_server.tools.miserver_approvals import RELAYED_ACTIONS

    assert RELAYED_ACTIONS["miserver_delete_probe_session"] == "probe_session_delete"
    assert RELAYED_ACTIONS["miserver_delete_batch_file"] == "batch_output_delete"


def test_the_descriptions_say_what_an_agent_must_know(world):
    wire = _wire(world)
    steering = wire["miserver_steering"].description
    assert "EVERY client" in steering and "FIRST attached SAE" in steering and "miserver_generate" in steering
    assert "NOT a lease" in wire["miserver_model_lock"].description
    assert "miserver_list_saes" in wire["miserver_sae"].description  # poll after a download
    assert "waits for the operator" in wire["miserver_delete_probe_session"].description
    assert "miserver_set_telemetry" in wire["miserver_set_environment"].description


def test_an_unknown_probe_session_is_miservers_refusal(world):
    """miServer refuses an unknown session `404 PROBE_SESSION_NOT_FOUND` before it files an approval: structured."""
    backend, _servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions(["probe_session_delete"])))
    backend.answer("DELETE", "/api/probes/sessions/{session_id}",
                   {"success": False, "data": None,
                    "error": {"code": "PROBE_SESSION_NOT_FOUND", "message": "No probe session ps_x", "details": {}}},
                   status=404)
    result = mcp_drive.call(mcp_drive.build_category("miserver_probes"), "miserver_delete_probe_session",
                            {"session_id": "ps_x"})
    answer = _structured(result)
    assert (answer["refused"], answer["status_code"], answer["code"]) == ("millm_refused", 404,
                                                                         "PROBE_SESSION_NOT_FOUND"), answer


@pytest.mark.parametrize("tool,args,field", [
    ("miserver_delete_probe_session", {}, "session_id"),
    ("miserver_delete_batch_file", {**PERM}, "file_id"),
])
@pytest.mark.parametrize("bad", ["../profiles/p1#", "..", "a?events=delete"])
def test_a_class2_id_cannot_change_the_route(world, tool, args, field, bad):
    """W-6 review F1's rule on the two class-2 deletes: only miServer's queue is read, no DELETE is sent."""
    _result, calls = _call(world, tool, {field: bad, **args}, actions=[RELAYED[tool]])
    assert [c for c in calls if c[0] != "GET"] == [], calls


RELAYED = {"miserver_delete_probe_session": "probe_session_delete", "miserver_delete_batch_file": "batch_output_delete"}
