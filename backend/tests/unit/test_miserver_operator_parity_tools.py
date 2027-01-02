"""The operator's SAE and profile controls as `miserver_*` tools (train W-6, operator decision UI-MCP-PARITY, 2026-11-29;
miServer MCP contract v1.34, its train S-5).

Six tools over routes miServer already serves and its admin UI already uses, none gated by miServer's approval queue:
`miserver_list_saes`, `miserver_attach_sae` (one SAE, or the multi-SAE set), `miserver_detach_sae`,
`miserver_update_profile`, `miserver_delete_profile` (category `miserver_runtime`) and `miserver_delete_cluster`
(`miserver_clusters`). Live check 3.3 (suite click session 2026-11-29) stopped because none of them existed.

Every assertion is through the LIVE registry: the built server's `tools/list` (as an agent reads it), and each call
through the SDK client (which validates the answer against the tool's advertised output schema) over the real
`MiServerClient` and a per-route fake answering miServer's own recorded answers (`miserver_answers_recorded_044.json`,
re-recorded from S-5). Each case asserts the route, the exact JSON body and that it is the ONE miServer call made.

Controls (train W-6 record, `0xcc/reviews/train_w6_2026-11-30.md`): each registration line removed, each payload
broken, the acknowledgement checks removed, and the empty-id check removed: every one red here.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any

import pytest

from tests.support import mcp_drive

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "miserver_answers_recorded_044.json"
SIX = {
    "miserver_list_saes": "miserver_runtime",
    "miserver_attach_sae": "miserver_runtime",
    "miserver_detach_sae": "miserver_runtime",
    "miserver_update_profile": "miserver_runtime",
    "miserver_delete_profile": "miserver_runtime",
    "miserver_delete_cluster": "miserver_clusters",
}


@functools.lru_cache(maxsize=1)
def _recorded() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))["answers"]


def _answer(key: str) -> tuple[int, Any]:
    entry = _recorded()[key]
    return int(entry["status"]), entry["body"]


@pytest.fixture(scope="module")
def world():
    """One per-route fake and the two categories' built servers, for the module."""
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.RouteBackend()
        with mcp_drive.patched_routes(mp, backend):
            servers = {c: mcp_drive.build_category(c) for c in sorted(set(SIX.values()))}
            yield backend, servers
            backend.unmapped.clear()


def _miserver_calls(backend: mcp_drive.RouteBackend) -> list[tuple[str, str, Any]]:
    return [(m, p, body) for m, p, body in backend.calls if not p.endswith("/health")]


#: ENH-014 PW1 FR-6 (decision D14b, train PW1r): attach and detach change what every client is served (class 3).
ACK = {"acknowledge_live_change": True}


def _call(world, tool: str, args: dict, *, route: tuple[str, str] | None = None):
    """Call `tool` on its category's built server; `route` = (METHOD, contract key path) it should reach."""
    backend, servers = world
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear()
    if route is not None:
        status, body = _answer(f"{route[0]} {route[1]}")
        backend.answer(route[0], route[1], body, status=status)
    result = mcp_drive.call(servers[SIX[tool]], tool, args)
    assert not backend.unmapped, sorted(backend.unmapped)
    return result, _miserver_calls(backend)


# ── the live registry ────────────────────────────────────────────────────────────────────────────────────────


def test_the_six_tools_are_on_the_built_servers_tools_list(world):
    _backend, servers = world
    listed = {name: category for category, mcp in servers.items() for name in (t.name for t in mcp_drive.wire_tools(mcp))}
    for tool, category in SIX.items():
        assert listed.get(tool) == category, (tool, listed.get(tool))


def test_the_six_tools_are_on_the_deployed_registry():
    from tests.support.live_registry import deployed_tools

    mp = pytest.MonkeyPatch()
    try:
        assert set(SIX) <= deployed_tools(mp)
    finally:
        mp.undo()


def test_the_three_route_families_are_covered_by_exactly_these_tools():
    """The routes each tool calls, from the one route walker joined to the live registry: nothing else writes them.
    A prohibition, so over every tool the build can register, deployed or not (W-7 review F2)."""
    from tests.support.live_registry import called_routes, every_category_tools

    mp = pytest.MonkeyPatch()
    try:
        covered = called_routes(every_category_tools(mp), "miserver")
    finally:
        mp.undo()
    writes = {k: sorted(v) for k, v in covered.items()
              if (k[1].startswith("/api/saes") or k[1].startswith("/api/profiles/{}") or k[1] == "/api/clusters/{}")
              and k[0] != "GET"} | {k: sorted(v) for k, v in covered.items() if k == ("GET", "/api/saes")}
    assert writes == {
        ("GET", "/api/saes"): ["miserver_list_saes"],
        ("POST", "/api/saes/{}/attach"): ["miserver_attach_sae"],
        ("POST", "/api/saes/attach-set"): ["miserver_attach_sae"],
        ("POST", "/api/saes/{}/detach"): ["miserver_detach_sae"],
        ("PATCH", "/api/profiles/{}"): ["miserver_update_profile"],
        ("DELETE", "/api/profiles/{}"): ["miserver_delete_profile"],
        ("DELETE", "/api/clusters/{}"): ["miserver_delete_cluster"],
        ("POST", "/api/profiles/{}/activate"): ["miserver_activate_profile"],
        ("POST", "/api/profiles/{}/deactivate"): ["miserver_deactivate_profile"],
        # ENH-014 PW1 (train PW1r): the family tools' writes under the same prefixes
        # (test_miserver_parity_wave1_tools.py pins every PW1 route to its tool)
        ("POST", "/api/saes/download"): ["miserver_sae"],
        ("POST", "/api/saes/preview"): ["miserver_sae"],
        ("POST", "/api/saes/{}/cancel"): ["miserver_sae"],
        ("DELETE", "/api/saes/{}"): ["miserver_sae"],
        ("POST", "/api/saes/steering"): ["miserver_steering"],
        ("POST", "/api/saes/steering/batch"): ["miserver_steering"],
        ("DELETE", "/api/saes/steering/{}"): ["miserver_steering"],
        ("DELETE", "/api/saes/steering"): ["miserver_steering"],
        ("POST", "/api/saes/steering/enable"): ["miserver_steering"],
        ("POST", "/api/saes/steering/disable"): ["miserver_steering"],
    }, writes


# ── each tool: route, payload, one call, the answer through the output schema ────────────────────────────────


def _structured(result) -> dict:
    assert not result.is_error, result.content[0].text[:500]
    return {k: v for k, v in result.structured_content.items() if k not in ("next_steps", "approval")}


def _data(key: str) -> Any:
    _status, body = _answer(key)
    return body["data"]


def test_list_saes_reads_the_list_once(world):
    result, calls = _call(world, "miserver_list_saes", {}, route=("GET", "/api/saes"))
    assert calls == [("GET", "/api/saes", None)]
    assert _structured(result) == _data("GET /api/saes")


def test_attach_one_sae_posts_its_layer_once(world):
    result, calls = _call(world, "miserver_attach_sae", {"sae_id": "sae_gamma", "layer": 1, **ACK},
                          route=("POST", "/api/saes/{sae_id}/attach"))
    assert calls == [("POST", "/api/saes/sae_gamma/attach", {"layer": 1})]
    assert _structured(result) == _data("POST /api/saes/{sae_id}/attach")


def test_attach_a_set_posts_the_items_once(world):
    saes = [{"sae_id": "sae_gamma", "layer": 0}, {"sae_id": "sae_delta", "layer": 1}]
    result, calls = _call(world, "miserver_attach_sae", {"saes": saes, **ACK}, route=("POST", "/api/saes/attach-set"))
    assert calls == [("POST", "/api/saes/attach-set", {"saes": saes})]
    assert _structured(result) == _data("POST /api/saes/attach-set")


def test_detach_posts_once_with_no_body(world):
    result, calls = _call(world, "miserver_detach_sae", {"sae_id": "sae_gamma", **ACK},
                          route=("POST", "/api/saes/{sae_id}/detach"))
    assert calls == [("POST", "/api/saes/sae_gamma/detach", None)]
    assert _structured(result) == _data("POST /api/saes/{sae_id}/detach")


def test_update_profile_re_points_a_cluster_with_only_the_named_fields(world):
    """Live check 3.3's step: the cluster bound to X re-pointed at Y, at Y's layer."""
    result, calls = _call(world, "miserver_update_profile",
                          {"profile_id": "prof_c1", "sae_id": "sae_y", "layer": 12},
                          route=("PATCH", "/api/profiles/{profile_id}"))
    assert calls == [("PATCH", "/api/profiles/prof_c1", {"sae_id": "sae_y", "layer": 12})]
    assert _structured(result) == _data("PATCH /api/profiles/{profile_id}")


def test_update_profile_sends_every_field_under_the_routes_own_keys(world):
    args = {"profile_id": "prof_m1", "name": "n", "description": "d", "steering": {"5": 2.0, "12": -1.5},
            "model_id": "m", "sae_id": "s", "layer": 0, "barrier_ids": ["pr_b1"]}
    _result, calls = _call(world, "miserver_update_profile", args, route=("PATCH", "/api/profiles/{profile_id}"))
    assert calls == [("PATCH", "/api/profiles/prof_m1",
                      {"name": "n", "description": "d", "steering": {"5": 2.0, "12": -1.5}, "model_id": "m",
                       "sae_id": "s", "layer": 0, "barrier_ids": ["pr_b1"]})]


@pytest.mark.parametrize("ids", [["pr_b1", "pr_b2"], []])
def test_update_profile_scopes_steering_barriers(world, ids):
    """070 F-7: miServer steers with a barrier only while the active profile's `barrier_ids` names it, and only its
    admin UI could set that list: an agent's approved arm steered nothing. [] clears the list, so it must be sent."""
    _result, calls = _call(world, "miserver_update_profile", {"profile_id": "prof_m1", "barrier_ids": ids},
                           route=("PATCH", "/api/profiles/{profile_id}"))
    assert calls == [("PATCH", "/api/profiles/prof_m1", {"barrier_ids": ids})]


def test_delete_profile_deletes_once_when_acknowledged(world):
    result, calls = _call(world, "miserver_delete_profile", {"profile_id": "prof_m1", "acknowledge_permanent": True},
                          route=("DELETE", "/api/profiles/{profile_id}"))
    assert calls == [("DELETE", "/api/profiles/prof_m1", None)]
    assert _structured(result) == _data("DELETE /api/profiles/{profile_id}")


def test_delete_cluster_deletes_once_when_acknowledged(world):
    result, calls = _call(world, "miserver_delete_cluster", {"cluster_id": "prof_c1", "acknowledge_permanent": True},
                          route=("DELETE", "/api/clusters/{cluster_id}"))
    assert calls == [("DELETE", "/api/clusters/prof_c1", None)]
    assert _structured(result) == _data("DELETE /api/clusters/{cluster_id}")


# ── refusals before anything is sent ─────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tool,args,key,value", [
    ("miserver_delete_profile", {"profile_id": "prof_m1"}, "refused", "delete_not_acknowledged"),
    ("miserver_delete_cluster", {"cluster_id": "prof_c1"}, "refused", "delete_not_acknowledged"),
    ("miserver_update_profile", {"profile_id": "prof_m1"}, "refused", "nothing_to_change"),
    ("miserver_update_profile", {"profile_id": "prof_m1", "sae_id": "  "}, "error", None),
    ("miserver_attach_sae", {"sae_id": "sae_gamma"}, "error", None),
    ("miserver_attach_sae", {}, "error", None),
    ("miserver_attach_sae", {"sae_id": "a", "layer": 1, "saes": [{"sae_id": "b", "layer": 1}]}, "error", None),
    ("miserver_attach_sae", {"saes": [{"sae_id": "b", "layer": 1}], "layer": 1}, "error", None),
    ("miserver_attach_sae", {"saes": []}, "error", None),
    # W-6 review (survivors G-set-max, G-blank-attach): over miServer's 16-item bound, and a blank single id
    ("miserver_attach_sae", {"saes": [{"sae_id": f"s{i}", "layer": 1} for i in range(17)]}, "error", None),
    ("miserver_attach_sae", {"sae_id": "  ", "layer": 1}, "error", None),
    # survivor G-both-modes: both modes and no `layer`, so only the exactly-one check refuses it
    ("miserver_attach_sae", {"sae_id": "a", "saes": [{"sae_id": "b", "layer": 1}]}, "error", None),
    # ENH-014 PW1 FR-6 (D14b, train PW1r): each mode of attach, and detach, without the acknowledgement
    ("miserver_attach_sae", {"sae_id": "sae_gamma", "layer": 1}, "refused", "live_change_not_acknowledged"),
    ("miserver_attach_sae", {"saes": [{"sae_id": "b", "layer": 1}]}, "refused", "live_change_not_acknowledged"),
    ("miserver_detach_sae", {"sae_id": "sae_gamma"}, "refused", "live_change_not_acknowledged"),
])
def test_a_refusal_sends_nothing(world, tool, args, key, value):
    result, calls = _call(world, tool, args)
    assert calls == [], calls
    answer = _structured(result)
    assert key in answer, answer
    if value is not None:
        assert answer[key] == value
    assert "Nothing was sent" in json.dumps(answer)


def test_the_update_descriptions_say_how_a_re_pointed_cluster_is_judged(world):
    """The agent must learn at the tool that the swap is judged against the definition (LATE-BIND-SWAP-READING)."""
    _backend, servers = world
    tools = {t.name: t for t in mcp_drive.wire_tools(servers["miserver_runtime"])}
    text = tools["miserver_update_profile"].description
    for phrase in ("DEFINITION", "LATE-BIND-SWAP-READING", "VALIDATION_ERROR", "import_sae_id", "SAE_NOT_ATTACHED"):
        assert phrase in text, phrase
    assert "NOT miWorkbench" in tools["miserver_list_saes"].description


def test_the_tool_and_the_recipe_say_to_send_layer_with_sae_id(world):
    """Live check 3.3 (W-6 review, point 4): X is attached at L13 and Y at L12. Re-pointing the cluster with `sae_id`
    alone leaves the row at L13, where no Y is attached, so its activation is refused `SAE_NOT_ATTACHED` (miServer
    `services/profile_targeting.py` matches the row's own `sae_id` AND `layer`). An agent learns to send `layer` from
    three places: the tool's description, the `layer` argument's description and the serving recipe. Each is pinned.
    Controls (review record `0xcc/reviews/train_w6_review_2026-11-30.md`, D-desc-layer, D-param-layer, D-howto-layer):
    each sentence removed → red."""
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server

    _backend, servers = world
    tool = {t.name: t for t in mcp_drive.wire_tools(servers["miserver_runtime"])}["miserver_update_profile"]
    assert "(`sae_id`, with `layer` when it differs)" in tool.description
    assert "SAE_NOT_ATTACHED" in tool.description
    assert ("name it with `sae_id` when the SAEs sit at different layers"
            in tool.input_schema["properties"]["layer"]["description"])
    mcp, _ = build_server(MCPSettings(tool_categories="read", allow_anonymous=True, _env_file=None,
                                      **mcp_drive.placeholder_overrides()), stdio=True)
    guidance = mcp_drive.call(mcp, "miworkbench_howto", {"topic": "serving"}).structured_content["guidance"]
    assert "miserver_update_profile(profile_id=<cluster id>, sae_id=..., layer=...)" in guidance
    assert "re-point `layer` with `sae_id`" in guidance
