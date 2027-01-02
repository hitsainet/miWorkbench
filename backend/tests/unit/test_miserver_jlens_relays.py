"""ENH-016 051 task 5.0 (FR-051.15 to FR-051.16a; R3, R4): the `miserver_jlens` relays.

miServer's MCP contract v1.37 §4 `miserver_jlens` (miServer 046) lists nine tools. Through the LIVE registry (the
category's built server over the real `MiServerClient` and a per-route fake miServer): the registered set EQUALS the
contract's; each tool sends its one request (method, path, body) exactly once; a delete without
`acknowledge_permanent` sends nothing; the three gated tools read miServer's approval queue first and relay the pending
answer with `decide_in: "miserver"`; with `MISERVER_API_URL` unset the category is absent; and `409
MODEL_NOT_RESIDENT` / `409 JLENS_NOT_MOUNTED` reach the caller as their structured refusals (R4).

FTASKS 5.1's `test_miserver_jlens_absent.py` never existed on this branch: miServer's routes were in its contract
(v1.37, branch `feat/enh016-046`) when the relays were written, so the presence tests below replace it.

Controls (0xcc/reviews/051_implementation_controls_2026-12-10.md): M15 remove the category from
`MISERVER_CATEGORY_MODULES`, then from `k8s/base/mcp.yaml`; M16/M23 remove the registration of
`miserver_delete_jlens_lens` (R3's named extra; `miserver_get_jlens_profile` is miServer 048's and joins this module
with 048's routes), then of `miserver_get_jlens_lens`; M25 the mount relay re-raises instead of calling `refusal()`.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.support import mcp_drive
from tests.support.miserver_fakes import approval_actions, envelope, pending_data

CATEGORY = "miserver_jlens"
LENS = "jl_0000000000c1"

#: miServer MCP contract v1.37 §4 `miserver_jlens` (read 2026-12-10 from miServer `feat/enh016-046` `ee49c33d`).
CONTRACT_TOOLS = {
    "miserver_list_jlens_lenses", "miserver_import_jlens_lens", "miserver_get_jlens_lens",
    "miserver_delete_jlens_lens", "miserver_mount_jlens_lens", "miserver_unmount_jlens_lens",
    "miserver_request_jlens_ungated_override", "miserver_revoke_jlens_ungated_override", "miserver_jlens_readout",
    # v1.38 (047, ledger row 047-2): watchlists
    "miserver_import_watchlist", "miserver_list_watchlists", "miserver_get_watchlist", "miserver_arm_watchlist",
    "miserver_disarm_watchlist", "miserver_delete_watchlist", "miserver_watchlist_events",
    "miserver_get_watchlist_event", "miserver_clear_watchlist_events",
    # v1.39 (048, ledger row 048-2): intervention profiles
    "miserver_import_jlens_profile", "miserver_list_jlens_profiles", "miserver_get_jlens_profile",
    "miserver_activate_jlens_profile", "miserver_deactivate_jlens_profile", "miserver_delete_jlens_profile",
    # v1.50 (Hub profiles, 2026-12-18): the index beside a published lens and one listed file imported
    "miserver_list_jlens_hub_documents", "miserver_import_jlens_hub_document",
    # v1.51 (write-level scope, 2026-12-19)
    "miserver_set_jlens_profile_scope",
    # v1.52 (demo gap G1, 2026-12-19)
    "miserver_rename_jlens_profile",
}
WL = "jw_0000000000a1"
PROF = "jp_0000000000b1"
ENTRY = {"document": {"name": "w"}, "scoring": {"concepts": [{"token_ids": [7], "threshold": 0.5}]}}
PROFILE_DOC = {"kind": "miworkbench.jlens-intervention-profile/v1", "name": "p"}

#: tool → (arguments, method, path sent, body sent)
CALLS = {
    "miserver_list_jlens_lenses": ({}, "GET", "/api/jlens/lenses", None),
    "miserver_import_jlens_lens": ({"hub": {"repo_id": "org/lenses", "path_in_repo": "m/jlens"}}, "POST",
                                   "/api/jlens/lenses/import", {"hub": {"repo_id": "org/lenses",
                                                                        "path_in_repo": "m/jlens"}}),
    "miserver_get_jlens_lens": ({"lens_id": LENS}, "GET", f"/api/jlens/lenses/{LENS}", None),
    "miserver_delete_jlens_lens": ({"lens_id": LENS, "acknowledge_permanent": True}, "DELETE",
                                   f"/api/jlens/lenses/{LENS}", None),
    "miserver_unmount_jlens_lens": ({"lens_id": LENS}, "POST", f"/api/jlens/lenses/{LENS}/unmount", None),
    "miserver_jlens_readout": ({"lens_id": LENS, "text": "hello", "top_n": 4}, "POST", "/api/jlens/readout",
                               {"lens_id": LENS, "text": "hello", "top_n": 4}),
    "miserver_import_watchlist": ({"entry": ENTRY}, "POST", "/api/jlens/watchlists/import", ENTRY),
    "miserver_list_watchlists": ({}, "GET", "/api/jlens/watchlists", None),
    "miserver_get_watchlist": ({"watchlist_id": WL}, "GET", f"/api/jlens/watchlists/{WL}", None),
    "miserver_disarm_watchlist": ({"watchlist_id": WL}, "POST", f"/api/jlens/watchlists/{WL}/disarm", None),
    "miserver_delete_watchlist": ({"watchlist_id": WL, "acknowledge_permanent": True}, "DELETE",
                                  f"/api/jlens/watchlists/{WL}", None),
    "miserver_watchlist_events": ({}, "GET", "/api/jlens/watch-events", None),
    "miserver_get_watchlist_event": ({"event_id": 42}, "GET", "/api/jlens/watch-events/42", None),
    "miserver_clear_watchlist_events": ({"watchlist_id": WL}, "DELETE", "/api/jlens/watch-events", None),
    "miserver_import_jlens_profile": ({"document": PROFILE_DOC}, "POST", "/api/jlens/profiles/import", PROFILE_DOC),
    "miserver_list_jlens_profiles": ({}, "GET", "/api/jlens/profiles", None),
    "miserver_list_jlens_hub_documents": ({"repo_id": "o/r", "path_in_repo": "m/jlens/s", "revision": "v1"}, "GET",
                                          "/api/jlens/hub-documents", None),
    "miserver_import_jlens_hub_document": ({"repo_id": "o/r", "path_in_repo": "m/jlens/s", "file": "profiles/a.json",
                                            "revision": "c" * 40}, "POST", "/api/jlens/hub-documents/import",
                                           {"repo_id": "o/r", "path_in_repo": "m/jlens/s", "file": "profiles/a.json",
                                            "revision": "c" * 40}),
    "miserver_get_jlens_profile": ({"profile_id": PROF}, "GET", f"/api/jlens/profiles/{PROF}", None),
    "miserver_set_jlens_profile_scope": ({"profile_id": PROF, "scope": "write"}, "POST",
                                         f"/api/jlens/profiles/{PROF}/scope", {"scope": "write"}),
    "miserver_rename_jlens_profile": ({"profile_id": PROF, "name": "cisco-juniper-16-23"}, "PATCH",
                                      f"/api/jlens/profiles/{PROF}", {"name": "cisco-juniper-16-23"}),
    "miserver_deactivate_jlens_profile": ({"profile_id": PROF}, "POST", f"/api/jlens/profiles/{PROF}/deactivate",
                                          None),
    "miserver_delete_jlens_profile": ({"profile_id": PROF, "acknowledge_permanent": True}, "DELETE",
                                      f"/api/jlens/profiles/{PROF}", None),
}

#: the contract key of each tool whose sent path carries an id
CONTRACT_PATH = {
    "miserver_get_jlens_lens": "/api/jlens/lenses/{lens_id}",
    "miserver_delete_jlens_lens": "/api/jlens/lenses/{lens_id}",
    "miserver_unmount_jlens_lens": "/api/jlens/lenses/{lens_id}/unmount",
    "miserver_get_watchlist": "/api/jlens/watchlists/{watchlist_id}",
    "miserver_disarm_watchlist": "/api/jlens/watchlists/{watchlist_id}/disarm",
    "miserver_delete_watchlist": "/api/jlens/watchlists/{watchlist_id}",
    "miserver_get_watchlist_event": "/api/jlens/watch-events/{event_id}",
    "miserver_get_jlens_profile": "/api/jlens/profiles/{profile_id}",
    "miserver_set_jlens_profile_scope": "/api/jlens/profiles/{profile_id}/scope",
    "miserver_rename_jlens_profile": "/api/jlens/profiles/{profile_id}",
    "miserver_deactivate_jlens_profile": "/api/jlens/profiles/{profile_id}/deactivate",
    "miserver_delete_jlens_profile": "/api/jlens/profiles/{profile_id}",
}

#: tool → (arguments, approval action, method, path sent, body sent)
GATED = {
    "miserver_mount_jlens_lens": ({"lens_id": LENS, "place_all": True}, "jlens_mount", "POST",
                                  f"/api/jlens/lenses/{LENS}/mount", {"place_all": True}),
    "miserver_request_jlens_ungated_override": ({"lens_id": LENS, "use_class": "watch", "reason": "pilot"},
                                                "jlens_ungated_use", "POST", f"/api/jlens/lenses/{LENS}/override",
                                                {"use_class": "watch", "reason": "pilot"}),
    "miserver_revoke_jlens_ungated_override": ({"lens_id": LENS, "use_class": "intervene"}, "jlens_override_revoke",
                                               "DELETE", f"/api/jlens/lenses/{LENS}/override/intervene", None),
    "miserver_arm_watchlist": ({"watchlist_id": WL, "windows": ["prompt"], "reason": "pilot"}, "jlens_ungated_use",
                               "POST", f"/api/jlens/watchlists/{WL}/arm", {"windows": ["prompt"], "reason": "pilot"}),
    "miserver_activate_jlens_profile": ({"profile_id": PROF, "acknowledge_layer_budget": True, "reason": "pilot"},
                                        "jlens_intervention_activate", "POST", f"/api/jlens/profiles/{PROF}/activate",
                                        {"acknowledge_layer_budget": True, "reason": "pilot"}),
}


@pytest.fixture(scope="module")
def world():
    with pytest.MonkeyPatch.context() as mp:
        backend = mcp_drive.RouteBackend()
        with mcp_drive.patched_routes(mp, backend):
            yield backend, mcp_drive.build_category(CATEGORY)
            backend.unmapped.clear()


def _calls(backend):
    return [(m, p, body) for m, p, body in backend.calls if not p.endswith("/health")]


def _reset(backend):
    backend.routes.clear(), backend.calls.clear(), backend.unmapped.clear(), backend.requests.clear()


def _structured(result) -> dict:
    assert not result.is_error, result.content[0].text[:500]
    return {k: v for k, v in result.structured_content.items() if k not in ("next_steps", "approval")}


# ── the set equals the contract ───────────────────────────────────────────────────────────────────────────────


def test_the_category_lists_exactly_the_contracts_tools(world):
    _backend, mcp = world
    assert {t.name for t in mcp_drive.wire_tools(mcp)} == CONTRACT_TOOLS


def test_the_tools_are_on_the_deployed_registry():
    """The DEPLOYED shape (`k8s/base/mcp.yaml`'s categories): every relay is reachable there."""
    from tests.support.live_registry import deployed_tools

    mp = pytest.MonkeyPatch()
    try:
        assert CONTRACT_TOOLS <= deployed_tools(mp)
    finally:
        mp.undo()


def test_named_extras_present(world):
    """R3: the delete (miServer PD-046-7) is in the live registry and sends its ONE request with the caller's id."""
    backend, mcp = world
    assert "miserver_delete_jlens_lens" in {t.name for t in mcp_drive.wire_tools(mcp)}
    _reset(backend)
    backend.answer("DELETE", "/api/jlens/lenses/{}", envelope({"lens_id": LENS, "lens_sha256": "2" * 64}))
    result = mcp_drive.call(mcp, "miserver_delete_jlens_lens", {"lens_id": LENS, "acknowledge_permanent": True})
    assert _calls(backend) == [("DELETE", f"/api/jlens/lenses/{LENS}", None)]
    assert _structured(result) == {"lens_id": LENS, "lens_sha256": "2" * 64}


def _miserver_contract_tools(repo: Path) -> set[str]:
    text = (repo / "docs" / "mcp-contract.md").read_text(encoding="utf-8")
    start = text.index("### `miserver_jlens`")
    end = text.find("\n### ", start + 1)
    section = text[start:end if end != -1 else None]
    return set(re.findall(r"^\| `(miserver_[a-z_]+)`(?: \(v[0-9.]+\))? \|", section, flags=re.M))


def test_the_set_equals_the_siblings_contract():
    """Cross-repo: the set equals the `miserver_jlens` table of miServer's own `docs/mcp-contract.md`. Skips loudly
    without the sibling; fails under the require switch."""
    from tests.support.cross_repo import require_cross_repo
    from tests.support.sibling_repos import MISERVER_CANDIDATES, sibling_repo_of

    repo = sibling_repo_of(MISERVER_CANDIDATES)
    contract = repo / "docs" / "mcp-contract.md"
    if not contract.is_file() or "### `miserver_jlens`" not in contract.read_text(encoding="utf-8"):
        reason = f"no miServer contract with a miserver_jlens section at {contract} (set MISERVER_REPO)"
        if require_cross_repo():
            pytest.fail(reason)
        pytest.skip(f"UNVERIFIED, not verified-clean: {reason}")
    assert _miserver_contract_tools(repo) == CONTRACT_TOOLS


# ── payload and call count ────────────────────────────────────────────────────────────────────────────────────


#: the paged lists (`PageResponse`): their contract answer carries `meta`
PAGED = {"GET /api/jlens/watchlists", "GET /api/jlens/watch-events"}


def _route_answer(key: str):
    """The route's complete sample plus, for a page, the `meta` its contract requires."""
    import copy

    from tests.unit.test_miserver_parity_wave1_tools import _answer

    status, answer = _answer(key)
    answer = copy.deepcopy(answer)
    if key in PAGED:
        answer["meta"] = {"next": None, "limit": 100}
    return status, answer


@pytest.mark.parametrize("tool", sorted(CALLS))
def test_each_tool_sends_its_one_request(world, tool):
    backend, mcp = world
    args, method, path, body = CALLS[tool]
    _reset(backend)
    from tests.unit.test_miserver_parity_wave1_tools import _answer, _data

    contract_path = CONTRACT_PATH.get(tool, path)
    status, answer = _route_answer(f"{method} {contract_path}")  # a complete sample of the route's contract answer
    backend.answer(method, path, answer, status=status)
    result = mcp_drive.call(mcp, tool, args)
    assert _calls(backend) == [(method, path, body)], tool
    data = answer["data"] if isinstance(answer, dict) and "success" in answer else answer
    got = _structured(result)
    assert (got["result"] if isinstance(data, list) else got) == data, tool


@pytest.mark.parametrize("tool,args", [("miserver_delete_jlens_lens", {"lens_id": LENS}),
                                       ("miserver_delete_watchlist", {"watchlist_id": WL}),
                                       ("miserver_delete_jlens_profile", {"profile_id": PROF})])
def test_a_delete_without_the_acknowledgement_sends_nothing(world, tool, args):
    backend, mcp = world
    _reset(backend)
    result = mcp_drive.call(mcp, tool, args)
    assert _calls(backend) == []
    answer = _structured(result)
    assert answer["refused"] == "delete_not_acknowledged" and answer["argument"] == "acknowledge_permanent"


@pytest.mark.parametrize("tool", sorted(GATED))
def test_a_gated_tool_reads_the_queue_and_relays_the_pending_answer(world, tool):
    backend, _mcp = world
    args, action, method, path, body = GATED[tool]
    _reset(backend)
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions([action])))
    pending = pending_data(action=action, approval_id="apr_" + "a" * 32)
    backend.answer(method, path, envelope(pending), status=202, headers={"X-miLLM-Approval": "pending"})
    result = mcp_drive.call(mcp_drive.build_category(CATEGORY), tool, args)
    assert _calls(backend) == [("GET", "/api/approvals/actions", None), (method, path, body)]
    answer = _structured(result)
    assert answer["approval_id"] == pending["approval_id"] and answer["decide_in"] == "miserver", answer


@pytest.mark.parametrize("tool", sorted(GATED))
def test_a_miserver_without_the_action_refuses_and_sends_nothing(world, tool):
    backend, _mcp = world
    args, _action, method, path, _body = GATED[tool]
    _reset(backend)
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions(["model_load"])))
    result = mcp_drive.call(mcp_drive.build_category(CATEGORY), tool, args)
    assert (method, path, _body) not in _calls(backend)
    assert result.is_error or "refused" in (result.structured_content or {})


# ── R4: the refusals in either casing ─────────────────────────────────────────────────────────────────────────


def test_mount_model_not_resident(world):
    backend, _mcp = world
    _reset(backend)
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions(["jlens_mount"])))
    backend.answer("POST", f"/api/jlens/lenses/{LENS}/mount",
                   {"success": False, "data": None,
                    "error": {"code": "MODEL_NOT_RESIDENT", "message": "load the lens's model", "details": {}}},
                   status=409)
    result = mcp_drive.call(mcp_drive.build_category(CATEGORY), "miserver_mount_jlens_lens", {"lens_id": LENS})
    answer = _structured(result)
    assert (answer["refused"], answer["next"]) == ("model_not_resident", "miserver_load_model")
    assert [c[:2] for c in _calls(backend)] == [("GET", "/api/approvals/actions"),
                                               ("POST", f"/api/jlens/lenses/{LENS}/mount")]


def test_readout_jlens_not_mounted(world):
    backend, mcp = world
    _reset(backend)
    backend.answer("POST", "/api/jlens/readout",
                   {"success": False, "data": None,
                    "error": {"code": "JLENS_NOT_MOUNTED", "message": "mount it first", "details": {}}}, status=409)
    result = mcp_drive.call(mcp, "miserver_jlens_readout", {"lens_id": LENS, "text": "hi"})
    answer = _structured(result)
    assert (answer["refused"], answer["next"]) == ("jlens_not_mounted", "miserver_mount_jlens_lens")
    assert len(_calls(backend)) == 1


def test_another_error_is_not_swallowed(world):
    backend, mcp = world
    _reset(backend)
    backend.answer("GET", f"/api/jlens/lenses/{LENS}",
                   {"success": False, "data": None, "error": {"code": "JLENS_NOT_FOUND", "message": "no lens",
                                                              "details": {}}}, status=404)
    result = mcp_drive.call(mcp, "miserver_get_jlens_lens", {"lens_id": LENS})
    assert result.is_error and "JLENS_NOT_FOUND" in result.content[0].text


# ── unavailable without miServer; the category's two registrations ────────────────────────────────────────────


# ── 047-2 / 048-2: query parameters reach the route; a clear with no scope sends nothing ─────────────────────

QUERIES = {
    "miserver_list_watchlists": ({"armed": True, "lens_sha256": "a" * 64, "cursor": "c1", "limit": 5},
                                 "/api/jlens/watchlists",
                                 {"armed": "true", "lens_sha256": "a" * 64, "cursor": "c1", "limit": "5"}),
    "miserver_watchlist_events": ({"watchlist_id": WL, "since": "2026-12-01T00:00:00+00:00", "fired_only": True,
                                   "limit": 7}, "/api/jlens/watch-events",
                                  {"watchlist_id": WL, "since": "2026-12-01T00:00:00+00:00", "fired_only": "true",
                                   "limit": "7"}),
    "miserver_clear_watchlist_events": ({"all": True}, "/api/jlens/watch-events", {"all": "true"}),
    "miserver_import_watchlist": ({"entry": ENTRY, "on_conflict": "fail"}, "/api/jlens/watchlists/import",
                                  {"on_conflict": "fail"}),
}


@pytest.mark.parametrize("tool", sorted(QUERIES))
def test_query_parameters_reach_the_route(world, tool):
    backend, mcp = world
    args, path, query = QUERIES[tool]
    _reset(backend)
    method = {"miserver_clear_watchlist_events": "DELETE", "miserver_import_watchlist": "POST"}.get(tool, "GET")
    _status, answer = _route_answer(f"{method} {path}")
    backend.answer(method, path, answer)
    result = mcp_drive.call(mcp, tool, args)
    assert not result.is_error, result.content[0].text[:300]
    sent = [r for r in backend.requests if not r.url.path.endswith("/health")]
    assert len(sent) == 1 and sent[0].method == method and sent[0].url.path == path, sent
    assert dict(sent[0].url.params) == query


def test_a_clear_without_a_scope_sends_nothing(world):
    backend, mcp = world
    _reset(backend)
    result = mcp_drive.call(mcp, "miserver_clear_watchlist_events", {})
    assert _calls(backend) == []
    assert _structured(result)["refused"] == "scope_required"


def test_unset_miserver_url_leaves_the_category_out(monkeypatch):
    import asyncio

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server

    monkeypatch.delenv("MISERVER_API_URL", raising=False)
    mcp, _ = build_server(MCPSettings(tool_categories="read,miserver_jlens", allow_anonymous=True), stdio=True)
    assert not ({t.name for t in asyncio.run(mcp.list_tools())} & CONTRACT_TOOLS)


def test_the_category_is_registered_and_deployed():
    from src.mcp_server.config import VALID_CATEGORIES
    from src.mcp_server.tools import MISERVER_CATEGORY_MODULES, miserver_jlens

    assert MISERVER_CATEGORY_MODULES.get(CATEGORY) == [miserver_jlens]
    assert CATEGORY in VALID_CATEGORIES
    manifest = (Path(__file__).resolve().parents[3] / "k8s" / "base" / "mcp.yaml").read_text(encoding="utf-8")
    categories = re.search(r'name: MCP_TOOL_CATEGORIES\s*\n(?:\s*#.*\n)*\s*value: "([^"]+)"', manifest).group(1)
    assert CATEGORY in categories.split(",")


# ── review 051-A (2026-12-10): every optional argument reaches miServer's body ───────────────────────────────────
# The CALLS table sends one argument shape per tool; a relay that dropped `token_ids`, `layers`, `types`, an import's
# `local_path` or `handoff`, or forwarded a fixed `place_all` / `use_class`, passed it. Each case asserts the body
# sent, and that it was sent once.

_HANDOFF = {"kind": "miworkbench.jlens-handoff/v1", "lens": {"shipped_lens_sha256": "3" * 64}}

BODIES = {
    "readout token_ids, layers, types": (
        "miserver_jlens_readout",
        {"lens_id": LENS, "token_ids": [1, 2, 3], "layers": [0, 5], "types": ["logit"], "top_n": 2},
        "POST", "/api/jlens/readout",
        {"lens_id": LENS, "token_ids": [1, 2, 3], "layers": [0, 5], "types": ["logit"], "top_n": 2}),
    "import local_path": ("miserver_import_jlens_lens", {"local_path": "m/jl"}, "POST", "/api/jlens/lenses/import",
                          {"local_path": "m/jl"}),
    "import handoff": ("miserver_import_jlens_lens", {"handoff": _HANDOFF}, "POST", "/api/jlens/lenses/import",
                       {"handoff": _HANDOFF}),
    "import hub revision": ("miserver_import_jlens_lens",
                            {"hub": {"repo_id": "o/l", "revision": "abc", "path_in_repo": "p"}}, "POST",
                            "/api/jlens/lenses/import", {"hub": {"repo_id": "o/l", "revision": "abc",
                                                                 "path_in_repo": "p"}}),
}


@pytest.mark.parametrize("case", sorted(BODIES))
def test_each_optional_argument_reaches_the_body(world, case):
    backend, mcp = world
    tool, args, method, path, body = BODIES[case]
    _reset(backend)
    from tests.unit.test_miserver_parity_wave1_tools import _answer

    status, answer = _answer(f"{method} {path}")  # a complete sample of the route's contract answer
    backend.answer(method, path, answer, status=status)
    result = mcp_drive.call(mcp, tool, args)
    assert not result.is_error, result.content[0].text[:300]
    assert _calls(backend) == [(method, path, body)], case


@pytest.mark.parametrize("tool,args,method,path,body", [
    ("miserver_mount_jlens_lens", {"lens_id": LENS}, "POST", f"/api/jlens/lenses/{LENS}/mount", {"place_all": False}),
    ("miserver_revoke_jlens_ungated_override", {"lens_id": LENS, "use_class": "watch"}, "DELETE",
     f"/api/jlens/lenses/{LENS}/override/watch", None),
    ("miserver_request_jlens_ungated_override", {"lens_id": LENS, "use_class": "intervene", "reason": "r2"}, "POST",
     f"/api/jlens/lenses/{LENS}/override", {"use_class": "intervene", "reason": "r2"}),
])
def test_the_gated_tools_forward_the_callers_values(world, tool, args, method, path, body):
    """The other value of each gated tool's argument (GATED sends `place_all=True`, `intervene`, `watch`)."""
    backend, _mcp = world
    action = {"miserver_mount_jlens_lens": "jlens_mount", "miserver_revoke_jlens_ungated_override":
              "jlens_override_revoke", "miserver_request_jlens_ungated_override": "jlens_ungated_use"}[tool]
    _reset(backend)
    backend.answer("GET", "/api/approvals/actions", envelope(approval_actions([action])))
    backend.answer(method, path, envelope(pending_data(action=action, approval_id="apr_" + "b" * 32)), status=202,
                   headers={"X-miLLM-Approval": "pending"})
    mcp_drive.call(mcp_drive.build_category(CATEGORY), tool, args)
    assert _calls(backend) == [("GET", "/api/approvals/actions", None), (method, path, body)]


def test_the_profile_import_passes_the_scope_query(world):
    """miServer v1.51: `scope` rides the import as its query, once; without it no query is sent (miServer's default)."""
    backend, mcp = world
    from tests.unit.test_miserver_parity_wave1_tools import _answer

    for args, expected in (({"document": PROFILE_DOC, "scope": "write"}, {"scope": "write"}),
                           ({"document": PROFILE_DOC}, {})):
        _reset(backend)
        status, answer = _route_answer("POST /api/jlens/profiles/import")
        backend.answer("POST", "/api/jlens/profiles/import", answer, status=status)
        mcp_drive.call(mcp, "miserver_import_jlens_profile", args)
        sent = [r for r in backend.requests if r.url.path == "/api/jlens/profiles/import"]
        assert len(sent) == 1 and dict(sent[0].url.params) == expected
        assert _calls(backend) == [("POST", "/api/jlens/profiles/import", PROFILE_DOC)]
