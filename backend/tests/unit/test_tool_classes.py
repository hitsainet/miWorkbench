"""045 FR-1 – FR-3: one classification table, applied to the live registry, and honest.

Every assertion reads the WIRE (`tools/list` through the SDK's in-memory client) of servers built the way production
builds them (`build_server`, one per category, placeholder product URLs), never the table alone. The honesty rules
read each tool's HTTP verbs from two recorders: `test_reachability.EXPECTED_CALLS` (payload-asserted) and the verbs
the tool actually sends through the real clients when driven over the SDK client (`tests/support/mcp_drive.py`).

Controls (record `0xcc/reviews/045_implementation_controls_2026-11-16.md`, restored from saved bytes):
  delete the `apply_tool_classes` call            → test_every_tool_is_annotated_on_the_wire red
  delete one row / add a stale row                → test_every_live_tool_has_a_row red
  skip `destructive_hint`                         → test_every_tool_is_annotated_on_the_wire red
  turn the raise into a warning                   → test_an_unclassified_tool_refuses_to_build red
  `delete_judge_prompt` → write                   → test_rules_hold[rule2] red
  `miserver_score_probes` → read                  → test_rules_hold[rule4] red
  `get_detector_success_report` → read            → test_rules_hold[rule4] red
  a gated tool → read                             → test_rules_hold[rule5] red
  drop a read tool's driven-call override         → test_rules_hold[rule6] red
  record sent verbs for read tools only           → test_rule3_reads_the_drive red (OR1-045-4)
"""
from __future__ import annotations

import re

import pytest

from tests.support import mcp_drive

#: Arguments for read tools whose generated arguments (required fields only) reach no HTTP call: a one-of choice
#: or a validated GPU UUID. Used only to record the verbs the tool sends (rule 6).
DRIVE_ARGUMENTS: dict[str, dict] = {
    "get_steering_samples": {"manifest_id": "vman_test"},
    "gpu_preflight": {"gpu": "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"},
}

#: Read-only tools that make no HTTP call at all, with the reason. Each is ALSO driven, and the test requires that
#: it really sends nothing (so a pure read that starts calling a route must earn an entry elsewhere).
NO_HTTP_READS: dict[str, str] = {
    "miworkbench_howto": "builds throwaway servers in-process and reads their registry; guidance text otherwise",
}

_DESTRUCTIVE_WORDS = ("delete", "purge", "clear", "cancel")
_READ_PREFIXES = ("get_", "list_", "search_", "find_", "read_")


def _bare(name: str) -> str:
    for prefix in ("miserver_", "dataworks_"):
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


#: Tools that send a DELETE with no `EXPECTED_CALLS` entry: rule 3 sees their DELETE only because every tool is
#: driven (R1 review fix OR1-045-4, 2026-11-16). `test_rule3_reads_the_drive` requires each to be seen.
#: `delete_experiment` and `delete_extraction` left it at train W-7: their first call only files an approval (ENH-014
#: D14 rule 2), so the drive never reaches their DELETE; `test_unrecoverable_deletes_wait.py` asserts the one DELETE each
#: sends once its approval is spent, and their rows are `_d` with `approval='call_again_with'`.
DELETE_WITHOUT_AN_ENTRY = ("cancel_steering_task", "delete_circuit", "cancel_model_download")


@pytest.fixture(scope="module")
def world():
    """Every category built, its wire tools listed, and EVERY tool's sent verbs recorded (OR1-045-4: rule 3 reads the
    verbs each tool really sends, not only the tools that have an `EXPECTED_CALLS` entry)."""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    with pytest.MonkeyPatch.context() as mp:
        # 046: the drive records the verbs each tool SENDS; its `{}` / `[]` answers are arbitrary, so it is an
        # off-contract fake, and a typed tool's client refusing them (the typing biting) does not stop the record.
        with mcp_drive.patched_http(mp, off_contract="the drive records each tool's sent verbs over arbitrary "
                                                     "answers") as backend:
            servers = mcp_drive.build_every_category()
            wire = {}
            sent: dict[str, set[str]] = {}
            for category, mcp in servers.items():
                for tool in mcp_drive.wire_tools(mcp):
                    wire[tool.name] = tool
                    if TOOL_CLASSES.get(tool.name) is None:
                        continue
                    verbs: set[str] = set()
                    for body in (mcp_drive.EMPTY_OBJECT, mcp_drive.EMPTY_LIST):
                        backend.body = body
                        backend.requests.clear()
                        args = DRIVE_ARGUMENTS.get(tool.name) or mcp_drive.sample_arguments(tool)
                        try:
                            mcp_drive.call(mcp, tool.name, args)
                        except Exception:  # noqa: BLE001 - a typed tool's client refuses `{}`; the verbs are sent
                            pass
                        verbs |= {f"{q.method} {q.url.path}" for q in backend.requests
                                  if not q.url.path.endswith("/health")}
                    sent[tool.name] = verbs
    return {"wire": wire, "sent": sent}


def _expected_verbs() -> dict[str, set[str]]:
    from tests.unit.test_reachability import EXPECTED_CALLS

    return {name: {"GET" if method == "RAW_GET" else method}
            for name, (method, _path, _kwargs, _payload) in EXPECTED_CALLS.items()}


def _verbs(world, name: str) -> set[str]:
    recorded = set(_expected_verbs().get(name, set()))
    recorded |= {v.split(" ", 1)[0] for v in world["sent"].get(name, set())}
    return recorded


def test_every_live_tool_has_a_row(world):
    """FR-1: the live names equal the table's keys, both directions (a stale row fails too)."""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    live = set(world["wire"])
    assert len(live) > 300, f"the registry was not built: {len(live)} tools"
    assert not live - set(TOOL_CLASSES), f"live tools with no row: {sorted(live - set(TOOL_CLASSES))}"
    assert not set(TOOL_CLASSES) - live, f"rows for no live tool: {sorted(set(TOOL_CLASSES) - live)}"


def test_every_tool_is_annotated_on_the_wire(world):
    """FR-2: per tool, a title and BOTH hints as booleans, equal to the table, as a client reads them."""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    wrong = []
    for name, tool in world["wire"].items():
        row = TOOL_CLASSES[name]
        ann = tool.annotations
        if (not tool.title or tool.title != row.title or ann is None or ann.title != row.title
                or ann.read_only_hint is not (row.kind == "read")
                or ann.destructive_hint is not (row.kind == "destructive")):
            wrong.append((name, tool.title, ann))
    assert not wrong, f"{len(wrong)} tools not annotated as the table says, e.g. {wrong[:3]}"
    dumped = next(iter(world["wire"].values())).model_dump(by_alias=True, exclude_none=True)
    assert {"readOnlyHint", "destructiveHint", "title"} <= set(dumped["annotations"]), dumped


def test_an_unclassified_tool_refuses_to_build(monkeypatch):
    """FR-2: `build_server` raises, naming the tool, when a registered tool has no row."""
    from src.mcp_server import tool_classes

    monkeypatch.delitem(tool_classes.TOOL_CLASSES, "list_models")
    with pytest.raises(RuntimeError, match="list_models"):
        mcp_drive.build_category("models")

    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("t")

    @mcp.tool()
    async def throwaway_tool_with_no_row() -> dict:
        return {}

    with pytest.raises(RuntimeError, match="throwaway_tool_with_no_row"):
        tool_classes.apply_tool_classes(mcp)


def test_titles_are_well_formed():
    """I45-D2: non-empty, at most 60 characters, unique, not the tool name, no trailing period."""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    titles = [row.title for row in TOOL_CLASSES.values()]
    assert len(titles) == len(set(titles)), "duplicate titles"
    bad = [(n, r.title) for n, r in TOOL_CLASSES.items()
           if not r.title.strip() or len(r.title) > 60 or r.title == n or r.title.endswith(".")]
    assert not bad, bad


def test_rule1_no_tool_is_both_read_only_and_destructive(world):
    bad = [n for n, t in world["wire"].items()
           if t.annotations and t.annotations.read_only_hint and t.annotations.destructive_hint]
    assert not bad, bad


def test_rule2_a_destructive_word_makes_a_tool_destructive():
    from src.mcp_server.tool_classes import TOOL_CLASSES

    bad = [n for n, r in TOOL_CLASSES.items()
           if any(w in _bare(n).split("_") for w in _DESTRUCTIVE_WORDS) and r.kind != "destructive"]
    assert not bad, f"named like a delete, purge, clear or cancel but not destructive: {bad}"


def test_rule2b_a_read_named_tool_that_is_not_read_says_why():
    from src.mcp_server.tool_classes import TOOL_CLASSES

    bad = [n for n, r in TOOL_CLASSES.items()
           if _bare(n).startswith(_READ_PREFIXES) and r.kind != "read" and not r.why]
    assert not bad, f"named like a read but classified {[(n, TOOL_CLASSES[n].kind) for n in bad]} with no why"


def test_rule3_a_recorded_delete_makes_a_tool_destructive(world):
    from src.mcp_server.tool_classes import TOOL_CLASSES

    bad = [n for n, r in TOOL_CLASSES.items() if "DELETE" in _verbs(world, n) and r.kind != "destructive"]
    assert not bad, f"issue a DELETE but are not destructive: {bad}"


def test_rule3_reads_the_drive(world):
    """OR1-045-4: the drive records the verbs of every tool, so a DELETE-sending tool with no `EXPECTED_CALLS` entry
    is seen by rule 3 (not only by the name rule). Control: record sent verbs for read tools only → red."""
    from tests.unit.test_reachability import EXPECTED_CALLS

    sends_delete = {n for n, verbs in world["sent"].items() if any(v.startswith("DELETE ") for v in verbs)}
    assert len(sends_delete) >= 11, sorted(sends_delete)  # 13 until W-7 (the two gated deletes, above)
    for name in DELETE_WITHOUT_AN_ENTRY:
        assert name not in EXPECTED_CALLS, f"{name} gained an EXPECTED_CALLS entry; drop it from this list"
        assert name in sends_delete, f"the drive did not see {name}'s DELETE"


def test_rule4_a_read_only_tool_only_gets_unless_it_says_why(world):
    from src.mcp_server.tool_classes import TOOL_CLASSES

    bad = {n: sorted(_verbs(world, n)) for n, r in TOOL_CLASSES.items()
           if r.kind == "read" and _verbs(world, n) - {"GET"} and "pure POST" not in r.why}
    assert not bad, f"read-only tools that send more than GET with no 'pure POST' why: {bad}"


def test_rule5_a_gated_tool_is_never_read_only():
    from src.mcp_server.tool_classes import TOOL_CLASSES

    gated = {n for n, r in TOOL_CLASSES.items() if r.approval}
    # 046-3: dataworks_resume_detector_send is not gated (its contract). W-7: +2 deletes. ENH-014 PW1 (train PW1r): +2,
    # miserver_delete_probe_session and miserver_delete_batch_file (miServer's queue). ENH-014 PW3a: +12 family tools with
    # a route-gated action and `delete_probe_spot_check`. ENH-014 PW3b: +2, `manage_setting` and `manage_cluster_profile`
    # (their class 2 actions' routes file the approval).
    # Integration: +1, `miserver_set_environment` relays miServer's pending `telemetry_write` (its row now says so).
    # Train W-ENH014c: +1, `manage_wsp_experiment` (its `evaluate` route files the approval).
    # 050 P4 4.4: +2, `request_jlens_override` and `revoke_jlens_override` (their routes file the approval).
    # 050 P4 4.5: +1, `record_jlens_gate` (POST /jlens/gate-requests files the approval for every agent).
    # 051 5.2: +3, miServer's mount, ungated-override request and revoke relays.
    # 047-2 / 048-2: +2, `miserver_arm_watchlist` (jlens_ungated_use) and `miserver_activate_jlens_profile`.
    # Gap G-M (2026-12-19): +1, `record_jlens_identity` (POST /jlens/identity-records files it for every agent).
    # miServer v1.54 (2026-12-23): +2, `miserver_apply_adapter` and `miserver_remove_adapter` (adapter_apply/_remove).
    # ENH-019 070-C: +2, `miserver_arm_barrier_steering` and `miserver_disarm_barrier_steering` (barrier_steer_arm/_disarm).
    # ENH-019 070-B: +1, `start_barrier_acceptance` (a GPU start, MCP-layer approval).
    assert len(gated) == 59, sorted(gated)  # + 056 import_jlens_wsp_candidate
    assert not [n for n in gated if TOOL_CLASSES[n].kind == "read"]


def test_rule6_every_read_only_tool_has_recorded_calls(world):
    """R1A-15: a read-only tool must have its HTTP verbs recorded (an `EXPECTED_CALLS` entry, or the verbs it sends
    when driven through the real clients), or be a declared no-HTTP read that really sends nothing."""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    reads = [n for n, r in TOOL_CLASSES.items() if r.kind == "read"]
    unproven = [n for n in reads if not _verbs(world, n) and n not in NO_HTTP_READS]
    assert not unproven, f"read-only tools with no recorded call: {unproven}"
    for name in NO_HTTP_READS:
        assert not world["sent"].get(name), f"{name} is declared no-HTTP but sent {world['sent'][name]}"


def test_the_proposed_counts():
    """The re-derived classification (FTASKS 2.1; FTID Appendix A plus the recorded differences). 2026-11-26: +1 read,
    `get_probe_evaluation_rows` (ENH-010 FU-7a G-1); +1 read, `get_dataset_rows` (ENH-010 FU-7a). 2026-11-28: +1 read,
    `miserver_probe_sessions` (O11). 2026-11-30 (train W-6, UI-MCP-PARITY): +1 read `miserver_list_saes`; +3 write
    `miserver_attach_sae`, `miserver_detach_sae`, `miserver_update_profile`; +2 destructive `miserver_delete_profile`,
    `miserver_delete_cluster`. 2026-11-30 (train PW1r, ENH-014 PW1): +1 read `miserver_test_hf_token`; +4 write
    `miserver_model_lock`, `miserver_profile`, `miserver_set_environment`, `miserver_reset_breaker`; +5 destructive
    `miserver_steering`, `miserver_monitoring`, `miserver_sae`, `miserver_delete_probe_session`,
    `miserver_delete_batch_file`. 2026-11-30 (ENH-014 PW3b): +3 read `list_presets`, `list_judge_endpoint_models`,
    `refine_cluster_edge`; +1 write `set_feature_star`; +8 destructive, the eight `manage_*` family tools (each the
    strictest of its actions)."""
    from collections import Counter

    from src.mcp_server.tool_classes import TOOL_CLASSES

    # ENH-014 PW1 (train PW1r): +1 read, +4 write, +5 destructive. ENH-014 PW3a: +3 write (manage_model,
    # release_analysis_gpu, build_wsp_bundle), +14 destructive (the families with a delete, cancel, prune or live change,
    # and the two deletes). ENH-014 PW3b: +3 read, +1 write, +8 destructive. PW3a's WSP slice (train W-ENH014c): +1 write,
    # `manage_wsp_experiment` (start and evaluate write; nothing deleted, cancelled or changed live). Staged steering
    # setups (2026-12-05): +1 read `get_staged_steering_setup`, +2 write `stage_steering_setup`,
    # `mark_staged_steering_setup_applied`. 050 P4 4.4: +1 read `list_jlens_overrides`, +2 write
    # `request_jlens_override`, `revoke_jlens_override` (append-only: a revocation deletes nothing). 051 (2.3, 5.2): +4 read
    # (`list_jlens_publications`, `miserver_list_jlens_lenses`, `miserver_get_jlens_lens`, `miserver_jlens_readout`), +4
    # write (import, mount, unmount, request override), +2 destructive (delete lens, revoke override: uses stop at once).
    # 047-2 / 048-2: +6 read (list/get watchlists, events, one event, list/get profiles), +6 write (import watchlist,
    # arm, disarm, import profile, activate, deactivate), +3 destructive (delete watchlist, clear events, delete profile).
    # 050 P5 5.6 (050-2): +1 read `list_jlens_replication_reports`, +1 write `start_jlens_replication_run`.
    # ENH-016 B5: +1 write `set_default_jlens` (renames lens directories, deletes nothing).
    # ENH-016 053 merge: +1 read `list_jlens_fit_parts`, +1 write `merge_jlens_parts` (writes staging only).
    # ENH-016 B3: +1 read `get_jlens_pass_at_k`, +1 write `start_jlens_pass_at_k`.
    # ENH-016 051-B: +2 read `list_jlens_handoffs`, `get_jlens_handoff`, +1 write `export_jlens_handoff`.
    # 052: +15 read (12 J-Lens relays: the gets, lists, two dry-run plans and the independence check; and
    # `list_jlens_overlap_checks`, `list_midataworks_jlens_sets`, `get_midataworks_jlens_set`), +8 write (7 relays that
    # start or store work in miDataworks, and `run_jlens_overlap_check`, which stores its report).
    # ENH-016 053: +1 read `list_jlens_fit_measurements`, +1 write `run_jlens_consumer_checks`.
    # 054: +3 read (list/get watchlists, list swap demos), +5 write (new watchlist version, calibrate, save/run swap
    # demo, import judge labels).
    # ENH-016 055: +5 read (`jlens_price_check`, `list_jlens_corpus_bands`, `get_jlens_steering_comparison`,
    # `list_jlens_steering_comparisons`, `propose_jlens_steering_concepts`), +2 write (`measure_jlens_corpus_band`,
    # `run_jlens_steering_comparison`).
    # debt2 item 1 (052 4.4, miDataworks answers revision 15): +1 read `dataworks_get_jlens_token_check`, +6 write
    # (watchlist calibration set, control vocabulary, annotation features/judging/queues/labels relays).
    # Part C gap fixes (jlens-mcp-gaps): +1 read `get_jlens_lens_comparison`, +1 write `compare_jlens_lenses`.
    # 053 D-053-A (automatic grouped fit): +1 read `get_jlens_fit_groups`.
    # debt B item 1 (2026-12-15): +1 destructive `remove_jlens_annotation_verdicts` (deletes imported judge verdicts).
    # 057 phase 12 (FR-057.39): +3 read `list_math_fixes`, `list_math_rerun_items`, `get_math_fix_stamps`.
    # 057-D 13.5 (2026-12-18): +2 read `miserver_get_serving_math`, `miserver_list_rerun_items`.
    # Acceptance 2026-12-18 (G1/G2): +1 write `send_jlens_handoff_to_miserver`.
    # Hub profiles (2026-12-18): +2 read (`list_jlens_hub_documents_publications`, `miserver_list_jlens_hub_documents`),
    # +2 write (`publish_jlens_handoff_to_hub`, `miserver_import_jlens_hub_document`).
    # J-Lens write scope (2026-12-19, miServer v1.51): +1 write `miserver_set_jlens_profile_scope`, +1 write
    # `set_sent_jlens_profile_scope` (the UI's route, through miWorkbench).
    # Demo gaps (2026-12-19): +1 read `get_jlens_intervention_prompts`; +2 write `miserver_rename_jlens_profile`,
    # `rename_sent_jlens_profile`; +1 destructive `delete_jlens_intervention_prompts`.
    # Gap G-M (2026-12-19): +1 write `record_jlens_identity`.
    # miServer v1.54 (2026-12-23): +2 write `miserver_apply_adapter`, `miserver_remove_adapter` (removing an adapter
    # changes what is served and deletes nothing, as `miserver_unload_model` is write).
    # 069 (ENH-019): +1 read `list_probe_architectures`, +1 write `miserver_upload_probe_weights` (a relay that streams a
    # weights file miServer verifies; it deletes nothing).
    # 070-C (ENH-019): +2 read (barrier steering status, captures), +2 write (arm, disarm; each waits in miServer).
    # 070-B (ENH-019): +2 read (get/list barrier acceptance), +1 write (start), +1 destructive (cancel).
    # 070 debt (TD-056-1, D48): +1 read `miserver_preview_barrier_steering` (the arm gates' verdict, files nothing).
    # ENH-020 057 (9.3): +1 read `miserver_agent_endpoints_status`.
    assert Counter(r.kind for r in TOOL_CLASSES.values()) == {"read": 235, "write": 215, "destructive": 76}  # + 056's three J-Lens WSP starts (build, capture, refit baseline) and its bundle list; + 056 import_jlens_wsp_candidate; + 057-C phase 12's 3 reads; + G-J's record read; + preflight_gpu_start (2026-12-21)
    pattern = re.compile(r"^[a-z][a-z0-9_]*$")
    assert all(pattern.match(n) for n in TOOL_CLASSES)


def test_the_deployed_shape_lists_every_row_with_its_payload():
    """B4 port wiring control (2026-11-24): ONE server with every category enabled, the shape the pod runs, read
    through the SDK client as an agent reads it. Its live `tools/list` equals the table in both directions, the count
    `initialize` states is the count `tools/list` returns, and each tool's annotation payload is exactly its row.

    Removing any registration line of `build_server` (the native and the external-product `module.register` calls),
    any module from a category map, or `apply_tool_classes` turns this red (controls record, B4 port section)."""
    from mcp import Client

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tool_classes import TOOL_CLASSES
    from src.mcp_server.tools import all_categories

    categories = sorted(all_categories())
    mcp, _client = build_server(
        MCPSettings(tool_categories=",".join(categories), allow_anonymous=True, _env_file=None,
                    **mcp_drive.placeholder_overrides()),
        stdio=True,
    )

    async def go():
        async with Client(mcp) as client:
            return client.instructions, (await client.list_tools()).tools

    init, tools = mcp_drive.run(go())
    names = [t.name for t in tools]
    assert len(names) == len(set(names)) == len(TOOL_CLASSES), (len(names), len(TOOL_CLASSES))
    assert set(names) == set(TOOL_CLASSES), {
        "live, no row": sorted(set(names) - set(TOOL_CLASSES)),
        "row, not live": sorted(set(TOOL_CLASSES) - set(names)),
    }
    assert f"{len(names)} tools in {len(categories)} categories here" in (init or ""), (init or "")[:300]
    wrong = []
    for tool in tools:
        row = TOOL_CLASSES[tool.name]
        payload = tool.model_dump(by_alias=True, exclude_none=True)
        expected = {"title": row.title, "readOnlyHint": row.kind == "read",
                    "destructiveHint": row.kind == "destructive"}
        got = {k: payload.get("annotations", {}).get(k) for k in expected}
        # mistudio.result-language/v1 AR-5: idempotentHint and openWorldHint stay unset.
        unset = {"idempotentHint", "openWorldHint"} & set(payload.get("annotations", {}))
        if got != expected or unset or payload.get("title") != row.title or payload.get("outputSchema", {}).get(
                "type") != "object":
            wrong.append((tool.name, got, payload.get("outputSchema", {}).get("type")))
    assert not wrong, f"{len(wrong)} tools whose payload is not their row, e.g. {wrong[:3]}"
