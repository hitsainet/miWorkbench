"""045 FR-17: proxied tools carry their source app's hints, compared only where the two tools do the same thing.

A `dataworks_*` relay's `readOnlyHint` and `destructiveHint` must equal those of the miDataworks tool of the same
name in miDataworks' published classification (`docs/mcp-annotations.json`, version 2, miDataworks 022) ONLY when the
relay's call set equals the source tool's `calls` set (A30 as settled in round 2; R1A-19; R2A-6). Otherwise the relay
is classified by A13 on its own calls (FR-3's rules, `test_tool_classes.py`), and its row's `why` names both sets.
The relay's calls are its `test_reachability.EXPECTED_CALLS` entry; a concrete segment there matches a template's
`{name}` segment by segment. The set of compared relays is pinned, so a comparison that silently stops is red.

Absent miDataworks (the public mirror) → loud skip; absent under the require-cross-repo switch → fail.

Controls (record `0xcc/reviews/045_implementation_controls_2026-11-16.md`):
  flip `dataworks_delete_version` to write              → red
  flip `dataworks_list_datasets` (equal sets) to write   → red
  give `dataworks_get_version_manifest` its source's hint → red (subset: classified by its own GET)
  replace set equality with "one call in common"         → the compared-set pin red
  skip the comparison step                               → the compared-set pin red
"""
from __future__ import annotations

import json

import pytest

from tests.support.cross_repo import require_cross_repo
from tests.support.sibling_repos import midataworks_repo

#: The relays whose call set equals the source's, so whose hints are compared (pinned, R2A-6).
COMPARED = frozenset({
    "dataworks_build_version_files", "dataworks_cancel_job", "dataworks_delete_version",
    "dataworks_get_detector_send", "dataworks_get_detector_set", "dataworks_get_probe_results",
    "dataworks_get_version", "dataworks_job_status", "dataworks_list_datasets", "dataworks_list_detector_sets",
    "dataworks_publish_version", "dataworks_refresh_probe_results", "dataworks_resume_detector_send",
    "dataworks_start_label_run", "dataworks_reread_behaviour_definition",
    "dataworks_get_approval_status",
    # 052 FR-052.13: the J-Lens relays (calls asserted in test_dataworks_jlens_relays.CASES).
    "dataworks_aggregate_judges", "dataworks_build_fit_corpus", "dataworks_check_judge_independence",
    "dataworks_compute_calibration", "dataworks_create_review_queue", "dataworks_get_calibration_set",
    "dataworks_get_jlens_overlap", "dataworks_get_jlens_set", "dataworks_get_leakage_pairs",
    "dataworks_get_leakage_report", "dataworks_get_minimal_pair_chain", "dataworks_get_review_decisions",
    "dataworks_list_calibration_sets", "dataworks_list_jlens_sets", "dataworks_plan_fit_corpus",
    "dataworks_plan_minimal_pairs", "dataworks_run_jlens_overlap", "dataworks_run_leakage_check",
    "dataworks_start_minimal_pairs",
    # 052 4.4 (miDataworks answers revision 15, debt2 item 1).
    "dataworks_get_jlens_token_check", "dataworks_build_watchlist_calibration_set", "dataworks_build_control_vocabulary",
    "dataworks_import_annotation_features", "dataworks_start_annotation_judging", "dataworks_create_annotation_queues",
    "dataworks_build_annotation_labels",
})


def _annotations() -> dict:
    path = midataworks_repo() / "docs" / "mcp-annotations.json"
    if not path.is_file():
        message = (f"miDataworks' published classification {path} is absent (set MIDATAWORKS_REPO); "
                   "FR-17 compared nothing")
        if require_cross_repo():
            pytest.fail(message + " and the require-cross-repo switch is on")
        pytest.skip(message)
    data = json.loads(path.read_text())
    assert data.get("version") == 2, f"{path} is version {data.get('version')}, FR-17 needs version 2 (with calls)"
    return data["tools"]


def _matches(concrete: str, template: str) -> bool:
    a, b = concrete.strip("/").split("/"), template.strip("/").split("/")
    return len(a) == len(b) and all(x == y or (y.startswith("{") and y.endswith("}")) for x, y in zip(a, b))


def same_calls(relay: set[tuple[str, str]], source: set[tuple[str, str]]) -> bool:
    """Set equality under template matching: every relay call is one of the source's, and every source call is
    made by the relay. Never "one call in common" (that would mark a pure-GET relay write)."""
    if not relay or not source:
        return False
    covered = {s for s in source for r in relay if r[0] == s[0] and _matches(r[1], s[1])}
    every_relay = all(any(r[0] == s[0] and _matches(r[1], s[1]) for s in source) for r in relay)
    return every_relay and covered == source


def _relay_calls(name: str) -> set[tuple[str, str]]:
    from tests.unit.test_reachability import EXPECTED_CALLS

    if name in EXPECTED_CALLS:
        method, path, _kwargs, _payload = EXPECTED_CALLS[name]
        return {(method, path)}
    # 052's J-Lens relays are asserted in their own file (test_reachability exempts them there).
    from tests.unit.test_dataworks_jlens_relays import CASES

    _kwargs, method, path, _payload = CASES[name]
    return {(method, path)}


def compared_relays(source_tools: dict) -> dict[str, bool]:
    from src.mcp_server.tool_classes import TOOL_CLASSES

    out = {}
    for name in sorted(n for n in TOOL_CLASSES if n.startswith("dataworks_")):
        src = source_tools.get(name)
        if src is None:
            continue
        source = {(c["method"], c["path"]) for c in src.get("calls") or []}
        out[name] = same_calls(_relay_calls(name), source)
    return out


def test_dataworks_relays_match_midataworks():
    from src.mcp_server.tool_classes import TOOL_CLASSES

    source_tools = _annotations()
    compared = compared_relays(source_tools)
    # 19 detector/version relays plus 052's 19 J-Lens relays (FR-052.13).
    assert len(compared) == 45, sorted(compared)  # 38 + 052 4.4 (answers revision 15)
    wrong = []
    for name, equal in compared.items():
        row = TOOL_CLASSES[name]
        if equal:
            src = source_tools[name]
            mine = (row.kind == "read", row.kind == "destructive")
            if mine != (src["readOnlyHint"], src["destructiveHint"]):
                wrong.append((name, mine, (src["readOnlyHint"], src["destructiveHint"])))
    assert not wrong, f"relays whose hints differ from their source's: {wrong}"
    assert frozenset(n for n, eq in compared.items() if eq) == COMPARED, (
        "the set of compared relays moved", sorted(set(n for n, eq in compared.items() if eq) ^ COMPARED))


def test_a_subset_relay_is_classified_by_its_own_calls():
    """R2A-6: `dataworks_get_version_manifest` makes one GET; its source also builds files when none exist. The call
    sets differ, so the relay is read-only by its own call."""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    source_tools = _annotations()
    assert not compared_relays(source_tools)["dataworks_get_version_manifest"]
    assert TOOL_CLASSES["dataworks_get_version_manifest"].kind == "read"


def test_the_matcher_is_set_equality_not_overlap():
    a = {("GET", "/api/v1/versions/v1/handoff-manifest")}
    b = {("GET", "/api/v1/versions/{version_id}/handoff-manifest"),
         ("POST", "/api/v1/versions/{version_id}/publish-builds")}
    assert not same_calls(a, b)
    assert same_calls(a, {("GET", "/api/v1/versions/{version_id}/handoff-manifest")})


def test_miserver_rows_follow_the_rules():
    """miServer publishes no table: its 124 rows (98, plus O11's `miserver_probe_sessions` 2026-11-28, plus W-6's six,
    2026-11-30, plus ENH-014 PW1r's ten, 2026-11-30, plus ENH-016 051's nine `miserver_jlens` relays, 2026-12-10, plus 047-2's nine watchlist and 048-2's six profile relays) follow A13 (FR-3's rules, checked for every row in
    `test_tool_classes.py`); here, that every `miserver_*` row exists and the gated ones are not read-only.
    (ENH-014 train review: PW1r's ten left this pin at 105, red in every run of this file since; no T0 set held it.)"""
    from src.mcp_server.tool_classes import TOOL_CLASSES

    rows = {n: r for n, r in TOOL_CLASSES.items() if n.startswith("miserver_")}
    assert {"miserver_steering", "miserver_monitoring", "miserver_sae", "miserver_profile", "miserver_set_environment",
            "miserver_reset_breaker", "miserver_test_hf_token", "miserver_model_lock", "miserver_delete_probe_session",
            "miserver_delete_batch_file"} <= set(rows), sorted(rows)
    # ENH-016 051 (review 051-A R-2: this pin read 115 at 7113efbd6, red in this file): the nine J-Lens relays.
    from tests.unit.test_miserver_jlens_relays import CONTRACT_TOOLS
    assert CONTRACT_TOOLS <= set(rows), sorted(CONTRACT_TOOLS - set(rows))
    assert len(rows) == 154  # + ENH-020 057: miserver_agent_endpoints_status (2027-01-02); + 070 debt (TD-056-1): miserver_preview_barrier_steering (2026-12-28); + 070-C: the four barrier-steering relays (2026-12-27); + 069-C: miserver_upload_probe_weights (2026-12-27); + v1.54: miserver_apply_adapter, miserver_remove_adapter (2026-12-23); + v1.52: miserver_rename_jlens_profile (demo gap G1, 2026-12-19); + v1.51: miserver_set_jlens_profile_scope (2026-12-19); + 057-D: miserver_get_serving_math, miserver_list_rerun_items; + Hub profiles: miserver_list_jlens_hub_documents, miserver_import_jlens_hub_document (2026-12-18)
    assert all(r.kind != "read" for r in rows.values() if r.approval)
    assert rows["miserver_generate"].kind == "write" and rows["miserver_delete_model"].kind == "destructive"
