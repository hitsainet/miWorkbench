"""Every scan of `tests/` survives a file that is listed and then gone (the xdist race, train W1 item 2, 2026-11-28).

`test_suite_reports_its_totals.py` writes `tests/unit/test_zz_totals_probe_<pid>.py` and deletes it after its inner run.
A scan that listed `tests/` and then read each file raised `FileNotFoundError` whenever another xdist worker deleted
the probe in between (`5196ba8f0` fixed two scans; ten more had the same read). Each now reads through
`tests.support.source_tree.python_sources`, which leaves out a file gone at read time.

The control here is deterministic: a dangling symlink in `tests/unit` lists as a `test_*.py` and fails to read with
`FileNotFoundError`, exactly as the deleted probe does. With it planted, each scan below runs in this process; one
that reads with a bare `read_text()` goes red. The symlink lives a few seconds, as the totals probe does.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

import tests.unit.support.test_answer_middleware_wiring as answer_middleware_wiring
import tests.unit.test_cross_repo_flag as cross_repo_flag
import tests.unit.test_deployed_registry as deployed_registry
import tests.unit.test_legacy_retired as legacy_retired
import tests.unit.test_mcp_fakes_go_through_transports as mcp_fakes
import tests.unit.test_miserver_package_is_located_by_helper as miserver_package_helper
import tests.unit.test_no_db_password_literal as db_password
import tests.unit.test_no_direct_category_union as category_union
import tests.unit.test_no_process_wide_legacy_env_writes as legacy_env_writes
import tests.unit.test_no_tautological_assertions as tautological
import tests.unit.test_no_test_defaults_to_the_dev_database as dev_database
import tests.unit.test_patch_targets_import as patch_targets
import tests.unit.test_sibling_interpreters as sibling_interpreters
import tests.unit.test_sibling_repos as sibling_repos_scan
from tests.support import miserver_readers
from tests.support.source_tree import python_sources

UNIT = Path(__file__).resolve().parent

SCANS = {
    "tautological assertions": lambda **_: tautological.test_no_assertion_is_unconditional(),
    "dev database default": lambda **_: dev_database.test_no_test_module_defaults_to_the_dev_database(),
    "home app path": lambda **_: sibling_repos_scan.test_no_test_or_script_hardcodes_a_home_app_path(),
    "category union": lambda **_: category_union.test_no_module_unions_category_maps_by_hand(),
    "db password literal": lambda **_: db_password.test_no_url_with_password_under_backend_tests(),
    "old-prefix switch": lambda **_: cross_repo_flag.test_no_direct_old_prefix_read_in_tests(),
    "miserver package helper": lambda **_: miserver_package_helper.test_no_package_located_outside_the_helper(),
    "old repo alias": lambda monkeypatch, tmp_path: legacy_retired.test_millm_repo_alias_gone(  # p9: keep, retired-name test
        monkeypatch, tmp_path),
    "answer middleware switch": lambda **_: answer_middleware_wiring.test_nothing_in_the_tree_turns_the_check_off(),
    "mcp fakes": lambda **_: mcp_fakes.test_no_mcp_test_fakes_a_client_without_a_transport(),
    "mcp plain fakes": lambda **_: mcp_fakes.test_no_new_file_hands_a_tool_a_plain_object_fake_and_the_debt_only_shrinks(),
    "sibling interpreters": lambda **_: sibling_interpreters.test_no_test_builds_a_sibling_interpreter_path_itself(),
    # 5196ba8f0's pair, already on the helper.
    "legacy env writes": lambda **_: legacy_env_writes.test_no_test_writes_a_legacy_env_name_process_wide(),
    "patch targets": lambda **_: patch_targets.test_every_string_patch_target_resolves(),
    # W-7 review: the CI job's file selector (its pin test runs it in every shard, under xdist).
    "miserver readers": lambda **_: (miserver_readers.job_files(), miserver_readers.unclassified()),
    "every-category readers": lambda **_: deployed_registry.test_only_the_registry_guards_read_every_category(),
}


@pytest.fixture
def vanished(tmp_path):
    """`tests/unit/test_zz_vanished_<pid>.py`, a link to nothing: listed by a glob, `FileNotFoundError` on read."""
    link = UNIT / f"test_zz_vanished_{os.getpid()}.py"
    link.symlink_to(tmp_path / "gone.py")
    try:
        yield link
    finally:
        link.unlink(missing_ok=True)


def test_the_planted_file_lists_and_does_not_read(vanished):
    assert vanished in set(UNIT.glob("test_*.py"))
    with pytest.raises(FileNotFoundError):
        vanished.read_text()
    assert vanished not in {p for p, _ in python_sources(UNIT)}


@pytest.mark.parametrize("name", sorted(SCANS))
def test_each_scan_survives_a_file_gone_at_read_time(name, vanished, monkeypatch, tmp_path):
    SCANS[name](monkeypatch=monkeypatch, tmp_path=tmp_path)

