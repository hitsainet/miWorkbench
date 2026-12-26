"""Pins `backend-tests.yml`'s `sibling-cross-repo` job (operator decision 2026-12-21): the miForge and miDataworks
readers run in the private CI with both siblings checked out and the cross-repo switch on, instead of skipping."""
from __future__ import annotations

from pathlib import Path

import yaml

from tests.support import sibling_readers

WORKFLOW = Path(__file__).resolve().parents[3] / ".github" / "workflows" / "backend-tests.yml"


def _job() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["sibling-cross-repo"]


def _step(job: dict, step_id: str) -> dict:
    return next(s for s in job["steps"] if s.get("id") == step_id)


def test_the_job_runs_only_in_the_private_repository():
    assert _job()["if"] == "(github.repository == 'Onegaishimas/miWorkbench')"


def test_each_sibling_is_checked_out_with_its_deploy_key_and_full_history():
    job = _job()
    for step_id, repo, secret in (("miforge", "miForge", "MIFORGE_DEPLOY_KEY"),
                                  ("midataworks", "miDataworks", "MIDATAWORKS_DEPLOY_KEY")):
        step = _step(job, step_id)
        assert step["with"]["repository"] == f"Onegaishimas/{repo}"
        assert step["with"]["path"] == repo
        assert step["with"]["fetch-depth"] == 0
        assert step["with"]["ssh-key"] == "${{ secrets.%s }}" % secret


def test_a_failed_checkout_fails_the_job_before_any_test():
    steps = _job()["steps"]
    names = [s.get("name", "") for s in steps]
    guard = names.index("Require both sibling checkouts")
    run = next(i for i, s in enumerate(steps) if "sibling_readers" in s.get("run", ""))
    assert guard < run
    body = steps[guard]["run"]
    for step_id, secret in (("miforge", "MIFORGE_DEPLOY_KEY"), ("midataworks", "MIDATAWORKS_DEPLOY_KEY")):
        assert "steps.%s.outcome" % step_id in body and secret in body
    assert "exit $failed" in body


def test_the_switch_and_the_sibling_paths_are_set():
    from tests.support.cross_repo import REQUIRE_SWITCH

    env = _job()["env"]
    assert [n for n in REQUIRE_SWITCH if str(env.get(n)) == "1"], "the job sets no cross-repo switch: absent = skip"
    assert env["MIFORGE_REPO"] == "${{ github.workspace }}/miForge"
    assert env["MIDATAWORKS_REPO"] == "${{ github.workspace }}/miDataworks"
    assert env["MIDATAWORKS_PYTHON"] == "/tmp/midataworks-venv/bin/python"
    assert any("/tmp/midataworks-venv" in s.get("run", "") and "python -m venv" in s.get("run", "")
               for s in _job()["steps"])


def test_the_run_step_runs_the_derived_readers():
    run = next(s["run"] for s in _job()["steps"] if "sibling_readers" in s.get("run", ""))
    assert "python -m tests.support.sibling_readers >" in run
    assert '"${files[@]}"' in run and "set -euo pipefail" in run


def test_the_selector_finds_both_siblings_readers():
    files = {Path(f).name for f in sibling_readers.job_files()}
    assert {"test_vendored_miforge_answers.py", "test_vendored_midataworks_answers.py",
            "test_g5_scores_route_accept_source_cross_repo.py", "test_wsp_patch_golden_cross_repo.py"} <= files
    assert not files & set(sibling_readers.NEEDS_MORE_THAN_THE_CHECKOUTS)
