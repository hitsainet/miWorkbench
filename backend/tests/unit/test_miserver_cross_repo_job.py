"""`backend-tests.yml` runs the miServer-reading tests against a miServer checkout, switch on (train W-7, 2026-11-30;
ENH-014 PW0 Q-E2 and FR-3, decision ENH014-D11a).

Before W-7 no workflow here checked out miServer, so `test_mcp_miserver_route_parity.py` and every other file that
reads miServer's tree SKIPPED in CI: the miServer route → relay parity had never run. These tests pin the job from the
PARSED YAML, and RUN its checkout guard's script, so removing the job, its checkout, its secret, its error path, its
switch or its file list is red here:

* the job exists, gated to the private repository like the shards, and checks out miServer (this repository's owner,
  read from the legacy export, never spelled here) into `miServer/` with `secrets.MISERVER_DEPLOY_KEY`,
  `continue-on-error`, and an id a later step reads;
* the step after it fails with `::error::` naming the secret and the deploy key when the checkout did not succeed (run
  with `outcome` = failure: exit 1; = success: exit 0), before any test runs;
* `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`, `MISERVER_REPO` at the checkout and `MISERVER_PYTHON` at the venv a step
  builds;
* the run step's files are `tests/support/miserver_readers.py`'s, which include the route parity guard.

Controls (record `0xcc/reviews/train_w7_2026-11-30.md`): delete the job, its checkout step, its `ssh-key`, the
switch, or the guard step's `exit 1` → red.

W-7 review (`0xcc/reviews/train_w7_review_2026-11-30.md`): nothing may turn the job's red into a green (no
`continue-on-error` but the checkout's, no step `if:`); the run step is RUN with a stand-in `python` and must hand
pytest exactly the selector's files, and stop before pytest when the selector fails or lists nothing; the selector
fails on a cross-repo test file it cannot classify instead of omitting it. Controls J1-J4, S2-S5 in that record.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

REPO = Path(__file__).resolve().parents[3]
BACKEND = REPO / "backend"
WORKFLOW = REPO / ".github" / "workflows" / "backend-tests.yml"
JOB = "miserver-cross-repo"
SECRET = "MISERVER_DEPLOY_KEY"


def _jobs() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]


def _job() -> dict:
    jobs = _jobs()
    assert JOB in jobs, f"backend-tests.yml has no {JOB!r} job: the miServer-reading tests skip in every CI run"
    return jobs[JOB]


def _checkout(job: dict) -> tuple[int, dict]:
    found = [(i, s) for i, s in enumerate(job["steps"])
             if str(s.get("uses", "")).startswith("actions/checkout@") and (s.get("with") or {}).get("path") == "miServer"]
    assert len(found) == 1, f"the job checks out miServer {len(found)} times (one expected)"
    return found[0]


def _private_owner() -> str:
    from tests.support import legacy_export as le
    from tests.support import workflow_gates as wg

    export = le.load()
    if export.is_public and any(n.startswith("repo:sha256:") for n in export.withheld):
        pytest.skip("on the public mirror the private repository's repo records are withheld")
    owner, _public = wg.private_and_public_owner(wg.load_workflows(), export)
    return owner


def test_the_job_runs_only_where_the_shards_run():
    assert _job().get("if") == _jobs()["test"].get("if"), "the job's repository gate differs from the shards'"


def test_the_job_checks_out_miserver_with_the_deploy_key():
    job = _job()
    _i, step = _checkout(job)
    with_ = step["with"]
    assert with_.get("repository") == f"{_private_owner()}/miServer", with_.get("repository")
    assert with_.get("ssh-key") == "${{ secrets.%s }}" % SECRET, with_.get("ssh-key")
    assert step.get("continue-on-error") is True, "a failed checkout must reach the guard step, which names the secret"
    assert step.get("id"), "the checkout has no id, so no step can read its outcome"



def test_the_miserver_checkout_has_full_history():
    """`test_vendored_miserver_answers` reads the vendored copy's source commit from miServer's history; a depth-1
    checkout cannot show it, and the job failed on its first CI run (2026-11-30, `cannot show 60f3c161:...`)."""
    _i, step = _checkout(_job())
    assert (step.get("with") or {}).get("fetch-depth") == 0, "the miServer checkout must be full-history (fetch-depth: 0)"


def test_the_job_migrates_a_schema_check_database_before_the_tests():
    """The selected files include schema guards that, under the require switch, fail loudly without a migrated
    database (first CI run, 2026-11-30). The job must set SCHEMA_CHECK_DATABASE_URL and migrate it before pytest."""
    job = _job()
    url = (job.get("env") or {}).get("SCHEMA_CHECK_DATABASE_URL", "")
    assert url.endswith("/mistudio_schema_check"), url
    steps = job["steps"]
    migrate = [k for k, s in enumerate(steps) if "alembic upgrade head" in str(s.get("run", ""))
               and "mistudio_schema_check" in str(s.get("run", ""))]
    tests = [k for k, s in enumerate(steps) if "miserver_readers" in str(s.get("run", ""))]
    assert len(migrate) == 1 and len(tests) == 1, (migrate, tests)
    assert migrate[0] < tests[0], "the schema-check database must be migrated before the tests run"

def _guard(job: dict) -> tuple[int, str]:
    i, step = _checkout(job)
    marker = "${{ steps.%s.outcome }}" % step["id"]
    guards = [(k, s["run"]) for k, s in enumerate(job["steps"]) if marker in str(s.get("run", ""))]
    assert guards, f"no step reads {marker}: a failed checkout would read as a failed or skipped test"
    k, run = guards[0]
    assert k > i, "the guard runs before the checkout"
    return k, run.replace(marker, "{outcome}")


@pytest.mark.parametrize(("outcome", "code"), [("failure", 1), ("success", 0)])
def test_the_guard_fails_loudly_naming_the_secret(outcome, code):
    _k, script = _guard(_job())
    proc = subprocess.run(["bash", "-c", script.replace("{outcome}", outcome)], capture_output=True, text=True)
    assert proc.returncode == code, (outcome, proc.returncode, proc.stdout, proc.stderr)
    if code:
        assert "::error::" in proc.stdout and SECRET in proc.stdout and "deploy key" in proc.stdout, proc.stdout


def test_the_guard_runs_before_any_test():
    job = _job()
    k, _ = _guard(job)
    tests = [i for i, s in enumerate(job["steps"]) if "pytest" in str(s.get("run", ""))]
    assert tests and min(tests) > k, (k, tests)


def test_the_switch_and_the_sibling_paths_are_set():
    from tests.support.cross_repo import REQUIRE_SWITCH

    job = _job()
    env = job.get("env") or {}
    assert [n for n in REQUIRE_SWITCH if str(env.get(n)) == "1"], "the job sets no cross-repo switch: absent = skip"
    _i, step = _checkout(job)
    assert env.get("MISERVER_REPO") == "${{ github.workspace }}/" + step["with"]["path"], env.get("MISERVER_REPO")
    python = env.get("MISERVER_PYTHON", "")
    assert python.endswith("/bin/python"), python
    venv = python[: -len("/bin/python")]
    assert any(f"python -m venv {venv}" in str(s.get("run", "")) for s in job["steps"]), \
        f"no step builds the interpreter MISERVER_PYTHON names ({python})"


def test_the_run_step_runs_the_derived_readers():
    job = _job()
    runs = [s for s in job["steps"] if "pytest" in str(s.get("run", ""))]
    assert len(runs) == 1, len(runs)
    step = runs[0]
    assert step.get("working-directory") == "miWorkbench/backend"
    assert "python -m tests.support.miserver_readers" in step["run"]
    assert "--noconftest" not in step["run"] and "-k " not in step["run"], "the run narrows the derived files"


def test_the_readers_include_the_route_parity_guard():
    from tests.support import miserver_readers as mr

    files = mr.job_files()
    assert "tests/unit/test_mcp_miserver_route_parity.py" in files
    assert len(files) >= 30, files  # 36 on 2026-11-30: a blind selector would pass the rest
    for name, reason in mr.NEEDS_MORE_THAN_MISERVER.items():
        assert f"tests/unit/{name}" in mr.readers(), f"{name} is excused but reads nothing of miServer's: remove it"
        assert f"tests/unit/{name}" not in files and len(reason) > 40


def test_the_selector_reads_code_not_comments():
    from tests.support import miserver_readers as mr

    comment = ast.parse("# miserver_repo() is named here, in a comment\nx = 'miserver_repo'\n")
    imports = ast.parse("from tests.support.sibling_repos import miserver_repo\n")
    attribute = ast.parse("from tests.support import sibling_repos\nsibling_repos.miserver_python()\n")
    assert not mr._reads_miserver(comment)  # noqa: SLF001
    assert mr._reads_miserver(imports) and mr._reads_miserver(attribute)  # noqa: SLF001


# ── W-7 review: nothing turns the job's red into a green ──────────────────────────────────────────────────────────


def test_nothing_turns_the_jobs_red_into_a_green():
    """A `continue-on-error` on the job or on any step after the checkout, or an `if:` on a step, lets the job pass with
    its tests failing or never run (mutations J1-J3, J6, J7 survived the build's pin)."""
    job = _job()
    assert "continue-on-error" not in job, "the job is continue-on-error: a red run reads green"
    i, _ = _checkout(job)
    tolerant = [k for k, s in enumerate(job["steps"]) if s.get("continue-on-error")]
    assert tolerant == [i], f"steps {tolerant} are continue-on-error; only the miServer checkout ({i}) may be"
    conditional = [s.get("name") or s.get("uses") for s in job["steps"] if "if" in s]
    assert not conditional, f"these steps can be skipped, and a skipped step is green: {conditional}"


def _run_step_script() -> str:
    runs = [s for s in _job()["steps"] if "pytest" in str(s.get("run", ""))]
    assert len(runs) == 1, len(runs)
    return runs[0]["run"]


def _run_with_stand_in_python(tmp_path: Path, selector_out: str, selector_rc: int) -> tuple[subprocess.CompletedProcess,
                                                                                              list[str] | None]:
    """Run the job's run step as GitHub does (`bash --noprofile --norc -eo pipefail`, in `miWorkbench/backend`), with a
    `python` on PATH that answers the selector call with `selector_out`/`selector_rc` and records pytest's argv."""
    bindir, record = tmp_path / "bin", tmp_path / "pytest-argv"
    bindir.mkdir()
    (tmp_path / "selector-out").write_text(selector_out)
    stand_in = bindir / "python"
    stand_in.write_text(
        "#!/usr/bin/env bash\n"
        f'if [ "$1 $2" = "-m tests.support.miserver_readers" ]; then cat "{tmp_path}/selector-out"; exit {selector_rc}; fi\n'
        f'if [ "$1 $2" = "-m pytest" ]; then shift 2; printf "%s\\n" "$@" > "{record}"; exit 0; fi\n'
        'echo "unexpected python call: $*" >&2; exit 97\n')
    stand_in.chmod(0o755)
    script = tmp_path / "step.sh"
    script.write_text(_run_step_script())
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}", "RUNNER_TEMP": str(tmp_path)}
    proc = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", str(script)], cwd=BACKEND, env=env,
                          capture_output=True, text=True)
    return proc, (record.read_text().splitlines() if record.exists() else None)


def test_the_run_step_hands_pytest_exactly_the_selected_files(tmp_path):
    """RUN, not read: a step that still calls the selector but passes pytest a fixed file (mutation J4) is red."""
    from tests.support import miserver_readers as mr

    files = mr.job_files()
    proc, argv = _run_with_stand_in_python(tmp_path, "\n".join(files) + "\n", 0)
    assert proc.returncode == 0, (proc.stdout, proc.stderr)
    assert argv is not None, "pytest was never called"
    paths = [a for a in argv if a.endswith(".py") or a.startswith("tests")]
    assert paths == files, (paths[:3], files[:3])
    assert f"running {len(files)} files" in proc.stdout


@pytest.mark.parametrize(("out", "rc"), [("tests/unit/test_mcp_miserver_route_parity.py\n", 1), ("", 0)],
                         ids=["selector-fails", "selector-lists-nothing"])
def test_the_run_step_stops_before_pytest_when_the_selector_does(tmp_path, out, rc):
    """A failing selector (an unclassified file) or an empty list never reaches pytest, which with no paths would run
    its default `tests` and report on files this job was not set up for."""
    proc, argv = _run_with_stand_in_python(tmp_path, out, rc)
    assert proc.returncode != 0, (proc.stdout, proc.stderr)
    assert argv is None, f"pytest ran: {argv}"


# ── W-7 review: the selector fails on what it cannot classify ─────────────────────────────────────────────────────


def test_no_cross_repo_test_file_is_unclassified():
    from tests.support import miserver_readers as mr

    assert mr.unclassified() == [], (
        "these files read the cross-repo switch or a locator that can reach any sibling, yet the selector finds no "
        "miServer read and no other sibling's locator in them. If one reads miServer, use sibling_repos.py's "
        "miServer locators; if not, give it a NOT_MISERVER reason in tests/support/miserver_readers.py")


def test_the_selector_command_is_what_the_job_reads():
    """The module run as the job runs it (`python -m …`, from `backend/`): exit 0 and exactly `job_files()`."""
    from tests.support import miserver_readers as mr

    proc = subprocess.run([sys.executable, "-m", "tests.support.miserver_readers"], cwd=BACKEND,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split() == mr.job_files()


def _sources(monkeypatch, **files: str) -> None:
    from tests.support import miserver_readers as mr

    monkeypatch.setattr(mr, "_test_sources", lambda: [(f"tests/unit/{n}.py", ast.parse(src)) for n, src in files.items()])


def test_an_unlocated_cross_repo_test_is_unclassified_and_fails_the_selector(monkeypatch, capsys):
    from tests.support import miserver_readers as mr

    _sources(monkeypatch,
             test_switch_only="from tests.support.cross_repo import require_cross_repo\n",
             test_other_sibling="from tests.support.cross_repo import require_cross_repo\n"
                                "from tests.support.sibling_repos import midataworks_repo\n",
             test_generic="from tests.support.cross_repo import require_cross_repo\n"
                          "from tests.support.sibling_repos import midataworks_repo, suite_root\n",
             test_generic_attr="from tests.support import sibling_repos\nsibling_repos.sibling_repo('x', 'X')\n",
             test_reader="from tests.support.cross_repo import require_cross_repo\n"
                         "from tests.support.sibling_repos import miserver_repo\n")
    assert mr.unclassified() == ["tests/unit/test_generic.py", "tests/unit/test_generic_attr.py",
                                 "tests/unit/test_switch_only.py"]
    assert mr.main() == 1
    err = capsys.readouterr().err
    assert "tests/unit/test_switch_only.py" in err and "NOT_MISERVER" in err


def test_the_other_ways_to_reach_miserver_make_a_reader():
    from tests.support import miserver_readers as mr

    read = mr._reads_miserver  # noqa: SLF001
    assert read(ast.parse("from tests.support.sibling_repos import REPO_ROOT\np = REPO_ROOT.parent / 'miServer'\n"))
    assert read(ast.parse("from pathlib import Path\np = Path('/x', 'miServer', 'docs')\n"))
    assert read(ast.parse("import os\np = os.environ['MISERVER_PYTHON']\n"))
    assert read(ast.parse("import tests.support.foo as f\n"), frozenset({"foo"}))
    assert read(ast.parse("from tests.support import foo\n"), frozenset({"foo"}))
    assert not read(ast.parse("x = 'the miServer docs'\n"))
    assert "miserver_hints" in mr.reading_modules()


def test_every_not_miserver_reason_is_still_needed():
    from tests.support import miserver_readers as mr

    sources = dict(mr._test_sources())  # noqa: SLF001
    by_name = {Path(rel).name: (rel, tree) for rel, tree in sources.items()}
    for name, reason in mr.NOT_MISERVER.items():
        assert name in by_name, f"NOT_MISERVER names {name}, which is gone: remove it"
        rel, tree = by_name[name]
        assert mr._names(tree) & (mr.SWITCH | mr.GENERIC_LOCATORS), f"{name} needs no reason: it is not cross-repo"  # noqa: SLF001
        assert rel not in mr.readers(), f"{name} reads miServer: it belongs in the job, not in NOT_MISERVER"
        assert len(reason) > 40, name


def test_the_selector_scans_every_test_directory_the_shards_run():
    """Not only `tests/unit/`'s top level: the shards also run `tests/unit/support/`, `tests/unit/covered_routes/`,
    `tests/api/` and `tests/` itself, and a reader there would be omitted (survivor S8: the scan narrowed back to
    `tests/unit/*.py`, green because no reader lives elsewhere today). `integration/` is not run by any job."""
    from tests.support import miserver_readers as mr

    scanned = {rel for rel, _tree in mr._test_sources()}  # noqa: SLF001
    for where in ("tests/unit/support/", "tests/unit/covered_routes/", "tests/api/"):
        assert any(rel.startswith(where) for rel in scanned), f"the selector does not scan {where}"
    assert any(rel.count("/") == 1 for rel in scanned), "the selector does not scan tests/ itself"
    assert not any(rel.startswith("tests/integration/") for rel in scanned)
