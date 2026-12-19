"""The sharded Backend Tests run the whole tree, each file exactly once (operator, 2026-10-20).

`backend-tests.yml` splits the tree across a matrix of jobs with `CI_SHARD=<i>/<n>`, and the
root conftest's `pytest_ignore_collect` skips every test file another shard owns
(`tests/support/ci_shard.py`). A split like that fails quietly: a file no shard owns never
runs and every job is green. So this file pins three things:

* the partition: for the real tree and the shard count the workflow declares, every test file
  belongs to exactly one shard, including a file the recorded durations have never seen;
* the wiring: the hook is registered in the LIVE plugin manager, from the root conftest, and
  answers for a real file (deleting the conftest hook turns this red);
* the behaviour under pytest itself: on a throwaway tree, `--collect-only` per shard gives
  disjoint node sets whose union is the unsharded collection, and an unset CI_SHARD ignores
  nothing.

The workflow side (matrix, CI_SHARD string, the all-shards aggregator) is pinned in
test_private_ci_trust.py.

Since the ENH-015 train (2026-12-01) it also pins that the split is CURRENT and BALANCED: the durations map names
every file the shards run (a few new files excepted), the predicted heaviest shard is within a stated factor of the
mean, and each shard still writes and uploads the junit file the map is refreshed from. Controls (train record):
durations for the heaviest files deleted, the packing reverted to a hash, the junit flag or the upload removed: red.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support import ci_shard

TEST_ROOT = Path(ci_shard.__file__).resolve().parent.parent


def _patterns(config) -> list[str]:
    return list(config.getini("python_files"))


def test_parse_accepts_only_a_valid_spec():
    assert ci_shard.parse(None) is None and ci_shard.parse("") is None
    assert ci_shard.parse("2/5") == (2, 5)
    for bad in ("0/3", "4/3", "3", "a/b", "1/0"):
        with pytest.raises(ValueError):
            ci_shard.parse(bad)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_every_real_test_file_lands_in_exactly_one_shard(request, n):
    files = ci_shard.collectable_files(TEST_ROOT, _patterns(request.config))
    assert len(files) > 20, "the walk found almost nothing - the partition below would be vacuous"
    durations = ci_shard.load_durations()
    assignment = ci_shard.assign(files, n, durations)
    assert sorted(assignment) == files
    owners = {
        f: [i for i in range(1, n + 1) if ci_shard.shard_of(f, n, assignment) == i] for f in files
    }
    assert all(len(v) == 1 for v in owners.values())
    # A file the durations never saw is still owned by exactly one shard.
    new = "unit/test_zz_not_in_the_durations_file.py"
    assert new not in durations
    grown = ci_shard.assign([*files, new], n, durations)
    assert grown[new] in range(1, n + 1)


def test_the_recorded_durations_name_real_files(request):
    """Stale durations cost balance, not coverage - but a name that matches nothing is a file that
    was renamed or deleted without the map following it. EVERY named file must still exist.

    This tolerated 20 % stale names until 2026-11-26, so an old file name left in the map (the
    ENH-009 P9 renames, 043 FR-043.13's own negative control) could never turn it red (043
    acceptance F-4, control B8). When a test file is renamed or deleted, drop or rename its line
    in `ci_shard_durations.json` (or refresh the map: see `tests/support/ci_shard.py`)."""
    files = set(ci_shard.collectable_files(TEST_ROOT, _patterns(request.config)))
    named = set(ci_shard.load_durations())
    assert named, "ci_shard_durations.json is missing or empty"
    assert sorted(named - files) == [], "ci_shard_durations.json names files that do not exist"


def test_the_root_conftest_registers_the_shard_hook(request, monkeypatch):
    impls = [
        h
        for h in request.config.pluginmanager.hook.pytest_ignore_collect.get_hookimpls()
        if Path(getattr(h.plugin, "__file__", "") or "").resolve() == TEST_ROOT / "conftest.py"
    ]
    assert len(impls) == 1, "the root conftest does not register pytest_ignore_collect"
    hook = impls[0].function

    files = ci_shard.collectable_files(TEST_ROOT, _patterns(request.config))
    assignment = ci_shard.assign(files, 2, ci_shard.load_durations())
    mine = next(f for f in files if assignment[f] == 1)
    theirs = next(f for f in files if assignment[f] == 2)

    monkeypatch.setenv(ci_shard.ENV, "1/2")
    assert hook(collection_path=TEST_ROOT / theirs, config=request.config) is True
    assert hook(collection_path=TEST_ROOT / mine, config=request.config) is None
    monkeypatch.delenv(ci_shard.ENV)
    assert hook(collection_path=TEST_ROOT / theirs, config=request.config) is None


_CONFTEST = """\
from pathlib import Path
import ci_shard

def pytest_ignore_collect(collection_path, config):
    return ci_shard.ignore(collection_path, config, Path(__file__).parent)
"""


def _collect(tree: Path, shard: str | None) -> set[str]:
    env = {k: v for k, v in os.environ.items() if k != ci_shard.ENV and not k.startswith("PYTEST_")}
    if shard:
        env[ci_shard.ENV] = shard
    env["PYTHONPATH"] = str(tree / "support")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            "-c",
            str(tree / "pytest.ini"),
            "--rootdir",
            str(tree),
            str(tree / "tests"),
        ],
        cwd=tree,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode in (0, 5), proc.stdout + proc.stderr
    return {line.strip() for line in proc.stdout.splitlines() if "::" in line}


def test_pytest_collects_each_node_in_exactly_one_shard(tmp_path):
    tree = tmp_path
    (tree / "support").mkdir()
    shutil.copy(ci_shard.__file__, tree / "support" / "ci_shard.py")
    (tree / "pytest.ini").write_text("[pytest]\npython_files = test_*.py\n")
    tests = tree / "tests"
    (tests / "deep" / "er").mkdir(parents=True)
    (tests / "conftest.py").write_text(_CONFTEST)
    for i in range(11):
        sub = tests if i % 3 == 0 else (tests / "deep" if i % 3 == 1 else tests / "deep" / "er")
        (sub / f"test_m{i}.py").write_text(
            "".join(f"def test_{j}():\n    pass\n" for j in range(i % 4 + 1))
        )
    (tests / "helper.py").write_text("def test_not_collected():\n    pass\n")

    everything = _collect(tree, None)
    assert len(everything) == sum(i % 4 + 1 for i in range(11))
    n = 3
    shards = [_collect(tree, f"{i}/{n}") for i in range(1, n + 1)]
    assert all(shards), "a shard collected nothing - the split is not balanced at all"
    assert set().union(*shards) == everything, "some test node is in no shard"
    assert sum(len(s) for s in shards) == len(everything), "some test node is in two shards"


# ── the split is current and balanced (ENH-015 train debt, 2026-12-01) ───────────────────────────────────────────
#
# Shard 1 hit the 30-minute cut on run 46507277932 (2026-11-30). Read from the shards' own logs, the split was not
# balanced: the shards ran 848, 1428, 1054, 1168 and 1135 s of tests on run 46524516617 (max/mean 1.27) while the map
# predicted 566 s each. Two causes, both measured: 55 test files had no line in the map and weighed the median (0.25 s;
# one of them ran 150 s on the runner), and the map was timed on a 16-thread workstation, where a file's time is not
# the runner's (the runner/workstation ratio ran from 1x to 4x per file). The map is now the runner's own seconds
# and names every collectable file; the tests below keep it current (a file the map's last change could see must have
# its line; at most a few files added since may lack one) and the predicted split balanced.

WORKFLOW = TEST_ROOT.parents[1] / ".github" / "workflows" / "backend-tests.yml"
#: A new test file runs at the median weight until the map is refreshed (the refresh names every collectable file,
#: 0 s for one no shard runs). More untimed new files than this and the split is stale: refresh the map
#: (`tests/support/ci_shard.py`), or add the new files' lines.
MAX_UNTIMED_FILES = 15
#: The predicted heaviest shard against the mean. Packing the measured map lands within 0.1 % of the mean; the
#: factor leaves room for the untimed files and is still well under the 1.27 the stale map gave.
MAX_LOAD_OVER_MEAN = 1.05


def _workflow() -> dict:
    yaml = pytest.importorskip("yaml")
    if not WORKFLOW.is_file():
        pytest.skip(f"UNVERIFIED, not verified-clean: {WORKFLOW} is absent (the public export carries no workflow)")
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _shard_job(doc: dict) -> dict:
    jobs = [j for j in doc["jobs"].values() if "shard" in ((j.get("strategy") or {}).get("matrix") or {})]
    assert len(jobs) == 1, "Backend Tests must have exactly one sharded job"
    return jobs[0]


def _git(*args: str) -> str | None:
    try:
        proc = subprocess.run(["git", "-C", str(TEST_ROOT), *args], capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired as exc:  # a loaded machine is not "no history": fail, never misclassify
        pytest.fail(f"git {' '.join(args)} did not answer: {exc!r}")
    except OSError:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _is_ancestor(commit: str, of: str) -> bool:
    """`git merge-base --is-ancestor`: exit 0 yes, 1 no, anything else (a lock, a timeout on a loaded machine, a bad
    object) is an ERROR, not a "no". Reading an error as "no" counted a file the map had seen as NEW, so with the map
    near MAX_UNTIMED_FILES a busy parallel run went red at random (train 3 integration, 2026-12-13)."""
    try:
        proc = subprocess.run(["git", "-C", str(TEST_ROOT), "merge-base", "--is-ancestor", commit, of],
                              capture_output=True, text=True, timeout=300)
    except (OSError, subprocess.TimeoutExpired) as exc:
        pytest.fail(f"git merge-base --is-ancestor {commit} {of} did not answer: {exc!r}")
    if proc.returncode not in (0, 1):
        pytest.fail(f"git merge-base --is-ancestor {commit} {of} failed ({proc.returncode}): {proc.stderr.strip()}")
    return proc.returncode == 0


def _untimed_since_the_map(untimed: list[str]) -> tuple[list[str], list[str]] | None:
    """(new, old): an untimed file is NEW when the map's last change could not have seen it (its adding commit is not
    an ancestor of that change, or it is not committed yet), and OLD otherwise: a file the refresh saw, whose line was
    deleted or never written. Topology, not dates, so a file added on a parallel branch is new after the merge. None
    when there is no history to read (the public mirror is one orphan commit)."""
    if _git("rev-parse", "HEAD^") is None:
        return None
    map_rel = ci_shard.DURATIONS.relative_to(TEST_ROOT).as_posix()
    map_commit = _git("log", "-1", "--format=%H", "--", map_rel)
    if not map_commit:
        return None
    new, old = [], []
    for f in untimed:
        added = _git("log", "--diff-filter=A", "--format=%H", "-1", "--", f)
        seen = bool(added) and _is_ancestor(added, map_commit)
        (old if seen else new).append(f)
    return new, old


def test_the_durations_time_every_file_the_shards_run(request):
    """A file the map's last change could see must have its line (a deleted line, a heavy file weighed at the median,
    is red); files added since, at most MAX_UNTIMED_FILES, run at the median until the next refresh."""
    files = ci_shard.collectable_files(TEST_ROOT, _patterns(request.config))
    assert len(files) > 500, len(files)
    untimed = sorted(set(files) - set(ci_shard.load_durations()))
    split = _untimed_since_the_map(untimed)
    new, old = split if split is not None else (untimed, [])
    assert old == [], (
        "test files the durations map's last change could see have no line in ci_shard_durations.json (a deleted "
        "line, or a map written without them): refresh the map (tests/support/ci_shard.py), or restore the lines:\n  "
        + "\n  ".join(old))
    assert len(new) <= MAX_UNTIMED_FILES, (
        f"{len(new)} test files added since the durations map last changed have no line (at most "
        f"{MAX_UNTIMED_FILES}): each weighs the median, so the split no longer balances. Refresh the map from a CI run "
        "(tests/support/ci_shard.py), or add a line per file:\n  " + "\n  ".join(new))


def test_the_predicted_split_is_balanced(request):
    """The split the shards compute, weighed as they weigh it: the heaviest shard within MAX_LOAD_OVER_MEAN of the
    mean, for the shard count the workflow declares."""
    n = len(_shard_job(_workflow())["strategy"]["matrix"]["shard"])
    files = ci_shard.collectable_files(TEST_ROOT, _patterns(request.config))
    durations = ci_shard.load_durations()
    loads = ci_shard.predicted_loads(files, n, durations)
    mean = sum(loads) / n
    assert max(loads) <= MAX_LOAD_OVER_MEAN * mean, (
        f"predicted shard loads {[round(x) for x in loads]} s: the heaviest is {max(loads) / mean:.3f}x the mean "
        f"(at most {MAX_LOAD_OVER_MEAN}). Refresh the durations, or split the heaviest file")
    assert min(loads) > 0.5 * mean, loads


def test_each_shard_uploads_the_timings_the_map_is_refreshed_from():
    """The refresh recipe (`tests/support/ci_shard.py`) reads each shard's junit artifact: the shard's pytest writes it
    with the per-file attribute the refresh needs, and an `if: always()` step uploads it under the shard's name."""
    job = _shard_job(_workflow())
    run = next(s["run"] for s in job["steps"] if s.get("name") == "Run tests")
    assert "-o junit_family=xunit1" in run and '--junitxml="$RUNNER_TEMP/junit.xml"' in run, run
    uploads = [s for s in job["steps"] if "upload-artifact" in str(s.get("uses", ""))
               and str((s.get("with") or {}).get("name", "")).startswith("junit-shard-")]
    assert len(uploads) == 1, "no step uploads the shard's junit file"
    step = uploads[0]
    assert step["with"]["name"] == "junit-shard-${{ matrix.shard }}"
    assert step["with"]["path"] == "${{ runner.temp }}/junit.xml"
    assert step.get("if") == "always()", "a red shard's timings are the ones most worth keeping"


def test_each_shard_runs_a_worker_per_vcpu():
    """`-n logical`, not `-n auto`: xdist's auto counts PHYSICAL cores, and the runner's two vCPUs are one core, so
    every shard ran a single worker for six weeks while the workflow's comment said two (ENH-015 train finding)."""
    run = next(s["run"] for s in _shard_job(_workflow())["steps"] if s.get("name") == "Run tests")
    command = "\n".join(line for line in run.splitlines() if not line.strip().startswith("#"))
    tokens = command.replace("\\\n", " ").split()
    assert "-n" in tokens and tokens[tokens.index("-n") + 1] == "logical", run
    assert "--dist" in tokens and tokens[tokens.index("--dist") + 1] == "loadfile", run


def test_the_history_split_reads_the_map_s_own_commit():
    """The split the staleness test leans on, on known files: a file older than the map's last change is OLD (its
    deleted line is red, whatever the allowance), and a path no commit added is NEW."""
    split = _untimed_since_the_map(["unit/test_ci_shards.py", "unit/test_zz_never_committed.py"])
    if split is None:
        pytest.skip("UNVERIFIED, not verified-clean: no git history here (the public mirror is one orphan commit)")
    assert split == (["unit/test_zz_never_committed.py"], ["unit/test_ci_shards.py"]), split


def test_a_refresh_names_every_collectable_file(tmp_path, monkeypatch, request):
    """`refresh` from one shard's junit: the timed file gets its seconds, every other collectable file a 0 line, so
    after a refresh a missing line always means a file the map never saw."""
    junit = tmp_path / "junit.xml"
    junit.write_text('<testsuites><testsuite><testcase file="tests/unit/test_ci_shards.py" name="t" time="1.5"/>'
                     '<testcase file="tests/unit/test_ci_shards.py" name="u" time="0.25"/></testsuite></testsuites>')
    out = tmp_path / "durations.json"
    monkeypatch.setattr(ci_shard, "DURATIONS", out)
    monkeypatch.chdir(TEST_ROOT.parent)
    ci_shard._refresh([str(junit)])
    written = ci_shard.load_durations(out)
    assert sorted(written) == ci_shard.collectable_files(TEST_ROOT, _patterns(request.config))
    assert written["unit/test_ci_shards.py"] == 1.75
    assert {v for k, v in written.items() if k != "unit/test_ci_shards.py"} == {0.0}


def test_the_packing_is_heaviest_first():
    """LPT, pinned on a planted set where packing in name order is not balanced (control B1-packing-unsorted: greedy
    in name order still lands within 1.02 of the mean on the real tree, so the factor alone cannot tell them apart)."""
    durations = {"a.py": 1.0, "b.py": 1.0, "c.py": 1.0, "d.py": 1.0, "e.py": 4.0}
    assert ci_shard.predicted_loads(sorted(durations), 2, durations) == [4.0, 4.0]
    assert ci_shard.assign(sorted(durations), 2, durations) == {"e.py": 1, "a.py": 2, "b.py": 2, "c.py": 2, "d.py": 2}


def test_a_git_error_is_not_read_as_not_an_ancestor(monkeypatch):
    """exit 128 (or a timeout) from `merge-base --is-ancestor` fails the test loudly instead of counting the file as
    NEW toward MAX_UNTIMED_FILES (the parallel-run flake)."""
    real_run = subprocess.run

    def broken(cmd, *a, **kw):
        if "merge-base" in cmd:
            return subprocess.CompletedProcess(cmd, 128, "", "fatal: simulated")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(pytest.fail.Exception, match="failed \\(128\\)"):
        _is_ancestor("HEAD", "HEAD")
