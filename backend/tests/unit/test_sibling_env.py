"""debt2 item 3: sibling code runs with a scrubbed environment and no `.env` in its working directory.

miWorkbench's dev `.env` sets `ENVIRONMENT=development`; miForge's `Settings` reads `.env` from the working directory
and refuses that value, and miDataworks' `get_settings` read it from the inherited environment, so 12 cross-repo tests
failed on a developer machine. Each case here plants both leaks (the variable in `os.environ`, a `.env` in the working
directory) and requires that the sibling sees neither.

Controls (recorded in the debt2 report):
  `scrubbed_environment` keeps `os.environ` as it is            -> test_in_process_code_sees_neither_leak red
  `sibling_modules` does not enter `scrubbed_environment`       -> test_in_process_code_sees_neither_leak red
  the G5 subprocess goes back to `os.environ` minus DATABASE_URL -> test_the_g5_subprocess_gets_the_scrubbed_env red
  a miForge loader goes back to its own sys.path swap           -> test_every_miforge_loader_scrubs red
"""
from __future__ import annotations

import ast
import os
from pathlib import Path

from tests.support.sibling_env import BASE_KEYS, scrubbed_environment, sibling_env, sibling_modules

UNIT = Path(__file__).resolve().parent


def _plant(monkeypatch, tmp_path):
    monkeypatch.setenv("ENVIRONMENT", "development")
    monkeypatch.setenv("DATABASE_URL", "postgresql://leak/leak")
    workdir = tmp_path / "workbench"
    workdir.mkdir()
    (workdir / ".env").write_text("ENVIRONMENT=development\n")
    monkeypatch.chdir(workdir)
    return workdir


def test_sibling_env_keeps_only_the_basics_and_the_needs(monkeypatch, tmp_path):
    _plant(monkeypatch, tmp_path)
    monkeypatch.setenv("MIFORGE_TOKEN", "t")
    env = sibling_env(needs=("MIFORGE_TOKEN",), extra={"X": "1"})
    assert "ENVIRONMENT" not in env and "DATABASE_URL" not in env
    assert env["MIFORGE_TOKEN"] == "t" and env["X"] == "1" and env["PATH"] == os.environ["PATH"]
    assert set(env) <= set(BASE_KEYS) | {"MIFORGE_TOKEN", "X"} | {k for k in env if k.startswith("LC_")}


def test_in_process_code_sees_neither_leak(monkeypatch, tmp_path):
    workdir = _plant(monkeypatch, tmp_path)
    src = tmp_path / "sibling_src"
    (src / "fakecfg").mkdir(parents=True)
    (src / "fakecfg" / "__init__.py").write_text(
        "import os\nfrom pathlib import Path\n"
        "def seen():\n    return os.environ.get('ENVIRONMENT'), os.environ.get('DATABASE_URL'), Path('.env').exists()\n")
    with sibling_modules(src):
        import fakecfg

        assert fakecfg.seen() == (None, None, False)
    assert os.environ["ENVIRONMENT"] == "development" and Path.cwd() == workdir
    with scrubbed_environment(needs=("ENVIRONMENT",)):
        assert os.environ["ENVIRONMENT"] == "development" and not Path(".env").exists()
    assert os.environ["DATABASE_URL"] == "postgresql://leak/leak"


def test_the_g5_subprocess_gets_the_scrubbed_env(monkeypatch, tmp_path):
    """The G5 test hands its miDataworks subprocess `sibling_env()`: read from the source by AST (the subprocess
    needs a miDataworks venv to run for real, which CI's sibling job has)."""
    tree = ast.parse((UNIT / "test_g5_scores_route_accept_source_cross_repo.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "run"]
    envs = [kw.value for c in calls for kw in c.keywords if kw.arg == "env"]
    assert len(envs) == 1 and isinstance(envs[0], ast.Name)
    assigned = [n.value for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(getattr(t, "id", None) == envs[0].id for t in n.targets)]
    assert len(assigned) == 1 and isinstance(assigned[0], ast.Call) and getattr(assigned[0].func, "id", "") == \
        "sibling_env", ast.dump(assigned[0])


class _Entered(Exception):
    pass


def test_every_miforge_loader_scrubs(monkeypatch, tmp_path):
    """Each in-process miForge loader enters `sibling_modules` with miForge's `backend/src`: the loader is called
    against a planted checkout with `sibling_modules` replaced by a recorder (behaviour, not a source scrape)."""
    import importlib

    src = tmp_path / "miForge" / "backend" / "src"
    for rel in ("api/v1/endpoints/wsp_candidates.py", "api/v1/endpoints/runs_index.py", "wsp/bundles.py",
                "clients/miworkbench.py"):
        (src / rel).parent.mkdir(parents=True, exist_ok=True)
        (src / rel).write_text("")
    monkeypatch.setenv("MIFORGE_REPO", str(tmp_path / "miForge"))
    loaders = {"tests.unit.test_wsp_import_by_candidate_cross_repo": "miforge",
               "tests.unit.test_gpu_preflight_cross_repo": "miforge",
               "tests.unit.test_bundle_route_cross_repo": "miforge_backend"}
    for module_name, loader in loaders.items():
        module = importlib.import_module(module_name)
        entered = []

        def recorder(path, *a, **k):
            entered.append(Path(path))
            raise _Entered

        monkeypatch.setattr(module, "sibling_modules", recorder)
        try:
            with getattr(module, loader)():
                pass
        except _Entered:
            pass
        assert entered == [src], (module_name, entered)


def test_the_locale_variables_travel(monkeypatch):
    """debt2 review: `LC_*` is kept (a sibling decoding bytes needs the caller's locale); dropping the prefix rule
    survived every case above."""
    monkeypatch.setenv("LC_ALL", "C.UTF-8")
    monkeypatch.setenv("LC_CTYPE", "C.UTF-8")
    monkeypatch.setenv("LCX_NOT_LOCALE", "x")
    env = sibling_env()
    assert env["LC_ALL"] == "C.UTF-8" and env["LC_CTYPE"] == "C.UTF-8"
    assert "LCX_NOT_LOCALE" not in env


def test_a_sibling_top_level_name_is_swapped_and_put_back(tmp_path):
    """debt2 review: a sibling package named like one already imported here (miForge's `api`, `models`, `core`) is
    imported FRESH from the sibling inside the block, and the name means what it meant before once the block ends.
    Both halves survived mutation: neither the pre-block removal nor the restore was pinned."""
    import sys
    import types

    name = "crc_sibling_top"
    ours = types.ModuleType(name)
    ours.WHO = "workbench"
    ours_sub = types.ModuleType(f"{name}.sub")
    sys.modules[name], sys.modules[f"{name}.sub"] = ours, ours_sub
    src = tmp_path / "sibling_src"
    (src / name).mkdir(parents=True)
    (src / name / "__init__.py").write_text("WHO = 'sibling'\n")
    try:
        with sibling_modules(src):
            import importlib

            assert importlib.import_module(name).WHO == "sibling"
            assert f"{name}.sub" not in sys.modules
        assert sys.modules[name] is ours and sys.modules[f"{name}.sub"] is ours_sub
    finally:
        sys.modules.pop(name, None)
        sys.modules.pop(f"{name}.sub", None)
