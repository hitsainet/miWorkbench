"""Run a sibling app's code with a SCRUBBED environment (debt2 item 3).

A cross-repo test that runs miForge's or miDataworks' code used to run it with miWorkbench's environment: every
variable of the developer's shell or CI job, and miWorkbench's working directory. miWorkbench's dev `.env` sets
`ENVIRONMENT=development`; miForge's `Settings` reads `.env` from the working directory and allows only
`dev|ci|prod`, so 11 cross-repo tests failed on a developer machine and passed in CI. The cure is not to ask
developers to edit their `.env`: the sibling gets only the variables it needs, and a working directory with no `.env`.

* `sibling_env(needs=..., extra=...)`: the environment for a sibling SUBPROCESS: the process basics (`BASE_KEYS`,
  `LC_*`), the named `needs` when set here, then `extra`.
* `scrubbed_environment(needs=...)`: the same for code loaded IN PROCESS: `os.environ` holds only that set and the
  working directory is an empty temporary directory for the block; both are restored afterwards.
* `sibling_modules(src, needs=...)`: `scrubbed_environment` plus `src` on `sys.path`, the sibling's top-level
  packages swapped out of `sys.modules` and restored afterwards (the loaders in the cross-repo tests).

`test_sibling_env.py` pins all three, and that each cross-repo loader goes through them.
"""
from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

#: What any process needs to start: the search path, the user, the locale and a temporary directory.
BASE_KEYS = ("PATH", "HOME", "USER", "LOGNAME", "LANG", "LANGUAGE", "TZ", "TMPDIR", "SYSTEMROOT")


def sibling_env(needs: Iterable[str] = (), extra: Mapping[str, str] | None = None,
                environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """The base keys and `LC_*` from `environ` (default `os.environ`), the named `needs` that are set, then `extra`."""
    env = os.environ if environ is None else environ
    wanted = set(BASE_KEYS) | set(needs)
    out = {k: v for k, v in env.items() if k in wanted or k.startswith("LC_")}
    out.update(extra or {})
    return out


@contextmanager
def scrubbed_environment(needs: Iterable[str] = ()) -> Iterator[Path]:
    """For the block: `os.environ` is `sibling_env(needs)` and the working directory an empty temporary directory
    (so no `.env` is read from it). Yields that directory."""
    saved_env = dict(os.environ)
    saved_cwd = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="sibling-cwd-") as cwd:
        os.environ.clear()
        os.environ.update(sibling_env(needs, environ=saved_env))
        os.chdir(cwd)
        try:
            yield Path(cwd)
        finally:
            os.chdir(saved_cwd)
            os.environ.clear()
            os.environ.update(saved_env)


@contextmanager
def sibling_modules(src: Path, needs: Iterable[str] = ()) -> Iterator[None]:
    """`src` importable for the block, in a scrubbed environment; the sibling's top-level names are taken out of
    `sys.modules` before and after, and whatever they named before is put back."""
    src = Path(src)
    tops = {p.name for p in src.iterdir() if (p / "__init__.py").is_file()} | {p.stem for p in src.glob("*.py")}
    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] in tops}
    for name in saved:
        del sys.modules[name]
    sys.path.insert(0, str(src))
    try:
        with scrubbed_environment(needs):
            yield
    finally:
        sys.path.remove(str(src))
        for name in [n for n in sys.modules if n.split(".")[0] in tops]:
            del sys.modules[name]
        sys.modules.update(saved)
