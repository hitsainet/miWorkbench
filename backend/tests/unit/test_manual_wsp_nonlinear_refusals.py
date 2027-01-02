"""071 FTASKS 8.7: the manual's non-linear WSP refusal table names only codes the server really sends.

`manual/docs/core-workflow/probe-monitors.md`, section "5. Non-linear heads: MLP and barrier probes", lists the
refusals of the `mlp_probe` and `barrier_probe` kinds with their HTTP statuses. Each row must be:

- a code in the live registry (`core.error_codes.CODES`), not reserved (a reserved code is sent by no route), with the
  status the registry gives it;
- RAISED somewhere in `src/`: the first argument of a call to a refusal (`...Refused`, `lens_refused`, `_refused`,
  `HTTPException`), as a string literal or a module-level constant naming one, or the `"code"` of an inline detail
  dict — read from the AST, never by a text search (a text search also matches docstrings and the registry itself).

The settings the section names (`wsp_mlp_enabled`, `wsp_barrier_enabled`, `wsp_score_*`) must be runtime keys of the
live settings registry, under the labels the section prints.

Controls (recorded in the FTASKS progress log): a made-up code added to the table → red; a real code's status changed
in the table → red; a registered, unreserved code that no route raises added to the table → red (the raise check
alone).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
MANUAL = REPO / "manual" / "docs" / "core-workflow" / "probe-monitors.md"
SRC = REPO / "backend" / "src"
HEADING = "### 5. Non-linear heads: MLP and barrier probes"


def _section() -> str:
    text = MANUAL.read_text()
    assert HEADING in text, f"{MANUAL.name} lost the section {HEADING!r}"
    body = text.split(HEADING, 1)[1]
    return re.split(r"\n#{2,3} ", body, maxsplit=1)[0]


def _table_rows() -> list[tuple[str, int]]:
    rows = re.findall(r"^\| `([a-z_]+)` \| (\d{3}) \|", _section(), flags=re.MULTILINE)
    return [(code, int(status)) for code, status in rows]


def _raised_codes() -> set[str]:
    """Every string a `...Refused(...)` / `HTTPException(...)` call in src/ passes as its code, with module-level string
    constants resolved (`NOT_BOUND = "candidate_not_the_registered_patch"` then `ScoreRefused(NOT_BOUND, ...)`)."""
    raised: set[str] = set()
    for path in SRC.rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        constants = {t.id: node.value.value for node in tree.body if isinstance(node, ast.Assign)
                     for t in node.targets if isinstance(t, ast.Name)
                     and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):   # an HTTP detail built inline: {"code": "...", ...}
                for key, value in zip(node.keys, node.values, strict=True):
                    if (isinstance(key, ast.Constant) and key.value == "code" and isinstance(value, ast.Constant)
                            and isinstance(value.value, str)):
                        raised.add(value.value)
                continue
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if not ("refused" in name.lower() or name == "HTTPException"):
                continue
            candidates = list(node.args[:2]) + [k.value for k in node.keywords if k.arg in ("code", "detail")]
            for arg in candidates:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    raised.add(arg.value)
                elif isinstance(arg, ast.Name) and arg.id in constants:
                    raised.add(constants[arg.id])
    return raised


def test_the_table_is_read():
    """The guard reads a real table (an empty parse would assert nothing)."""
    rows = _table_rows()
    assert len(rows) >= 10, rows
    assert len({c for c, _ in rows}) == len(rows), "a code is listed twice"


def test_every_listed_code_is_a_live_unreserved_code_with_its_status():
    from src.core.error_codes import CODES

    wrong = []
    for code, status in _table_rows():
        entry = CODES.get(code)
        if entry is None:
            wrong.append(f"{code}: not in core.error_codes.CODES")
        elif entry.reserved:
            wrong.append(f"{code}: reserved (no route sends it): {entry.reserved}")
        elif status not in entry.statuses:
            wrong.append(f"{code}: the manual says {status}, the registry says {entry.statuses}")
    assert not wrong, "\n".join(wrong)


def test_every_listed_code_is_raised_by_the_server():
    raised = _raised_codes()
    assert {"wsp_phase_not_enabled", "coverage_regressed"} <= raised, "the AST reader no longer finds raises"
    missing = [code for code, _ in _table_rows() if code not in raised]
    assert not missing, f"the manual lists codes no `...Refused(...)` call in src/ raises: {missing}"


@pytest.mark.parametrize("key", ["wsp_mlp_enabled", "wsp_barrier_enabled", "wsp_score_max_heads",
                                 "wsp_score_max_heads_per_set", "wsp_score_max_changed_entries_ceiling",
                                 "wsp_score_timeout_seconds"])
def test_the_settings_named_are_runtime_keys_under_their_printed_labels(key):
    from src.core.config import RUNTIME_KEYS

    section = _section()
    assert key in RUNTIME_KEYS, f"{key} is not a runtime key"
    label = RUNTIME_KEYS[key].label
    assert f"**{label}**" in section, f"the section does not print {key}'s label {label!r}"
