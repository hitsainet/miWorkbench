"""The UI/MCP parity guard's inputs and its two-side rule (ENH-014 PW0, miWorkbench's share; PW0 FPRD FR-1 to FR-24).

Every input comes from an authority, never from a hand-kept list of routes:

* **Write routes**: `app.openapi()["paths"]` of the real app (POST, PUT, PATCH, DELETE), parameters normalised to
  `{}` (memory: app-routes-is-not-a-route-list). Cross-checked against the committed answers contract (FR-1).
* **The MCP side**: the DEPLOYED registry, `tests/support/live_registry.deployed_tools()` (train W-7, ENH-014 D11a:
  native categories in `DEFAULT_CATEGORIES` and the manifest, relays with their address set there, every switch the
  manifest's), joined to the one route walker (`called_routes`). Only miWorkbench's own server counts: never a
  miAssist adapter (D15b, FR-5).
* **The UI side**: the generated UI call index `frontend/parity/ui-call-index.json`
  (`frontend/scripts/parity/ui-call-index.mjs`), whose entries are the calls the MOUNTED UI makes (FR-6).

A write route needs both sides. A missing side must be covered by a code-backed exemption (`exemptions.py`) or a
baseline row (`baseline.json`), which can only shrink (FR-16). Three failures are kept apart (FR-9): a GAP (a side
missing with neither), a CONTRADICTION (an exemption or row for a side that is present) and STALE (one for a route
or side that does not exist).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field as dc_field
from pathlib import Path
from typing import Iterable, Mapping, Optional

from src.mcp_server.route_map import normalise

API = "/api/v1"
WRITE_METHODS = ("POST", "PUT", "PATCH", "DELETE")
HTTP = {"get", "post", "put", "patch", "delete"}
SIDES = ("ui", "mcp")

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
INDEX_PATH = REPO_ROOT / "frontend" / "parity" / "ui-call-index.json"
INDEX_KIND = "miworkbench.ui-call-index/v1"
ANSWERS_PATH = REPO_ROOT / "docs" / "schemas" / "miworkbench-answers-v1.json"
BASELINE_PATH = HERE / "baseline.json"
ORIGIN_PATH = HERE / "baseline_origin.json"
BASELINE_KIND = "miworkbench.parity-baseline/v1"
#: The sub-waves that close miWorkbench rows (PW3 FPRD §3.1) and PW1r, the miServer relays built in miWorkbench.
WAVES = ("PW1", "PW1r", "PW2", "PW3a", "PW3b", "PW3c", "PW4")

Route = tuple[str, str]


def served_routes(app=None) -> set[Route]:
    """Every `(METHOD, normalised path)` the live app serves, all methods."""
    if app is None:
        from src.main import app
    return {
        (method.upper(), normalise(path))
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method in HTTP
    }


def write_routes(served: Iterable[Route]) -> set[Route]:
    return {r for r in served if r[0] in WRITE_METHODS}


def answers_contract_routes(path: Path = ANSWERS_PATH) -> set[Route]:
    """Every route the committed answers contract names: `responses`, `excluded` and `not_covered` (FR-1)."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    out: set[Route] = set()
    for section in ("responses", "excluded", "not_covered"):
        for key in doc.get(section) or {}:
            method, route = key.split(" ", 1)
            out.add((method.upper(), normalise(route)))
    return out


def load_index(path: Path = INDEX_PATH) -> dict:
    index = json.loads(path.read_text(encoding="utf-8"))
    if index.get("kind") != INDEX_KIND:
        raise AssertionError(f"{path}: kind {index.get('kind')!r}, expected {INDEX_KIND!r}")
    return index


def ui_routes(index: Mapping) -> dict[Route, list[str]]:
    """`{(METHOD, path): [call sites]}` of the MOUNTED calls only (`unmounted` never counts)."""
    out: dict[Route, list[str]] = {}
    for e in index["entries"]:
        out.setdefault((e["method"], normalise(e["path"])), []).append(e["site"])
    return out


def mcp_routes(monkeypatch, env: Optional[Mapping[str, str]] = None) -> dict[Route, set[str]]:
    """`{(METHOD, path): {tools}}` for the tools the DEPLOYED server registers (W-7's reader)."""
    from tests.support import live_registry as lr

    tools = lr.deployed_tools(monkeypatch, env)
    return lr.called_routes(tools, "miworkbench", API)


# ── exemptions and baseline rows ─────────────────────────────────────────────────────────────────────────────────

KINDS = ("OPERATOR_ONLY", "INTERNAL", "COVERED", "DECISION")
#: The keys each kind's backing must carry (PW0 FPRD Q-B1 (a)); the guard checks each by behaviour (FR-12 to FR-15).
BACKING_KEYS = {
    "OPERATOR_ONLY": {"refusal_code"},
    "INTERNAL": {"caller"},
    "COVERED": {"twin", "service"},
    "DECISION": {"decision"},
}


@dataclass(frozen=True)
class Exemption:
    method: str
    path: str
    side: str
    kind: str
    backing: Mapping
    reason: str
    source: str
    field: Optional[str] = None

    @property
    def route(self) -> Route:
        return (self.method, normalise(self.path))


@dataclass(frozen=True)
class BaselineRow:
    method: str
    path: str
    side: str
    wave: str
    source: str
    field: Optional[str] = None

    @property
    def route(self) -> Route:
        return (self.method, normalise(self.path))

    def key(self) -> tuple:
        return (self.method, normalise(self.path), self.field, self.side)

    def as_dict(self) -> dict:
        return {"method": self.method, "path": self.path, "field": self.field, "side": self.side,
                "wave": self.wave, "source": self.source}


def validate_exemption(e: Exemption) -> list[str]:
    """FR-11: every field present and valid. A reason alone is never enough (BR-1's fourth control)."""
    problems = []
    where = f"{e.method} {e.path} [{e.side}]"
    if e.method not in WRITE_METHODS:
        problems.append(f"{where}: method {e.method!r} is not a write method")
    if e.side not in SIDES:
        problems.append(f"{where}: side {e.side!r} is not one of {SIDES}")
    if e.kind not in KINDS:
        problems.append(f"{where}: kind {e.kind!r} is not one of {KINDS}")
    elif not isinstance(e.backing, Mapping) or not BACKING_KEYS[e.kind] <= set(e.backing) or \
            not all(e.backing.get(k) for k in BACKING_KEYS[e.kind]):
        problems.append(f"{where}: a {e.kind} exemption needs a backing with {sorted(BACKING_KEYS[e.kind])}")
    if not (e.reason or "").strip():
        problems.append(f"{where}: no reason")
    if not valid_source(e.source):
        problems.append(f"{where}: source {e.source!r} is not a sweep row, a BRD decision or a dated decision id")
    if e.field is not None:
        problems.append(f"{where}: field-level exemptions wait for PW0 FR-10 (not built in miWorkbench yet)")
    return problems


def valid_source(source: str) -> bool:
    import re

    s = (source or "").strip()
    return bool(
        re.fullmatch(r"sweep miWorkbench [AB] \d+", s)
        or re.fullmatch(r"D\d+[a-z]?", s)
        or re.fullmatch(r"PW0-R\d+", s)
        or re.fullmatch(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9.]+)+", s)
    )


def load_baseline(path: Path = BASELINE_PATH) -> list[BaselineRow]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("kind") != BASELINE_KIND:
        raise AssertionError(f"{path}: kind {doc.get('kind')!r}, expected {BASELINE_KIND!r}")
    return [BaselineRow(r["method"], r["path"], r["side"], r["wave"], r["source"], r.get("field"))
            for r in doc["rows"]]


def baseline_text(rows: Iterable[BaselineRow]) -> str:
    """The one serialisation of a baseline file (sorted; regenerated by `tests.support.parity.regenerate`)."""
    ordered = sorted(rows, key=lambda r: (normalise(r.path), r.method, r.field or "", r.side))
    return json.dumps({"kind": BASELINE_KIND, "rows": [r.as_dict() for r in ordered]}, indent=1) + "\n"


def validate_row(r: BaselineRow) -> list[str]:
    where = f"{r.method} {r.path} [{r.side}]"
    problems = []
    if r.method not in WRITE_METHODS or r.side not in SIDES:
        problems.append(f"{where}: not a write route side")
    if r.wave not in WAVES:
        problems.append(f"{where}: wave {r.wave!r} is not one of {WAVES}")
    if not valid_source(r.source):
        problems.append(f"{where}: source {r.source!r} is neither a sweep row nor a PW0 ruling (FR-17)")
    if r.field is not None:
        problems.append(f"{where}: field-level rows wait for PW0 FR-10 (not built in miWorkbench yet)")
    return problems


# ── the two-side rule ────────────────────────────────────────────────────────────────────────────────────────────

FIXES = ("add the missing side (a mounted UI call, or a tool in a deployed category)",
         "add a code-backed exemption in backend/tests/support/parity/exemptions.py",
         "(PW0 only) add a reconciled baseline row: python -m tests.support.parity.regenerate --write")


@dataclass
class Findings:
    gaps: list[str] = dc_field(default_factory=list)
    contradictions: list[str] = dc_field(default_factory=list)
    stale: list[str] = dc_field(default_factory=list)

    def message(self, kind: str) -> str:
        items = getattr(self, kind)
        head = {
            "gaps": f"{len(items)} write-route side(s) with no UI caller or no deployed tool, and no exemption or "
                    "baseline row. Each fix is one of: " + "; ".join(f"({i + 1}) {f}" for i, f in enumerate(FIXES)),
            "contradictions": f"{len(items)} exemption(s) or baseline row(s) for a side that is PRESENT. Remove them "
                              "(a closed gap leaves the baseline in the commit that closes it, BR-3):",
            "stale": f"{len(items)} exemption(s) or baseline row(s) for a route or side the app does not serve. "
                     "Remove them:",
        }[kind]
        return head + "\n  " + "\n  ".join(items)


def evaluate(writes: set[Route], ui: Mapping[Route, list[str]], mcp: Mapping[Route, set[str]],
             exemptions: Iterable[Exemption], baseline: Iterable[BaselineRow]) -> Findings:
    """FR-9: for each served write route and each side, the side is present, exempt or baselined."""
    f = Findings()
    present = {"ui": set(ui), "mcp": set(mcp)}
    covered: dict[tuple[Route, str], str] = {}
    for e in exemptions:
        covered[(e.route, e.side)] = f"exemption {e.kind} ({e.source})"
    for r in baseline:
        covered.setdefault((r.route, r.side), f"baseline row {r.wave} ({r.source})")
    for route in sorted(writes, key=lambda x: (x[1], x[0])):
        for side in SIDES:
            where = f"{route[0]} {route[1]} side {side}"
            if route in present[side]:
                if (route, side) in covered:
                    by = sorted(ui[route]) if side == "ui" else sorted(mcp[route])
                    f.contradictions.append(f"{where}: {covered[(route, side)]}, but it is reached by {by}")
            elif (route, side) not in covered:
                other = "ui" if side == "mcp" else "mcp"
                has = (sorted(ui.get(route, [])) if other == "ui" else sorted(mcp.get(route, set()))) or "nothing"
                f.gaps.append(f"{where} is missing (the {other} side has {has})")
    for (route, side), what in sorted(covered.items()):
        if route not in writes:
            f.stale.append(f"{route[0]} {route[1]} side {side}: {what} names a route the app does not serve")
    return f


def require_cross_repo() -> bool:
    """The suite's one reader of the cross-repo switch (ENH-014 train review: this read the two spellings itself,
    which `test_cross_repo_flag.py::test_no_direct_old_prefix_read_in_tests` refuses, and which hid the guard from the
    miServer-reader selector's switch census)."""
    from tests.support.cross_repo import require_cross_repo as _shared

    return _shared()
