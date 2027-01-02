"""The behaviour checks behind each exemption kind (ENH-014 PW0 FPRD FR-12 to FR-15, Q-B2 (a)).

Each function returns a list of problems (empty: the backing bites). None of them reads a reason string.
"""
from __future__ import annotations

import ast
import asyncio
import importlib
import re
from pathlib import Path
from typing import Any, Optional

from src.mcp_server.route_map import normalise
from tests.support.parity.guard import REPO_ROOT, Exemption

AGENT_HEADER = "X-MiStudio-Agent"
PADR_GLOB = "000_PADR|*.md"


def _concrete(path: str, value: str = "parity_x") -> str:
    return path.replace("{}", value)


async def _call(app, method: str, url: str, headers=None, json=None, params=None):
    import httpx

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://parity") as c:
        return await c.request(method, url, headers=headers or {}, json=json, params=params)


def _code(response) -> Optional[str]:
    try:
        detail = response.json().get("detail")
    except Exception:  # noqa: BLE001 — a non-JSON answer has no code
        return None
    if isinstance(detail, dict):
        return detail.get("code")
    return None


def check_operator_only(e: Exemption, app=None) -> list[str]:
    """FR-12: the agent header is refused 403 with the recorded code."""
    if app is None:
        from src.main import app
    r = asyncio.run(_call(app, e.method, _concrete(e.path), headers={AGENT_HEADER: "mcp"},
                          json=e.backing.get("body"), params=e.backing.get("query")))
    if r.status_code != 403 or _code(r) != e.backing["refusal_code"]:
        return [f"{e.method} {e.path}: OPERATOR_ONLY says 403 {e.backing['refusal_code']!r}, the route answered "
                f"{r.status_code} {_code(r)!r} to the agent header ({r.text[:160]})"]
    return []


# ── INTERNAL: resolve the caller's call by AST ─────────────────────────────────────────────────────────────────

def _sibling_root(repo: Optional[str]) -> Optional[Path]:
    if not repo:
        return REPO_ROOT
    import os

    override = os.environ.get(f"{repo.upper()}_REPO")
    from tests.support.sibling_repos import checkouts_parent

    root = Path(override) if override else checkouts_parent() / repo
    return root if root.is_dir() else None


def _function(tree: ast.Module, name: str) -> Optional[ast.AST]:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _module_strings(tree: ast.Module) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            out[node.targets[0].id] = _patterns(node.value, {}, {})
    return out


def _patterns(expr: ast.AST, consts: dict, locals_: dict) -> list[str]:
    """String patterns an expression can take; a formatted value is `{}`."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return [expr.value]
    if isinstance(expr, ast.JoinedStr):
        return ["".join(v.value if isinstance(v, ast.Constant) else "{}" for v in expr.values)]
    if isinstance(expr, ast.Name):
        return locals_.get(expr.id) or consts.get(expr.id) or []
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return [a + b for a in _patterns(expr.left, consts, locals_) for b in _patterns(expr.right, consts, locals_)]
    return []


def _matches(pattern: str, route_path: str) -> bool:
    p = pattern.split("?", 1)[0]
    while p.startswith("{}"):           # a base URL held in a variable: `{settings.internal_api_url}/api/...`
        p = p[2:]
    if not p.startswith("/"):
        return False
    p = normalise(p)
    return p == route_path or "/api/v1" + p == route_path


def check_internal(e: Exemption) -> tuple[list[str], Optional[str]]:
    """FR-13: `(problems, skip_reason)`. The caller holds a call with the route's method whose path argument (or the
    `path_from` function's string) resolves to the route."""
    root = _sibling_root(e.backing.get("repo"))
    if root is None:
        return [], f"{e.backing['repo']} is not checked out beside this repository (set {e.backing['repo'].upper()}_REPO)"
    file_name, func_name = e.backing["caller"].split(":", 1)
    path = root / file_name
    if not path.is_file():
        return [f"{e.method} {e.path}: caller file {path} does not exist"], None
    tree = ast.parse(path.read_text(encoding="utf-8"))
    fn = _function(tree, func_name)
    if fn is None:
        return [f"{e.method} {e.path}: no function {func_name!r} in {file_name}"], None
    consts = _module_strings(tree)
    locals_: dict[str, list[str]] = {}
    for node in ast.walk(fn):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            locals_.setdefault(node.targets[0].id, []).extend(_patterns(node.value, consts, locals_))
    extra: list[str] = []
    if e.backing.get("path_from"):
        pf_file, pf_name = e.backing["path_from"].split(":", 1)
        pf_tree = ast.parse((root / pf_file).read_text(encoding="utf-8"))
        pf_fn = _function(pf_tree, pf_name)
        if pf_fn is None:
            return [f"{e.method} {e.path}: no function {pf_name!r} in {pf_file}"], None
        extra = [p for n in ast.walk(pf_fn) if isinstance(n, ast.Return) and n.value is not None
                 for p in _patterns(n.value, _module_strings(pf_tree), {})]
    route_path = normalise(e.path)
    verbs = {e.method.lower()}
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in verbs):
            continue
        if not node.args:
            continue
        candidates = _patterns(node.args[0], consts, locals_) or extra
        if any(_matches(p, route_path) for p in candidates):
            return [], None
    return [f"{e.method} {e.path}: INTERNAL caller {e.backing['caller']} holds no .{e.method.lower()}(…) call "
            f"that resolves to the route"], None


# ── COVERED: both routes reach the same service ────────────────────────────────────────────────────────────────

def check_covered(e: Exemption, monkeypatch, app=None) -> list[str]:
    """FR-14: the route and its twin, each driven once with `service` replaced by a recorder, reach it once each
    with the expected argument."""
    if app is None:
        from src.main import app
    module_name, attr = e.backing["service"].split(":", 1)
    module = importlib.import_module(module_name)
    seen: list[tuple[Any, ...]] = []

    async def recorder(*args, **kwargs):
        seen.append(args + tuple(kwargs.values()))
        return {"recorded": True}

    monkeypatch.setattr(module, attr, recorder)
    problems = []
    twin_method, twin_path = e.backing["twin"].split(" ", 1)
    arg = e.backing.get("expect_arg")
    for method, url, body in ((e.method, _concrete(e.path, arg or "parity_x"), e.backing.get("body")),
                              (twin_method, _concrete(twin_path, arg or "parity_x"), e.backing.get("twin_body"))):
        before = len(seen)
        r = asyncio.run(_call(app, method, url, json=body))
        calls = seen[before:]
        if len(calls) != 1 or (arg is not None and arg not in calls[0]):
            problems.append(f"{e.method} {e.path}: COVERED by {e.backing['twin']}, but {method} {url} reached "
                            f"{e.backing['service']} {len(calls)} time(s) with {calls} (answer {r.status_code})")
    return problems


# ── DECISION: a dated row in the PADR's "Parity decisions" table ──────────────────────────────────────────────

def padr_path() -> Optional[Path]:
    found = sorted((REPO_ROOT / "0xcc" / "adrs").glob(PADR_GLOB)) if (REPO_ROOT / "0xcc" / "adrs").is_dir() else []
    return found[0] if found else None


def decision_rows(text: str) -> dict[str, dict[str, str]]:
    """`{id: {date, routes, decision}}` from the table under the heading `Parity decisions`."""
    rows: dict[str, dict[str, str]] = {}
    m = re.search(r"^#+ .*Parity decisions.*$", text, re.M)
    if not m:
        return rows
    for line in text[m.end():].splitlines():
        if line.startswith("#"):
            break
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 4 and re.fullmatch(r"PD-\d+", cells[0]):
            rows[cells[0]] = {"date": cells[1], "routes": cells[2], "decision": cells[3]}
    return rows


def check_decision(e: Exemption, text: str) -> list[str]:
    """FR-15: the id resolves to a dated row that names this route."""
    row = decision_rows(text).get(e.backing["decision"])
    if row is None:
        return [f"{e.method} {e.path}: decision {e.backing['decision']!r} is not in the PADR's Parity decisions table"]
    problems = []
    if not re.search(r"\d{4}-\d{2}-\d{2}", row["date"]):
        problems.append(f"{e.method} {e.path}: decision {e.backing['decision']} has no date")
    named = {normalise(m.group(2)) for m in re.finditer(r"`(POST|PUT|PATCH|DELETE) ([^`]+)`", row["routes"])
             if m.group(1) == e.method}
    if normalise(e.path) not in named:
        problems.append(f"{e.method} {e.path}: decision {e.backing['decision']} does not name this route "
                        f"({row['routes']})")
    return problems
