"""Every site in `src/` that sets an error code, found by walking the AST (train W-4, WB-ERROR-CODES-DOC).

`src/core/error_codes.py` is the registry; `tests/unit/test_error_codes_registry.py` holds it to what this scan finds.
The scan is a second view beside the runtime check in `tests/support/answer_middleware.py` (which sees every refusal a
test provokes); it exists for the refusals no test provokes.

**What a site is.** An *origin* is a dict display with the key `"code"` (`{"code": ...}`) or a `dict(code=...)` call.
Its value is RESOLVED to the codes it can hold:

* a string literal, or a conditional or boolean of literals;
* a name bound in the enclosing function (every binding must resolve), at module level, or imported (the imported
  module is loaded and the attribute read: it must be a `str`);
* `module.NAME` for an imported module, read the same way;
* a parameter of an enclosing function: that function becomes a **carrier** (it carries a code in from its caller),
  and every call of it is resolved in turn, at the call's own site;
* `self.<attr>` in a class whose `__init__` (or dataclass field) stores a parameter in `<attr>`: the class becomes a
  carrier, and so does every subclass (`super().__init__(...)` is a call of the base);
* `<v>.<attr>` where `<v>` is bound by `except SomeClass as <v>`: that class's carrier, as for `self`.

**Fail closed.** Anything else (a subscript, an argument that is not one of the above, a starred call, a carrier
called by a name that resolves to two definitions, a carrier passed around as a value) is UNRESOLVED and the guard
fails, unless the site is named in `UNRESOLVED_SITES` with the reason it is not one of miWorkbench's codes. A site
whose code is not an error answer (a reason inside a 2xx body, a code stored on a row) is named in
`NOT_ERROR_ANSWERS`, by scope. Both tables are checked for stale entries, so neither can rot. A scan that finds no
origin at all, or fewer than `MIN_ORIGINS`, fails: it looked in the wrong place.

**Statuses.** Where the status is a literal beside the code (`HTTPException(409, {"code": ...})`, or a carrier's
`status`/`status_code` argument or default), it is recorded; the registry must list it.

Not scanned, by directory (each with its reason in `EXCLUDED_DIRS`): the MCP server (`{"refused": <code>}` tool
answers, not HTTP refusals) and the rule runner (its own process on a private socket; the backend maps its answers).
"""
from __future__ import annotations

import ast
import importlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

SRC = Path(__file__).resolve().parents[2] / "src"

EXCLUDED_DIRS = {
    "mcp_server": "MCP tool answers (`{\"refused\": <code>}`), not HTTP refusals; miAssist reads them as tool results",
    "rule_runner": "the code-rule runner, its own process on a private socket (`{\"error\": {code}}`); the backend "
                   "maps its answers to `FAILURE_WORDS` and its own refusals",
}

#: Scopes (`relpath`, `qualname`) whose `{"code": ...}` is NOT an HTTP error answer's code. Each origin or carrier in
#: one of these scopes is skipped. A scope that skips nothing is a stale entry and fails the guard.
NOT_ERROR_ANSWERS: dict[tuple[str, ...], str] = {
    # 057 phase A (review M2): readers no route calls yet; each entry leaves when phase B/C wires its route.
    ("services/steering_scope.py", "sensing_threshold"): "057 rule, no capture caller before phase B (6.9)",
    ("services/sae_loading.py", "SaeConfigIncomplete"): "057 loader; since phase B (5.3) raised in the capture, extraction "
        "and steering workers (a failed task's message), not yet an HTTP answer",
    ("services/probe_blend/engine.py", "blend_criterion_verdict"):
        "a blend criterion's `reasons[]` in a 2xx blend report, not a refusal",
    ("services/probe_blend/service.py", "stale_from"):
        "a blend report's `stale_reasons[]`, computed on read into a 2xx answer",
    ("services/probe_blend/service.py", "envelope"):
        "a failed blend report's stored `failure` in a 2xx answer",
    ("services/detector_success_report.py", "_reason"):
        "a success-report criterion's `reasons[]` in a 2xx report",
    ("workers/rules_evaluation_tasks.py", "_fail"):
        "a rules evaluation's stored `error` on its row (a 2xx read), set by the worker",
    ("workers/cleanup_stuck_rules_evaluations.py", "sweep"):
        "a stuck rules evaluation's stored `error` on its row (a 2xx read), set by the janitor",
    ("services/probe_dataset_lifecycle.py", "purge_many"):
        "one view's result inside the 2xx batch-purge answer (`results[]`), relaying that view's refusal",
    ("services/probe_dataset_lifecycle.py", "Blocker"):
        "a blocker: listed in a view's 2xx purge plan, and nested in `purge_blocked`'s `blockers[]` (not `detail.code`)",
    ("services/probe_monitor_run.py", "selection_exclusions"):
        "a probe's `reasons[]` for being left out of selection, in a 2xx answer",
    ("services/jlens_watchlist_store.py", "multi_piece_caveats"):
        "057 phase 10 (M12e): a watchlist concept's `caveats[]` in a 2xx create answer (the watchlist is saved)",
    ("services/behaviour_detector_definition.py", "warnings"):
        "a behaviour version's `warnings[]` in a 2xx answer (the version is saved)",
    ("services/probe_blend/service.py", "suggested", "'report_gone'"):
        "a suggested blend's `stale_reasons[]` in a 2xx answer (the refusal in the same function is kept)",
    ("api/error_codes_document.py", "document_body"):
        "the error-code document's own `$defs.code` schema (a JSON Schema keyword map, not an answer)",
    ("services/rule_set_store.py", "describe"):
        "a stored rule set's `validation` in a 2xx answer (the refusal's code, relayed)",
    ("services/rules_evaluation.py", "validate_request"):
        "the 2xx `valid: false` answer of the rule-set check route (the refusal's code, relayed)",
}

#: Origins whose value does not resolve to a miWorkbench code, by (`relpath`, `qualname`, the value's source text).
UNRESOLVED_SITES: dict[tuple[str, str, str], str] = {
    ("api/v1/endpoints/wsp_experiments.py", "_refused", "exc.code"):
        "miForge's own refusal relayed by its code with `decide_in: \"miforge\"` (registry `RELAYED`)",
    ("services/mcp_client_auth/service.py", "continue_", "minted"):
        "ENH-015 FR-9: the OAuth authorization CODE (RFC 6749 §4.1.2) put in the redirect's query; not an error code",
}

#: Fewer origins than this means the scan is looking in the wrong place (there were 151 at train W-4).
MIN_ORIGINS = 120

_STATUS_PARAMS = ("status", "status_code")
_HTTP_CALLS = {"HTTPException": (0, "status_code", 1, "detail"),
               "JSONResponse": (1, "status_code", 0, "content")}


@dataclass
class Site:
    relpath: str
    qualname: str
    line: int

    def __str__(self) -> str:
        return f"{self.relpath}:{self.line} ({self.qualname})"


@dataclass
class Scan:
    codes: dict[str, list[Site]] = field(default_factory=dict)
    statuses: dict[str, set[int]] = field(default_factory=dict)
    unresolved: list[str] = field(default_factory=list)
    origins: int = 0
    carriers: set[str] = field(default_factory=set)
    used_not_error: set[tuple[str, ...]] = field(default_factory=set)
    used_unresolved: set[tuple[str, str, str]] = field(default_factory=set)
    #: carrier key -> the codes its call sites carry; carrier key -> statuses of the sites that relay it.
    carrier_codes: dict[str, set[str]] = field(default_factory=dict)
    relay_statuses: dict[str, set[int]] = field(default_factory=dict)

    def add(self, code: str, site: Site, statuses: set[int]) -> None:
        self.codes.setdefault(code, []).append(site)
        self.statuses.setdefault(code, set()).update(statuses)


class _Module:
    def __init__(self, path: Path, root: Path = SRC) -> None:
        self.path = path
        self.relpath = path.relative_to(root).as_posix()
        parts = list(path.relative_to(root.parent).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        self.name = ".".join(parts)
        self.package = self.name if path.name == "__init__.py" else self.name.rsplit(".", 1)[0]
        self.tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        self.parent: dict[ast.AST, ast.AST] = {}
        for node in ast.walk(self.tree):
            for child in ast.iter_child_nodes(node):
                self.parent[child] = node
        self.imports: dict[str, tuple[str, Optional[str]]] = {}  # local name -> (module, attribute or None)
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname:
                        self.imports[alias.asname] = (alias.name, None)
            elif isinstance(node, ast.ImportFrom):
                base = self._absolute(node)
                for alias in node.names:
                    self.imports[alias.asname or alias.name] = (base, alias.name)
        self.module_values: dict[str, list[ast.expr]] = {}
        for stmt in self.tree.body:
            for target, value in _bindings(stmt):
                self.module_values.setdefault(target, []).append(value)

    def _absolute(self, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ""
        base = self.package.split(".")
        if node.level > 1:
            base = base[: len(base) - (node.level - 1)]
        return ".".join(base + ([node.module] if node.module else []))

    def scopes(self, node: ast.AST) -> list[ast.AST]:
        """The enclosing function and class definitions, innermost first."""
        out = []
        while node in self.parent:
            node = self.parent[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.append(node)
        return out

    def qualname(self, node: ast.AST) -> str:
        names = [s.name for s in reversed(self.scopes(node))]  # type: ignore[attr-defined]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        return ".".join(names) or "<module>"


def _bindings(stmt: ast.stmt) -> Iterable[tuple[str, ast.expr]]:
    if isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            yield from _pairs(target, stmt.value)
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
        yield stmt.target.id, stmt.value


def _pairs(target: ast.expr, value: ast.expr) -> Iterable[tuple[str, ast.expr]]:
    if isinstance(target, ast.Name):
        yield target.id, value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
            and len(target.elts) == len(value.elts):
        for t, v in zip(target.elts, value.elts, strict=True):
            yield from _pairs(t, v)


def _params(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    return [*fn.args.posonlyargs, *fn.args.args]


def _is_method(fn: ast.AST, module: _Module) -> bool:
    parent = module.parent.get(fn)
    return isinstance(parent, ast.ClassDef)


@dataclass(frozen=True)
class Carrier:
    """A function or class that carries a code in from its caller: the parameter, its call position and default."""

    relpath: str
    qualname: str
    name: str
    param: str
    index: Optional[int]
    default: Optional[ast.expr]
    status: Optional[tuple[str, Optional[int], Optional[ast.expr]]]

    @property
    def key(self) -> str:
        return f"{self.relpath}::{self.qualname}({self.param})"


class _Scanner:
    def __init__(self, root: Path = SRC) -> None:
        self.modules = [_Module(p, root) for p in sorted(root.rglob("*.py"))
                        if p.relative_to(root).parts[0] not in EXCLUDED_DIRS]
        self.by_name = {m.name: m for m in self.modules}
        self.defs: dict[str, list[tuple[_Module, ast.AST]]] = {}
        for m in self.modules:
            for node in ast.walk(m.tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    self.defs.setdefault(node.name, []).append((m, node))
        self.calls: list[tuple[_Module, ast.Call]] = [(m, n) for m in self.modules for n in ast.walk(m.tree)
                                                     if isinstance(n, ast.Call)]
        self.scan = Scan()
        self._done: set[str] = set()
        self._queue: list[Carrier] = []
        self._touched: list[str] = []

    # ── resolution ──────────────────────────────────────────────────────────────────────────────

    def resolve(self, expr: ast.expr, module: _Module, at: ast.AST, depth: int = 0) -> tuple[list[str], list[str]]:
        """(codes, problems) for `expr` as seen at `at`; a parameter it reaches is queued as a carrier."""
        if depth > 12:
            return [], [f"{ast.unparse(expr)}: resolution too deep"]
        if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
            return [expr.value], []
        if isinstance(expr, ast.IfExp):
            return self._merge(self.resolve(expr.body, module, at, depth + 1),
                               self.resolve(expr.orelse, module, at, depth + 1))
        if isinstance(expr, ast.BoolOp):
            out: tuple[list[str], list[str]] = ([], [])
            for value in expr.values:
                out = self._merge(out, self.resolve(value, module, at, depth + 1))
            return out
        if isinstance(expr, ast.Name):
            return self._resolve_name(expr.id, module, at, depth)
        if isinstance(expr, ast.Attribute):
            return self._resolve_attribute(expr, module, at, depth)
        return [], [f"{ast.unparse(expr)}: not a literal, a name or an attribute"]

    @staticmethod
    def _merge(a: tuple[list[str], list[str]], b: tuple[list[str], list[str]]) -> tuple[list[str], list[str]]:
        return a[0] + b[0], a[1] + b[1]

    def _resolve_name(self, name: str, module: _Module, at: ast.AST, depth: int) -> tuple[list[str], list[str]]:
        for scope in module.scopes(at):
            if isinstance(scope, ast.ClassDef):
                continue
            params = _params(scope)  # type: ignore[arg-type]
            local = [v for stmt in ast.walk(scope) if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                     and module.scopes(stmt)[:1] == [scope] for t, v in _bindings(stmt) if t == name]
            other = [n for n in ast.walk(scope) if isinstance(n, ast.Name) and n.id == name
                     and isinstance(n.ctx, ast.Store) and module.scopes(n)[:1] == [scope]
                     and not any(n is t for stmt in ast.walk(scope) if isinstance(stmt, (ast.Assign, ast.AnnAssign))
                                 for t in ast.walk(stmt) if t is n and _bound_plainly(stmt, n))]
            if other:
                return [], [f"{name}: bound in {scope.name} by a loop, a with or an unpacking"]  # type: ignore
            if any(p.arg == name for p in params):
                index = next(i for i, p in enumerate(params) if p.arg == name)
                self._carrier(module, scope, name, index)
                if local:
                    return self._fold(local, module, scope, depth)
                return [], []
            if local:
                return self._fold(local, module, scope, depth)
        if name in module.module_values:
            return self._fold(module.module_values[name], module, module.tree, depth)
        if name in module.imports:
            return self._imported(*module.imports[name], name)
        return [], [f"{name}: not bound in {module.relpath}"]

    def _fold(self, values: list[ast.expr], module: _Module, at: ast.AST, depth: int) -> tuple[list[str], list[str]]:
        out: tuple[list[str], list[str]] = ([], [])
        for value in values:
            out = self._merge(out, self.resolve(value, module, value, depth + 1))
        return out

    def _imported(self, mod: str, attr: Optional[str], name: str) -> tuple[list[str], list[str]]:
        try:
            target = importlib.import_module(mod)
            value = getattr(target, attr) if attr else target
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            return [], [f"{name}: importing {mod}.{attr} failed: {exc!r}"]
        if isinstance(value, str):
            return [value], []
        return [], [f"{name}: {mod}.{attr} is {type(value).__name__}, not a str"]

    def _resolve_attribute(self, expr: ast.Attribute, module: _Module, at: ast.AST,
                           depth: int) -> tuple[list[str], list[str]]:
        base = expr.value
        if isinstance(base, ast.Name) and base.id == "self":
            cls = next((s for s in module.scopes(at) if isinstance(s, ast.ClassDef)), None)
            if cls is None:
                return [], [f"{ast.unparse(expr)}: `self` outside a class"]
            return self._class_family_attribute(module, cls, expr.attr, depth)
        if isinstance(base, ast.Name):
            bound = self._except_class(base.id, module, at) or self._annotated_class(base.id, module, at)
            if bound is not None:
                found = self._class_named(bound, module)
                if found is None:
                    return [], [f"{ast.unparse(expr)}: `{bound}` names no one class in src/"]
                return self._class_family_attribute(found[0], found[1], expr.attr, depth)
            if base.id in module.imports and module.imports[base.id][1] is None or (
                    base.id in module.imports and self._is_module(*module.imports[base.id])):
                mod, attr = module.imports[base.id]
                return self._imported(mod if attr is None else f"{mod}.{attr}", expr.attr, ast.unparse(expr))
        return [], [f"{ast.unparse(expr)}: not `self.<attr>`, an `except` variable's attribute or a module constant"]

    @staticmethod
    def _is_module(mod: str, attr: Optional[str]) -> bool:
        if attr is None:
            return True
        try:
            importlib.import_module(f"{mod}.{attr}")
            return True
        except Exception:  # noqa: BLE001 - a name that is not a module
            return False

    def _except_class(self, name: str, module: _Module, at: ast.AST) -> Optional[str]:
        node = at
        while node in module.parent:
            node = module.parent[node]
            if isinstance(node, ast.ExceptHandler) and node.name == name and node.type is not None:
                t = node.type
                if isinstance(t, ast.Name):
                    return t.id
                if isinstance(t, ast.Attribute):
                    return t.attr
                return None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return None
        return None

    def _annotated_class(self, name: str, module: _Module, at: ast.AST) -> Optional[str]:
        """The class a parameter `name` of the enclosing function is annotated with (`exc: engine.EngineRefused`)."""
        for scope in module.scopes(at):
            if isinstance(scope, ast.ClassDef):
                continue
            for p in [*_params(scope), *scope.args.kwonlyargs]:  # type: ignore[arg-type, attr-defined]
                if p.arg == name:
                    t = p.annotation
                    return t.id if isinstance(t, ast.Name) else t.attr if isinstance(t, ast.Attribute) else None
            return None
        return None

    def _subclasses(self, cls: ast.ClassDef) -> list[tuple[_Module, ast.ClassDef]]:
        out: list[tuple[_Module, ast.ClassDef]] = []
        frontier = [cls.name]
        while frontier:
            name = frontier.pop()
            for m, n in (d for ds in self.defs.values() for d in ds):
                if isinstance(n, ast.ClassDef) and all(n is not o for _, o in out) and any(
                        (b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else None) == name
                        for b in n.bases):
                    out.append((m, n))
                    frontier.append(n.name)
        return out

    def _class_family_attribute(self, module: _Module, cls: ast.ClassDef, attr: str,
                                depth: int) -> tuple[list[str], list[str]]:
        """`<instance of cls or a subclass>.<attr>`: the union over the class and every subclass in src/ that sets
        `attr` itself (a class-level constant, or its own `__init__`)."""
        out = self._class_attribute(module, cls, attr, depth)
        for m, sub in self._subclasses(cls):
            if _class_level(sub, attr) is not None or any(
                    isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == "__init__"
                    and any(n == attr for stmt in ast.walk(x) if isinstance(stmt, ast.Assign) for t in stmt.targets
                            for n, _v in _self_pairs(t, stmt.value)) for x in sub.body):
                out = self._merge(out, self._class_attribute(m, sub, attr, depth))
        return out

    def _class_named(self, name: str, module: _Module) -> Optional[tuple[_Module, ast.ClassDef]]:
        found = [(m, n) for m, n in self.defs.get(name, ()) if isinstance(n, ast.ClassDef)]
        if len(found) == 1:
            return found[0]  # type: ignore[return-value]
        local = [(m, n) for m, n in found if m is module]
        return local[0] if len(local) == 1 else None  # type: ignore[return-value]

    def _class_attribute(self, module: _Module, cls: ast.ClassDef, attr: str,
                         depth: int) -> tuple[list[str], list[str]]:
        """`self.<attr>` of `cls`: from its `__init__`, its dataclass fields, a class-level constant, or its base's."""
        level = _class_level(cls, attr)
        own_init = any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"
                       and any(name == attr for stmt in ast.walk(n) if isinstance(stmt, ast.Assign)
                               for t in stmt.targets for name, _v in _self_pairs(t, stmt.value)) for n in cls.body)
        dataclass_ = any(_is_dataclass_decorator(d) for d in cls.decorator_list)
        if level is not None and not own_init and not dataclass_:
            return self.resolve(level, module, level, depth + 1)
        init = next((n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                     and n.name == "__init__"), None)
        if init is not None:
            values = [v for stmt in ast.walk(init) if isinstance(stmt, ast.Assign) for t in stmt.targets
                      for name, v in _self_pairs(t, stmt.value) if name == attr]
            if values:
                return self._fold(values, module, init, depth)
            sup = self._super_init(init)
            base = self._base_class(module, cls)
            if sup is not None and base is not None:
                return self._class_attribute(base[0], base[1], attr, depth)
            return [], [f"{cls.name}.{attr}: not set in __init__"]
        if any(_is_dataclass_decorator(d) for d in cls.decorator_list):
            fields = [n for n in cls.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
            index = next((i for i, f in enumerate(fields) if f.target.id == attr), None)  # type: ignore[union-attr]
            if index is not None:
                self._queue_carrier(Carrier(module.relpath, module.qualname(cls), cls.name, attr, index,
                                            fields[index].value, None))
                return [], []
        base = self._base_class(module, cls)
        if base is not None:
            return self._class_attribute(base[0], base[1], attr, depth)
        return [], [f"{cls.name}.{attr}: no __init__, no dataclass field and no base in src/"]

    def _base_class(self, module: _Module, cls: ast.ClassDef) -> Optional[tuple[_Module, ast.ClassDef]]:
        for base in cls.bases:
            name = base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
            if name is None:
                continue
            found = self._class_named(name, module)
            if found is not None:
                return found
        return None

    @staticmethod
    def _super_init(init: ast.AST) -> Optional[ast.Call]:
        for node in ast.walk(init):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "__init__" \
                    and isinstance(node.func.value, ast.Call) and isinstance(node.func.value.func, ast.Name) \
                    and node.func.value.func.id == "super":
                return node
        return None

    # ── carriers ────────────────────────────────────────────────────────────────────────────────

    def _carrier(self, module: _Module, fn: ast.AST, param: str, index: int) -> None:
        params = _params(fn)  # type: ignore[arg-type]
        cls = module.parent.get(fn)
        shift = 1 if _is_method(fn, module) and params and params[0].arg in ("self", "cls") else 0
        defaults = fn.args.defaults  # type: ignore[attr-defined]
        first_default = len(params) - len(defaults)
        default = defaults[index - first_default] if index >= first_default else None
        if default is None:
            kwonly = fn.args.kwonlyargs  # type: ignore[attr-defined]
            for arg, value in zip(kwonly, fn.args.kw_defaults, strict=True):  # type: ignore[attr-defined]
                if arg.arg == param:
                    default = value
        status = None
        for i, p in enumerate(params):
            if p.arg in _STATUS_PARAMS:
                sd = defaults[i - first_default] if i >= first_default else None
                status = (p.arg, i - shift, sd)
        for arg, value in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):  # type: ignore[attr-defined]
            if arg.arg in _STATUS_PARAMS:
                status = (arg.arg, None, value)
        if fn.name == "__init__" and isinstance(cls, ast.ClassDef):  # type: ignore[attr-defined]
            self._queue_carrier(Carrier(module.relpath, module.qualname(cls), cls.name, param, index - shift,
                                        default, status))
        else:
            self._queue_carrier(Carrier(module.relpath, module.qualname(fn), fn.name, param,  # type: ignore
                                        index - shift, default, status))

    def _queue_carrier(self, carrier: Carrier) -> None:
        self._touched.append(carrier.key)
        if carrier.key not in self._done:
            self._done.add(carrier.key)
            self._queue.append(carrier)

    def _skip(self, relpath: str, qualname: str, value: Optional[ast.expr] = None) -> bool:
        """Whether a scope (or, with `value`, one origin in it) is listed in `NOT_ERROR_ANSWERS`."""
        for entry in NOT_ERROR_ANSWERS:
            path, scope = entry[0], entry[1]
            if path != relpath or not (qualname == scope or qualname.startswith(scope + ".")):
                continue
            if len(entry) == 3 and (value is None or ast.unparse(value) != entry[2]):
                continue
            self.scan.used_not_error.add(entry)
            return True
        return False

    def _carrier_names(self, carrier: Carrier) -> list[tuple[_Module, ast.AST]]:
        """The carrier's definition and, for a class, every subclass in src/ (by base name)."""
        defs = [(m, n) for m, n in self.defs.get(carrier.name, ()) if m.relpath == carrier.relpath
                and m.qualname(n) == carrier.qualname]
        if not defs or not isinstance(defs[0][1], ast.ClassDef):
            return defs
        out = list(defs)
        frontier = [carrier.name]
        while frontier:
            name = frontier.pop()
            for m, n in (d for ds in self.defs.values() for d in ds):
                if isinstance(n, ast.ClassDef) and any(
                        (b.id if isinstance(b, ast.Name) else b.attr if isinstance(b, ast.Attribute) else None) == name
                        for b in n.bases) and (m, n) not in out:
                    own_init = any(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == "__init__"
                                   for x in n.body)
                    if not own_init:
                        out.append((m, n))
                        frontier.append(n.name)
                    # A subclass with its own __init__ calls the base through `super().__init__`: that call is a call
                    # site of this carrier (below), and the subclass becomes its own carrier from there.
        return out

    def _calls_of(self, carrier: Carrier) -> list[tuple[_Module, ast.Call, str]]:
        names = self._carrier_names(carrier)
        out = []
        targets = {(m.relpath, m.qualname(n)) for m, n in names}
        simple = {n.name for _, n in names}  # type: ignore[attr-defined]
        for module, call in self.calls:
            func = call.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name == "__init__" and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call) \
                    and isinstance(func.value.func, ast.Name) and func.value.func.id == "super":
                cls = next((s for s in module.scopes(call) if isinstance(s, ast.ClassDef)), None)
                base = self._base_class(module, cls) if cls is not None else None
                if base is not None and (base[0].relpath, base[0].qualname(base[1])) in targets:
                    out.append((module, call, cls.name))  # type: ignore[union-attr]
                continue
            if name not in simple:
                continue
            target = self._call_target(module, func, name)
            if target is None:
                self.scan.unresolved.append(f"{module.relpath}:{call.lineno}: a call of {name} that names more than "
                                            f"one definition (carrier {carrier.key})")
                continue
            if target in targets:
                out.append((module, call, name))
        return out

    def _call_target(self, module: _Module, func: ast.expr, name: str) -> Optional[tuple[str, str]]:
        candidates = self.defs.get(name, [])
        if len(candidates) == 1:
            m, n = candidates[0]
            return m.relpath, m.qualname(n)
        if isinstance(func, ast.Name):
            if name in module.imports:
                mod, attr = module.imports[name]
                owner = self.by_name.get(mod)
                hits = [(m, n) for m, n in candidates if owner is not None and m is owner
                        and module.parent.get(n) is None or (owner is not None and m is owner
                                                             and isinstance(m.parent.get(n), ast.Module))]
                if len(hits) == 1:
                    return hits[0][0].relpath, hits[0][0].qualname(hits[0][1])
            local = [(m, n) for m, n in candidates if m is module and isinstance(m.parent.get(n), ast.Module)]
            if len(local) == 1:
                return local[0][0].relpath, local[0][0].qualname(local[0][1])
            return None
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            alias = func.value.id
            if alias in ("self", "cls"):
                cls = next((s for s in module.scopes(func) if isinstance(s, ast.ClassDef)), None)
                hits = [(m, n) for m, n in candidates if m is module and module.parent.get(n) is cls]
                if len(hits) == 1:
                    return hits[0][0].relpath, hits[0][0].qualname(hits[0][1])
                return None
            if alias in module.imports:
                mod, attr = module.imports[alias]
                owner = self.by_name.get(mod if attr is None else f"{mod}.{attr}")
                hits = [(m, n) for m, n in candidates if m is owner and isinstance(m.parent.get(n), ast.Module)]
                if len(hits) == 1:
                    return hits[0][0].relpath, hits[0][0].qualname(hits[0][1])
        return None

    def _carrier_escapes(self, carrier: Carrier) -> list[str]:
        """A carrier referred to other than by a call, a raise, an `except`, `isinstance`, a base or an import: it
        could be called by another name, which no scan sees."""
        names = {n.name for _, n in self._carrier_names(carrier)}  # type: ignore[attr-defined]
        out = []
        for module in self.modules:
            for node in ast.walk(module.tree):
                if not (isinstance(node, ast.Name) and node.id in names and isinstance(node.ctx, ast.Load)):
                    continue
                parent = module.parent.get(node)
                if isinstance(parent, ast.Call) and parent.func is node:
                    continue
                if isinstance(parent, ast.ExceptHandler) or (isinstance(parent, ast.Tuple) and isinstance(
                        module.parent.get(parent), ast.ExceptHandler)):
                    continue
                if isinstance(parent, ast.ClassDef) and node in parent.bases:
                    continue
                if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id in (
                        "isinstance", "issubclass"):
                    continue
                if isinstance(parent, ast.Tuple) and isinstance(module.parent.get(parent), ast.Call) and isinstance(
                        module.parent.get(parent).func, ast.Name) and module.parent.get(parent).func.id in (  # type: ignore
                        "isinstance", "issubclass"):
                    continue
                if isinstance(parent, (ast.Subscript, ast.BinOp)) or isinstance(module.parent.get(parent), ast.arg) \
                        or isinstance(parent, ast.arg) or _in_annotation(node, module):
                    continue
                if isinstance(parent, ast.Attribute):  # `Carrier.something`: a class attribute read, not a call
                    continue
                out.append(f"{module.relpath}:{node.lineno}: {ast.unparse(parent)}")
        return out

    def _drain(self) -> None:
        while self._queue:
            carrier = self._queue.pop(0)
            self.scan.carriers.add(carrier.key)
            if self._skip(carrier.relpath, carrier.qualname):
                continue
            for escape in self._carrier_escapes(carrier):
                self.scan.unresolved.append(f"{escape}: carrier {carrier.key} used as a value")
            for module, call, _name in self._calls_of(carrier):
                qual = module.qualname(next(iter(module.scopes(call)), module.tree)) if module.scopes(call) \
                    else "<module>"
                if self._skip(module.relpath, qual):
                    continue
                arg = self._argument(call, carrier.param, carrier.index)
                site = Site(module.relpath, qual, call.lineno)
                if arg is _STARRED:
                    self.scan.unresolved.append(f"{site}: a starred call of carrier {carrier.key}")
                    continue
                if arg is None:
                    arg = carrier.default
                    if arg is None or (isinstance(arg, ast.Constant) and arg.value is None):
                        self.scan.unresolved.append(f"{site}: carrier {carrier.key} called without its code")
                        continue
                    self._touched = []
                    codes, problems = self._resolve_default(carrier, arg)
                    pairs = [(code, self._status(call, carrier, module)) for code in codes]
                    self._relayed(set().union(*(st for _, st in pairs)) if pairs else set())
                else:
                    pairs, problems = self._paired(arg, call, carrier, module)
                self.scan.carrier_codes.setdefault(carrier.key, set()).update(code for code, _ in pairs)
                for code, statuses in pairs:
                    self.scan.add(code, site, statuses)
                for problem in problems:
                    self.scan.unresolved.append(f"{site}: {problem}")

    def _resolve_default(self, carrier: Carrier, arg: ast.expr) -> tuple[list[str], list[str]]:
        module = next(m for m in self.modules if m.relpath == carrier.relpath)
        return self.resolve(arg, module, arg)

    @staticmethod
    def _argument(call: ast.Call, param: str, index: Optional[int]) -> object:
        for kw in call.keywords:
            if kw.arg == param:
                return kw.value
        positional = call.args
        if index is not None:
            for i, a in enumerate(positional):
                if isinstance(a, ast.Starred) and i <= index:
                    return _STARRED
            if index < len(positional):
                return positional[index]
        if any(kw.arg is None for kw in call.keywords):
            return _STARRED
        return None

    def _status_argument(self, call: ast.Call, carrier: Carrier) -> Optional[ast.expr]:
        if carrier.status is None:
            return None
        name, index, default = carrier.status
        arg = self._argument(call, name, index)
        return default if arg is None or arg is _STARRED else arg  # type: ignore[return-value]

    def _status(self, call: ast.Call, carrier: Carrier, module: _Module) -> set[int]:
        arg = self._status_argument(call, carrier)
        if arg is None:
            return set()
        owner = module if carrier.status and self._argument(call, carrier.status[0], carrier.status[1]) not in (
            None, _STARRED) else next(m for m in self.modules if m.relpath == carrier.relpath)
        return self._int_values(arg, owner)

    def _paired(self, arg: ast.expr, call: ast.Call, carrier: Carrier,
                module: _Module) -> tuple[list[tuple[str, set[int]]], list[str]]:
        """Each code the argument can hold with its statuses. `"a" if t else "b"` beside `409 if t else 404` (the same
        test) pairs branch with branch; otherwise every code gets every status."""
        status_arg = self._status_argument(call, carrier)
        if isinstance(arg, ast.IfExp) and isinstance(status_arg, ast.IfExp) \
                and ast.dump(arg.test) == ast.dump(status_arg.test):
            out: list[tuple[str, set[int]]] = []
            problems: list[str] = []
            for code_branch, status_branch in ((arg.body, status_arg.body), (arg.orelse, status_arg.orelse)):
                self._touched = []
                codes, more = self.resolve(code_branch, module, call)
                statuses = self._int_values(status_branch, module)
                self._relayed(statuses)
                out += [(c, statuses) for c in codes]
                problems += more
            return out, problems
        self._touched = []
        codes, problems = self.resolve(arg, module, call)
        statuses = self._status(call, carrier, module)
        self._relayed(statuses)
        return [(c, statuses) for c in codes], problems

    def _int_values(self, expr: ast.expr, module: _Module, depth: int = 0) -> set[int]:
        """The integer literals an HTTP status expression can hold (`409`, `409 if t else 404`, `status.HTTP_409_…`,
        a module constant); empty when it is computed."""
        if depth > 6:
            return set()
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int) and not isinstance(expr.value, bool):
            return {expr.value}
        if isinstance(expr, ast.IfExp):
            return self._int_values(expr.body, module, depth + 1) | self._int_values(expr.orelse, module, depth + 1)
        if isinstance(expr, ast.Name):
            if expr.id in module.module_values:
                return set().union(*(self._int_values(v, module, depth + 1) for v in module.module_values[expr.id]))
            if expr.id in module.imports:
                return _int_attr(*module.imports[expr.id])
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id in module.imports:
            mod, attr = module.imports[expr.value.id]
            return _int_attr(mod if attr is None else f"{mod}.{attr}", expr.attr)
        return set()

    # ── origins ─────────────────────────────────────────────────────────────────────────────────

    def run(self) -> Scan:
        for module in self.modules:
            for node in ast.walk(module.tree):
                value = _origin_value(node)
                if value is None:
                    continue
                self.scan.origins += 1
                scopes = module.scopes(node)
                qual = module.qualname(scopes[0]) if scopes else "<module>"
                if self._skip(module.relpath, qual, value):
                    continue
                key = (module.relpath, qual, ast.unparse(value))
                if key in UNRESOLVED_SITES:
                    self.scan.used_unresolved.add(key)
                    continue
                site = Site(module.relpath, qual, node.lineno)
                self._touched = []
                codes, problems = self.resolve(value, module, node)
                statuses = self._origin_status(module, node)
                self._relayed(statuses)
                for code in codes:
                    self.scan.add(code, site, statuses)
                for problem in problems:
                    self.scan.unresolved.append(f"{site}: {problem}")
        self._http_relays()
        self._drain()
        self._propagate()
        return self.scan

    def _relayed(self, statuses: set[int]) -> None:
        """Each carrier the last resolution reached is relayed here with `statuses` (when they are literals)."""
        for key in self._touched:
            if statuses:
                self.scan.relay_statuses.setdefault(key, set()).update(statuses)
        self._touched = []

    def _http_relays(self) -> None:
        """`HTTPException(<literal status>, detail=<v>.detail())` and its kin: `<v>`'s carrier is relayed at that
        status (the dict is built in the carrier's own method, where no status is in sight)."""
        for module, call in self.calls:
            func = call.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if name not in _HTTP_CALLS:
                continue
            s_index, s_kw, d_index, d_kw = _HTTP_CALLS[name]
            status = next((kw.value for kw in call.keywords if kw.arg == s_kw), None)
            if status is None and len(call.args) > s_index:
                status = call.args[s_index]
            detail = next((kw.value for kw in call.keywords if kw.arg == d_kw), None)
            if detail is None and len(call.args) > d_index:
                detail = call.args[d_index]
            statuses = self._int_values(status, module) if status is not None else set()
            if not statuses or detail is None or isinstance(detail, ast.Dict):
                continue
            scopes = module.scopes(call)
            if self._skip(module.relpath, module.qualname(scopes[0]) if scopes else "<module>"):
                continue
            for node in ast.walk(detail):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and (
                        self._except_class(node.id, module, call) or self._annotated_class(node.id, module, call)):
                    self._touched = []
                    self._resolve_attribute(ast.Attribute(value=node, attr="code", ctx=ast.Load()), module, call, 0)
                    self._relayed(statuses)

    def _propagate(self) -> None:
        """A carrier relayed at a status gives that status to every code its call sites carry (transitively: a carrier
        whose call sites relay another carrier passes its own statuses on)."""
        changed = True
        while changed:
            changed = False
            for key, statuses in list(self.scan.relay_statuses.items()):
                for code in self.scan.carrier_codes.get(key, ()):
                    have = self.scan.statuses.setdefault(code, set())
                    if not statuses <= have:
                        have.update(statuses)
                        changed = True

    def _origin_status(self, module: _Module, node: ast.AST) -> set[int]:
        parent = module.parent.get(node)
        if isinstance(parent, ast.keyword):
            call, via = module.parent.get(parent), parent.arg
        else:
            call, via = parent, None
        if not isinstance(call, ast.Call):
            return set()
        func = call.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
        if name not in _HTTP_CALLS:
            return set()
        s_index, s_kw, d_index, d_kw = _HTTP_CALLS[name]
        is_detail = via == d_kw or (via is None and len(call.args) > d_index and call.args[d_index] is node)
        if not is_detail:
            return set()
        status = next((kw.value for kw in call.keywords if kw.arg == s_kw), None)
        if status is None and len(call.args) > s_index:
            status = call.args[s_index]
        return self._int_values(status, module) if status is not None else set()


_STARRED = object()


def _int_attr(mod: str, attr: Optional[str]) -> set[int]:
    try:
        value = getattr(importlib.import_module(mod), attr) if attr else None
    except Exception:  # noqa: BLE001 - a status that cannot be read is simply not known statically
        return set()
    return {value} if isinstance(value, int) and not isinstance(value, bool) else set()


def _bound_plainly(stmt: ast.AST, node: ast.Name) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(node is t or (isinstance(t, (ast.Tuple, ast.List)) and isinstance(stmt.value, (ast.Tuple, ast.List))
                                 and node in t.elts) for t in stmt.targets)
    return isinstance(stmt, ast.AnnAssign) and stmt.target is node


def _self_pairs(target: ast.expr, value: ast.expr) -> Iterable[tuple[str, ast.expr]]:
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
        yield target.attr, value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)) \
            and len(target.elts) == len(value.elts):
        for t, v in zip(target.elts, value.elts, strict=True):
            yield from _self_pairs(t, v)


def _class_level(cls: ast.ClassDef, attr: str) -> Optional[ast.expr]:
    for stmt in cls.body:
        for name, value in _bindings(stmt):
            if name == attr:
                return value
    return None


def _is_dataclass_decorator(node: ast.expr) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    return (isinstance(target, ast.Name) and target.id == "dataclass") or (
        isinstance(target, ast.Attribute) and target.attr == "dataclass")


def _in_annotation(node: ast.AST, module: _Module) -> bool:
    child = node
    while child in module.parent:
        parent = module.parent[child]
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) and child is parent.returns:
            return True
        if isinstance(parent, ast.AnnAssign) and child is parent.annotation:
            return True
        if isinstance(parent, ast.arg) and child is parent.annotation:
            return True
        if isinstance(parent, ast.stmt):
            return False
        child = parent
    return False


def _origin_value(node: ast.AST) -> Optional[ast.expr]:
    if isinstance(node, ast.Dict):
        for k, v in zip(node.keys, node.values, strict=True):
            if isinstance(k, ast.Constant) and k.value == "code":
                return v
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
        for kw in node.keywords:
            if kw.arg == "code":
                return kw.value
    return None


def scan(root: Path = SRC) -> Scan:
    """Scan `root` (default `src/`)."""
    return _Scanner(root).run()
