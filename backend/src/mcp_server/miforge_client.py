"""MiForgeReader: the ONE path from miWorkbench's MCP server to miForge, and the run-time check of what miForge answers
(046 MF6, FR-046.31 to FR-046.35; operator decision Q3, 2026-11-28).

Two native tools read miForge, and neither relays a miForge tool: `gpu_preflight` (`tools/gpu_ops.py`: the pending
and running training runs) and `import_wsp_candidate` (`tools/wsp.py`: a candidate's summary, run document and patch
files). Both build their reader here, with their own timeout, from `MIFORGE_API_URL`.

**Every 2xx JSON answer is checked against miForge's answer contract at run time** (`miforge.answer-contract/v1`, the
copy vendored byte-identical at `vendored/miforge-answers-v1.json`, pinned by `test_vendored_miforge_answers.py`).
What the check refuses and what it lets through is the operator's MF6-STRICTNESS decision (2026-11-28):

* **Breakage is refused**, never passed through: an answer that fails the contract AS PUBLISHED (a missing required
  field, a wrong type, a value outside an enum, a pinned document's own rule) makes `get` raise `ContractMismatch`,
  which names the tool, miForge's route (the contract's key), the contract revision and the first failing JSON
  pointer, NEVER the value (an answer can carry a run's text or a path), and logs the same line. Each tool turns it
  into its answer: `{"refused": "contract_mismatch", ...}`.
* **An undeclared key is logged and counted, and the answer passes.** The contract leaves its objects open; a key it
  does not declare is what an ADDITIVE miForge revision sends before this repo re-vendors it, so it must not take
  `gpu_preflight` or `import_wsp_candidate` down. It is found by the contract's STRICT form (`strict_form`, the rule
  the fake check holds fakes to, MW3), logged as one `miforge_undeclared_keys` line naming the tool, the route and
  each key's path (list indexes as `*`, never a value), and counted in `DRIFT`, which the MCP pod's `/health` shows
  as `miforge_answers` (`drift_snapshot()`).
* **Tests stay strict:** every faked miForge answer is judged against the strict form by `tests/support/contract_fakes.py`,
  so an invented key in a fake still fails CI.

A binary answer the contract lists as a media alternative (`edit.npz`, `x-media-alternatives`) is not JSON and is not
checked here; the tool checks its `X-Content-SHA256`.

**Cheap:** the contract is read once, and two compiled validators (the published form and the strict form) per route
entry the tools read (`READS`) are built when the server registers the tools (`answer_checks()`, cached for the
process), never per call.

Standard library, `httpx` and `jsonschema` only (the MCP pod has no backend: memory
`mcp-server-is-a-separate-deployment`; `test_mcp_tools_stay_on_http.py`). The WSP documents the contract pins are read
as FILES from `src/schemas/vendored/` (shipped in the image), by the sha256 the contract pins, never imported.
"""
from __future__ import annotations

import collections
import copy
import functools
import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any, Optional

import httpx

from . import http_common

logger = logging.getLogger(__name__)

CONTRACT_PATH = Path(__file__).parent / "vendored" / "miforge-answers-v1.json"
#: The backend image's copies of the documents miForge's contract pins (the WSP bundle, patch and run schemas).
DOCUMENT_DIR = Path(__file__).resolve().parents[1] / "schemas" / "vendored"
API_PREFIX = "/api/v1"
#: The contract entries the two tools read (`route_map.tool_routes()` records exactly these; `test_miforge_reads.py`).
READS: tuple[str, ...] = (
    "GET /api/v1/runs",
    "GET /api/v1/wsp/candidates/{candidate_id}",
    "GET /api/v1/wsp/candidates/{candidate_id}/run-document",
    "GET /api/v1/wsp/candidates/{candidate_id}/patch/{name}",
)
REFUSED = "contract_mismatch"
#: The log line's name for an answer that passed with keys the vendored contract does not declare (MF6-STRICTNESS).
UNDECLARED = "miforge_undeclared_keys"
#: At most this many distinct (tool, route, key path) rows are kept; further distinct paths count under `other`.
DRIFT_ROWS = 100


def strict_form(node: Any) -> Any:
    """Every object with `properties` refuses keys it does not declare; a copy. The same rule as
    `src.api.contract_tools.strict_form` (miServer's TD5), which this pod cannot import: `test_miforge_reader.py`
    holds the two equal on the vendored contract."""
    out = copy.deepcopy(node)

    def close(value: Any, conditional: bool) -> None:
        if isinstance(value, dict):
            if not conditional and isinstance(value.get("properties"), dict) and "additionalProperties" not in value:
                value["additionalProperties"] = False
            for key, sub in value.items():
                if key == "properties" and isinstance(sub, dict):
                    for prop in sub.values():
                        close(prop, False)
                elif key == "allOf" and isinstance(sub, list):
                    for member in sub:
                        close(member, True)
                else:
                    close(sub, key in ("if", "then", "else"))
        elif isinstance(value, list):
            for item in value:
                close(item, False)

    close(out, False)
    return out


class ContractMismatch(Exception):
    """A miForge answer its vendored contract does not allow. `answer()` is the refusal a tool returns."""

    def __init__(self, tool: str, route: str, status: int, revision: Any, pointer: str, rule: str) -> None:
        self.tool, self.route, self.status, self.revision, self.pointer, self.rule = (
            tool, route, status, revision, pointer, rule)
        super().__init__(self.line())

    def line(self) -> str:
        return (f"{REFUSED}: {self.tool} refused miForge's answer to {self.route} ({self.status}): it does not match "
                f"miforge-answers-v1.json revision {self.revision} at {self.pointer or '/'} ({self.rule})")

    def answer(self) -> dict[str, Any]:
        return {"refused": REFUSED, "tool": self.tool, "miforge_route": self.route, "miforge_status": self.status,
                "contract": CONTRACT_PATH.name, "contract_revision": self.revision, "pointer": self.pointer or "/",
                "reason": (f"miForge's answer to {self.route} does not match the contract this server vendors "
                           f"(revision {self.revision}) at {self.pointer or '/'}: {self.rule}. Nothing was used. "
                           "Re-vendoring miForge's contract (or a miForge fix) resolves it; do not retry in a loop.")}


def _pointer(path: Any) -> str:
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in path)


class AnswerChecks:
    """Two compiled validators (published form, strict form) per contract entry the tools read, built once
    (`answer_checks`)."""

    def __init__(self, contract_path: Path = CONTRACT_PATH, reads: tuple[str, ...] = READS,
                 document_dir: Path = DOCUMENT_DIR) -> None:
        from jsonschema import Draft202012Validator
        from referencing import Registry, Resource
        from referencing.jsonschema import DRAFT202012

        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        self.revision = contract.get("revision")
        self.entries = {key: contract["responses"][key] for key in reads}
        copies = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in sorted(document_dir.glob("*.json"))}
        documents = [(contract["$id"], contract)]
        for sid, row in (contract.get("external") or {}).items():
            found = copies.get(row["sha256"])
            if found is not None:  # a document no read reaches may have no copy here (five do not)
                documents.append((sid, json.loads(found.read_text(encoding="utf-8"))))

        def absent(uri: str):
            raise LookupError(f"miForge's contract reaches {uri}, which this image holds no copy of at the pinned bytes")

        def registry(form):
            return Registry(retrieve=absent).with_resources(
                [(sid, Resource.from_contents(form(doc), default_specification=DRAFT202012)) for sid, doc in documents])

        # MF6-STRICTNESS: the PUBLISHED form refuses breakage; the STRICT form only finds undeclared keys to log.
        published, strict = registry(lambda doc: doc), registry(strict_form)
        #: (route, status) → (the published-form validator, the strict-form validator)
        self.validators: dict[tuple[str, str], tuple[Any, Any]] = {}
        for key, entry in self.entries.items():
            for status in entry:
                if status[:1] == "2":
                    pointer = "/responses/" + key.replace("~", "~0").replace("/", "~1") + "/" + status
                    ref = {"$ref": contract["$id"] + "#" + pointer}
                    self.validators[(key, status)] = (Draft202012Validator(ref, registry=published),
                                                      Draft202012Validator(ref, registry=strict))
        self._templates = [(key, re.compile("^" + "/".join("[^/]+" if part.startswith("{") else re.escape(part)
                                                           for part in key.split(" ", 1)[1].split("/")) + "$"))
                           for key in self.entries]

    def route_of(self, method: str, path: str) -> Optional[str]:
        """The contract key a concrete request names (`GET /api/v1/wsp/candidates/wspc_…` → its template)."""
        for key, pattern in self._templates:
            if key.split(" ", 1)[0] == method and pattern.match(path):
                return key
        return None

    def check(self, tool: str, response: httpx.Response) -> None:
        """Raise `ContractMismatch` when a 2xx answer breaks the contract as published; log and count the keys it does
        not declare and let it pass (MF6-STRICTNESS). A non-2xx is the tool's to read."""
        if not 200 <= response.status_code < 300:
            return
        method, path = response.request.method, response.request.url.path
        route = self.route_of(method, path)
        if route is None:
            raise self._refuse(tool, f"{method} {path}", response.status_code, "", "the route is not one this server "
                               "reads from miForge's contract")
        entry = self.entries[route]
        status = str(response.status_code)
        validators = self.validators.get((route, status))
        if validators is None:
            raise self._refuse(tool, route, response.status_code, "", f"status {status} is not declared")
        try:
            body = response.json()
        except ValueError:
            if "application/octet-stream" in (entry.get("x-media-alternatives") or {}):
                return  # a declared binary alternative (`edit.npz`): the tool checks its digest
            raise self._refuse(tool, route, response.status_code, "", "the body is not JSON") from None
        from jsonschema.exceptions import best_match
        from referencing.exceptions import Unresolvable

        published, strict = validators
        try:
            error = best_match(published.iter_errors(body))
            undeclared = [] if error is not None else undeclared_keys(strict.iter_errors(body))
        except Unresolvable:
            # a pinned document this image holds no copy of: the answer cannot be judged, so it is not used
            raise self._refuse(tool, route, response.status_code, "", "a pinned document this server does not "
                               "hold") from None
        if error is not None:
            while error.context:
                error = best_match(error.context)
            raise self._refuse(tool, route, response.status_code, _pointer(error.absolute_path), error.validator)
        DRIFT.checked(tool, route, undeclared)
        if undeclared:
            # MF6-STRICTNESS: logged and counted, and the answer passes. Key paths only, never a value.
            logger.warning("%s: tool=%s route=%r status=%s contract=%s revision=%s keys=%s (the answer was used; "
                           "re-vendor miForge's contract to declare them)", UNDECLARED, tool, route, status,
                           CONTRACT_PATH.name, self.revision, ",".join(undeclared),
                           extra={"miforge_undeclared": {"tool": tool, "route": route, "status": int(status),
                                                         "revision": self.revision, "keys": undeclared}})

    def _refuse(self, tool: str, route: str, status: int, pointer: str, rule: str) -> ContractMismatch:
        mismatch = ContractMismatch(tool, route, status, self.revision, pointer, str(rule))
        logger.warning(mismatch.line())  # the value is never logged: only the pointer and the keyword that failed
        DRIFT.refused(tool, route)
        return mismatch


def _undeclared_in(error: Any) -> Optional[list[str]]:
    """The undeclared keys one strict-form error stands for, as paths with list indexes as `*`; `None` when the error
    is not (only) undeclared keys. An `anyOf`/`oneOf` error is read through the branch whose errors are all undeclared
    keys (the branch the published form accepted), the fewest if several."""
    if error.validator == "additionalProperties" and error.validator_value is False and isinstance(error.instance, dict):
        declared = error.schema.get("properties") or {}
        patterns = list((error.schema.get("patternProperties") or {}))
        base = list(error.absolute_path)
        return [_pointer(["*" if isinstance(p, int) else p for p in [*base, key]])
                for key in error.instance if key not in declared and not any(re.search(p, key) for p in patterns)]
    if error.validator in ("anyOf", "oneOf") and error.context:
        branches: dict[Any, list[Any]] = collections.defaultdict(list)
        for sub in error.context:
            branches[sub.relative_schema_path[0]].append(sub)
        readings = [found for found in (_undeclared_all(errs) for _, errs in sorted(branches.items(), key=str))
                    if found is not None]
        return min(readings, key=len) if readings else None
    return None


def _undeclared_all(errors: Any) -> Optional[list[str]]:
    found: list[str] = []
    for error in errors:
        keys = _undeclared_in(error)
        if keys is None:
            return None
        found += keys
    return found


def undeclared_keys(errors: Any) -> list[str]:
    """The sorted, distinct undeclared-key paths behind an answer's strict-form errors (it passed the published form).
    An error this cannot read as undeclared keys alone is reported at its own path, so nothing is dropped silently."""
    errors = list(errors)
    found = _undeclared_all(errors)
    if found is None:
        found = [_pointer(["*" if isinstance(p, int) else p for p in e.absolute_path]) + " (undeclared)" for e in errors]
    return sorted(set(found))


class Drift:
    """What the run-time check saw since the process started (MF6-STRICTNESS): answers checked and refused, and the
    undeclared keys of answers that passed, by (tool, route, key path). Shown on `/health` (`drift_snapshot`)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.answers_checked = 0
        self.answers_refused = 0
        self.answers_with_undeclared_keys = 0
        self.rows: collections.Counter[tuple[str, str, str]] = collections.Counter()
        self.other = 0

    def checked(self, tool: str, route: str, undeclared: list[str]) -> None:
        self.answers_checked += 1
        if not undeclared:
            return
        self.answers_with_undeclared_keys += 1
        for path in undeclared:
            row = (tool, route, path)
            if row in self.rows or len(self.rows) < DRIFT_ROWS:
                self.rows[row] += 1
            else:
                self.other += 1

    def refused(self, tool: str, route: str) -> None:
        self.answers_checked += 1
        self.answers_refused += 1

    def snapshot(self) -> dict[str, Any]:
        return {"contract": CONTRACT_PATH.name, "answers_checked": self.answers_checked,
                "answers_refused": self.answers_refused,
                "answers_with_undeclared_keys": self.answers_with_undeclared_keys,
                "undeclared_keys": [{"tool": t, "route": r, "path": p, "count": n}
                                    for (t, r, p), n in sorted(self.rows.items())],
                "undeclared_keys_other": self.other}


#: The process's counts (one MCP pod, one event loop: no lock needed).
DRIFT = Drift()


def drift_snapshot() -> dict[str, Any]:
    """`/health`'s `miforge_answers` block: counts and key paths only, never a value or a URL (the route is open)."""
    return DRIFT.snapshot()


@functools.lru_cache(maxsize=1)
def answer_checks() -> AnswerChecks:
    """The process's compiled checks. `register` of each tool module calls it, so they are built at server start."""
    return AnswerChecks()


class MiForgeReader:
    """A read-only miForge client for one tool: `get` answers the raw response (the tools read statuses and
    headers), after `checks` has judged a 2xx against the contract."""

    def __init__(self, base_url: str, timeout: float, tool: str, checks: Optional[AnswerChecks] = None) -> None:
        self._http = httpx.AsyncClient(base_url=base_url, timeout=timeout)
        self.tool = tool
        self.checks = checks if checks is not None else answer_checks()

    async def get(self, path: str, **params: Any) -> httpx.Response:
        http_common.refuse_unsafe_path("miForge", "GET", path)  # W-6 review F1
        response = await self._http.get(path, params={k: v for k, v in params.items() if v is not None} or None)
        self.checks.check(self.tool, response)
        return response

    async def aclose(self) -> None:
        await self._http.aclose()
