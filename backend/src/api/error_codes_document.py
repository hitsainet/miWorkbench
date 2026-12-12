"""miWorkbench's published error-code document, GENERATED from the registry (train W-4; WB-ERROR-CODES-DOC).

`docs/schemas/miworkbench-error-codes-v1.json` (kind `miworkbench.error-codes/v1`) lists every code in
`src/core/error_codes.py`: its statuses, meaning, families and, for a code no route sends today, why it is reserved;
the route families; and the sibling apps whose refusals a route relays with their own code. `$defs.code` is the codes as
an `enum`, so a consumer can `$ref` it to check a key. It is a document apart from the answer contract
(`answers_contract.CONTRACT_FILENAME`), which it does not change: the answer contract's writer lists only the `$id`s an answer
references (W-3 finding item 5, candidate H).

Written by `write_document` (`MIWORKBENCH_WRITE_CONTRACTS=1` on `tests/unit/test_error_codes_document.py`), with a
`revision` and a `content_sha256` in the answer contracts' form (`contract_tools.content_digest`: the sha256 of the
rendered document without those two keys). Its own change rule (`classify`): a new code, a new relay, or a change to a
code's statuses, meaning, families or reservation is ADDITIVE (`revision` + 1); a code or a relay that disappears is
BREAKING and is refused: it needs `miworkbench-error-codes-v2.json` beside v1.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from src.api.contract_tools import UNDIGESTED, content_digest, render

DOCUMENT_FILENAME = "miworkbench-error-codes-v1.json"
DOCUMENT_ID = "https://hitsai.net/schemas/" + DOCUMENT_FILENAME
KIND = "miworkbench.error-codes/v1"
SCHEMAS_DIR = Path(__file__).resolve().parents[3] / "docs" / "schemas"
DEFAULT_PATH = SCHEMAS_DIR / DOCUMENT_FILENAME

_DESCRIPTION = (
    "GENERATED from src/core/error_codes.py (miWorkbench's error-code registry); do not edit by hand. Regenerate with "
    "MIWORKBENCH_WRITE_CONTRACTS=1 on tests/unit/test_error_codes_document.py. An error code is the `code` of an HTTP "
    "error answer (4xx or 5xx) whose `detail` is an object: {\"detail\": {\"code\": <code>, \"message\": ..., ...}}. "
    "`codes` maps each code to the statuses it is sent with, a one-line meaning, the route families that send it and, "
    "for a code no route sends today, `reserved` (why it stays listed). `$defs.code` is the same codes as an enum. Not "
    "listed: FastAPI's own 422 (its `detail` is a list and has no code), a string `detail`, codes inside a 2xx body, "
    "and MCP tool answers. A refusal whose `detail` carries a relay's marker (`relayed`) is that app's own code. A new "
    "code is additive; a code that disappears is breaking and needs miworkbench-error-codes-v2.json beside this file."
)


class BreakingErrorCodeChange(Exception):
    """The writer met a change this document's rule calls breaking."""

    def __init__(self, changes: list[str]) -> None:
        self.changes = changes
        super().__init__(f"{len(changes)} breaking change(s) to {DOCUMENT_FILENAME}:\n"
                         + "\n".join(f"  {c}" for c in changes)
                         + "\na breaking change needs miworkbench-error-codes-v2.json beside v1")


def document_body(codes: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """The document body (no `revision`, no `content_sha256`) of the registry (or of `codes`, for a test)."""
    from src.core import error_codes as registry

    codes = registry.CODES if codes is None else codes
    out_codes: dict[str, Any] = {}
    for code, entry in sorted(codes.items()):
        row: dict[str, Any] = {"statuses": list(entry.statuses), "meaning": entry.meaning,
                               "families": list(entry.families)}
        if entry.reserved:
            row["reserved"] = entry.reserved
        out_codes[code] = row
    relayed = {app: {"marker": {relay.marker[0]: relay.marker[1]}, "families": list(relay.families),
                     "meaning": relay.meaning} for app, relay in sorted(registry.RELAYED.items())}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": DOCUMENT_ID,
        "kind": KIND,
        "title": "miWorkbench error codes",
        "description": _DESCRIPTION,
        "codes": out_codes,
        "families": dict(sorted(registry.FAMILIES.items())),
        "relayed": relayed,
        "$defs": {"code": {"type": "string", "enum": sorted(out_codes),
                           "description": "A miWorkbench error code (`detail.code` of an error answer)."}},
    }


def body_of(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in UNDIGESTED}


def finished(body: dict[str, Any], revision: int) -> dict[str, Any]:
    doc = dict(body)
    doc["revision"] = revision
    doc["content_sha256"] = content_digest(body)
    return doc


def classify(old: dict[str, Any], new: dict[str, Any]) -> tuple[list[str], list[str]]:
    """(breaking, additive) changes from `old` to `new` (bodies)."""
    breaking, additive = [], []
    for section in ("codes", "relayed"):
        before, after = old.get(section) or {}, new.get(section) or {}
        breaking += [f"{section}: {name!r} removed" for name in sorted(set(before) - set(after))]
        additive += [f"{section}: {name!r} added" for name in sorted(set(after) - set(before))]
        additive += [f"{section}: {name!r} changed" for name in sorted(set(before) & set(after))
                     if before[name] != after[name]]
    for key in sorted(set(old) | set(new)):
        if key not in ("codes", "relayed") and old.get(key) != new.get(key):
            if key in ("$id", "kind"):
                breaking.append(f"{key} changed")
            else:
                additive.append(f"{key} changed")
    return breaking, additive


def write_document(path: Path = DEFAULT_PATH, body: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Write `path` from `body` (default: the registry's), refusing a breaking change.

    Equal bodies: nothing is written. Additive changes: `revision` + 1. No committed file: revision 1. A breaking change:
    `BreakingErrorCodeChange`, and the committed bytes are left as they were."""
    body = document_body() if body is None else body_of(body)
    if path.is_file():
        old: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        if body_of(old) == body:
            return old
        bad, _additive = classify(body_of(old), body)
        if bad:
            raise BreakingErrorCodeChange(bad)
        doc = finished(body, int(old.get("revision", 0)) + 1)
    else:
        doc = finished(body, 1)
    path.write_text(render(doc), encoding="utf-8")
    return doc


def problems(doc: dict[str, Any]) -> list[str]:
    """What is wrong with a committed document on its own: a hand edit leaves `content_sha256` stale."""
    out = []
    revision = doc.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        out.append(f"revision {revision!r} is not a positive integer")
    if doc.get("content_sha256") != content_digest(doc):
        out.append("content_sha256 does not match the content: was it edited by hand? Regenerate it with the writer "
                   "(MIWORKBENCH_WRITE_CONTRACTS=1)")
    return out
