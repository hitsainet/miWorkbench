"""The runtime error-code check (train W-4, WB-ERROR-CODES-DOC): every error answer a `src.` route gives during the test
session carries a REGISTERED code at a REGISTERED status (`src/core/error_codes.py`).

Called by the answer middleware (`tests/support/answer_middleware.py`, `check`) for every 4xx and 5xx answer whose
route's endpoint lives in `src.` (a test's own route is skipped, as for the 2xx check). A JSON body whose `detail` is an
object with a string `code` is checked:

* a code the registry does not list FAILS (a sibling app's code relayed with its marker, `error_codes.RELAYED`, is
  counted and passes);
* a status the code's entry does not list FAILS;
* a `reserved` code that is sent FAILS: a reserved code is one no route sends, and this one just was.

A string `detail`, a list `detail` (FastAPI's validation 422) and a non-JSON body carry no code and are not checked.
Each failure is appended to the answer middleware's `FAILURES`, so the same autouse fixture charges it to the test that
produced it, even when the caller swallowed the error answer. `OBSERVED` counts every code seen, per status, for the
summary line and the record.
"""
from __future__ import annotations

import json
from typing import Any

JSON = "application/json"

#: code -> {status: answers}, this session (merged from xdist workers by `tests/conftest.py`).
OBSERVED: dict[str, dict[str, int]] = {}
#: relay app -> answers, this session.
RELAYED: dict[str, int] = {}


class ErrorCodeError(AssertionError):
    """An error answer whose code, or code and status, the registry does not hold."""

    def __init__(self, key: str, status: int, code: Any, message: str) -> None:
        self.key, self.status, self.code, self.message = key, status, code, message
        super().__init__(f"{key} answered {status} with error code {code!r}: {message} (src/core/error_codes.py, "
                         "WB-ERROR-CODES-DOC)")


def code_of(media: str | None, raw: bytes) -> tuple[Any, dict[str, Any] | None]:
    """(`detail.code`, `detail`) of an error body, or (None, None) when the body carries no code."""
    if media != JSON or not raw:
        return None, None
    try:
        body = json.loads(raw)
    except ValueError:
        return None, None
    detail = body.get("detail") if isinstance(body, dict) else None
    if not isinstance(detail, dict) or "code" not in detail:
        return None, None
    return detail["code"], detail


def check(key: str, status: int, media: str | None, raw: bytes) -> list[ErrorCodeError]:
    """The failures of one error answer from the route `key` (none when it carries no code, or a registered one)."""
    from src.core import error_codes

    code, detail = code_of(media, raw)
    if detail is None:
        return []
    relay = error_codes.relay_of(detail)
    if relay is not None:
        RELAYED[relay.app] = RELAYED.get(relay.app, 0) + 1
        return []
    if not isinstance(code, str):
        return [ErrorCodeError(key, status, code, "the code is not a string")]
    seen = OBSERVED.setdefault(code, {})
    seen[str(status)] = seen.get(str(status), 0) + 1
    entry = error_codes.CODES.get(code)
    if entry is None:
        return [ErrorCodeError(key, status, code, "the code is not registered")]
    if status not in entry.statuses:
        return [ErrorCodeError(key, status, code, f"the status is not registered for it (registered: "
                                                  f"{list(entry.statuses)})")]
    if entry.reserved:
        return [ErrorCodeError(key, status, code, f"the code is registered as reserved ({entry.reserved}) and was "
                                                  "sent; unreserve it")]
    return []


def summary() -> str:
    answers = sum(n for by in OBSERVED.values() for n in by.values())
    relayed = sum(RELAYED.values())
    return f"ERROR CODE CHECK: {answers} error answers carried {len(OBSERVED)} codes ({relayed} relayed)"
