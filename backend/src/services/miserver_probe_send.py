"""Send a built probe definition to miServer by its id, and its weights file after it (069 FR-069.21, I69-D8, I69-D9).

WHY. A `mistudio.probe-definition/v2` document names a separate weights file (`head.weights_file`), which can be
hundreds of megabytes for a wide MLP head. An agent cannot carry it through MCP, and the MCP pod should not carry it
either (the bytes would cross it twice). So miWorkbench reads its own built files and sends them itself: the document
to miServer's `POST /api/probes/import`, then, when miServer answers `head_state: "awaiting_weights"`, the weights file
to `PUT /api/probes/{probe_id}/weights` (miServer 055 FR-055.24). A v1 document has no weights file: the import alone.

THE STEER-PARITY SIDECAR (070 D070-14; miServer 056 FR-056.64 – .67, amendment 2026-12-28). A steerable barrier
definition also names `steering.parity_file`, `<stem>.steer-parity.safetensors`: the cases miServer runs through its
served steer rule before it lets the barrier steer (gate 8). It goes to the same route with `?file=steer_parity`, AFTER
the weights file, streamed the same way. The sender follows miServer's `next` (`ProbeWeightsNext`; since 056 it carries
`file`: `weights` or `steer_parity`): after the import and after each upload it sends the file miServer names next,
each at most once, and stops when miServer awaits nothing. A miServer before 056 never asks for the sidecar: the report
then says `steer_parity_state: null` and the definition's `steer_parity_file`, so nobody reads "sent" into it.

STREAMING (FR-069.20, D069-14). The `PUT` body is an async generator of 1 MiB reads of the open file, with
`Content-Length` set from the file's size so miServer's `PROBE_HEAD_SIZE_MISMATCH` check runs before it stores a byte.
The file is never read whole. The timeout scales with the size: `max(60 s, bytes / SEND_MIN_BYTES_PER_S)`.

MEASURED ON EVERY SEND (069 debt). `SEND_MIN_BYTES_PER_S` is a floor chosen without a live miServer; each weights
`PUT` records its elapsed seconds and the bytes per second it achieved (`WeightsSent`), and the send report carries
both (`weights_seconds`, `weights_bytes_per_s`), so the constant can be set from real sends rather than guessed.

NO AUTOMATIC RETRY. A resend is the operator's or the agent's explicit act (`send-weights-to-miserver`), so two uploads
of one head never race inside miServer's store.

miServer's refusals come back verbatim (its code, message and details, and its status); a transport failure is
`MiserverSendFailed(step, bytes_sent)`, which the route answers 502 `miserver_send_failed`. `step` is `import`,
`weights` or `steer_parity`, and both carry `held`: what miServer holds at the failure (its probe id, `head_state`,
`steer_parity_state`), read from its LAST answer, so a refused sidecar never reads as a missing weights file.

⚠ THE ROUTE NAMES ARE miServer's (055), module constants pinned against miServer's live OpenAPI document by
`tests/unit/test_miserver_probe_send.py::test_routes_pinned_against_miserver_openapi` (skips loudly without the
sibling checkout or before miServer 055 lands; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`).

PRIVACY. Nothing here logs a document, a tensor or an answer body.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Optional

import httpx

from . import miserver_read
from .miserver_jlens_send import _error_of
from .miserver_read import _unwrap, base_url

IMPORT_ROUTE = "/api/probes/import"
WEIGHTS_ROUTE = "/api/probes/{probe_id}/weights"
#: The weights route's `file` query (miServer 056 FR-056.64): the head's weights file (the default, sent with no query)
#: or a steerable barrier's steer-parity sidecar.
WEIGHTS_FILE = "weights"
STEER_PARITY_FILE = "steer_parity"
FILES = (WEIGHTS_FILE, STEER_PARITY_FILE)
#: The MCP tool miServer's `next` names for either file (`ProbeWeightsNext.tool`).
UPLOAD_TOOL = "miserver_upload_probe_weights"

#: The read size of the streamed `PUT` body.
CHUNK_BYTES = 1 << 20
#: The slowest link the send allows for before timing out: 1 MiB/s. ⚠ NOT MEASURED against a live miServer at build
#: (069-C was built without a cluster); a conservative floor so a large head on a slow link is not cut off. A 590,593
#: parameter head (2.4 MB) gets the 60 s floor.
SEND_MIN_BYTES_PER_S = 1 << 20
MIN_TIMEOUT_S = 60.0
IMPORT_TIMEOUT = httpx.Timeout(120.0, connect=5.0)


class NotConfigured(Exception):
    """`MISERVER_API_URL` is unset: miServer is not connected (a normal, complete state)."""


class DefinitionNotBuilt(Exception):
    """No built definition (or its file is gone): the same 409 `GET /probes/{id}/definition` answers."""


class WeightsAbsent(Exception):
    """A v1 definition (no weights file) asked to send weights, or the weights file is missing on disk."""


def held_state(answer: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """What miServer holds, from one of its probe answers: its id and the two files' states (empty for no answer)."""
    if not answer:
        return {}
    return {"miserver_probe_id": answer.get("id") or answer.get("probe_id"), "head_state": answer.get("head_state"),
            "steer_parity_state": answer.get("steer_parity_state")}


class MiserverRefused(Exception):
    """miServer answered an error; `error` is its `{http_status, miserver_code, message, details}`, verbatim. `held`
    is what miServer held when it refused (from its last answer before this request; empty at the import)."""

    def __init__(self, step: str, error: Dict[str, Any], import_answer: Optional[Dict[str, Any]] = None,
                 held: Optional[Dict[str, Any]] = None):
        super().__init__(error.get("message") or error.get("miserver_code") or "refused")
        self.step = step
        self.error = error
        self.import_answer = import_answer
        self.held = held if held is not None else held_state(import_answer)


class MiserverSendFailed(Exception):
    """The transport failed mid-request: nothing answered. `step` is `import`, `weights` or `steer_parity`."""

    def __init__(self, step: str, bytes_sent: int, reason: str, import_answer: Optional[Dict[str, Any]] = None,
                 held: Optional[Dict[str, Any]] = None):
        super().__init__(reason)
        self.step = step
        self.bytes_sent = bytes_sent
        self.import_answer = import_answer
        self.held = held if held is not None else held_state(import_answer)


@dataclass
class Built:
    """A built definition as stored: the document, its weights file when the document names one (v2), and a steerable
    barrier's steer-parity sidecar when the document names one (`steering.parity_file`, 070)."""

    document: Dict[str, Any]
    weights_path: Optional[Path] = None
    parity_path: Optional[Path] = None

    @property
    def is_v2(self) -> bool:
        return self.weights_path is not None

    @property
    def parity_ref(self) -> Optional[Dict[str, Any]]:
        """The document's `steering.parity_file` (`path`, `sha256`, `bytes`, `tensors`), or None."""
        steering = self.document.get("steering") if isinstance(self.document, dict) else None
        ref = steering.get("parity_file") if isinstance(steering, dict) else None
        return ref if isinstance(ref, dict) else None

    def path_of(self, file: str) -> Optional[Path]:
        return self.weights_path if file == WEIGHTS_FILE else self.parity_path if file == STEER_PARITY_FILE else None


#: The clock a weights upload is timed with (monotonic: a wall-clock step cannot make an upload look fast or slow).
_clock = time.monotonic


@dataclass
class WeightsSent:
    """One weights `PUT`: miServer's answer, the bytes sent and how long the upload took (request to answer)."""

    answer: Dict[str, Any]
    bytes_sent: int
    elapsed: float

    @property
    def seconds(self) -> float:
        """The upload's elapsed seconds, to the millisecond."""
        return round(self.elapsed, 3)

    @property
    def bytes_per_s(self) -> Optional[float]:
        """The rate achieved, for comparing against `SEND_MIN_BYTES_PER_S`; None when no time was measured."""
        return round(self.bytes_sent / self.elapsed, 1) if self.elapsed > 0 else None


@dataclass
class SendResult:
    import_answer: Dict[str, Any]
    weights_answer: Optional[Dict[str, Any]] = None
    head_state: str = "ready"
    bytes_sent: int = 0
    extra: Dict[str, Any] = field(default_factory=dict)
    #: The weights `PUT`'s elapsed seconds and achieved bytes per second; None when no weights were sent.
    weights_seconds: Optional[float] = None
    weights_bytes_per_s: Optional[float] = None
    #: miServer's `steer_parity_state` after the send (`ready`, `awaiting_sidecar`; None when it names none, which a
    #: miServer before 056 never does), and the sidecar `PUT`'s answer, bytes, seconds and rate (None when not sent).
    steer_parity_state: Optional[str] = None
    steer_parity_answer: Optional[Dict[str, Any]] = None
    steer_parity_bytes_sent: int = 0
    steer_parity_seconds: Optional[float] = None
    steer_parity_bytes_per_s: Optional[float] = None
    #: miServer's `next` in its last answer (`ProbeWeightsNext`), verbatim: what it still waits for; None when nothing.
    next: Optional[Dict[str, Any]] = None

    @property
    def miserver_probe_id(self) -> Optional[str]:
        return self.import_answer.get("id") or self.import_answer.get("probe_id")


def read_built(definition_path: Path) -> Built:
    """The stored document and, for v2, the weights file beside it (`head.weights_file.path` is a bare file name)."""
    if not definition_path.exists():
        raise DefinitionNotBuilt("the definition file is gone; build again")
    document = json.loads(definition_path.read_text())
    ref = ((document.get("head") or {}).get("weights_file") or {}) if isinstance(document, dict) else {}
    name = ref.get("path")
    if not name:
        return Built(document=document)
    built = Built(document=document, weights_path=definition_path.parent / name)
    parity = built.parity_ref
    if parity and parity.get("path"):
        # A bare file name beside the document, as `probe_definition_files` reads it (never a path the JSON steers).
        built.parity_path = definition_path.parent / Path(str(parity["path"])).name
    return built


def make_client(timeout: httpx.Timeout = IMPORT_TIMEOUT) -> httpx.AsyncClient:
    """An async client on miServer's address, with the test transport when one is injected."""
    url = base_url()
    if not url:
        raise NotConfigured("miServer is not connected (MISERVER_API_URL is not set on the miWorkbench backend)")
    factory = miserver_read._transport_factory
    transport = factory() if factory is not None else None
    return httpx.AsyncClient(base_url=url, timeout=timeout, transport=transport)


def weights_timeout(size: int) -> httpx.Timeout:
    seconds = max(MIN_TIMEOUT_S, size / SEND_MIN_BYTES_PER_S)
    return httpx.Timeout(seconds, connect=5.0)


def _answer(response: httpx.Response) -> Dict[str, Any]:
    try:
        body = _unwrap(response.json())
    except ValueError:
        body = None
    return body if isinstance(body, dict) else {"answer": body}


async def send_definition(document: Dict[str, Any], *, client: httpx.AsyncClient,
                          on_conflict: str = "rename") -> Dict[str, Any]:
    """`POST /api/probes/import` with the document; miServer's row, or `MiserverRefused` / `MiserverSendFailed`."""
    try:
        response = await client.post(IMPORT_ROUTE, json=document, params={"on_conflict": on_conflict})
    except httpx.HTTPError as exc:
        raise MiserverSendFailed("import", 0, f"miServer at {base_url()} did not answer the import "
                                              f"({type(exc).__name__})") from exc
    if response.status_code >= 400:
        raise MiserverRefused("import", _error_of(response))
    return _answer(response)


async def _file_chunks(path: Path, counter: list) -> AsyncIterator[bytes]:
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_BYTES)
            if not chunk:
                return
            counter[0] += len(chunk)
            yield chunk


async def _put_file(path: Path, miserver_probe_id: str, *, file: str, client: httpx.AsyncClient,
                    import_answer: Optional[Dict[str, Any]], held: Optional[Dict[str, Any]]) -> WeightsSent:
    """One streamed `PUT /api/probes/{id}/weights` (with `?file=steer_parity` for the sidecar): miServer's answer, the
    bytes sent and the elapsed seconds. Never retried here."""
    what = "weights file" if file == WEIGHTS_FILE else "steer-parity file"
    if not path.is_file():
        raise WeightsAbsent(f"the {what} {path.name} is gone; build the definition again")
    size = path.stat().st_size
    counter = [0]
    started = _clock()
    try:
        response = await client.put(
            WEIGHTS_ROUTE.format(probe_id=miserver_probe_id),
            # The weights file goes with no query (miServer 055 takes it; `weights` is 056's default), the sidecar
            # with `file=steer_parity`.
            params={} if file == WEIGHTS_FILE else {"file": file},
            content=_file_chunks(path, counter),
            headers={"Content-Type": "application/octet-stream", "Content-Length": str(size)},
            timeout=weights_timeout(size),
        )
    except httpx.HTTPError as exc:
        raise MiserverSendFailed(file, counter[0], f"miServer at {base_url()} did not answer the {what} upload "
                                                   f"({type(exc).__name__})",
                                 import_answer=import_answer, held=held) from exc
    elapsed = _clock() - started
    if response.status_code >= 400:
        raise MiserverRefused(file, _error_of(response), import_answer=import_answer, held=held)
    return WeightsSent(_answer(response), counter[0], elapsed)


async def send_weights(weights_path: Path, miserver_probe_id: str, *, client: httpx.AsyncClient,
                       import_answer: Optional[Dict[str, Any]] = None,
                       held: Optional[Dict[str, Any]] = None) -> WeightsSent:
    """One streamed `PUT /api/probes/{id}/weights`: miServer's answer, the bytes sent and the elapsed seconds. Never
    retried here."""
    return await _put_file(weights_path, miserver_probe_id, file=WEIGHTS_FILE, client=client,
                           import_answer=import_answer, held=held)


async def send_steer_parity(parity_path: Path, miserver_probe_id: str, *, client: httpx.AsyncClient,
                            import_answer: Optional[Dict[str, Any]] = None,
                            held: Optional[Dict[str, Any]] = None) -> WeightsSent:
    """One streamed `PUT /api/probes/{id}/weights?file=steer_parity` (miServer 056 FR-056.64): a steerable barrier's
    steer-parity sidecar, streamed as the weights file is. Never retried here."""
    return await _put_file(parity_path, miserver_probe_id, file=STEER_PARITY_FILE, client=client,
                           import_answer=import_answer, held=held)


def awaited_file(answer: Optional[Dict[str, Any]]) -> Optional[str]:
    """Which of the probe's files miServer waits for next, from one of its answers: `next.file` (056), `weights` for a
    `next` without `file` (055), else the states (`head_state: awaiting_weights`, then `steer_parity_state:
    awaiting_sidecar`). None when it waits for nothing. A file name this sender does not know is returned as it came,
    and `send` stops on it."""
    if not isinstance(answer, dict):
        return None
    nxt = answer.get("next")
    if isinstance(nxt, dict) and nxt.get("tool") == UPLOAD_TOOL:
        return str(nxt.get("file") or WEIGHTS_FILE)
    if answer.get("head_state") == "awaiting_weights":
        return WEIGHTS_FILE
    if answer.get("steer_parity_state") == "awaiting_sidecar":
        return STEER_PARITY_FILE
    return None


async def send(built: Built, *, client: httpx.AsyncClient, on_conflict: str = "rename") -> SendResult:
    """Import, then each file miServer names next: the weights file while it answers `awaiting_weights`, then (056) a
    steerable barrier's steer-parity sidecar while it answers `awaiting_sidecar`. Each file at most once; a file miServer
    already holds answers `ready` and is not sent."""
    for file in FILES:
        path = built.path_of(file)
        if built.is_v2 and path is not None and not path.is_file():
            # Before the import: a row miServer would hold awaiting a file we no longer have helps no one.
            what = "weights file" if file == WEIGHTS_FILE else "steer-parity file"
            raise WeightsAbsent(f"the {what} {path.name} is gone; build the definition again")
    imported = await send_definition(built.document, client=client, on_conflict=on_conflict)
    head_state = imported.get("head_state") or "ready"
    result = SendResult(import_answer=imported, head_state=head_state,
                        steer_parity_state=imported.get("steer_parity_state"))
    answer = imported
    sent: set = set()
    while built.is_v2:
        file = awaited_file(answer)
        path = built.path_of(file) if file is not None else None
        if file is None or file in sent or path is None:
            # Nothing awaited; or miServer asks again for a file it was just sent, or for one this definition does
            # not name (or this sender does not know): stop, and report its `next` as it stands.
            break
        probe_id = result.miserver_probe_id
        if not probe_id:
            raise MiserverRefused("import", {"http_status": 502, "miserver_code": None, "details": None,
                                             "message": "miServer's import answer named no probe id"},
                                  import_answer=imported)
        held = {**held_state(answer), "miserver_probe_id": probe_id}
        if file == WEIGHTS_FILE:
            put = await send_weights(path, probe_id, client=client, import_answer=imported, held=held)
            result.weights_answer = put.answer
            result.bytes_sent = put.bytes_sent
            result.weights_seconds = put.seconds
            result.weights_bytes_per_s = put.bytes_per_s
            result.head_state = put.answer.get("head_state") or "ready"
        else:
            put = await send_steer_parity(path, probe_id, client=client, import_answer=imported, held=held)
            result.steer_parity_answer = put.answer
            result.steer_parity_bytes_sent = put.bytes_sent
            result.steer_parity_seconds = put.seconds
            result.steer_parity_bytes_per_s = put.bytes_per_s
            result.head_state = put.answer.get("head_state") or result.head_state
        result.steer_parity_state = put.answer.get("steer_parity_state", result.steer_parity_state)
        sent.add(file)
        answer = put.answer
    result.next = answer.get("next") if isinstance(answer.get("next"), dict) else None
    return result
