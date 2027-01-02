"""
miServer probe-monitor tools (category: miserver_probes) — Feature 24 / 033 phase 7.

A probe monitor is a linear detector trained in miWorkbench: a vector, a threshold, and a
record of how well it actually worked. These tools import one into a miServer deployment,
arm it against live traffic, and read what it reported.

**Contract:** miServer `docs/mcp-contract.md` v1.6, §4d and §4d-bis. These tools and
miServer's `/api/probes/*` routes are a CO-RELEASE; neither half is shippable alone.

Three rules run through this module, and each exists because the alternative reads as a
claim nobody measured:

1. **`rung_language` is returned verbatim, never composed here from `rung`.** miWorkbench
   owns the vocabulary, miServer mirrors it, and a third rendering in this layer would be
   free to drift — with the most likely drift being a detector's language rising above
   its evidence. No number→phrase map exists in this file, by construction.

2. **A probe records; it does not act.** Nothing here stops, re-routes or alters a
   generation. A verdict is evidence for whoever reads it, not a gate, and not a cause —
   a probe detects, it does not explain.

3. **Arming below rung 2 needs an explicit acknowledgement**, and that acknowledgement
   is stored separately from the one inside the definition. The agent that exported a
   weak probe and the one arming it against live traffic are not necessarily the same,
   and only the second is choosing to monitor with it.
"""

import inspect
import logging
import re
import time
from typing import Annotated, Any, Literal, Optional

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, Field

from ..patterns import HEX64, PROBE_MONITOR_ID
from ..client import BackendError
from ..context import ExternalContext
from ..health_gate import OWN_PRODUCT, HealthGate, gated
from ..miserver_client import MiServerClient, error_fields
from ..miserver_send import send, sent_headers
from ..products import MISERVER
from ..result_language import next_step
from .miserver_approvals import RELAYED_ACTIONS, ApprovalQueueCheck, relayed

logger = logging.getLogger(__name__)

#: miServer's own per-request cap (`PROBE_SCORE_MAX_INPUTS`, contract §4 `miserver_probes` v1.10).
MAX_PROBE_INPUTS = 64
#: 069 FR-069.21: the send route streams a weights file server to server; the relay waits for it (the route's own
#: timeout scales with the file, `services/miserver_probe_send.weights_timeout`).
SEND_RELAY_TIMEOUT_S = 1800.0
#: The v2 kind (`schemas/probe_definition_v2.PROBE_DEFINITION_V2_KIND`), spelled here: the MCP pod imports no
#: backend schema module.
PROBE_DEFINITION_V2_KIND = "mistudio.probe-definition/v2"


class ProbeScoreInput(BaseModel):
    """One input to score: exactly one of `token_ids` (with optional `prompt_tokens`), `messages`
    or `text` (miServer FR-27.4a). Checked in the tool, before the gate."""

    model_config = ConfigDict(extra="forbid")

    token_ids: Optional[list[int]] = Field(default=None, min_length=1)
    prompt_tokens: Optional[int] = Field(default=None, ge=0)
    messages: Optional[list[dict[str, str]]] = Field(default=None, min_length=1)
    text: Optional[str] = Field(default=None, min_length=1)


SCORE_PROBES_DESCRIPTION = inspect.cleandoc("""
    Score stored inputs with imported probes — armed or not — and get each probe's verdict.

    **It records nothing and changes nothing armed**: no probe event is written, no runtime
    state is touched, no parity report changes. Use it to label or audit data offline with
    exactly the code live serving uses.

    Each input is EXACTLY ONE of `token_ids` (authoritative — what the probe was trained and
    calibrated on; `prompt_tokens` marks where the reply starts), `messages` (rendered as a live
    chat request is), or `text` (refused by miServer until its render is verified). At most
    {MAX_PROBE_INPUTS} inputs per call; for more, batch them (`/api/probes/score` is a batch
    endpoint).

    `probe_ids` are miServer's probe ids, not miWorkbench's `pm_…` ids. Results per input, probe and
    window carry `score`, `threshold`, `verdict`, `rung` and `rung_language` VERBATIM.
    `verdict: null` means the probe SAID NOTHING (no threshold, or nothing scored) — it is never
    false. A per-input `error` and the top-level `skipped` list are returned as they come, so
    one bad input does not hide the others. Probe scoring is unsteered by construction. From
    miServer Feature 038 each result is also a `mi.probe.result/v1` object (`result_id`, `outcome`,
    `reason`, `decision`, detector identity, `origin: stateless`, `persistence: not_persisted`),
    passed through unchanged.

    `export_results=true` asks miServer to EXPORT these per-input results to its telemetry backend.
    Only sent when true. miServer exports only when its deployment also permits it, and then answers
    `export: {requested, permitted, records_queued}` — `permitted: false` is a normal success
    (scoring never fails over telemetry), it just means nothing left the box. A miServer without
    Feature 038's export phase refuses the field outright (a 422 naming `export_results`) and
    scores nothing: leave it unset against such a miServer.

    Never loads a model; a 503 returns `retry_after_s`. Shapes: `{"result", "millm_headers"}`;
    `{"refused": <code>, "next", "retry_after_s"}`; `{"unavailable": "miserver", "reason"}`;
    `{"error": …}` (your arguments).
""").replace("{MAX_PROBE_INPUTS}", str(MAX_PROBE_INPUTS))


#: The fields a contract `WindowDecision` carries — what may be sent for each window.
CONTRACT_WINDOW_FIELDS = ("threshold", "target_fpr", "realised_fpr", "n_negatives", "scope", "length_bands")


def contract_windows(windows: dict) -> dict:
    """A proposal's `window_decisions` reduced to the contract's fields, per window.

    ⚠ THE PROPOSAL CARRIES miWORKBENCH'S BOOKKEEPING — `scores_path`, `lengths_path` — which was
    forwarded verbatim and stored in miServer's copy of the definition: host paths in another
    service's document, and fields the contract's `WindowDecision` (`extra="forbid"`) refuses.
    Pure dict filtering, so this module stays HTTP-only (`test_mcp_tools_stay_on_http.py`).
    """
    out: dict = {}
    for window, entry in (windows or {}).items():
        if not isinstance(entry, dict):
            continue
        kept = {key: entry[key] for key in CONTRACT_WINDOW_FIELDS if entry.get(key) is not None}
        if kept.get("threshold") is not None:
            out[str(window)] = kept
    return out


#: The one identity algorithm whose detector digest this tool compares with miWorkbench's (D-T10, R-1):
#: a digest defined differently must not refuse every push.
IDENTITY_ALGORITHM = "mistudio.probe-identity/1"

#: miServer's OpenAPI document, per process and per miServer URL: `{url: (fetched_at, fields)}` (D3 (a)).
_OPENAPI_CACHE: dict[str, tuple[float, frozenset]] = {}


def _strip_nulls(value: Any) -> Any:
    """A JSON value with null-valued keys removed at every depth: "absent" and "null" compare equal
    (the contract hashes them equal too, FR-1 A3)."""
    if isinstance(value, dict):
        return {k: _strip_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_strip_nulls(v) for v in value]
    return value


def decision_differences(agent: dict, decision: dict) -> list[dict]:
    """Field by field, the agent's bar against miWorkbench's decision IN FORCE (OQ-1 (a)). Floats are
    compared exactly — both sides come from the same JSON. Windows are compared after
    `contract_windows` (bookkeeping stripped); null and absent are equal."""
    out = []
    for field in ("threshold", "target_fpr", "realised_fpr", "threshold_source"):
        if agent.get(field) != decision.get(field):
            out.append({"field": field, "yours": agent.get(field), "in_force": decision.get(field)})
    windows = contract_windows(agent["windows"]) if agent.get("windows") is not None else None
    if _strip_nulls(windows or None) != _strip_nulls(decision.get("windows") or None):
        out.append({"field": "windows", "yours": windows, "in_force": decision.get("windows")})
    if _strip_nulls(agent.get("length_bands") or None) != _strip_nulls(decision.get("length_bands") or None):
        out.append({"field": "length_bands", "yours": agent.get("length_bands"),
                    "in_force": decision.get("length_bands")})
    return out


async def advertised_recalibrate_fields(miserver: Any, ttl_seconds: int) -> frozenset:
    """The properties miServer's `ProbeRecalibrationRequest` advertises, from its OpenAPI document.

    Cached per process and per miServer URL for `ttl_seconds` (0 = never cached). A failed read is not
    cached and advertises nothing — the push then carries only `calibration_id`, which every miServer
    accepts.
    """
    key = str(getattr(miserver, "base_url", None) or id(miserver))
    now = time.monotonic()
    cached = _OPENAPI_CACHE.get(key)
    if ttl_seconds > 0 and cached is not None and now - cached[0] < ttl_seconds:
        return cached[1]
    try:
        document = await miserver.get("/openapi.json")
    except BackendError:
        return frozenset()
    schema = (((document or {}).get("components") or {}).get("schemas") or {}).get(
        "ProbeRecalibrationRequest") or {}
    fields = frozenset((schema.get("properties") or {}).keys())
    if ttl_seconds > 0:
        _OPENAPI_CACHE[key] = (now, fields)
    return fields


def with_probe_id(answer: Any) -> Any:
    """miServer's import answer with `probe_id` beside its `id` (ENH-006 G17).

    miServer's probe row names its id `id`; every other `miserver_*_probe` tool takes it as `probe_id`, and
    an agent reading `.probe_id` off the import got null. A copy, never a rename: `id` stays.
    Any other shape (a refusal, a non-dict) is returned untouched.
    """
    if isinstance(answer, dict) and answer.get("id") and answer.get("probe_id") is None:
        return {**answer, "probe_id": answer["id"]}
    return answer


#: O11 (operator 2026-11-28; 038 FTASKS 5.2): the keys of one probe session that reach an agent through
#: `miserver_probe_sessions`: ids, times, the served model, how the turns were linked, turn counts and the verdict
#: tallies. An ALLOWLIST, so a field miServer adds later (a title, a first message) is dropped here rather than relayed.
SESSION_KEYS = (
    "id", "client_session_id", "predecessor_id", "opened_at", "last_seen_at", "open", "served_model", "source",
    "link_ambiguous", "n_turns", "n_transcribed", "behaviours",
)
#: One column's tally in `behaviours` (miServer's `SessionBehaviourTally`): counts and a score, no text.
TALLY_KEYS = ("n_scored", "n_fired", "max_score")


def session_summaries(rows: Any) -> dict:
    """`{"sessions": [...], "count": n}` from GET /api/probes/sessions' rows, each cut to `SESSION_KEYS` and each
    column tally to `TALLY_KEYS`. Anything but a list of objects is refused: an unknown shape is never relayed."""
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise BackendError(502, {"code": "unexpected_answer",
                                 "message": "miServer answered GET /api/probes/sessions with something other than a "
                                            "list of sessions; nothing of it is relayed"}, product="miserver")
    sessions = []
    for row in rows:
        session = {k: row[k] for k in SESSION_KEYS if k in row}
        tallies = session.get("behaviours")
        if isinstance(tallies, dict):
            session["behaviours"] = {str(column): {k: tally[k] for k in TALLY_KEYS if k in tally}
                                     for column, tally in tallies.items() if isinstance(tally, dict)}
        elif "behaviours" in session:
            session["behaviours"] = {}
        sessions.append(session)
    return {"sessions": sessions, "count": len(sessions)}


#: 070 follow-up (miServer 056 FR-056.64): the upload tool miServer's `next` and its gate 8 name for either file.
UPLOAD_TOOL = "miserver_upload_probe_weights"


def file_next_steps(next_file: Any, miserver_probe_id: Any, mistudio_probe_id: str) -> list:
    """`next_steps` for the file miServer still waits for after a send (its `next`, a `ProbeWeightsNext`): the one
    upload call with every argument this server's tool needs (miServer's `next` names its own route and cannot know
    the miWorkbench probe id). `[]` when it waits for nothing."""
    if not isinstance(next_file, dict) or next_file.get("tool") != UPLOAD_TOOL or not miserver_probe_id:
        return []
    file = str(next_file.get("file") or "weights")
    return [next_step(UPLOAD_TOOL, {"probe_id": str(miserver_probe_id), "mistudio_probe_id": mistudio_probe_id,
                                    "file": file},
                      f"miServer still waits for this probe's {'steer-parity' if file == 'steer_parity' else file} "
                      "file; miWorkbench streams it")]


def barrier_parity_next_steps(probe_id: str, details: Any) -> Optional[list]:
    """`next_steps` for miServer's gate 8 refusal (`BARRIER_STEER_PARITY_REQUIRED`), by its `details.part` (miServer 056,
    amendment 2026-12-28). miServer's own `details.next` names its tool; this server's upload tool also needs the file
    and the miWorkbench probe id, so the step says so. The refusal itself is relayed unchanged. None for any other
    refusal or part; `[]` when nothing can fix it here (`steer_parity` failed: the definition must be re-exported)."""
    if not isinstance(details, dict) or not details.get("part"):
        return None
    part, reason = details.get("part"), details.get("reason")
    if part == "steer_parity_file":
        return [next_step(UPLOAD_TOOL, {"probe_id": probe_id, "file": "steer_parity"},
                          "miServer has not received this barrier's steer-parity file: send it, adding "
                          "mistudio_probe_id (the pm_ probe the definition was built from), then run "
                          "miserver_probe_parity")]
    if part == "scoring" or (part == "steer_parity" and reason == "not_run"):
        return [next_step("miserver_probe_parity", {"probe_id": probe_id},
                          "gate 8 needs a passing parity record at the served weights, with the steering cases")]
    return []


def _with_parity_steps(answer: Any, probe_id: str, details: Any) -> Any:
    """`answer` plus `next_steps` when `details` is a gate 8 refusal's; otherwise unchanged."""
    steps = barrier_parity_next_steps(probe_id, details)
    if steps is None or not isinstance(answer, dict):
        return answer
    return {**answer, "next_steps": steps}


def _next(tool: str, arguments: dict, why: str, needs: Optional[list] = None) -> dict:
    """One `next` entry, the shape `services/next_calls.py` defines (built here: tools stay HTTP-only)."""
    call = {"tool": tool, "arguments": arguments, "why": why}
    if needs:
        call["needs"] = needs
    return call


def register(
    mcp: MCPServer, miserver: MiServerClient, gate: HealthGate, ctx: ExternalContext
) -> None:
    @mcp.tool()
    # NO @gated: the decorator runs the gate before the body, and an agent debugging its
    # own payload must not be told "miserver is down". A gate failure is about the SERVER;
    # an argument error is about the CALL, and conflating them sends the agent to fix the
    # wrong thing (the miserver_clusters / miserver_circuits precedent).
    async def miserver_import_probe(
        definition: Annotated[Optional[dict], Field(description="A `mistudio.probe-definition/v1` document, inline (a v2 document names a weights file and is sent by mistudio_probe_id instead). Exactly one of definition, repo_id or mistudio_probe_id")] = None,
        repo_id: Annotated[Optional[str], Field(description="A HuggingFace repo tagged `mistudio-probe-definition` or its twin `miworkbench-probe-definition`, e.g. 'mistudio/probes-lfm2'. Requires filename")] = None,
        filename: Annotated[Optional[str], Field(description="The `.probe.json` inside that repo")] = None,
        revision: Annotated[Optional[str], Field(description="Hub revision; defaults to the repo's main")] = None,
        on_conflict: Annotated[Optional[str], Field(description="'rename' (default — keep both) | 'fail' (refuse if the name exists). There is NO 'replace'")] = None,
        mistudio_probe_id: Annotated[Optional[str], Field(description="A miWorkbench probe id (pm_…) whose definition build_probe_definition has built. miWorkbench sends the built document (and a v2 definition's weights file) to miServer itself, so neither passes through you")] = None,
    ) -> Any:
        """Import a probe definition: one miWorkbench has built, a document, or one on HuggingFace.

        FROM miWorkbench (ENH-006 G17; 069): `mistudio_probe_id="pm_…"` has miWorkbench send its BUILT
        definition to miServer itself (`POST /probe-monitors/probes/{id}/send-to-miserver`), so neither the
        document nor a weights file passes through the agent. A `mistudio.probe-definition/v2` definition (an
        MLP probe) also carries a weights file: miWorkbench streams it after the import, and the answer adds
        `head_state` (`ready`, or `awaiting_weights`: then call `miserver_upload_probe_weights`), `weights`,
        `bytes_sent` and the upload's `weights_seconds` and `weights_bytes_per_s`. A steerable BARRIER definition
        also names a steer-parity file (`steer_parity_file`), which miWorkbench streams after the weights file when
        miServer asks for it: the answer adds `steer_parity_state` (`ready`; `awaiting_sidecar`: then call
        `miserver_upload_probe_weights` with `file="steer_parity"`; null: miServer did not ask for it, so it was not
        sent), `steer_parity` (miServer's answer to that upload), `steer_parity_bytes_sent`, `steer_parity_seconds`
        and `steer_parity_bytes_per_s`. `next` is what miServer still waits for after the send (null: nothing).
        Not built yet, or invalidated since → `{"refused": "definition_not_built", "reason",
        "next"}` and nothing is posted; miWorkbench unreachable → `{"unavailable": "miworkbench"}`. A v2
        document passed INLINE is refused (`definition_needs_weights_file`): pass its probe id instead.

        The answer is miServer's probe row; `probe_id` is a copy of its `id` (the miServer id every other
        `miserver_*_probe` tool takes), never a miWorkbench `pm_…` id.

        Importing does NOT arm. A probe sits idle until `miserver_arm_probe`, which runs
        four gates: the armed-probe limit, model identity, the evidence rung, and parity
        against the scores miWorkbench recorded.

        `on_conflict` is 'rename' or 'fail'. **There is deliberately no 'replace':**
        overwriting a definition in place while its probe is armed would change the
        detector underneath a running monitor while every event before and after kept
        the same `probe_id` — the history would then describe two different detectors as
        one. To replace a probe, disarm it, delete it, and import the new one.
        """
        if on_conflict not in (None, "rename", "fail"):
            return {"error": "`on_conflict` must be 'rename' or 'fail'. There is no "
                             "'replace' — disarm, delete, then import"}
        sources = [name for name, value in (("definition", definition), ("repo_id", repo_id),
                                            ("mistudio_probe_id", mistudio_probe_id))
                   if value is not None]
        if len(sources) > 1:
            return {"error": f"pass exactly ONE of `definition`, `repo_id`+`filename` or "
                             f"`mistudio_probe_id`, not {' and '.join(sources)}"}
        if not sources:
            return {"error": "pass one of `mistudio_probe_id` (a definition miWorkbench built), "
                             "`definition` (the document) or `repo_id`+`filename` (a "
                             "HuggingFace import)"}
        if mistudio_probe_id is not None and (not isinstance(mistudio_probe_id, str)
                                              or not re.fullmatch(PROBE_MONITOR_ID, mistudio_probe_id)):
            # Before the gate and before any request: the id goes into a URL path.
            return {"error": f"`mistudio_probe_id` must be a miWorkbench probe id, `pm_` and "
                             f"lowercase hex (e.g. pm_8b2c68df722a), not {str(mistudio_probe_id)[:80]!r}; "
                             "nothing was sent"}
        if definition is not None and not isinstance(definition, dict):
            return {"error": "`definition` must be the probe document object"}
        if repo_id is not None and not filename:
            return {"error": "`filename` is required with `repo_id` — a repo publishes "
                             "one definition per layer, and importing the wrong one "
                             "passes every gate except parity"}

        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}

        if mistudio_probe_id is not None:
            # 069 I69-D8/I69-D9: miWorkbench SENDS its own built definition (and a v2 definition's weights file,
            # streamed server to server), so neither the document nor a tensor byte passes through this pod or the
            # agent. One POST; the answer for a v1 definition is miServer's row exactly as before.
            try:
                report = await ctx.miworkbench.post(
                    f"/probe-monitors/probes/{mistudio_probe_id}/send-to-miserver",
                    json_body={"on_conflict": on_conflict or "rename"}, timeout=SEND_RELAY_TIMEOUT_S)
            except BackendError as exc:
                detail = exc.detail if isinstance(exc.detail, dict) else {}
                if exc.status_code == 409 and not detail.get("code"):
                    return {"refused": "definition_not_built", "reason": exc.detail,
                            "next": [_next("build_probe_definition",
                                           {"probe_id": mistudio_probe_id},
                                           "Build the definition in miWorkbench, poll its "
                                           "task_queue_id with get_task_status, then import "
                                           "again.")]}
                if exc.status_code == 404 and not detail.get("code"):
                    return {"error": f"miWorkbench has no probe {mistudio_probe_id}",
                            "detail": exc.detail}
                if detail.get("code") == "miserver_not_configured":
                    return {"unavailable": MISERVER.name, "reason": detail.get("message")}
                if detail.get("code") in ("miserver_refused", "miserver_send_failed", "definition_weights_absent"):
                    raise  # miServer's own refusal, or where the send broke: verbatim to the agent
                return {"unavailable": OWN_PRODUCT,
                        "reason": f"miWorkbench could not send probe {mistudio_probe_id}'s definition "
                                  f"({exc.status_code}: {exc.detail}); nothing was imported"}
            if not isinstance(report, dict) or not isinstance(report.get("import_answer"), dict):
                return {"unavailable": OWN_PRODUCT,
                        "reason": f"miWorkbench answered something that is not a send report for "
                                  f"{mistudio_probe_id}"}
            answer = with_probe_id(report["import_answer"])
            if report.get("definition_kind") == PROBE_DEFINITION_V2_KIND:
                answer = {**answer, "head_state": report.get("head_state"),
                          "weights": report.get("weights_answer"), "bytes_sent": report.get("bytes_sent"),
                          # 069 debt: the upload's measured time and rate, as miWorkbench recorded them.
                          "weights_seconds": report.get("weights_seconds"),
                          "weights_bytes_per_s": report.get("weights_bytes_per_s"),
                          # 070 follow-up (miServer 056): the steer-parity sidecar, sent after the weights file.
                          "steer_parity_file": report.get("steer_parity_file"),
                          "steer_parity_state": report.get("steer_parity_state"),
                          "steer_parity": report.get("steer_parity_answer"),
                          "steer_parity_bytes_sent": report.get("steer_parity_bytes_sent"),
                          "steer_parity_seconds": report.get("steer_parity_seconds"),
                          "steer_parity_bytes_per_s": report.get("steer_parity_bytes_per_s"),
                          # What miServer still waits for AFTER the send (the import answer's `next` named the
                          # weights file, which has gone since): miServer's last `next`, or null, and the call that
                          # sends it with every argument this server's tool takes.
                          "next": report.get("next"),
                          "next_steps": file_next_steps(report.get("next"), report.get("miserver_probe_id"),
                                                        mistudio_probe_id)}
            return answer
        if isinstance(definition, dict) and definition.get("kind") == PROBE_DEFINITION_V2_KIND:
            return {"refused": "definition_needs_weights_file",
                    "reason": "a mistudio.probe-definition/v2 document names a separate weights file, which cannot "
                              "travel inline; send it by its miWorkbench id so miWorkbench streams both files",
                    "next": [_next("miserver_import_probe",
                                   {"mistudio_probe_id": (definition.get("provenance") or {}).get("probe_id")},
                                   "miWorkbench posts the document and streams its weights file to miServer")]}
        if definition is not None:
            return with_probe_id(await miserver.post(
                "/api/probes/import", json_body=definition,
                on_conflict=on_conflict or "rename",
            ))
        return with_probe_id(await miserver.post(
            "/api/probes/hub/import",
            json_body={
                "repo_id": repo_id,
                "filename": filename,
                "revision": revision,
                "on_conflict": on_conflict or "rename",
            },
        ))

    @mcp.tool()
    async def miserver_upload_probe_weights(
        probe_id: Annotated[str, Field(description="miServer's id of the imported probe that waits for the file (`head_state: awaiting_weights`, or `steer_parity_state: awaiting_sidecar` for file='steer_parity'), as miserver_import_probe answered it")],
        mistudio_probe_id: Annotated[str, Field(description="The miWorkbench probe id (pm_…) the definition was built from; miWorkbench streams that definition's file")],
        file: Annotated[Literal["weights", "steer_parity"], Field(description="Which file: 'weights' (the head's weights file, the default) or 'steer_parity' (a steerable barrier's steer-parity file; miServer's `next.file` and a `BARRIER_STEER_PARITY_REQUIRED` refusal with `details.part: steer_parity_file` name it)")] = "weights",
    ) -> Any:
        """Send a v2 definition's weights file, or a barrier's steer-parity file, to miServer (069, miServer 055/056).

        For a probe miServer imported and holds `awaiting_weights` (the first upload was refused or broke off):
        miWorkbench streams the built weights file to miServer's `PUT /api/probes/{probe_id}/weights` itself, so
        no tensor byte passes through you. With `file="steer_parity"`, for a barrier miServer holds
        `steer_parity_state: awaiting_sidecar` (miServer's `next.file`, or its steer arm refused
        `BARRIER_STEER_PARITY_REQUIRED` with `details.part: steer_parity_file`): the built steer-parity file to
        `PUT …/weights?file=steer_parity`, streamed the same way; then run `miserver_probe_parity`. One upload per
        call, never retried on its own. The answer is miWorkbench's send report, verbatim: `head_state` (`ready` once
        miServer verified the file), `steer_parity_state`, `bytes_sent` and `steer_parity_bytes_sent`, miServer's
        `weights_answer` or `steer_parity_answer`, each upload's seconds and bytes per second, and miServer's `next`.
        miServer's refusals arrive with its code and `step` naming the file (`PROBE_HEAD_SHA_MISMATCH`,
        `PROBE_HEAD_TOO_LARGE`, `PROBE_HEAD_TENSOR_MISMATCH`, `INSUFFICIENT_STORAGE`, …; a sidecar refusal's
        `details.file` is `steer_parity`); a v1 definition has no weights file, and a definition that names no
        steer-parity file has no sidecar (`definition_weights_absent`)."""
        if not isinstance(mistudio_probe_id, str) or not re.fullmatch(PROBE_MONITOR_ID, mistudio_probe_id):
            return {"error": f"`mistudio_probe_id` must be a miWorkbench probe id, `pm_` and lowercase hex, not "
                             f"{str(mistudio_probe_id)[:80]!r}; nothing was sent"}
        if file not in ("weights", "steer_parity"):
            return {"error": f"`file` must be 'weights' or 'steer_parity', not {str(file)[:40]!r}; nothing was sent"}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await ctx.miworkbench.post(
            f"/probe-monitors/probes/{mistudio_probe_id}/send-weights-to-miserver",
            json_body={"miserver_probe_id": probe_id, "file": file}, timeout=SEND_RELAY_TIMEOUT_S)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_probes(
        armed: Annotated[Optional[bool], Field(description="True for only the armed probes, False for only the idle ones, omit for all")] = None,
        architecture: Annotated[Optional[str], Field(max_length=64, description="Only probes of this head: all (the default), linear, nonlinear (every type miServer registers other than linear), or one registered type (e.g. mlp, barrier_mlp). miServer refuses any other value (422 VALIDATION_ERROR, details.accepted lists the values)")] = None,
        hf_id: Annotated[Optional[str], Field(max_length=255, description="Only probes for this model (its Hugging Face id)")] = None,
        layer: Annotated[Optional[int], Field(ge=0, description="Only probes at this decoder layer (0-based)")] = None,
    ) -> Any:
        """Imported probes, with their evidence and their parity report. Each row names its head in `architecture`
        (never null); narrow with `armed`, `architecture`, `hf_id` and `layer`.

        Each row carries `rung` AND `rung_language` — surface the language verbatim;
        do not compose your own phrase from the number. `next_step` says what would
        raise a probe's rung.

        Two fields are `null` for a reason and must not be read as zero or false:
        `threshold` is null when no threshold was placed (the probe **ranks** without
        deciding), and `parity` is null when parity has not been checked here yet —
        which is not the same as having passed.

        `label_mapping` is what the probe was FITTED on — `{raw_label: "positive" |
        "negative" | "excluded"}` from its training view, in the corpus's own strings.
        Read both sides before describing what a probe detects: a probe is a boundary,
        and the same positive label fitted against a different negative one is a
        different detector. `concept` is miWorkbench's own one-line statement of the
        positive side. Both are absent against a miServer older than 2026-10-01.
        """
        return await miserver.get("/api/probes", armed=armed, architecture=architecture, hf_id=hf_id, layer=layer)

    @mcp.tool()
    # NO @gated — validation before the gate, as above.
    async def miserver_arm_probe(
        probe_id: Annotated[str, Field(description="miServer probe id from miserver_list_probes")],
        acknowledge_below_rung2: Annotated[bool, Field(description="Required to arm a probe below rung 2. Asserts that YOU are choosing to monitor live traffic with a detector that has not been shown to work on unseen tasks")] = False,
        reason: Annotated[str, Field(description="Why you are arming it. Recorded with the acknowledgement")] = "",
        windows: Annotated[Optional[list[str]], Field(description="Which slices of a request to report, from 'all', 'prompt', 'response', 'last_user'. Omit for 'all', 'prompt' and 'response', plus 'last_user' when the probe carries its own bar for it; a bar pushed to an ARMED probe for a window it was not armed with is read only after re-arming. 'last_user' reads the newest user message alone; 'prompt' reads everything before the reply (system text and every earlier turn included) and is independent of how long the reply was; 'response' reads the model's own output and is UNTRAINED for probes fitted on user text, so its verdicts come back flagged provisional")] = None,
    ) -> Any:
        """Arm a probe. Four gates run, in the order they are cheapest to fail.

        1. **Limit** — `PROBE_LIMIT` when the deployment's armed cap is reached.
        2. **Identity** — `PROBE_MODEL_MISMATCH` when the loaded model is not the one
           this probe was fitted on. `details.mismatches` names EVERY differing field,
           so you can tell "wrong model loaded" from "wrong probe imported". This gate
           cannot be waived: a probe's weights are a direction in one specific model's
           residual space, and read in another's they produce numbers that are
           plausible, stable, well-behaved and about nothing.
        3. **Evidence rung** — `UNVALIDATED_PROBE` below rung 2 unless
           `acknowledge_below_rung2=True`. The refusal carries `rung`, `rung_language`
           and `next_step`.
        4. **Parity** — `PROBE_PARITY_FAILED` when this build does not reproduce the
           scores miWorkbench recorded for the definition's test vectors. Note that
           `details.max_abs_diff` may be **null**, meaning no vector could be compared
           at all — which is not "zero off".

        ⚠ `UNVALIDATED_PROBE` and `PROBE_MODEL_MISMATCH` are not interchangeable. The
        first is resolved by asserting intent; the second can never be resolved by
        retrying.

        Arming has a throughput cost: while any probe is armed the deployment may run
        requests serially. Read `miserver_probe_status` for what that is costing.

        ⚠ **`windows` IS NOT THE PROBE'S SCOPE AND DOES NOT CHANGE IT.** `scope` is the
        probe's identity — what it was trained on, what its threshold was cut under, and
        the only thing gate 4 can verify. `windows` chooses which slices of a request the
        same weights are READ over, because the prompt says something about the USER and
        the response says something about the MODEL, and a mean over both answers neither.
        A probe whose CONTRACT scope is `prompt` or `response` is still refused here.

        Each window produces its own verdict and its own event, so a request yields up to
        four. `last_user` reads the newest user message alone — use it on any client that resends
        the conversation, where `prompt` keeps firing on an earlier turn that matched. A window is returned **provisional** when it has no threshold of its own (the
        threshold is the (1 - target_fpr) quantile of negatives aggregated under ONE window, so
        over a different one the same number no longer names the same false-positive rate), and
        `response` is provisional whatever bar it carries, because the weights never saw a model
        reply. Treat a provisional verdict as a ranking, not a rate.
        """
        if not isinstance(probe_id, str) or not probe_id.strip():
            return {"error": "`probe_id` is required — get one from miserver_list_probes"}
        ok, reason_unavailable = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason_unavailable}
        return await miserver.post(
            f"/api/probes/{probe_id}/arm",
            json_body={
                "acknowledge_below_rung2": acknowledge_below_rung2,
                "reason": reason,
                # `None` is sent through deliberately: miServer reads null as "the default set"
                # and an explicit `[]` as "the probe's own scope alone". Omitting the key
                # entirely would work too, but sending it makes the payload one shape, which
                # is what the reachability assertion pins.
                "windows": windows,
            },
        )

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_disarm_probe(
        probe_id: Annotated[str, Field(description="miServer probe id from miserver_list_probes")],
    ) -> Any:
        """Disarm a probe: it stops scoring and its layer hook is removed.

        Non-destructive — the definition and its recorded events stay. Disarming is
        also the first step of replacing a probe (disarm → delete → import), since
        there is no in-place overwrite.
        """
        return await miserver.post(f"/api/probes/{probe_id}/disarm")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_recalibrate_probe(
        probe_id: Annotated[str, Field(description="miServer probe id from miserver_list_probes")],
        mistudio_probe_id: Annotated[str, Field(description="The pm_… id the cut was made for. Compared against the stored definition's provenance.probe_id and REFUSED on a mismatch")],
        threshold: Annotated[Optional[float], Field(description="The re-cut bar. `null` means the probe ranks but does not decide — not a bar of zero")] = None,
        target_fpr: Annotated[Optional[float], Field(description="The false-positive budget it was cut at. Required whenever `threshold` is given")] = None,
        realised_fpr: Annotated[Optional[float], Field(description="What it actually spends, which is usually not the target")] = None,
        threshold_source: Annotated[Optional[str], Field(description="Which negatives it was cut from, e.g. calibration_set. Required whenever `threshold` is given")] = None,
        windows: Annotated[Optional[dict], Field(description="Per-window bars, straight from the proposal's `window_decisions`. Omit if there are none")] = None,
        length_bands: Annotated[Optional[list], Field(description="Per-length bars, straight from the proposal's `length_bands`. Must tile every length from 0 with an open-ended final band")] = None,
        calibration_id: Annotated[Optional[str], Field(description="The producer's id for this cut. Filled with miWorkbench's decision digest; a different non-null value is refused")] = None,
        reason: Annotated[str, Field(description="Why the bar moved. Recorded in the probe's threshold_history")] = "",
        decision_digest: Annotated[Optional[str], Field(pattern=HEX64, description="The decision digest you hold (from the re-cut's `current`). Checked against miWorkbench's; filled from it when omitted")] = None,
        decision_revision: Annotated[Optional[int], Field(ge=1, description="The decision revision you hold. Checked against miWorkbench's; filled from it when omitted")] = None,
    ) -> Any:
        """Push an already re-cut decision bar onto an imported, possibly ARMED miServer probe.

        TWO STEPS, DELIBERATELY. Call `recalibrate_probe_monitor(<pm_id>, target_fpr)` FIRST: it
        re-cuts the bar in miWorkbench from the negatives already on disk — no GPU — and returns what
        the candidate bar would do to every evaluation set, plus a `transfer_proposed.caution`.
        Read that, then pass its `proposed` block here.

        ⚠ IT IS TWO TOOLS BECAUSE THIS SERVER CANNOT DO BOTH HALVES. The MCP server is a separate
        deployment from the miWorkbench backend: it has no database credentials, so a tool that
        imported `SyncSessionLocal` would be registered, documented, unit-tested and dead on
        arrival — this estate's signature defect, which the first version of this tool reproduced.
        Every other tool here reaches its service over HTTP, and so does this one.

        ⚠ AND IT IS TWO STEPS BECAUSE A BAR SHOULD NOT MOVE WITHOUT SOMEBODY READING THE
        CONSEQUENCE. A re-cut is still a quantile of the SAME calibration corpus and does not make
        a threshold transfer between distributions: on the first shipped probe, five evaluation
        sets' own 1% thresholds spanned 24 points. Lowering a bar until a probe fires on the
        traffic in front of you is not calibration.

        ⚠ THIS IS THE ONLY WAY TO CHANGE AN IMPORTED PROBE'S BAR WITHOUT DESTROYING ITS HISTORY.
        The alternative is disarm → delete → import, which assigns a new `probe_id`, renames the
        row, leaves a monitoring gap and CASCADE-DELETES every recorded verdict.

        It moves the BAR, never the detector. `on_conflict=replace` is still refused on import;
        miServer's route cannot carry a detector field at all, refuses a cut it cannot match to the
        stored `provenance.probe_id`, and refuses a threshold with no budget and no named source.

        The response says whether the LIVE runtime was refreshed (`registry_updated`) and reports a
        row claiming armed with no live entry (`stale_armed`) rather than quietly fixing it — that
        probe is not scoring at all and needs re-arming.

        IDENTITY CHECKS (Feature 039), in order, and NOTHING is posted on any refusal:
        1. miWorkbench's decision in force is read (`GET …/probes/{pm}/decision`). miWorkbench unreachable →
           `{"unavailable": "miworkbench"}`; a bar miWorkbench cannot write as a decision →
           `decision_not_formable` with `next`.
        2. Your values must EQUAL that decision, field by field (`threshold`, `target_fpr`,
           `realised_fpr`, `threshold_source`, `windows`, `length_bands`) — else
           `decision_not_current`, naming each field with yours and the one in force, and a `next`
           re-cut. The bar is moved to the decision miWorkbench holds, never to numbers typed here.
        3. `decision_digest`, `decision_revision` or a non-null `calibration_id` that disagree with
           miWorkbench's → `decision_identity_mismatch`; omitted ones are filled from miWorkbench, and
           `calibration_id` is always the decision digest.
        4. miServer's copy is read: when it states a detector digest under `mistudio.probe-identity/1`
           that differs from miWorkbench's last built one → `detector_mismatch` (the copy is another
           detector — re-import it). A miServer that states none, or another algorithm, is pushed to with
           `detector_unverified: true` and the reason.
        5. miServer's OpenAPI says whether it takes `decision_digest` / `decision_revision` as fields
           (cached for a short time, an MCP server setting); they are sent only when advertised.
        6. ONE POST, carrying miWorkbench's WHOLE decision (calibration included) — miServer refuses a digest
           that does not name the decision it stores (`PROBE_IDENTITY_MISMATCH`).
        """
        agent = {"threshold": threshold, "target_fpr": target_fpr, "realised_fpr": realised_fpr,
                 "threshold_source": threshold_source, "windows": windows,
                 "length_bands": length_bands}

        # ── 1. miWorkbench's record of the decision in force ─────────────────────────────────
        try:
            current = await ctx.miworkbench.get(f"/probe-monitors/probes/{mistudio_probe_id}/decision")
        except BackendError as exc:
            return {"unavailable": OWN_PRODUCT,
                    "reason": f"miWorkbench could not be asked for probe {mistudio_probe_id}'s decision "
                              f"({exc.status_code}: {exc.detail}); nothing was pushed"}
        decision = (current or {}).get("decision")
        if decision is None:
            return {"refused": "decision_not_formable",
                    "reason": (current or {}).get("detail") or "miWorkbench cannot write this probe's "
                              "bar as a contract decision",
                    "next": [_next("build_probe_definition", {"probe_id": mistudio_probe_id},
                                   "The build names what makes the decision unformable (usually a "
                                   "calibration dataset with no HuggingFace id).")]}

        # ── 2. the agent's bar must BE the decision in force ──────────────────────────────
        differences = decision_differences(agent, decision)
        if differences:
            return {"refused": "decision_not_current", "differences": differences,
                    "reason": "these values are not the decision miWorkbench holds now; push the "
                              "decision in force, or re-cut it first",
                    "next": [_next("recalibrate_probe_monitor",
                                   {"probe_id": mistudio_probe_id,
                                    "target_fpr": decision.get("target_fpr") or target_fpr or 0.01,
                                    "preview": False},
                                   "Commit the bar you meant in miWorkbench first; its result's `next` "
                                   "carries the push with the committed values.")]}

        # ── 3. the identity the agent holds must agree; then it is filled from miWorkbench ────
        digest = current.get("decision_digest")
        revision = current.get("decision_revision")
        mismatched = [
            {"field": field, "yours": yours, "in_force": theirs}
            for field, yours, theirs in (("decision_digest", decision_digest, digest),
                                         ("decision_revision", decision_revision, revision),
                                         ("calibration_id", calibration_id, digest))
            if yours is not None and yours != theirs
        ]
        if mismatched:
            return {"refused": "decision_identity_mismatch", "mismatched": mismatched,
                    "reason": "the identity you passed does not name miWorkbench's decision in force"}

        # ── 4. the detector miServer holds must be the one miWorkbench built ─────────────────────
        copy = await miserver.get(f"/api/probes/{probe_id}")
        theirs = (copy or {}).get("detector_digest")
        algorithm = (copy or {}).get("identity_algorithm")
        ours = current.get("detector_digest")
        unverified: Optional[str] = None
        if theirs and algorithm == IDENTITY_ALGORITHM and ours:
            if theirs != ours:
                logger.info("detector_mismatch probe=%s miworkbench_probe=%s miserver=%s miworkbench=%s",
                            probe_id, mistudio_probe_id, theirs, ours)
                return {"refused": "detector_mismatch",
                        "detector_digest": {"millm": theirs, "mistudio": ours},
                        "reason": "miServer's copy is a different detector from the one miWorkbench last "
                                  "built; moving its bar would put this decision on another detector",
                        "next": [_next("export_probe_definition", {"probe_id": mistudio_probe_id},
                                       "Fetch the definition miWorkbench built."),
                                 _next("miserver_import_probe", {},
                                       "Import it into miServer as a new copy (the old copy keeps its "
                                       "history).", needs=["definition"])]}
        elif not ours:
            unverified = "miWorkbench has no built detector digest for this probe (never built)"
        elif not theirs:
            unverified = "miServer does not report a detector digest for this copy (it predates 038)"
        else:
            unverified = (f"miServer reports a detector digest under {algorithm!r}, not "
                          f"{IDENTITY_ALGORITHM!r}, so the two cannot be compared")

        # ── 5. which identity fields miServer's request takes ─────────────────────────────────
        fields = await advertised_recalibrate_fields(
            miserver, int(getattr(ctx.settings, "miserver_openapi_ttl_seconds", 60)))
        body: dict[str, Any] = {
            # ⚠ THE WHOLE DECISION miWorkbench HOLDS, `calibration` INCLUDED — not one rebuilt from the
            # agent's arguments. miServer digests the decision it stores and refuses a sent digest that
            # names another (`PROBE_IDENTITY_MISMATCH`, 038 R-039); a block without `calibration`
            # would be refused for every calibration-set probe.
            "decision": decision,
            "mistudio_probe_id": mistudio_probe_id,
            "calibration_id": digest,
            "reason": reason,
        }
        if "decision_digest" in fields:
            body["decision_digest"] = digest
        if "decision_revision" in fields:
            body["decision_revision"] = revision

        # ── 6. one POST ─────────────────────────────────────────────────────────────────────
        result = await miserver.post(f"/api/probes/{probe_id}/recalibrate", json_body=body)
        if unverified is not None:
            if not isinstance(result, dict):
                result = {"result": result}
            result = {**result, "detector_unverified": True, "detector_unverified_reason": unverified}
        return result

    @mcp.tool(description=SCORE_PROBES_DESCRIPTION)
    async def miserver_score_probes(
        inputs: Annotated[list[ProbeScoreInput], Field(description="What to score. Each is EXACTLY ONE of token_ids (optionally with prompt_tokens), messages, or text", min_length=1)],
        probe_ids: Annotated[Optional[list[str]], Field(description="miServer probe ids (from miserver_list_probes), NOT miWorkbench's pm_… ids. Omit to score with every imported probe", min_length=1)] = None,
        windows: Annotated[Optional[list[str]], Field(description="Which windows to report; omit for every window the probe has")] = None,
        return_token_ids: Annotated[bool, Field(description="Return the token ids each input was scored on")] = False,
        export_results: Annotated[bool, Field(description="Ask miServer to export the per-input results to its telemetry backend (only if the deployment permits it; the response's `export` block says). Sent only when true")] = False,
        lease_id: Annotated[Optional[str], Field(description="Your lease id, if you hold miServer's lease; sent as X-miLLM-Lease")] = None,
    ) -> Any:
        """Score stored inputs with imported probes — armed or not — and record nothing."""
        # Arguments BEFORE the gate (FR-14 / BR-011): an agent fixing its payload must not be
        # told "miserver is down".
        if len(inputs) > MAX_PROBE_INPUTS:
            return {"error": "over_synchronous_cap",
                    "message": f"{len(inputs)} inputs is over this tool's cap of "
                               f"{MAX_PROBE_INPUTS}; split the work, or score them as a batch "
                               "with miserver_upload_batch_file and miserver_submit_batch "
                               "(endpoint /api/probes/score)."}
        for index, item in enumerate(inputs):
            kinds = [k for k in ("token_ids", "messages", "text") if getattr(item, k) is not None]
            if len(kinds) != 1:
                return {"error": "invalid_input",
                        "message": f"inputs[{index}] must carry exactly one of token_ids, "
                                   f"messages or text; it carries {kinds or 'none'}"}
            if item.prompt_tokens is not None and kinds != ["token_ids"]:
                return {"error": "invalid_input",
                        "message": f"inputs[{index}]: prompt_tokens goes only with token_ids "
                                   "(for messages it is derived by miServer)"}
        body: dict[str, Any] = {
            "inputs": [item.model_dump(exclude_none=True) for item in inputs],
        }
        if probe_ids is not None:
            body["probe_ids"] = list(probe_ids)
        if windows is not None:
            body["windows"] = list(windows)
        if return_token_ids:
            body["return_token_ids"] = True
        if export_results:
            # Only when true (038 FR-38.17): an explicit `false` still earns an `export` summary
            # from miServer, and an older miServer refuses the field outright under strict mode.
            body["export_results"] = True
        ok, reason_unavailable = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason_unavailable}
        # miServer's body VERBATIM — the verdict, `null` and `rung_language` included. This tool
        # computes nothing from score and threshold (P-03: the boundary lives in miServer).
        return await send(gate, miserver.post(
            "/api/probes/score", json_body=body, headers=sent_headers(lease_id), full=True,
        ))

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_probe_status() -> Any:
        """What every armed probe is doing, and why any of them is NOT scoring.

        ⚠ **Read `paused_reason` and `paused_reasons` before concluding anything from a
        quiet probe.** An armed probe that is not scoring always says why; silence would
        otherwise read as "nothing detected", which is a claim the probe never made.
        Requests go unscored when they are batched, under speculative decoding, or
        served by continuous batching.

        Also carries the last request's measured overhead and the warning threshold, and
        whether continuous batching is currently disabled — arming costs throughput, and
        on a busy deployment that is a capacity decision rather than a detail.
        """
        return await miserver.get("/api/probes/status")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_probe_events(
        probe_id: Annotated[Optional[str], Field(description="Only this probe's verdicts")] = None,
        request_id: Annotated[Optional[str], Field(description="The /v1 completion id: every verdict of one response")] = None,
        result_id: Annotated[Optional[str], Field(description="One result's id (a UUID) from millm_probe_verdicts, a score result, an event or an exported record — exactly one event", max_length=36)] = None,
        trace_id: Annotated[Optional[str], Field(description="A W3C trace id (32 lowercase hex) from a telemetry backend — that request's events", pattern=r"^[0-9a-f]{32}$")] = None,
        # Bounds are miServer's own `Query(ge=1, le=500)` on GET /api/probes/events (review R1,
        # 038 S3-M): out of range used to travel and come back as miServer's 422.
        limit: Annotated[int, Field(description="Max rows to return (1-500)", ge=1, le=500)] = 50,
        architecture: Annotated[Optional[str], Field(max_length=64, description="Only verdicts of probes with this head: all (the default), linear, nonlinear, or one registered type; miServer refuses any other value")] = None,
    ) -> Any:
        """Verdicts, newest first.

        Filter by `probe_id`, by `request_id` (the /v1 completion id), by `result_id` (exactly one
        event: the id in `millm_probe_verdicts`, a score result or an exported record) or by
        `trace_id` (the request a telemetry backend's alert names) — the join from anywhere a
        result travelled back to the stored event.

        Each row is a `mi.probe.result/v1` object (miServer Feature 038), passed through unchanged:
        `outcome` is `completed`, `skipped`, `failed` or `interrupted`, and any outcome but
        `completed` carries a `reason` code from miServer's published list (e.g. `judge_traffic`,
        `batched_request`, `continuous_batching`, `engine_unsupported`, `no_scored_tokens`,
        `encoder_failed`, `non_finite_score`, `client_disconnected`, `cancelled`). Both lists are
        open within v1: read an unknown outcome or code as "other", never as a no.

        ⚠ **These rows carry NO prompt or context text.** The decoded window around a
        firing position is user content and is served only per event, by
        `miserver_get_probe_event(event_id)` — one deliberate request per conversation, never a
        feed. Fetch it only when you need to read what the user actually wrote.

        Three things a row does not say:

        * **`verdict: null`** — no threshold was placed. The probe ranked without
          deciding. It is not a "no".
        * **`scored: false`** — this request was not scored, and `not_scored_reason`
          always says why (`batched_request`, `speculative_decoding`,
          `continuous_batching`, `role_mask_unreliable`). Also not a "no".
        * **A high score is not a cause.** A probe detects; it does not explain, and
          nothing here has shown the detected thing caused the output.

        `rung` on a row is the rung **as of that observation**, not the probe's rung
        today — re-evaluating a probe does not retroactively change what an old verdict
        was worth.
        """
        return await miserver.get(
            "/api/probes/events",
            probe_id=probe_id, request_id=request_id, result_id=result_id, trace_id=trace_id,
            limit=limit, architecture=architecture,
        )

    # ── O11 (operator 2026-11-28; 038 FTASKS 5.2): the probe sessions, metadata only ──────────────────

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_probe_sessions(
        since: Annotated[Optional[str], Field(description="Only sessions seen at or after this time (ISO 8601)", max_length=64)] = None,
        until: Annotated[Optional[str], Field(description="Only sessions seen before this time (ISO 8601)", max_length=64)] = None,
        served_model: Annotated[Optional[str], Field(description="Only sessions served by this model (miServer's model name)", max_length=255)] = None,
        behaviour: Annotated[Optional[str], Field(description="Only sessions with verdicts in this column (a behaviour key, else a probe's name)", max_length=64)] = None,
        fired_only: Annotated[bool, Field(description="Only sessions where some verdict in the column fired")] = False,
        source: Annotated[Optional[Literal["header", "fingerprint", "single"]], Field(description="How miServer linked the turns into a session")] = None,
        # Bounds are miServer's own `Query(ge=1, le=500)` on GET /api/probes/sessions.
        limit: Annotated[int, Field(description="Max sessions to return (1-500), most recently seen first", ge=1, le=500)] = 50,
    ) -> Any:
        """The conversations miServer's probes watched: METADATA ONLY, never text.

        Each session: its `id` (and the client's own `client_session_id`, `predecessor_id`), `opened_at` and
        `last_seen_at`, whether it is `open`, the `served_model`, how the turns were linked (`source`,
        `link_ambiguous`), how many turns it has (`n_turns`, `n_transcribed`), and per column of verdicts
        (`behaviours`: a behaviour key, else the probe's name) the counts `n_scored` and `n_fired` and the
        highest `max_score`. Answers `{"sessions": [...], "count": n}`, most recently seen first.

        ⚠ **No user or reply text is in this answer, by construction:** only the keys above are copied from
        miServer's answer, so a text field miServer adds later is dropped here, not relayed. A session's
        transcript is user data; it is read by miWorkbench's spot-check service (`start_probe_spot_check`),
        not by this tool. A count is evidence for whoever reads it, not a cause: a probe detects, it does
        not explain.
        """
        rows = await miserver.get(
            "/api/probes/sessions",
            since=since, until=until, served_model=served_model, behaviour=behaviour,
            fired_only=fired_only, source=source, limit=limit,
        )
        return session_summaries(rows)

    #: ENH-014 PW1 FR-14 (decision D7): the fail-closed check that this miServer gates `probe_session_delete`; and
    #: (070 debt, D48) `barrier_steer_arm` / `barrier_steer_disarm`. One per module, so one cached read serves all.
    session_queue = ApprovalQueueCheck(miserver, gate)

    @mcp.tool()
    async def miserver_delete_probe_session(
        session_id: Annotated[str, Field(description="miServer probe session id (miserver_probe_sessions `id`)", min_length=1, max_length=24)],
        events: Annotated[Literal["keep", "delete"], Field(description="keep (default): the session's verdicts stay, detached from it; delete: they go too")] = "keep",
    ) -> Any:
        """Ask to delete a recorded probe session: its turns and its users' prompt and reply TEXT (miServer contract
        v1.35, decision D7). **This waits for the operator** in miServer's Approvals page: the call answers
        miServer's pending answer plus `"decide_in": "miserver"`, and nothing is deleted until the operator approves;
        then miServer runs it once, by itself, and the counts say what went (`turns`, `transcripts`,
        `events_kept`, `events_deleted`). Poll `miserver_get_approval_status(approval_id)`; never call this again to
        "use" an approval. A miServer that does not gate `probe_session_delete` is refused
        (`millm_has_no_approval_queue`) and nothing is sent."""
        ok, why = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": why}
        refused = await session_queue.refusal(RELAYED_ACTIONS["miserver_delete_probe_session"])
        if refused is not None:
            return refused
        try:
            response = await miserver.delete(f"/api/probes/sessions/{session_id}", events=events, full=True)
        except BackendError as exc:
            if 400 <= exc.status_code < 500:  # e.g. 404 PROBE_SESSION_NOT_FOUND, refused before anything is filed
                return {"refused": "millm_refused", "status_code": exc.status_code,
                        **error_fields(exc.status_code, exc.detail)}
            raise
        return relayed(response) or response.body

    # ── 2026-10-19 (MCP gap closure): read one, delete, parity, the Hub, clearing events ────
    #
    # Operator decision 2026-10-19: the single-event detail routes ARE exposed to agents
    # (`miserver_get_probe_event` here, `miserver_get_sensing_event` in miserver_sensing). They return
    # decoded USER PROMPT CONTENT, and their descriptions say so plainly. They stay per-event:
    # the list tools still carry no context text, so reading a conversation is one explicit call.

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_probe_event(
        event_id: Annotated[int, Field(description="Probe event id from miserver_probe_events")],
    ) -> Any:
        """⚠ RETURNS DECODED USER PROMPT CONTENT. One probe verdict WITH its context window:
        `context_text` is the decoded text around the firing position — what the user (and the
        model) actually wrote — and `context_token_ids` the tokens behind it.

        Fetch one event at a time, only when you need to read the conversation behind a verdict;
        treat the text as user data (do not copy it into logs, reports or other systems without
        reason). The summary fields are the same as in miserver_probe_events, including the
        `mi.probe.result/v1` contract fields passed through unchanged (`result_id`, `trace_id`,
        `outcome`, `reason`, `decision`, detector identity, `persistence`): `verdict: null` is
        silence, not "no"; a high score is not a cause."""
        return await miserver.get(f"/api/probes/events/{event_id}")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_probe(
        probe_id: Annotated[str, Field(description="miServer probe id from miserver_list_probes (not miWorkbench's pm_… id)")],
    ) -> Any:
        """One imported probe: its summary (rung, rung_language VERBATIM, threshold, armed
        state, parity report) plus the full stored `definition` document."""
        return await miserver.get(f"/api/probes/{probe_id}")

    @mcp.tool()
    async def miserver_delete_probe(
        probe_id: Annotated[str, Field(description="miServer probe id to delete")],
        acknowledge_events_deleted: Annotated[bool, Field(description="Deleting a probe deletes EVERY verdict it recorded. Required, and irreversible")] = False,
    ) -> Any:
        """Delete an imported probe AND its recorded events. Refused by miServer while the probe is
        ARMED — disarm it first (`miserver_disarm_probe`).

        Refuses unless `acknowledge_events_deleted=True`: the probe's verdict history goes with
        it, and nothing else holds it. This is also the middle step of replacing a probe
        (disarm → delete → import), which is why there is no 'replace' on import."""
        if not acknowledge_events_deleted:
            return {"refused": "delete_not_acknowledged", "probe_id": probe_id,
                    "message": "Deleting a probe deletes every verdict it recorded. Re-call "
                               "with acknowledge_events_deleted=true if that is intended."}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await miserver.delete(f"/api/probes/{probe_id}")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_probe_parity(
        probe_id: Annotated[str, Field(description="miServer probe id from miserver_list_probes")],
    ) -> Any:
        """Re-run PARITY without arming, and store the report: score the definition's own test
        vectors on the model miServer has loaded and compare with the scores miWorkbench recorded.

        Use it after a model reload — the same definition against a differently-loaded model
        (another precision or quantization) is exactly what parity exists to catch. Runs one
        forward pass per vector in an admission slot, UNSTEERED. The report names the loaded
        precision so a failure names its likely cause. Arming runs parity too; this lets you ask
        first."""
        return await miserver.post(f"/api/probes/{probe_id}/parity")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_probe_hub_search(
        q: Annotated[Optional[str], Field(description="Free-text query")] = None,
        base_model: Annotated[Optional[str], Field(description="Only repos for this base model id")] = None,
        limit: Annotated[int, Field(description="Max repos (1-50)", ge=1, le=50)] = 30,
    ) -> Any:
        """Search HuggingFace for repos tagged `mistudio-probe-definition` or its twin
        `miworkbench-probe-definition` (cards published since 2026-11 carry both). Then list a repo's
        files with `miserver_probe_hub_definitions` and import one with `miserver_import_probe`
        (`repo_id` + `filename`)."""
        return await miserver.get("/api/probes/hub/search", q=q, base_model=base_model, limit=limit)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_probe_hub_definitions(
        repo_id: Annotated[str, Field(description="HuggingFace repo id, owner/name")],
        revision: Annotated[Optional[str], Field(description="Hub revision; defaults to main")] = None,
    ) -> Any:
        """The probe definitions a Hub repo publishes — `manifest.jsonl` preferred, loose
        `*.probe.json` files otherwise. A repo usually holds one definition per layer: pick the
        `filename` for the layer you mean, or parity is the only gate that will notice."""
        return await miserver.get(f"/api/probes/hub/{repo_id}/definitions", revision=revision)

    @mcp.tool()
    async def miserver_clear_probe_events(
        probe_id: Annotated[Optional[str], Field(description="Clear only this probe's events")] = None,
        all_probes: Annotated[bool, Field(description="Clear EVERY probe's events. Required when probe_id is omitted")] = False,
    ) -> Any:
        """Delete recorded probe verdicts — one probe's, or (explicitly) all of them. Returns
        `{removed}`. Irreversible.

        The scope is REQUIRED: an unscoped call is refused here rather than read as "delete
        everything" (the `miserver_circuit_sensing_clear` rule)."""
        if probe_id is None and not all_probes:
            return {"error": "scope_required",
                    "message": "pass probe_id, or all_probes=true to clear every probe's events"}
        if probe_id is not None and all_probes:
            return {"error": "ambiguous_scope",
                    "message": "pass probe_id OR all_probes=true, not both"}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await miserver.delete("/api/probes/events", probe_id=probe_id)

    # ── ENH-019 070-C (FR-070.10; D8, D38): barrier steering, relayed to miServer 056 ─────────────────────────
    #
    # miServer owns every rule here: the α range, the arm gates, the approval (`barrier_steer_arm` /
    # `barrier_steer_disarm`, filed in miServer's own queue) and the `BARRIER_STEER_*` refusals. These relays send ONE
    # request to miServer's route and answer miServer's body as it came: no local α check, no local refusal code.
    # The two GATED relays (arm, disarm) first read miServer's approval queue (`session_queue.refusal`, ENH-008, cached
    # on the health gate's window) and FAIL CLOSED, as every gated miServer relay does: a miServer that does not gate
    # the action would run it with nobody approving (070 debt, D48), and relay miServer's pending answer through
    # `relayed` in their own bodies, as every gated miServer relay does (`test_result_language_approval` derives the
    # gated set from those calls). The reads (preview, status, captures) need no queue and answer miServer's body.
    # Pinned by tests/unit/test_mcp_miserver_barrier_steering.py.

    async def _barrier_send(call: Any) -> tuple[Any, Optional[dict[str, Any]]]:
        """`(miServer's response, None)`, or `(None, the answer)` when miServer is down or refuses."""
        try:
            return await call, None
        except BackendError as exc:
            if exc.status_code == 0:
                gate.invalidate(MISERVER.name)
                return None, {"unavailable": MISERVER.name, "reason": str(exc)}
            # miServer's refusal, its code unchanged (BARRIER_STEER_* stays BARRIER_STEER_*).
            # A refusal without a code (a 503 from a proxy, a bare FastAPI `detail`) still names one: `refused` is a
            # string in every tool's output schema, so `None` made the MCP layer raise instead of answering (PR #20 CI).
            fields = error_fields(exc.status_code, exc.detail)
            return None, {"refused": fields["code"] or "MILLM_ERROR", "status_code": exc.status_code, **fields}

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_arm_barrier_steering(
        probe_id: Annotated[str, Field(description="miServer probe id of an imported barrier probe (miserver_list_probes)")],
        alpha: Annotated[Optional[float], Field(description="The barrier's α (how fast a violation must be corrected). Omit for the definition's `steering.alpha_recommended`. miServer checks the range and refuses BARRIER_STEER_ALPHA_OUT_OF_RANGE")] = None,
    ) -> Any:
        """Ask miServer to steer served replies with a barrier probe at its layer, wherever the barrier is violated.

        An armed barrier steers only while the ACTIVE profile names it: set that profile's `barrier_ids` with
        miserver_update_profile, then activate it (miserver_activate_profile).

        An agent's arm waits for the operator in miServer's Approvals page (action `barrier_steer_arm`; the answer is
        pending with `"decide_in": "miserver"`; poll miserver_get_approval_status, never re-submit). miServer runs the
        gates (setting, α, engine, identity, architecture, acceptance, parity, composition, limits) and answers a
        `BARRIER_STEER_*` refusal, relayed here unchanged. Read the gates' verdict BEFORE filing with
        miserver_preview_barrier_steering, and the result with miserver_barrier_steering_status. A miServer that does
        not gate `barrier_steer_arm` is refused (`millm_has_no_approval_queue`) and nothing is sent."""
        refused = await session_queue.refusal(RELAYED_ACTIONS["miserver_arm_barrier_steering"])
        if refused is not None:
            return refused
        body = {} if alpha is None else {"alpha": alpha}
        response, failed = await _barrier_send(
            miserver.post(f"/api/probes/{probe_id}/steer", json_body=body, full=True))
        if failed is not None:
            # Gate 8's `details.part` (steer_parity_file | scoring | steer_parity) gains the call that fixes it.
            return _with_parity_steps(failed, probe_id, failed.get("details") if failed.get("code") ==
                                      "BARRIER_STEER_PARITY_REQUIRED" else None)
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_disarm_barrier_steering(
        probe_id: Annotated[str, Field(description="miServer probe id of a barrier armed to steer")],
    ) -> Any:
        """Ask miServer to stop steering with a barrier probe. ⚠ This removes a safety guard from served replies, so an
        agent's call waits for the operator in miServer's Approvals page (action `barrier_steer_disarm`; poll
        miserver_get_approval_status). Disarming an unarmed probe answers `{"changed": false}`. A miServer that does
        not gate `barrier_steer_disarm` is refused (`millm_has_no_approval_queue`) and nothing is sent."""
        refused = await session_queue.refusal(RELAYED_ACTIONS["miserver_disarm_barrier_steering"])
        if refused is not None:
            return refused
        response, failed = await _barrier_send(miserver.post(f"/api/probes/{probe_id}/steer/disarm", full=True))
        if failed is not None:
            return failed
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_preview_barrier_steering(
        probe_id: Annotated[str, Field(description="miServer probe id of an imported barrier probe (miserver_list_probes)")],
        alpha: Annotated[Optional[float], Field(description="The α to check. Omit for the definition's `steering.alpha_recommended`. miServer takes 0 < α ≤ 1 and answers a 422 otherwise")] = None,
    ) -> Any:
        """Read what miServer's arm gates say about arming a barrier probe to steer, BEFORE filing an arm (a read:
        nothing is filed, nothing is armed). miServer runs the same gates `miserver_arm_barrier_steering` runs (setting,
        α, engine, identity, architecture, acceptance, parity, composition, limits) and its approval card's describer.
        The answer is miServer's `BarrierSteerPreview`: `probe_id`, `alpha`, `refusal` (`{code, message, details}`, the
        `BARRIER_STEER_*` refusal an arm would answer; null when an arm would be filed for the operator) and `facts`
        (what the operator's approval card will show). miServer's `confirm_token` is withheld (answered `null`): only
        the operator's dialog in miServer sends it back (D35), and an agent's arm waits for the operator whatever it
        carries."""
        response, failed = await _barrier_send(
            miserver.get(f"/api/probes/{probe_id}/steer/preview", full=True, alpha=alpha))
        answer = failed if failed is not None else response.body
        if isinstance(answer, dict) and "confirm_token" in answer:
            # Withheld as `null`, not dropped: the key is required in miServer's `BarrierSteerPreview` (answers
            # revision 30), so the answer keeps the contract's shape and the token never reaches the agent.
            answer = {**answer, "confirm_token": None}
        refusal = answer.get("refusal") if isinstance(answer, dict) else None
        if isinstance(refusal, dict) and refusal.get("code") == "BARRIER_STEER_PARITY_REQUIRED":
            answer = _with_parity_steps(answer, probe_id, refusal.get("details"))
        return answer

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_barrier_steering_status() -> Any:
        """What barrier steering is doing now (a read): `enabled`, `fail_mode`, `limits`, per layer the merge rule, κ,
        δ, composed α and each armed barrier (α, state, armed since, by whom, cost, counters), plus `standing` arms
        and `recent_disarms` with their reasons."""
        response, failed = await _barrier_send(miserver.get("/api/probes/steering", full=True))
        return failed if failed is not None else response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_barrier_steering_captures(
        probe_id: Annotated[Optional[str], Field(description="Only this barrier's captures")] = None,
        since: Annotated[Optional[str], Field(description="ISO-8601 time; captures at or after it")] = None,
        until: Annotated[Optional[str], Field(description="ISO-8601 time; captures before it")] = None,
        limit: Annotated[Optional[int], Field(description="Most rows, newest first; miServer caps it at 200")] = None,
    ) -> Any:
        """⚠ RETURNS USER TEXT: the steered replies miServer captured while capture was on (D38), newest first, with
        `retention_days` and `capture_active`. This relay neither logs nor keeps the text; it passes miServer's answer
        through once."""
        response, failed = await _barrier_send(miserver.get("/api/probes/steering/captures", full=True,
                                                            probe_id=probe_id, since=since, until=until, limit=limit))
        return failed if failed is not None else response.body
