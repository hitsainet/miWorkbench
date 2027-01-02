"""
miServer runtime tools (category: miserver_runtime) — Feature 9, Unified MCP.

Status/profile control against a deployed miServer, and (miServer contract v1.34, train W-6, operator decision
UI-MCP-PARITY) the operator's SAE and profile controls: list, attach and detach SAEs, edit and delete profiles. All tools are health-gated:
when miServer is unreachable they return {"unavailable": MISERVER.name, "reason": …}
instead of raising (tools are never unregistered — contract §3).

`miserver_set_telemetry` (miServer MCP contract v1.23, ENH-006 D75–D78) writes telemetry keys only: miServer gates
an agent's telemetry write in its own approval queue (`telemetry_write`), so the tool refuses every other key BEFORE
sending anything. Since contract v1.35 (ENH-014 PW1, Q-A4 (a)) `miserver_set_environment` writes the other runtime
keys, acknowledged here (decision D14 class 3), and refuses the telemetry keys the same way; miServer refuses an
agent's write of its operator-only keys (Q-B4 (a)). The two key sets do not overlap.

ENH-014 PW1 also adds the admin UI's global steering, monitoring, SAE files, profile authoring, breaker reset and
token check as family tools (decision D17), and the acknowledgement on attach and detach (D14b).
"""

from typing import Annotated, Any, Literal, Optional, Union

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, Field

from ..client import BackendError
from ..context import ExternalContext
from ..health_gate import HealthGate, gated
from ..miserver_client import MiServerClient, error_fields
from .miserver_approvals import RELAYED_ACTIONS, ApprovalQueueCheck, relayed
from ..products import MISERVER
from ..result_language import next_step

#: Every key `miserver_set_telemetry` may name starts with this.
TELEMETRY_PREFIX = "TELEMETRY_"
#: miServer's environment-only telemetry settings (`runtime_settings.TELEMETRY_ENV_ONLY`, contract
#: v1.23): the receiver's headers, the client key and the certificate paths are secrets or files
#: that must be mounted into the pod, and OTEL_SDK_DISABLED is the SDK's kill switch. miServer answers
#: 422 SETTING_NOT_RUNTIME for them; refusing here says so without filing a request the operator
#: could only watch fail. Pinned equal to miServer's set by test_miserver_set_telemetry.py (cross-repo).
TELEMETRY_ENV_ONLY: frozenset[str] = frozenset({
    "TELEMETRY_HEADERS", "TELEMETRY_TLS_CLIENT_KEY_FILE", "TELEMETRY_TLS_CA_FILE",
    "TELEMETRY_TLS_CLIENT_CERT_FILE", "OTEL_SDK_DISABLED",
})

#: miServer's `runtime_settings.REASON_MAX_CHARS`: the longest `reason` `PUT /api/environment` accepts
#: (`EnvironmentSave.reason`, max_length). Pinned equal to miServer's by test_miserver_set_telemetry.py.
REASON_MAX_CHARS = 500


def telemetry_key_refusal(values: dict[str, Any], reset: list[str]) -> Optional[dict[str, Any]]:
    """`None` when every named key is a writable telemetry setting; otherwise the answer to return.

    Checked BEFORE the gate and before any request: a key outside `TELEMETRY_*` is not gated by
    miServer's `telemetry_write`, so sending it would change a setting with nobody approving it."""
    named = [*values, *reset]
    if not named:
        return {"refused": "nothing_to_change",
                "message": "Name at least one setting in `values` or `reset`. Nothing was sent."}
    for key in named:
        if key in TELEMETRY_ENV_ONLY:
            return {
                "refused": "setting_not_runtime", "key": key,
                "message": (f"{key} is set only in miServer's environment (a secret, a file mounted "
                            "into the pod, or the SDK's kill switch); it cannot be changed while "
                            "miServer runs. Nothing was sent."),
            }
        if not isinstance(key, str) or not key.startswith(TELEMETRY_PREFIX):
            return {
                "refused": "not_a_telemetry_setting", "key": key, "next": "miserver_set_environment",
                "message": (f"{key!r} is not a telemetry setting. miserver_set_telemetry changes only "
                            f"{TELEMETRY_PREFIX}* settings; change other miServer settings with "
                            "miserver_set_environment (ENH-014 PW1). Nothing was sent."),
            }
    return None


def reason_refusal(reason: Optional[str]) -> Optional[dict[str, Any]]:
    """`None` when `reason` fits miServer's limit; otherwise the answer to return, before any request.

    miServer's `EnvironmentSave.reason` is `max_length=REASON_MAX_CHARS` (the change-history column's
    width); a longer one is a 422 the operator never sees. F-3 (2026-10-29)."""
    if reason is not None and len(reason) > REASON_MAX_CHARS:
        return {"refused": "reason_too_long", "length": len(reason), "max": REASON_MAX_CHARS,
                "message": (f"`reason` is {len(reason)} characters; miServer keeps at most "
                            f"{REASON_MAX_CHARS}. Shorten it and call again. Nothing was sent.")}
    return None


#: miServer's SAE id column width (`miserver/api/schemas/common.SAE_ID_MAX_LENGTH`, since its train S-4).
SAE_ID_MAX_LENGTH = 100
#: miServer's `AttachSetRequest.saes` bounds (`max_length=16`).
ATTACH_SET_MAX = 16
#: The PATCH fields of miServer's `UpdateProfileRequest` (`miserver/api/schemas/profile.py`), in the route's own names.
PROFILE_PATCH_FIELDS = ("name", "description", "steering", "model_id", "sae_id", "layer", "barrier_ids")


class AttachItem(BaseModel):
    """One `(sae_id, layer)` of a multi-SAE attachment set (miServer `AttachSetItem`)."""

    sae_id: str = Field(min_length=1, max_length=SAE_ID_MAX_LENGTH, description="miServer SAE id (miserver_list_saes)")
    layer: int = Field(ge=0, description="Layer to hook it at")


def attach_refusal(sae_id: Optional[str], layer: Optional[int],
                   saes: Optional[list[AttachItem]]) -> Optional[dict[str, Any]]:
    """`None` when exactly one mode is named and complete; otherwise the argument error, before any request."""
    if (sae_id is not None) == (saes is not None):
        return {"error": "name exactly one of `sae_id` (with `layer`) or `saes` (the multi-SAE set). Nothing was sent."}
    if saes is not None:
        if layer is not None:
            return {"error": "`layer` goes inside each `saes` item, not beside it. Nothing was sent."}
        if not 1 <= len(saes) <= ATTACH_SET_MAX:
            return {"error": f"`saes` takes 1 to {ATTACH_SET_MAX} items. Nothing was sent."}
        return None
    if not str(sae_id).strip():
        return {"error": "`sae_id` is empty. Nothing was sent."}
    if layer is None:
        return {"error": "`layer` is required with `sae_id` (normally the SAE's `trained_layer`, from "
                         "miserver_list_saes). Nothing was sent."}
    return None


def profile_patch(fields: dict[str, Any]) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
    """(the PATCH body, None), or (None, the refusal): only the named fields, under miServer's own keys."""
    body = {k: fields[k] for k in PROFILE_PATCH_FIELDS if fields.get(k) is not None}
    if not body:
        return None, {"refused": "nothing_to_change",
                      "message": "Name at least one of " + ", ".join(PROFILE_PATCH_FIELDS) + ". Nothing was sent."}
    if "sae_id" in body and not str(body["sae_id"]).strip():
        return None, {"error": "`sae_id` is empty: miServer would store an empty SAE id. Nothing was sent."}
    return body, None


# ── ENH-014 PW1 (miServer contract v1.35; train PW1r): shared argument rules of the family tools ─────────────────

#: The acknowledgement a class-3 change takes (decision D14 class 3: a live-serving change or a recreatable delete is
#: acknowledged in the tool, PW1 Q-B1 (a)). Pinned name and default by test_miserver_parity_wave1_tools.py (FR-28).
LIVE_CHANGE_ACK = ("Required for a change to what miServer serves EVERY client (global steering, monitoring, the SAE "
                   "attachment, a model lock, a runtime setting). Refused without it; nothing is sent")
PERMANENT_ACK = "Deleting is permanent. Required; refused without it and nothing is sent"
#: miServer's steering bound (`SteeringRequest.value`, `SteeringBatchRequest`): [-200, 200].
STEERING_MIN, STEERING_MAX = -200.0, 200.0
#: miServer's `SteeringBatchRequest` cap (`_MAX_BATCH_FEATURES`).
STEERING_BATCH_MAX = 1000
#: A feature index as an MCP argument key (JSON object keys are strings): digits only.
FEATURE_KEY = r"^[0-9]+$"
#: miServer's HuggingFace repository id pattern (`DownloadSAERequest.repository_id`, `PreviewSAERequest`).
HF_REPO_PATTERN = r"^[\w-]+/[\w.-]+$"

FeatureKey = Annotated[str, Field(pattern=FEATURE_KEY)]
SteeringValue = Annotated[float, Field(ge=STEERING_MIN, le=STEERING_MAX)]


def live_change_refusal(acknowledged: bool, tool: str, what: str, *, code: str = "live_change_not_acknowledged",
                        argument: str = "acknowledge_live_change") -> Optional[dict[str, Any]]:
    """`None` when acknowledged; otherwise the refusal (D14 class 3: refused in the tool, nothing sent)."""
    if acknowledged:
        return None
    return {"refused": code, "tool": tool,
            "message": f"{what}. Re-call with {argument}=true if that is intended. Nothing was sent."}


def family_refusal(tool: str, action: str, rules: dict[str, tuple[frozenset[str], frozenset[str]]],
                   named: dict[str, Any]) -> Optional[dict[str, Any]]:
    """`None` when `named` (the arguments other than `action` that are not None) fits the action's rule; otherwise
    the argument error, naming the argument and what the action accepts (FPRD §7, honesty). `rules[action]` is
    (the arguments it needs, the arguments it accepts)."""
    needs, accepts = rules[action]
    given = {k for k, v in named.items() if v is not None}
    for name in sorted(needs - given):
        return {"error": f"{tool} action `{action}` needs `{name}`. Nothing was sent.", "action": action,
                "missing": name, "accepts": sorted(accepts)}
    for name in sorted(given - accepts):
        return {"error": f"{tool} action `{action}` does not take `{name}`. Nothing was sent.", "action": action,
                "unexpected": name, "accepts": sorted(accepts)}
    return None


def miserver_refusal(exc: BackendError) -> Optional[dict[str, Any]]:
    """A miServer 4xx as `{"refused": "millm_refused", "status_code", "code", "message", "details"}` (the
    `miserver_set_telemetry` shape), or `None` for anything else (raised on)."""
    if 400 <= exc.status_code < 500:
        return {"refused": "millm_refused", "status_code": exc.status_code, **error_fields(exc.status_code, exc.detail)}
    return None


def environment_key_refusal(values: dict[str, Any], reset: list[str]) -> Optional[dict[str, Any]]:
    """`miserver_set_environment`'s key check, before anything is sent: something named, and no telemetry key (those
    wait for the operator through miserver_set_telemetry; a save mixing both would make the whole save wait)."""
    named = [*values, *reset]
    if not named:
        return {"refused": "nothing_to_change",
                "message": "Name at least one setting in `values` or `reset`. Nothing was sent."}
    for key in named:
        if isinstance(key, str) and (key.startswith(TELEMETRY_PREFIX) or key in TELEMETRY_ENV_ONLY):
            return {"refused": "telemetry_setting", "key": key, "next": "miserver_set_telemetry",
                    "message": (f"{key} is a telemetry setting: ask for it with miserver_set_telemetry, which waits "
                                "for the operator in miServer's Approvals page. Nothing was sent.")}
    return None


#: `miserver_steering`: action → (the arguments it needs, the arguments it accepts) (FPRD FR-7).
STEERING_RULES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "get": (frozenset(), frozenset()),
    "set": (frozenset({"features"}), frozenset({"features"})),
    "remove": (frozenset({"feature_idx"}), frozenset({"feature_idx"})),
    "clear": (frozenset(), frozenset()),
    "enable": (frozenset(), frozenset()),
    "disable": (frozenset(), frozenset()),
}
#: `miserver_monitoring` (FR-8); `configure` needs at least one of its three (checked after).
MONITORING_CONFIGURE_FIELDS = ("top_k", "features", "history_size")
MONITORING_RULES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "get": (frozenset(), frozenset()),
    "configure": (frozenset(), frozenset(MONITORING_CONFIGURE_FIELDS)),
    "enable": (frozenset(), frozenset()),
    "disable": (frozenset(), frozenset()),
    "clear_history": (frozenset(), frozenset()),
    "reset_statistics": (frozenset(), frozenset()),
    "top_features": (frozenset(), frozenset({"k", "metric"})),
}
#: The monitoring actions that change what is served (class 3: `acknowledge_live_change`) and those that drop records
#: (class 3, PW1 Q-B3 (a): `acknowledge_permanent`; the names miServer's PW1-S FTDD BC-3 records).
MONITORING_LIVE = frozenset({"configure", "enable", "disable"})
MONITORING_DROPS = frozenset({"clear_history", "reset_statistics"})
#: `miserver_sae` (FR-5). No action takes a token (Q-B6 (a)).
SAE_RULES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "download": (frozenset({"repository_id"}), frozenset({"repository_id", "revision", "file_path"})),
    "preview": (frozenset({"repository_id"}), frozenset({"repository_id", "revision"})),
    "cancel_download": (frozenset({"sae_id"}), frozenset({"sae_id"})),
    "delete": (frozenset({"sae_id"}), frozenset({"sae_id"})),
}
#: `miserver_profile` (FR-1).
PROFILE_CREATE_FIELDS = ("name", "description", "steering", "model_id", "sae_id", "layer")
PROFILE_RULES: dict[str, tuple[frozenset[str], frozenset[str]]] = {
    "create": (frozenset({"name"}), frozenset(PROFILE_CREATE_FIELDS)),
    "save_current": (frozenset({"name"}), frozenset({"name", "description"})),
    "import": (frozenset({"document"}), frozenset({"document"})),
    "export": (frozenset({"profile_id"}), frozenset({"profile_id"})),
}
#: miServer's refusals on the flat profile routes that mean "use the cluster tool" → that tool.
CLUSTER_REDIRECTS = {"IS_CLUSTER_DOCUMENT": ("is_cluster_document", "miserver_import_cluster"),
                     "IS_CLUSTER": ("is_cluster", "miserver_export_cluster")}


def cluster_redirect(exc: BackendError) -> Optional[dict[str, Any]]:
    """miServer's `IS_CLUSTER_DOCUMENT` / `IS_CLUSTER` as a refusal naming the cluster tool, or `None`."""
    detail = exc.detail if isinstance(exc.detail, dict) else {}
    hit = CLUSTER_REDIRECTS.get(str(detail.get("code")))
    if hit is None:
        return None
    code, tool = hit
    message = str(detail.get("message") or f"miServer refused: {detail.get('code')}")
    return {"refused": code, "next": tool, "message": message + " Nothing was imported or exported.",
            "next_steps": [next_step(tool, {}, message)]}


def register(
    mcp: MCPServer, miserver: MiServerClient, gate: HealthGate, ctx: ExternalContext
) -> None:
    #: ENH-008: the fail-closed check that this miServer gates `telemetry_write` in its own queue.
    queue = ApprovalQueueCheck(miserver, gate)

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_status() -> Any:
        """miServer runtime status in one call: loaded model, attached SAE,
        inference backend, circuit breakers, and the ACTIVE steering profile
        (id/name/source_kind/intensity/sensing_enabled) or null.

        Two more blocks to read before acting on the resident model:

        * `lease` — the live lease on the resident model (holder, reason, expiry), or null.
          A held lease means another client's load will be REFUSED; the lease ID itself is
          never shown here (only its holder has it).
        * `weights` — weight state and attachment (miServer Feature 31): `weights_state`,
          `barrier`, `attached`, `attachment_state` (`active` | `stale`). While a trainer
          (miForge) holds the weights or the barrier is up, the served model is being changed
          underneath; `error` replaces the facts when they could not be read — it is not
          "nothing attached".
        * `telemetry` — miServer's OpenTelemetry export (Feature 038), when that miServer reports it:
          `enabled`, the non-secret `config`, and per signal (`traces`, `metrics`, `logs`) its
          `state`, `exported` / `failed` / `dropped` counters and `last_success_at`. Confirm an
          export by reading `signals.logs.exported` before and after a request. Absent on a
          miServer without it; `{"error": …}` means it could not be read, not "disabled".
        * `jlens` — miServer's J-Lens block (contract v1.37), passed through from `GET /api/jlens/status`:
          `served_identity`, `weights_may_change`, and per lens its gate, overrides, mount, placement per card and the
          stale rule read now. Absent on a miServer without the route (`404`); `{"error": …}` means it could not be
          read, not "no lenses"."""
        status = await miserver.get("/api/health/detailed")
        try:
            jlens = await miserver.get("/api/jlens/status")
        except BackendError as exc:
            if exc.status_code == 404:
                return status
            jlens = {"error": str(exc)}
        if isinstance(status, dict):
            return {**status, "jlens": jlens}
        return status

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_profiles() -> Any:
        """List miServer steering profiles (manual rows and imported clusters —
        source_kind discriminates)."""
        return await miserver.get("/api/profiles")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_activate_profile(profile_id: Annotated[str, Field(description="Cluster-profile id from list_cluster_profiles")],
                                     apply_steering: Annotated[bool, Field(description="Apply the profile's steering immediately on activation")] = True) -> Any:
        """Activate a miServer profile by id — replaces the live steering.
        Cluster rows enforce the declared-feature-space gate server-side
        (a mismatched SAE refuses with a clear reason)."""
        # The route declares a required request body (009 R1: a body-less
        # POST 422s with 'Field required').
        return await miserver.post(f"/api/profiles/{profile_id}/activate",
                                json_body={"apply_steering": bool(apply_steering)})

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_deactivate_profile(profile_id: Annotated[str, Field(description="Cluster-profile id from list_cluster_profiles")]) -> Any:
        """Deactivate a miServer profile (clears live steering when it is the
        active one)."""
        return await miserver.post(f"/api/profiles/{profile_id}/deactivate")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_set_intensity(intensity: Annotated[float, Field(description="Global steering dial. Bounded by the artifact's AUTHORED intensity_range (server-enforced), not a fixed 0-2")],
                                  reapply: Annotated[Optional[bool], Field(description="Re-apply the steering hooks after setting intensity. Omit to keep the default (true)")] = None,
                                  cluster_id: Annotated[Optional[str], Field(description="Set THIS cluster's stored dial instead of the active one's (miserver_list_clusters); it need not be active", min_length=1)] = None) -> Any:
        """Set the ACTIVE cluster's persistent intensity dial (lambda). The
        authored intensity_range is enforced server-side; dialing to 0 is
        always allowed. Affects all traffic (global dial) — per-request
        dialing uses the OpenAI-side steering_intensity field instead.

        With `cluster_id` (miServer contract v1.35, ENH-014 PW1 FR-4) it sets that cluster's stored dial
        (`PUT /api/clusters/{cluster_id}/intensity`), active or not; an active one is re-applied when
        `reapply` is true, as on the admin UI's cluster card."""
        # None means "use the default" (True) — bool(None) inverted it
        # for agents that populate optional fields with null (009 R1).
        body = {"intensity": intensity, "reapply": reapply is not False}
        if cluster_id is not None:
            return await miserver.put(f"/api/clusters/{cluster_id}/intensity", json_body=body)
        return await miserver.put("/api/clusters/active/intensity", json_body=body)

    # ENH-003 D5 (closed 2026-10-21): every MCP surface gets a READ of its app's runtime settings.
    # miServer hosts no MCP server, so its read lives here. Writes: telemetry settings since miServer contract v1.23
    # (ENH-006 D75-D78), through miserver_set_telemetry, which miServer holds for the operator's approval; the other
    # runtime settings since v1.35 (ENH-014 PW1), through miserver_set_environment below.
    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_environment() -> Any:
        """miServer's runtime settings and where each value comes from (miServer Feature 35): the value
        in force, the environment's value, `source` (env | override), the group, when a change
        takes effect, and the last change. Secrets appear only as set / not set. Read-only. A
        telemetry setting (`TELEMETRY_*`) is asked for with miserver_set_telemetry, which waits for the
        operator in miServer's Approvals page; the other runtime settings are changed with
        miserver_set_environment (acknowledged; miServer refuses an agent's write of its operator-only
        keys)."""
        return await miserver.get("/api/environment")

    @mcp.tool()
    async def miserver_set_telemetry(
        values: Annotated[dict[str, Any], Field(description="Telemetry settings to change: TELEMETRY_* key -> new value (read the keys, types and limits with miserver_get_environment)")],
        reset: Annotated[list[str], Field(description="Telemetry settings (TELEMETRY_* keys) to return to the value miServer's environment sets")] = [],  # noqa: B006
        reason: Annotated[Optional[str], Field(description=f"Why; shown to the operator and kept in miServer's change history (at most {REASON_MAX_CHARS} characters)")] = None,
    ) -> Any:
        """Ask to change miServer's telemetry settings: whether each OpenTelemetry signal is exported,
        where to (the receiver endpoint), sampling, queue and timing. All in one save.

        **This waits for the operator.** The call files the change in **miServer's** Approvals page
        and returns miServer's pending answer plus `"decide_in": "miserver"`; nothing changes yet. When
        the operator approves, miServer applies exactly this change once, by itself, and restarts its
        export. Poll `miserver_get_approval_status(approval_id)`; never call this again to "use" an
        approval. The operator can also change these settings directly on miServer's Settings page.

        Only `TELEMETRY_*` settings: any other key is refused here (`not_a_telemetry_setting`, naming
        miserver_set_environment, which changes the others) and nothing is sent. Five stay
        set only in miServer's environment and are refused too: TELEMETRY_HEADERS,
        TELEMETRY_TLS_CLIENT_KEY_FILE, TELEMETRY_TLS_CA_FILE, TELEMETRY_TLS_CLIENT_CERT_FILE and
        OTEL_SDK_DISABLED. An endpoint carrying a user name, password or query is refused by miServer
        (credentials belong in TELEMETRY_HEADERS); miServer's refusals come back as
        `{"refused": "millm_refused", "status_code", "code", "message", "details"}`, whatever shape
        miServer answered in (message always set). A `reason` over 500 characters is refused here
        (`reason_too_long`) and nothing is sent. A miServer without its own approval queue is
        refused (`millm_has_no_approval_queue`) and nothing is sent."""
        refused = telemetry_key_refusal(values, reset) or reason_refusal(reason)
        if refused is not None:
            return refused
        ok, why = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": why}
        refused = await queue.refusal(RELAYED_ACTIONS["miserver_set_telemetry"])
        if refused is not None:
            return refused
        body = {"values": dict(values), "reset": list(reset), "reason": reason}
        try:
            response = await miserver.put("/api/environment", json_body=body, full=True)
        except BackendError as exc:
            if exc.status_code == 0:
                gate.invalidate(MISERVER.name)
                return {"unavailable": MISERVER.name, "reason": str(exc)}
            if 400 <= exc.status_code < 500:
                # F-3 (2026-10-29): every refusal shape — envelope, FastAPI `detail`, plain text.
                return {"refused": "millm_refused", "status_code": exc.status_code,
                        **error_fields(exc.status_code, exc.detail)}
            raise
        return relayed(response) or response.body

    # ── v1.34 (train W-6, operator decision UI-MCP-PARITY): the operator's SAE and profile controls ──────────────
    # None of these routes is gated by miServer's approval queue (miServer contract v1.34 §4), so each answers the
    # route's own answer at once. The two deletes need an explicit acknowledgement, as miserver_delete_probe does.

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_saes() -> Any:
        """The SAEs miServer holds (`{saes, total, attachment}`): each one's miServer id, repository, `d_in`, `d_sae`,
        `trained_layer` and `status` (`cached`, `attached`, …). These ids are miServer's own, NOT miWorkbench's
        `sae_…` ids: use them with miserver_attach_sae, miserver_detach_sae and miserver_update_profile."""
        return await miserver.get("/api/saes")

    @mcp.tool()
    async def miserver_attach_sae(
        sae_id: Annotated[Optional[str], Field(description="miServer SAE id (miserver_list_saes) to attach alone; give `layer` with it")] = None,
        layer: Annotated[Optional[int], Field(description="Layer to hook it at, normally its `trained_layer`", ge=0)] = None,
        saes: Annotated[Optional[list[AttachItem]], Field(description="Instead: the multi-SAE set [{sae_id, layer}] (1-16) circuits serve through")] = None,
        acknowledge_live_change: Annotated[bool, Field(description=LIVE_CHANGE_ACK)] = False,
    ) -> Any:
        """Attach an SAE to the model miServer has loaded: it loads the SAE into the model's memory and hooks it at
        `layer`. ⚠ This changes what EVERY client is served (steering and monitoring run through attached SAEs), so
        it is refused here unless `acknowledge_live_change=true` (decision D14b, miServer contract v1.35); nothing is
        sent.

        Name `sae_id` and `layer` (`POST /api/saes/{sae_id}/attach`), or `saes` for a multi-SAE set
        (`POST /api/saes/attach-set`, idempotent per (sae_id, layer)). Refusals are miServer's: `SAE_NOT_FOUND`,
        `MODEL_NOT_LOADED`, `SAE_ALREADY_ATTACHED`, `SAE_INCOMPATIBLE` (its size does not match the model),
        `INSUFFICIENT_MEMORY`. Not an approval: miServer runs it at once."""
        refused = attach_refusal(sae_id, layer, saes) or live_change_refusal(
            acknowledge_live_change, "miserver_attach_sae", "Attaching an SAE changes what every client is served")
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        if saes is not None:
            return await miserver.post("/api/saes/attach-set",
                                       json_body={"saes": [item.model_dump() for item in saes]})
        return await miserver.post(f"/api/saes/{sae_id}/attach", json_body={"layer": layer})

    @mcp.tool()
    async def miserver_detach_sae(
        sae_id: Annotated[str, Field(description="miServer SAE id (miserver_list_saes, or `sae_ids` in miserver_status)")],
        acknowledge_live_change: Annotated[bool, Field(description=LIVE_CHANGE_ACK)] = False,
    ) -> Any:
        """Detach an SAE from the loaded model and free its memory. ⚠ First it DEACTIVATES every active circuit and
        the active profile or cluster that steered through it; the answer names them (`deactivated_circuits`,
        `deactivated_profiles`). Refused `SAE_NOT_ATTACHED` when it is not attached. It changes what every client is
        served, so it is refused here unless `acknowledge_live_change=true` (decision D14b); nothing is sent."""
        refused = live_change_refusal(acknowledge_live_change, "miserver_detach_sae",
                                      "Detaching an SAE deactivates what steers through it, for every client")
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await miserver.post(f"/api/saes/{sae_id}/detach")

    @mcp.tool()
    async def miserver_update_profile(
        profile_id: Annotated[str, Field(description="miServer profile or cluster id (miserver_list_profiles, miserver_list_clusters)")],
        name: Annotated[Optional[str], Field(description="New name (1-100 characters, unique)")] = None,
        description: Annotated[Optional[str], Field(description="New description (up to 500 characters)")] = None,
        steering: Annotated[Optional[dict[str, float]], Field(description="New steering map, feature index -> value; REPLACES the map. Refused by miServer for a cluster")] = None,
        model_id: Annotated[Optional[str], Field(description="Model identifier the profile was made for")] = None,
        sae_id: Annotated[Optional[str], Field(description="miServer SAE id to bind the profile or cluster to (miserver_list_saes)")] = None,
        layer: Annotated[Optional[int], Field(description="Layer of that SAE; name it with `sae_id` when the SAEs sit at different layers", ge=0)] = None,
        barrier_ids: Annotated[Optional[list[Annotated[str, Field(min_length=1, max_length=64)]]], Field(description="miServer probe ids of the steering barriers in scope while this profile is active; REPLACES the list, [] clears it", max_length=256)] = None,
    ) -> Any:
        """Edit a miServer profile or imported cluster (clusters are profiles): only the fields you name are sent
        (`PATCH /api/profiles/{profile_id}`), and the answer is the updated profile. Live steering does not change
        until the next activation, except `barrier_ids`, which takes effect at once on the active profile.

        An armed steering barrier (miserver_arm_barrier_steering) steers only while the ACTIVE profile's
        `barrier_ids` names it; armed and unnamed, it steers nothing.

        ⚠ Re-pointing a CLUSTER at another SAE (`sae_id`, with `layer` when it differs): its next activation is
        judged against the weights hash its DEFINITION records (miServer decision LATE-BIND-SWAP-READING). Another
        SAE whose known hash differs is refused at activation with `VALIDATION_ERROR` naming
        `declared_weights_sha256`, `attached_weights_sha256`, `attached_sae_id` and `import_sae_id` (`null` when the
        row was bound by an edit); a matching hash serves; an unknown hash is not compared. A `sae_id`/`layer` with
        no such SAE attached is refused at activation `SAE_NOT_ATTACHED`. A cluster's `steering` is refused (use
        miserver_set_intensity or a re-import). Not an approval: miServer applies the edit at once."""
        body, refused = profile_patch({"name": name, "description": description, "steering": steering,
                                       "model_id": model_id, "sae_id": sae_id, "layer": layer,
                                       "barrier_ids": barrier_ids})
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await miserver.patch(f"/api/profiles/{profile_id}", json_body=body)

    @mcp.tool()
    async def miserver_delete_profile(
        profile_id: Annotated[str, Field(description="miServer profile id (miserver_list_profiles); a cluster's id works too")],
        acknowledge_permanent: Annotated[bool, Field(description="Deleting is permanent. Required")] = False,
    ) -> Any:
        """Delete a miServer profile permanently (any profile, an imported cluster too: prefer
        miserver_delete_cluster for a cluster). An ACTIVE profile is deactivated and its live steering cleared
        first (`was_active` in the answer). Refused here unless `acknowledge_permanent=true`; nothing is sent."""
        if not acknowledge_permanent:
            return {"refused": "delete_not_acknowledged", "profile_id": profile_id,
                    "message": "Deleting a profile is permanent and clears its live steering if it is active. "
                               "Re-call with acknowledge_permanent=true if that is intended. Nothing was sent."}
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        return await miserver.delete(f"/api/profiles/{profile_id}")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_environment_history(
        limit: Annotated[int, Field(description="Newest changes first, at most this many", ge=1, le=500)] = 50,
    ) -> Any:
        """The history of operator changes to miServer's runtime settings, newest first: key, old
        and new value, who, why and when. Read-only."""
        return await miserver.get("/api/environment/history", limit=limit)

    # ── ENH-018 057-D (FR-057.47; miServer 049 FR-049.25, .26): the served math and what to re-run after it changed ──
    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_get_serving_math() -> Any:
        """The math miServer serves now (`GET /api/serving-math`): `fix_version` (e.g. `049.1`), the served
        `conventions` by miWorkbench 057's registered names, each threshold with its value and source, and each served
        (architecture, activation) SAE encode rule. Read-only, CPU only, no approval. What to re-run after the fix is
        miserver_list_rerun_items."""
        return await miserver.get("/api/serving-math")

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_list_rerun_items() -> Any:
        """What was computed before miServer's serving-math fix and should be re-run (`GET /api/serving-math/rerun`):
        per stored kind its count, up to 200 ids (`truncated` when more) and where to re-run it (`next: {ui, tool}`);
        the SAEs that now refuse with their reason; and the clusters and circuits whose served values change
        (`served_differently`) or now refuse (`now_refused`). Read-only, CPU only, no approval."""
        return await miserver.get("/api/serving-math/rerun")

    # ── ENH-020 057 (miServer FR-057.30, contract v1.60): what coding agents asked of miServer's agent endpoints ──
    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_agent_endpoints_status() -> Any:
        """What coding agents asked of miServer since it started (`GET /api/agent-endpoints/status`). Names and counts
        only, never text. Read-only, no approval.

        Per endpoint its requests and errors by code; `mismatches`, the tool calls whose arguments did not fit their
        own schema (tool, schema rule, count); `prompt_tokens` `{total, read, reused}`, where `read` and `reused` are
        null when nothing was measured, never 0; and `model_names`, the extra names that mean the loaded model. The
        counts start again at each restart (`since`). The names are the setting `AGENT_MODEL_NAMES`: an agent's change
        with miserver_set_environment waits for the operator."""
        return await miserver.get("/api/agent-endpoints/status")


    # ── ENH-014 PW1 (miServer contract v1.35; train PW1r): what the operator does in miServer's admin UI, as tools ─────
    # Family tools (decision D17): one tool per resource with an `action`. The gate classes are D14's (FPRD §3.11):
    # a live-serving change or a recreatable delete is acknowledged HERE (class 3, PW1 Q-B1 (a)); nothing here waits
    # for an approval. Order in each: argument errors, the acknowledgement, the health gate, the ONE call.

    @mcp.tool()
    async def miserver_steering(
        action: Annotated[Literal["get", "set", "remove", "clear", "enable", "disable"], Field(description="get (read), set (features), remove (feature_idx), clear (every value), enable, disable")],
        features: Annotated[Optional[dict[FeatureKey, SteeringValue]], Field(description="For `set`: feature index -> value in [-200, 200]; MERGED into the stored values. One entry or up to 1000", min_length=1, max_length=STEERING_BATCH_MAX)] = None,
        feature_idx: Annotated[Optional[int], Field(description="For `remove`: the feature index whose value to drop", ge=0)] = None,
        acknowledge_live_change: Annotated[bool, Field(description=LIVE_CHANGE_ACK)] = False,
        sae_id: Annotated[Optional[str], Field(description="Optional target: the attached SAE to steer through (miServer contract v1.36). Omitted: the first attached SAE", min_length=1, max_length=SAE_ID_MAX_LENGTH)] = None,
        layer: Annotated[Optional[int], Field(description="Optional target: that SAE's layer, needed when it is attached at more than one layer", ge=0)] = None,
    ) -> Any:
        """miServer's GLOBAL SAE steering: feature values applied to EVERY client's requests through the attached SAE
        (the admin UI's Steering page). Per-request steering is miserver_generate's `steering` instead; profiles,
        clusters and circuits are the stored forms (miserver_activate_profile, …).

        Actions: `get` reads `{enabled, values}`; `set` merges `features` into the stored values and turns steering ON
        (one entry → `POST /api/saes/steering`, several → `POST /api/saes/steering/batch`); `remove` drops one
        feature's value (steering turns off when none is left); `clear` drops every value and turns it off; `enable`
        and `disable` switch it without changing the values. Every action but `get` changes what is served and is
        refused here unless `acknowledge_live_change=true`; nothing is sent.

        Target (miServer v1.36, DEF-8): `sae_id` (and `layer`, for an SAE attached at several layers) names the ONE
        attached SAE every action acts on; omitted, miServer steers the FIRST attached SAE. Every answer says which
        (`sae_id`, `layer`). Refused by miServer `SAE_NOT_ATTACHED` when none is attached or none matches, and
        `INVALID_PARAMETER` when the target names several."""
        refused = family_refusal("miserver_steering", action, STEERING_RULES,
                                 {"features": features, "feature_idx": feature_idx})
        if refused is None and action != "get":
            refused = live_change_refusal(acknowledge_live_change, "miserver_steering",
                                          "Global steering changes what every client is served")
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        # DEF-8 (miServer v1.36): the target is body fields of the two POST writes and query parameters of the rest;
        # an omitted one is not sent (the clients drop None), so an untargeted call is byte-identical to before.
        target = {k: v for k, v in (("sae_id", sae_id), ("layer", layer)) if v is not None}
        if action == "get":
            return await miserver.get("/api/saes/steering", **target)
        if action == "set":
            assert features is not None  # family_refusal: `set` needs it
            if len(features) == 1:
                (index, value), = features.items()
                return await miserver.post("/api/saes/steering",
                                           json_body={"feature_idx": int(index), "value": value, **target})
            return await miserver.post("/api/saes/steering/batch", json_body={"steering": dict(features), **target})
        if action == "remove":
            return await miserver.delete(f"/api/saes/steering/{feature_idx}", **target)
        if action == "clear":
            return await miserver.delete("/api/saes/steering", **target)
        if action == "enable":
            return await miserver.post("/api/saes/steering/enable", **target)
        return await miserver.post("/api/saes/steering/disable", **target)

    @mcp.tool()
    async def miserver_monitoring(
        action: Annotated[Literal["get", "configure", "enable", "disable", "clear_history", "reset_statistics", "top_features"], Field(description="get, configure (top_k, features, history_size), enable, disable, clear_history, reset_statistics, top_features (k, metric)")],
        top_k: Annotated[Optional[int], Field(description="For `configure`: top activated features captured per forward pass (1-1000)", ge=1, le=1000)] = None,
        features: Annotated[Optional[Union[Literal["all"], list[Annotated[int, Field(ge=0)]]]], Field(description='For `configure`: the feature indices to monitor, or "all"')] = None,
        history_size: Annotated[Optional[int], Field(description="For `configure`: the history buffer's size (1-1000)", ge=1, le=1000)] = None,
        k: Annotated[Optional[int], Field(description="For `top_features`: how many (1-100, default 10)", ge=1, le=100)] = None,
        metric: Annotated[Optional[Literal["mean", "max", "active_ratio", "count"]], Field(description="For `top_features`: rank by (default mean)")] = None,
        acknowledge_live_change: Annotated[bool, Field(description="For `configure`, `enable`, `disable`: " + LIVE_CHANGE_ACK)] = False,
        acknowledge_permanent: Annotated[bool, Field(description="For `clear_history`, `reset_statistics`: the records go. Required; refused without it and nothing is sent")] = False,
    ) -> Any:
        """miServer's feature-activation monitoring through the attached SAE (the admin UI's Monitoring page).

        `get` reads the state; `configure` changes ONLY the fields you name (`POST /api/monitoring/configure`; miServer
        contract v1.35 keeps the others, DEF-1); `enable`/`disable` switch it; `clear_history` empties the in-memory
        history buffer (at most 1000 entries; a restart loses it too); `reset_statistics` zeroes the per-feature
        statistics; `top_features` reads the top `k` features by `metric` (a read sent as POST). `configure`, `enable`
        and `disable` are refused here unless `acknowledge_live_change=true`, and `clear_history` and
        `reset_statistics` unless `acknowledge_permanent=true`; nothing is sent. Monitoring records feature indices
        and activation values, never request text."""
        refused = family_refusal("miserver_monitoring", action, MONITORING_RULES,
                                 {"top_k": top_k, "features": features, "history_size": history_size,
                                  "k": k, "metric": metric})
        if refused is None and action == "configure" and top_k is None and features is None and history_size is None:
            refused = {"refused": "nothing_to_change", "action": action,
                       "message": "Name at least one of top_k, features, history_size. Nothing was sent."}
        if refused is None and action in MONITORING_LIVE:
            refused = live_change_refusal(acknowledge_live_change, "miserver_monitoring",
                                          f"`{action}` changes miServer's monitoring for every client")
        if refused is None and action in MONITORING_DROPS:
            refused = live_change_refusal(acknowledge_permanent, "miserver_monitoring",
                                          f"`{action}` drops the recorded monitoring data",
                                          code="delete_not_acknowledged", argument="acknowledge_permanent")
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        if action == "get":
            return await miserver.get("/api/monitoring")
        if action == "configure":
            body: dict[str, Any] = {}
            if top_k is not None:
                body["top_k"] = top_k
            if features is not None:
                body["features"] = None if features == "all" else list(features)
            if history_size is not None:
                body["history_size"] = history_size
            return await miserver.post("/api/monitoring/configure", json_body=body)
        if action in ("enable", "disable"):
            return await miserver.post("/api/monitoring/enable", json_body={"enabled": action == "enable"})
        if action == "clear_history":
            return await miserver.delete("/api/monitoring/history")
        if action == "reset_statistics":
            return await miserver.delete("/api/monitoring/statistics")
        return await miserver.post("/api/monitoring/statistics/top",
                                   json_body={"k": 10 if k is None else k, "metric": metric or "mean"})

    @mcp.tool()
    async def miserver_sae(
        action: Annotated[Literal["download", "preview", "cancel_download", "delete"], Field(description="download or preview (repository_id), cancel_download or delete (sae_id)")],
        repository_id: Annotated[Optional[str], Field(description="For `download`/`preview`: the HuggingFace repository, owner/name", pattern=HF_REPO_PATTERN, max_length=255)] = None,
        revision: Annotated[Optional[str], Field(description="For `download`/`preview`: git revision (miServer's default main)", min_length=1, max_length=100)] = None,
        file_path: Annotated[Optional[str], Field(description="For `download`: ONE SAE file in the repository (from `preview`); its directory is fetched. Omit for the whole repository", min_length=1, max_length=500)] = None,
        sae_id: Annotated[Optional[str], Field(description="For `cancel_download`/`delete`: miServer's SAE id (miserver_list_saes)", min_length=1, max_length=SAE_ID_MAX_LENGTH)] = None,
        acknowledge_permanent: Annotated[bool, Field(description="For `delete`: " + PERMANENT_ACK)] = False,
    ) -> Any:
        """miServer's SAE files (the admin UI's SAE page): `preview` lists a HuggingFace repository's SAE files without
        downloading; `download` fetches one (or the repository) in the background and answers at once with a
        `status` (`downloading`, `cached`, `attached`, `already_downloading`): poll miserver_list_saes; `cancel_download`
        stops one in progress; `delete` removes a cached SAE from disk (refused by miServer while it is attached;
        detach it first) and is refused here unless `acknowledge_permanent=true`. Not an approval: miServer runs each
        at once.

        No token is taken or sent: miServer uses the HuggingFace token the operator saved on its Settings page
        (decision D1); check it with miserver_test_hf_token."""
        refused = family_refusal("miserver_sae", action, SAE_RULES,
                                 {"repository_id": repository_id, "revision": revision, "file_path": file_path,
                                  "sae_id": sae_id})
        if refused is None and action == "delete":
            refused = live_change_refusal(acknowledge_permanent, "miserver_sae",
                                          "Deleting an SAE removes its files (getting it back is a new download)",
                                          code="delete_not_acknowledged", argument="acknowledge_permanent")
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        if action in ("download", "preview"):
            body: dict[str, Any] = {"repository_id": repository_id}
            if revision is not None:
                body["revision"] = revision
            if action == "download":
                if file_path is not None:
                    body["file_path"] = file_path
                return await miserver.post("/api/saes/download", json_body=body)
            return await miserver.post("/api/saes/preview", json_body=body)
        if action == "cancel_download":
            return await miserver.post(f"/api/saes/{sae_id}/cancel")
        return await miserver.delete(f"/api/saes/{sae_id}")

    @mcp.tool()
    async def miserver_profile(
        action: Annotated[Literal["create", "save_current", "import", "export"], Field(description="create, save_current (the live steering), import (document), export (profile_id)")],
        name: Annotated[Optional[str], Field(description="For `create`/`save_current`: unique name (1-100 characters)", min_length=1, max_length=100)] = None,
        description: Annotated[Optional[str], Field(description="For `create`/`save_current`: up to 500 characters", max_length=500)] = None,
        steering: Annotated[Optional[dict[FeatureKey, SteeringValue]], Field(description="For `create`: feature index -> value in [-200, 200]")] = None,
        model_id: Annotated[Optional[str], Field(description="For `create`: the model it was made for (its HuggingFace repository id)", max_length=100)] = None,
        sae_id: Annotated[Optional[str], Field(description="For `create`: miServer SAE id it targets (miserver_list_saes)", max_length=SAE_ID_MAX_LENGTH)] = None,
        layer: Annotated[Optional[int], Field(description="For `create`: that SAE's layer", ge=0)] = None,
        document: Annotated[Optional[dict[str, Any]], Field(description="For `import`: a profile export (the `export` answer's shape: version, name, description, model_id, sae_id, layer, steering)")] = None,
        profile_id: Annotated[Optional[str], Field(description="For `export`: miServer profile id (miserver_list_profiles)", min_length=1)] = None,
    ) -> Any:
        """Make or move a miServer MANUAL steering profile (the admin UI's Profiles page). `create` stores one from
        the fields named; `save_current` stores the steering serving now (with its SAE and layer) under `name`;
        `import` stores a profile `document`; `export` reads one as a portable document. A new profile is INACTIVE:
        nothing served changes until miserver_activate_profile. Not an approval: miServer runs each at once.

        A cluster is not a flat profile: importing a cluster definition is refused `is_cluster_document` (use
        miserver_import_cluster) and exporting a cluster `is_cluster` (use miserver_export_cluster), after miServer's
        one answer. Edit or delete a profile with miserver_update_profile / miserver_delete_profile."""
        named = {"name": name, "description": description, "steering": steering, "model_id": model_id,
                 "sae_id": sae_id, "layer": layer, "document": document, "profile_id": profile_id}
        refused = family_refusal("miserver_profile", action, PROFILE_RULES, named)
        if refused is None and action == "create" and sae_id is not None and not sae_id.strip():
            refused = {"error": "`sae_id` is empty: miServer would store an empty SAE id. Nothing was sent."}
        if refused is not None:
            return refused
        ok, reason = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": reason}
        try:
            if action == "create":
                body = {k: named[k] for k in PROFILE_CREATE_FIELDS if named[k] is not None}
                return await miserver.post("/api/profiles", json_body=body)
            if action == "save_current":
                body = {k: named[k] for k in ("name", "description") if named[k] is not None}
                return await miserver.post("/api/profiles/save-current", json_body=body)
            if action == "import":
                return await miserver.post("/api/profiles/import", json_body=dict(document or {}))
            return await miserver.get(f"/api/profiles/{profile_id}/export")
        except BackendError as exc:
            redirect = cluster_redirect(exc)
            if redirect is not None:
                return redirect
            raise

    @mcp.tool()
    async def miserver_set_environment(
        values: Annotated[dict[str, Any], Field(description="Runtime settings to change: key -> new value (keys, types and limits from miserver_get_environment). NOT telemetry keys")] = {},  # noqa: B006
        reset: Annotated[list[str], Field(description="Settings to return to the value miServer's environment sets")] = [],  # noqa: B006
        reason: Annotated[Optional[str], Field(description=f"Why; kept in miServer's change history (at most {REASON_MAX_CHARS} characters)")] = None,
        acknowledge_live_change: Annotated[bool, Field(description=LIVE_CHANGE_ACK)] = False,
    ) -> Any:
        """Change miServer's runtime settings other than telemetry, in one save (`PUT /api/environment`; the admin UI's
        Settings page). It applies at once: refused here unless `acknowledge_live_change=true`; nothing is sent.

        A `TELEMETRY_*` key (or `OTEL_SDK_DISABLED`) is refused here (`telemetry_setting`): ask for it with
        miserver_set_telemetry, which waits for the operator. Some settings are the OPERATOR's alone and miServer
        refuses an agent's write naming one (403, contract v1.35): any that keeps users' text or events longer, turns
        transcripts on, or changes an approval or sandbox limit. A setting that bounds what miServer admits (e.g.
        `PROBE_HEAD_MAX_BYTES`, or the list `AGENT_MODEL_NAMES`) waits for the operator: the answer is then
        `{"approval_id", "status": "pending", "decide_in": "miserver"}`. miServer's refusals come back as
        `{"refused": "millm_refused", "status_code", "code", "message", "details"}`. A `reason` over 500 characters is
        refused here (`reason_too_long`)."""
        refused = (environment_key_refusal(values, reset) or reason_refusal(reason)
                   or live_change_refusal(acknowledge_live_change, "miserver_set_environment",
                                          "A runtime setting changes what miServer serves, at once"))
        if refused is not None:
            return refused
        ok, why = await gate.check(MISERVER.name)
        if not ok:
            return {"unavailable": MISERVER.name, "reason": why}
        body = {"values": dict(values), "reset": list(reset), "reason": reason}
        try:
            response = await miserver.put("/api/environment", json_body=body, full=True)
        except BackendError as exc:
            if exc.status_code == 0:
                gate.invalidate(MISERVER.name)
                return {"unavailable": MISERVER.name, "reason": str(exc)}
            refused = miserver_refusal(exc)
            if refused is not None:
                return refused
            raise
        return relayed(response) or response.body

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_reset_breaker(
        name: Annotated[str, Field(description="The circuit breaker's name, from miserver_status `circuit_breakers` (today only `huggingface`)", min_length=1, max_length=64)],
    ) -> Any:
        """Reset one of miServer's circuit breakers to closed (`POST /api/health/circuits/{name}/reset`), so the calls it
        guards (the HuggingFace Hub) resume after a fault. It deletes nothing and spends nothing; reset only when the
        cause is fixed, or it trips again. An unknown name is miServer's 404 (`millm_refused`)."""
        try:
            return await miserver.post(f"/api/health/circuits/{name}/reset")
        except BackendError as exc:
            refused = miserver_refusal(exc)
            if refused is not None:
                return refused
            raise

    @mcp.tool()
    @gated(gate, MISERVER.name)
    async def miserver_test_hf_token() -> Any:
        """Check the HuggingFace token the operator saved on miServer's Settings page (else its `HF_TOKEN`) against the
        Hub: `{ok, source, user, verified_at}`. No token is taken, sent or returned (decision D1): saving or clearing
        one is the operator's, in miServer's admin UI."""
        return await miserver.post("/api/settings/hf-token/test")
