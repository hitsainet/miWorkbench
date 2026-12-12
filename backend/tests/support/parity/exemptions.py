"""Code-backed exemptions for miWorkbench's write routes (ENH-014 PW0 FPRD FR-11 to FR-15, Q-B1 (a), Q-B2 (a)).

One record says why ONE side of ONE write route need not exist. A reason alone is never enough: each kind carries a
backing the guard checks by behaviour (`tests/unit/test_ui_mcp_parity.py`):

* `OPERATOR_ONLY` (side `mcp`): the route is driven through the live app with the agent header
  (`X-MiStudio-Agent`) and `body`/`query`, and must answer 403 with `refusal_code` (FR-12).
* `INTERNAL`: `caller` (`<file under the repository root or a sibling>:<function>`) is resolved by AST to a call with
  the route's method and path (FR-13). A caller in a sibling app (`repo` set) is checked when that sibling is checked
  out, and fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` when it is not.
* `COVERED`: the route and its `twin` are both driven with `service` replaced by a recorder; each must reach it once
  with the same `expect` arguments (FR-14).
* `DECISION`: `decision` must resolve to a dated row of the "Parity decisions" table in the PADR
  (`0xcc/adrs/000_PADR|miStudio.md`) that names this route (FR-15). The public mirror strips `0xcc/`, so the check
  skips loudly there and fails under the require switch.

Sources are the parity sweep's rows (`sweep miWorkbench A 43`) or a PW0 ruling (`PW0-R<n>`, recorded in
`0xcc/reviews/train_pw3c_2026-11-30.md`).
"""
from __future__ import annotations

from tests.support.parity.guard import Exemption

_A = "sweep miWorkbench A"
_B = "sweep miWorkbench B"


def _op(method: str, path: str, code: str, source: str, reason: str, body=None, query=None) -> Exemption:
    backing = {"refusal_code": code}
    if body is not None:
        backing["body"] = body
    if query is not None:
        backing["query"] = query
    return Exemption(method, path, "mcp", "OPERATOR_ONLY", backing, reason, source)


def _internal(method: str, path: str, side: str, caller: str, source: str, reason: str, repo: str | None = None,
              path_from: str | None = None):
    backing = {"caller": caller}
    if repo:
        backing["repo"] = repo
    if path_from:
        backing["path_from"] = path_from
    return Exemption(method, path, side, "INTERNAL", backing, reason, source)


EXEMPTIONS: list[Exemption] = [
    # ── OPERATOR_ONLY: the route refuses every agent; the operator acts in the UI ────────────────────────────────
    _op("POST", "/api/v1/code-rules/{}/approve", "code_rule_operator_only", f"{_A} 43",
        "approving operator code is the operator's (Feature 040 S4, FTDD C.6)"),
    _op("POST", "/api/v1/code-rules/{}/revoke", "code_rule_operator_only", f"{_A} 44",
        "revoking operator code is the operator's (Feature 040 S4)"),
    _op("DELETE", "/api/v1/environment/{}", "environment_operator_only", f"{_A} 57",
        "runtime environment writes are the operator's (ENH-003 D5); agents read them"),
    _op("PUT", "/api/v1/environment/{}", "environment_operator_only", f"{_A} 58",
        "runtime environment writes are the operator's (ENH-003 D5); keeps code_rules_enabled out of agents' reach",
        body={"value": "x"}),
    _op("POST", "/api/v1/mcp/approvals/approve-batch", "approval_operator_only", f"{_A} 118",
        "approving is the operator's act; no MCP path can approve (Feature 034 FR-20, ENH-006 D81)"),
    _op("POST", "/api/v1/mcp/approvals/{}/approve", "approval_operator_only", f"{_A} 119",
        "approving is the operator's act (Feature 034 FR-20)"),
    _op("POST", "/api/v1/mcp/approvals/{}/deny", "approval_operator_only", f"{_A} 121",
        "denying is the operator's act (Feature 034 FR-20)"),
    _op("POST", "/api/v1/probe-monitors/blend-reports/{}/prune-rows", "purge_operator_only", f"{_B} 31",
        "pruning a blend report's per-row values is the operator's (Feature 041 FR-19)"),
    _op("POST", "/api/v1/probe-monitors/datasets/purge", "purge_operator_only", f"{_B} 34",
        "permanent delete of archived probe views is the operator's (decision 2026-10-21); agents archive"),
    _op("POST", "/api/v1/probe-monitors/datasets/purge/plan", "purge_operator_only", f"{_B} 35",
        "the purge plan belongs to the operator's purge dialog (decision 2026-10-21)"),
    _op("DELETE", "/api/v1/probe-monitors/datasets/{}", "purge_operator_only", f"{_B} 36",
        "the single-view purge is the operator's (decision 2026-10-21)"),
    _op("POST", "/api/v1/probe-monitors/datasets/{}/confirm-positive", "confirm_operator_only", f"{_B} 40",
        "the operator confirms that a view's positive labels are a behaviour (D48, Feature 037 TI5)",
        body={"key": "parity_behaviour"}),
    # Integration (train W-ENH014; PW3c record §7): PW3a made the pin route refuse every agent (FR-3a.13, Q-E4 (a)).
    _op("POST", "/api/v1/probe-monitors/spot-checks/{}/pin", "spot_check_pin_operator_only", f"{_B} 76",
        "keeping a spot-check's recorded text past its seven days, or undoing that, is the operator's (D39; PW3a "
        "FR-3a.13, Q-E4 (a))", body={"pinned": True}),
    _op("POST", "/api/v1/settings/pin/remove", "settings_operator_only", f"{_B} 99",
        "the settings PIN is the operator's (OR1-045a0-6)", body={"current_pin": "0000"}),
    _op("POST", "/api/v1/settings/pin/set", "settings_operator_only", f"{_B} 100",
        "the settings PIN is the operator's (OR1-045a0-6)", body={"pin": "0000"}),
    _op("POST", "/api/v1/settings/pin/verify", "settings_operator_only", f"{_B} 101",
        "a PIN guess with no limit is the operator's page only (train W-6)", body={"pin": "0000"}),
    _op("POST", "/api/v1/wsp/sensitivity-marks", "operator_or_service_only", f"{_B} 147",
        "a sensitivity mark is the operator's decision about their own data (044 FR-7, P11)"),

    # ── INTERNAL: a backend, worker or service caller; no operator action ───────────────────────────────────────
    _internal("POST", "/api/internal/steering/reconcile-worker", "ui", "backend/src/workers/steering_reconcile_task.py:"
              "steering_worker_reconcile", f"{_A} 1", "the Celery reconcile task calls the backend"),
    _internal("POST", "/api/internal/steering/reconcile-worker", "mcp", "backend/src/workers/steering_reconcile_task.py:"
              "steering_worker_reconcile", f"{_A} 1", "the Celery reconcile task calls the backend"),
    _internal("POST", "/api/internal/ws/emit", "ui", "backend/src/workers/websocket_emitter.py:_post_with_retries",
              f"{_A} 2", "the worker-to-backend WebSocket relay", path_from="backend/src/core/config.py:websocket_emit_url"),
    _internal("POST", "/api/internal/ws/emit", "mcp", "backend/src/workers/websocket_emitter.py:_post_with_retries",
              f"{_A} 2", "the worker-to-backend WebSocket relay", path_from="backend/src/core/config.py:websocket_emit_url"),
    _internal("POST", "/api/v1/system/legacy-names", "ui", "backend/src/mcp_server/legacy_names_push.py:push",
              f"{_B} 118", "the MCP pod's own old-name heartbeat (042 FR-042.9)"),
    _internal("POST", "/api/v1/system/legacy-names", "mcp", "backend/src/mcp_server/legacy_names_push.py:push",
              f"{_B} 118", "the MCP pod's own old-name heartbeat, sent by the server, not a tool"),
    _internal("POST", "/api/v1/code-rules/{}/approval-requests", "ui",
              "backend/src/mcp_server/tools/rule_sets.py:request_code_rule_approval", f"{_A} 42",
              "agent plumbing: an agent files the request; the operator decides it in the Approvals view"),
    _internal("POST", "/api/v1/mcp/approvals", "ui", "backend/src/mcp_server/tools/experiments.py:_wait_for_operator",
              f"{_A} 117", "agent plumbing: the MCP tools file approval requests; the UI lists and decides them"),
    _internal("POST", "/api/v1/mcp/approvals/{}/consume", "ui", "backend/src/mcp_server/tools/experiments.py:_wait_for_operator",
              f"{_A} 120", "agent plumbing: a re-call consumes its own approved request"),
    _internal("POST", "/api/v1/wsp/score", "ui", "backend/src/clients/miworkbench.py:score", f"{_B} 146",
              "miForge's backend scores a candidate against the held-out sets; agents are refused", repo="miForge"),
    _internal("POST", "/api/v1/wsp/score", "mcp", "backend/src/clients/miworkbench.py:score", f"{_B} 146",
              "miForge's backend scores a candidate against the held-out sets; agents are refused", repo="miForge"),

    # ── COVERED: the operator reaches the same service through a twin route ───────────────────────────────────
    Exemption("DELETE", "/api/v1/probe-monitors/datasets/{}", "ui", "COVERED",
              {"twin": "POST /api/v1/probe-monitors/datasets/purge",
               "service": "src.services.probe_dataset_lifecycle:purge_one",
               "path_args": {"dataset_id": "pv_parity"}, "twin_body": {"ids": ["pv_parity"]},
               "expect_arg": "pv_parity"},
              "the purge dialog deletes one or many archived views through the same purge_one", f"{_B} 36"),

    # ── ENH-015 (FTDD 049): Connected clients are the operator's (FR-17, BR-10); the pod's two internal calls ───────
    _op("POST", "/api/v1/mcp/clients/keys", "mcp_clients_operator_only", "ENH-015-FR-17",
        "issuing a per-client key is the operator's, in Connected clients (ENH-015 FR-17, BR-10)",
        body={"client_name": "agent-made"}),
    _op("POST", "/api/v1/mcp/clients/{}/revoke", "mcp_clients_operator_only", "ENH-015-FR-17",
        "revoking a connected client is the operator's, in Connected clients (ENH-015 FR-17, BR-10)"),
    _internal("POST", "/internal/mcp-auth/introspect", "ui", "backend/src/mcp_server/oauth_resource.py:introspect",
              "ENH-015-FR-12", "the MCP pod's token check on every request (FTDD 049 §2.4), routed by no Ingress"),
    _internal("POST", "/internal/mcp-auth/introspect", "mcp", "backend/src/mcp_server/oauth_resource.py:introspect",
              "ENH-015-FR-12", "the MCP pod's token check, sent by its middleware, not a tool"),
    _internal("POST", "/internal/mcp-auth/legacy-uses", "ui", "backend/src/mcp_server/oauth_resource.py:push_legacy",
              "ENH-015-FR-18", "the MCP pod's static-token use counts (FTDD 049 §2.4), routed by no Ingress"),
    _internal("POST", "/internal/mcp-auth/legacy-uses", "mcp", "backend/src/mcp_server/oauth_resource.py:push_legacy",
              "ENH-015-FR-18", "the MCP pod's static-token use counts, sent from /health, not a tool"),
    *[Exemption("POST", path, side, "DECISION", {"decision": "PD-2"},
                "an OAuth endpoint MCP clients call while connecting; neither the UI nor a tool signs a client in",
                "ENH-015-BR-10")
      for path in ("/register", "/token", "/revoke") for side in ("ui", "mcp")],

    # ── 050 task 4.5 (ENH016-W-GATE-ROUTE, operator 2026-12-09): the operator records a J-lens gate on POST /gate; an
    # agent's record waits for the operator on POST /gate-requests (`record_jlens_gate`) ───────────────────────────
    _op("POST", "/api/v1/jlens/gate", "jlens_gate_record_needs_approval", "ENH016-W-GATE-ROUTE",
        "the operator's own Phase-0 gate record, from the UI; an agent's is filed for approval on POST /gate-requests "
        "(050 FR-050.7)", body={"model_id": "m_parity", "claim_set_replicated": False, "rationale": "parity"}),
    Exemption("POST", "/api/v1/jlens/gate-requests", "ui", "DECISION", {"decision": "PD-3"},
              "an agent's gate record, filed for the operator's approval; the operator records on POST /jlens/gate",
              "ENH016-W-GATE-ROUTE"),

    # ── DECISION: a dated decision in the PADR's "Parity decisions" table ──────────────────────────────────────
    Exemption("POST", "/api/v1/system/restart", "ui", "DECISION", {"decision": "PD-1"},
              "break-glass only, with the internal token: a restart kills every in-flight GPU job", f"{_B} 119"),
    Exemption("POST", "/api/v1/system/restart", "mcp", "DECISION", {"decision": "PD-1"},
              "break-glass only, with the internal token (MIS-E2E-099); never an agent capability", f"{_B} 119"),
]
