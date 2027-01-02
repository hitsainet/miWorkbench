"""Route → tool parity for miWorkbench: every route the LIVE app serves is called by a REGISTERED MCP
tool, or carries a written reason it is not (MCP gap closure, operator decision 2026-10-18).

Modelled on miDataworks' `backend/tests/unit/test_mcp_parity.py` (FR-010.44). Both halves come
from an authority:

* **Served routes** — `app.openapi()["paths"]` of the real FastAPI app. Never `app.routes`:
  included routers are wrapped with no `.path` (memory: app-routes-is-not-a-route-list).
* **Covered routes** — the routes REGISTERED tools call. Membership is the built server's
  `list_tools()` as the deployed manifest builds it (`tests/support/live_registry.deployed_tools`, D11a); the AST
  walk only says which route each registered tool issues. Delete a category's registration line
  and its routes go uncovered here — that is the negative control this file was written for.

Three failures are kept apart:

1. a served route with no tool and no exemption — add the tool, or a reason below;
2. an exemption for a route nobody serves — stale, remove it;
3. an exemption for a route a tool now calls — a contradiction, remove the exemption.

Controls (recorded 2026-10-19 in the hand-back; each red, each restored from saved bytes):
  C1 delete `"probe_monitors": [probe_monitors],` from CATEGORY_MODULES → test 1 red (22 routes)
  C2 add a dummy `GET /probe-monitors/__parity_dummy` route with no tool → test 1 red
"""
from __future__ import annotations

import pytest

from tests.support.live_registry import (
    called_routes,
    normalise,
    deployed_tools,
    tool_routes,
    unreadable_calls,
)

API = "/api/v1"

# ── reasons ──────────────────────────────────────────────────────────────────────────────────

R_INFRA = ("framework or infrastructure route (root page, liveness, backend<->worker internal "
           "callbacks), not an API capability")
R_SYSTEM = ("host telemetry for the dashboard (CPU/disk/network/GPU metrics, worker internals); "
            "list_gpus exposes the one fact tools need (the GPU ids), and an agent has no action "
            "for the rest")
R_LEGACY_NAMES = ("042 FR-042.9: the MCP pod's own old-name report to the backend (a heartbeat every ten "
                  "minutes, sent by the server itself from /health), not an agent capability")
R_ENH015_OAUTH = ("ENH-015 (BRD-SUITE-MCPAUTH-001 BR-10, D1, D3): the MCP hosts' OAuth authorization server, called by "
                  "MCP CLIENTS while they connect (discovery, registration, the approval wait, tokens), never by a "
                  "tool: a tool cannot sign a client in")
R_ENH015_INTERNAL = ("ENH-015 (FTDD 049 §2.4): the MCP pod's own token check and legacy-token push to the backend, sent "
                     "by its middleware and /health, routed by no Ingress; not an agent capability")
R_ENH015_CLIENTS = ("ENH-015 FR-17 (BR-10): Connected clients are UI only; the routes refuse the agent header and no "
                    "MCP tool lists, revokes or issues a client")
R_RESTART = ("restarts the backend process: operator-only, because an agent-triggered restart "
             "kills every in-flight GPU job (memory: deploys-kill-inflight-gpu-runs)")
R_SETTINGS = ("application settings hold credentials (HuggingFace token, API keys) and the UI PIN; "
              "credentials never travel via MCP — tools resolve them server-side")
R_APPROVE = ("approving or denying is the OPERATOR's act; no MCP code path can approve (Feature 034 "
             "FR-20) — tools only file and consume their own requests")
R_APPROVAL_LIST = ("the approval queue listing is the operator banner's surface; an agent reads "
                   "its own request by re-calling the tool with its approval_request_id")
# ENH-014 PW3b (2026-11-30): R_TEMPLATES ("a second source of truth", a design preference, not a refusal) is gone; the
# preset writes are the four `manage_*_template` tools and `list_presets`. What stays are reads those tools do not need.
R_PRESET_READS = ("a preset's single-row read, the favorites list, the labeling default and its usage count: "
                  "list_presets (and list_labeling_templates) answer every field of every row, and each manage_* "
                  "family tool answers the row it wrote")
# 2026-11-02 (ENH-006 D116 G1, operator's word): `POST /datasets/download` left this list; it is the
# route `download_dataset` calls. Uploads, tokenizing, deleting and cancelling stay the operator's.
# ENH-014 PW3b (2026-11-30): the dataset and tokenization writes are `manage_dataset` and `manage_tokenization`.
R_DATASET_ACQ = ("the dataset view's own reads (samples, the task-status poll, the tokenization list and row): "
                 "get_dataset answers the dataset with its tokenizations and their status, and get_dataset_rows "
                 "its rows")
R_SAE_ADMIN = ("SAE acquisition, HuggingFace upload, import, deletion and feature extraction are "
               "operator-run (Hub pushes, TB-scale extraction, irreversible deletes); agents read "
               "SAEs with list_saes/get_sae and features with search_features/get_feature_by_index")
R_TRAINING = ("SAE training (multi-hour GPU runs, checkpoint retention and pruning, finalize) is "
              "operator-run; agents read runs with list_trainings/get_training. Tracked debt: "
              "read-only metrics/evaluation/checkpoint readers")
R_EXTRACTION_JOBS = ("activation extraction (multi-hour GPU, TB-scale disk; memory: "
                     "sae-16k-unique-run-constraints) is operator-run from the Models panel")
R_MODEL_ADMIN = ("model row edits, re-download, the HF cache listing and the download task poll "
                 "are operator maintenance; the six `models` tools cover acquisition, inspection, "
                 "progress and deletion")
R_BULK_LABEL = ("bulk labeling jobs (paid LLM calls across every feature of an extraction) are "
                "operator-run; agents label per feature (run_enhanced_labeling, "
                "update_feature_label) and through the trial/resume tools")
R_NEURONPEDIA = ("the Neuronpedia export and push READS (a job's state, its archive download, the push status): "
                 "ENH-014 PW3a gave the writes a tool (`manage_neuronpedia`, D6); its answers carry the job ids, and "
                 "these reads are not in PW3a's rows (read-route parity is BRD O7)")
R_TASK_QUEUE_ADMIN = ("the failed-operations list read; ENH-014 PW3a gave dismiss, dismiss-all, delete and retry "
                      "`manage_failed_tasks`, and train W-ENH014b its undismiss (B 121, the DELETE on the same route)")
# ENH-015 train (PW3 Q-E3 (a)): R_RETIRED, R_SYNC_STEERING and R_BULK_EXP_DELETE left with the ten retired routes.
R_CAPTURE_READ = ("list_circuit_captures returns every capture run's state; the per-run read adds "
                  "nothing an agent acts on")
R_DISCOVERY_LIST = ("get_discovery_results reads a run by id and run ids come back from "
                    "run_circuit_discovery. Tracked debt: a listing tool")
R_PROBE_WEIGHTS = ("a v2 definition's binary weights file (and a steerable barrier's steer-parity sidecar, 070) (safetensors, up to the model's size), streamed for programs; "
                   "an agent never carries tensor bytes: it publishes the definition (publish_probe_definition) or sends "
                   "it to miServer (miserver_import_probe, miserver_upload_probe_weights), which stream it server to server")
R_PROBE_EXPORT = ("the same document export_probe_definition returns, served as a file download "
                  "(Content-Disposition) for the browser")
R_VIEW_LIST_WHOLE = ("the Probes screen's whole list of views; agents read the same views a page at a "
                     "time, filtered, through list_probe_datasets (GET /probe-monitors/datasets-page, "
                     "ENH-006 G35), and one view whole through get_probe_dataset")
R_RUN_LIST_WHOLE = ("the Probes screen's and miDataworks' list of runs (miDataworks probes this route's "
                    "train_dataset_id by name, 035 XR-4); agents read runs a page at a time through "
                    "list_probe_training_runs (GET /probe-monitors/runs-page, ENH-006 G36)")
R_VERSION = "build metadata for the UI footer and support requests"
R_ENV_WRITE = ("runtime environment writes are the operator's in v1 (Feature 036, ENH-003 D5): "
               "miWorkbench's approvals are caller-executed, so a write tool would need a backend "
               "executor; agents read with get_environment_settings")
R_PURGE = ("operator-only permanent delete of an ARCHIVED probe dataset view (decision 2026-10-21, "
           "the miForge/miDataworks pattern): agents archive with archive_probe_dataset, and every "
           "purge route also refuses the MCP server's X-MiStudio-Agent header with 403")
R_WSP_PHASE2 = ("ENH-010 044: the WSP bundle routes and the capture listing get their MCP tools with 044-C's experiment "
                "driver (FTASKS 13.x, 15.1); the capture and the candidate import already have theirs (`wsp` "
                "category). A route that gains its tool must leave this list (the both-covered check below fails "
                "otherwise).")
R_WSP_UI = ("ENH-010 044 FR-12 – FR-16 (train W-2, 2026-11-28): the probe page's bundle list and the editor endpoints "
            "of its start form. The experiments themselves have their tool since ENH-014 PW3a's WSP slice "
            "(manage_wsp_experiment, import_wsp_candidate(experiment_id=…)); an agent reads the bundle list through "
            "build_wsp_bundle's answer and the endpoints through miForge's forge_wsp_list_endpoints. A route that "
            "gains its tool must leave this list.")
R_WSP_SERVICE = ("ENH-010 044 FR-3, P41 (F44-D16): the bundle manifest with file names, its files and its live "
                 "sensitivity are read by the operator and by miForge's backend, never by an agent (the route refuses "
                 "the agent header); agents read the summary instead.")
R_JLENS_SERVICE_EXPORTS = ("BR-135 (1), (5): a handoff's raw document and its lens bytes are read by a service reader "
                           "(miForge 027's watchlist score), never by an agent (the route refuses the agent header); "
                           "agents read the handoff through get_jlens_handoff.")
R_WSP_OPERATOR = ("ENH-010 044 FR-7 (P11): a sensitivity mark is the operator's decision about their own data and the "
                  "route refuses agents; the effective value is the operator's page read, and no MCP tool exists for "
                  "either in the 044 design (FTDD 5.4).")
R_BLEND_PRUNE = ("Feature 041 FR-19: pruning a blend report's per-row values is the operator's alone (the route "
                 "refuses the MCP server's X-MiStudio-Agent header with 403); agents read the report")
R_BLEND_BYTES = ("Feature 041: the stored report.json bytes behind get_blend_report (which returns the parsed "
                 "report and its sha256) — for byte comparison and download")
R_FAMILY_ZIP = ("Feature 041 T13: a binary ZIP archive; agents use export_probe_family, whose index names each "
                "member's single-export route and sha256")
R_CONFIRM_POSITIVE = ("D48: the OPERATOR confirms that a view's positive labels are a behaviour — the check "
                      "that lets a probe be made primary — so the route refuses the MCP server's "
                      "X-MiStudio-Agent header with 403 (Feature 037 TI5)")
R_SPOT_TEXT = ("carries recorded user text from miServer sessions (judged excerpts and judge replies, D35): "
               "the item list and the JSONL export are the operator's, from the Behaviours tab; agents read "
               "the counts and the report through get_probe_spot_check")
R_SPOT_ADMIN = ("keeping (pinning) a spot-check's excerpts past seven days, or deleting a check and its text, "
                "is the operator's decision about recorded user text (D39)")
R_CODE_RULE_DECIDE = ("Feature 040 S4 (FTDD Appendix C.6): approving and revoking operator code is the OPERATOR's — "
                      "revoke and re-approve refuse the MCP server's X-MiStudio-Agent header with 403 and have no "
                      "tool by design; agents file a request with request_code_rule_approval")
R_CODE_RULE_READ = ("Feature 040 S4: the rule-set screen's read of one code rule (document, state, Revoke); an agent "
                    "learns a hash's state from validate_rule_set / evaluate_rule_signals (code_rules) and the "
                    "approval it filed (get_approval_status)")
R_JLENS_GATE_OPERATOR = ("050 FR-050.7 (suite agent 2026-12-09, option (c)): POST /jlens/gate records the OPERATOR's "
                         "own gate decision from the UI and refuses every agent with 403 "
                         "jlens_gate_record_needs_approval; an agent records through POST /jlens/gate-requests "
                         "(record_jlens_gate), which waits for the operator")
R_CLUSTER_CONSTANTS = ("057 FR-057.24: the steering page's read of an SAE's cluster-law constants with sources; an agent "
                       "gets the same constants, sources and default budget in compute_cluster_allocation's answer "
                       "(constant_sources, default_budget)")
R_ENV_HISTORY = ("the change history is the operator page's audit view; get_environment_settings "
                 "carries each setting's last change")


def _routes(reason: str, *pairs: str) -> dict[tuple[str, str], str]:
    out = {}
    for pair in pairs:
        method, path = pair.split(" ", 1)
        full = path if path.startswith("/api/") or path in ("/", "/ws") else API + path
        out[(method, normalise(full))] = reason
    return out


#: Every served route NO registered tool calls, with the reason. Adding a route to the app adds a
#: red here until it gets a tool or a sentence; that is the whole design.
MIWORKBENCH_ROUTE_EXEMPT: dict[tuple[str, str], str] = {
    **_routes(R_LEGACY_NAMES, "POST /system/legacy-names"),
    **{(m, p): R_ENH015_OAUTH for m, p in (
        ("GET", "/.well-known/oauth-authorization-server"), ("POST", "/register"), ("GET", "/authorize"),
        ("GET", "/authorize/status"), ("GET", "/authorize/continue"), ("POST", "/token"), ("POST", "/revoke"))},
    **{(m, p): R_ENH015_INTERNAL for m, p in (
        ("POST", "/internal/mcp-auth/introspect"), ("POST", "/internal/mcp-auth/legacy-uses"))},
    **_routes(R_ENH015_CLIENTS, "GET /mcp/clients", "POST /mcp/clients/{}/revoke", "POST /mcp/clients/keys"),
    **_routes(R_INFRA, "GET /", "GET /api/health", "POST /api/internal/steering/reconcile-worker",
              "POST /api/internal/ws/emit"),
    **_routes(R_SYSTEM, "GET /system/all", "GET /system/disk-rates", "GET /system/disk-usage",
              "GET /system/gpu-info", "GET /system/gpu-metrics", "GET /system/gpu-metrics/all",
              "GET /system/gpu-processes", "GET /system/health", "GET /system/metrics",
              "GET /system/network-rates", "GET /system/resource-estimate",
              "GET /workers/active", "GET /workers/health", "GET /workers/queues",
              "GET /workers/stats"),
    **_routes(R_RESTART, "POST /system/restart"),
    **_routes(R_SETTINGS, "GET /settings",
              "GET /settings/{key}", "POST /settings/pin/set",
              "GET /settings/pin/status", "POST /settings/pin/verify",
              "POST /settings/pin/remove"),
    **_routes(R_APPROVE, "POST /mcp/approvals/{id}/approve", "POST /mcp/approvals/{id}/deny",
              "POST /mcp/approvals/approve-batch"),
    **_routes(R_APPROVAL_LIST, "GET /mcp/approvals"),
    **_routes(R_PRESET_READS,
              *(f"GET /{kind}{p}" for kind in ("extraction-templates", "prompt-templates", "training-templates")
                for p in ("/favorites", "/{id}")),
              "GET /labeling-prompt-templates/default", "GET /labeling-prompt-templates/{id}",
              "GET /labeling-prompt-templates/{id}/usage-count"),
    **_routes(R_DATASET_ACQ, "GET /datasets/{id}/samples", "GET /datasets/{id}/task-status",
              "GET /datasets/{id}/tokenizations", "GET /datasets/{id}/tokenizations/{m}"),
    **_routes(R_SAE_ADMIN, "GET /saes/training/{id}/available", "GET /saes/{id}/extraction-status",
              "GET /saes/{id}/features"),
    **_routes(R_TRAINING,
              "GET /trainings/checkpoints/prune-preview-all",
              "GET /trainings/{id}/checkpoints", "GET /trainings/{id}/checkpoints/best",
              "GET /trainings/{id}/checkpoints/prune-preview", "GET /trainings/{id}/evaluation",
              "GET /trainings/{id}/features",
              "GET /trainings/{id}/metrics"),
    **_routes(R_EXTRACTION_JOBS, "GET /models/{id}/extractions", "GET /models/{id}/extractions/active"),
    **_routes(R_MODEL_ADMIN, "GET /models/local-cache/list", "GET /models/tasks/{id}"),
    **_routes(R_BULK_LABEL, "GET /labeling", "GET /labeling/models/available",
              "GET /labeling/{id}",
              "GET /labeling/{id}/available-judges"),
    **_routes(R_NEURONPEDIA,
              "GET /neuronpedia/export/{id}", "GET /neuronpedia/export/{id}/download",
              "GET /neuronpedia/exports", "GET /neuronpedia/local-status", "GET /neuronpedia/push-local",
              "GET /neuronpedia/push-local/{id}"),
    **_routes(R_TASK_QUEUE_ADMIN, "GET /task-queue/failed"),
    **_routes(R_CAPTURE_READ, "GET /circuit-capture/{id}"),
    **_routes(R_DISCOVERY_LIST, "GET /circuit-discovery"),
    **_routes(R_PROBE_EXPORT, "GET /probe-monitors/probes/{id}/export"),
    **_routes(R_PROBE_WEIGHTS, "GET /probe-monitors/probes/{id}/definition/weights",
              "GET /probe-monitors/probes/{id}/definition/steer-parity"),
    **_routes(R_PURGE, "DELETE /probe-monitors/datasets/{id}", "POST /probe-monitors/datasets/purge",
              "POST /probe-monitors/datasets/purge/plan", "GET /probe-monitors/dataset-purges"),
    **_routes(R_VIEW_LIST_WHOLE, "GET /probe-monitors/datasets"),
    **_routes(R_RUN_LIST_WHOLE, "GET /probe-monitors/runs"),
    **_routes(R_VERSION, "GET /version"),
    **_routes(R_ENV_WRITE, "PUT /environment/{key}", "DELETE /environment/{key}"),
    **_routes(R_ENV_HISTORY, "GET /environment/history"),
    **_routes(R_CONFIRM_POSITIVE, "POST /probe-monitors/datasets/{id}/confirm-positive"),
    **_routes(R_SPOT_TEXT, "GET /probe-monitors/spot-checks/{id}/items",
              "GET /probe-monitors/spot-checks/{id}/disagreements.jsonl"),
    **_routes(R_SPOT_ADMIN, "POST /probe-monitors/spot-checks/{id}/pin"),
    **_routes(R_BLEND_PRUNE, "POST /probe-monitors/blend-reports/{id}/prune-rows"),
    # 044 FTASKS 4.4 / 14.2: `POST /wsp/captures` (and its preflight) and `POST /wsp/candidates/import` left this
    # list with `capture_wsp_heldout` and `import_wsp_candidate`.
    # ENH-014 PW3a FR-3a.18: `build_wsp_bundle` calls POST /wsp/bundles (integration, train W-ENH014: the row left).
    **_routes(R_WSP_PHASE2, "GET /wsp/captures", "GET /wsp/bundles/{id}/summary"),
    # ENH-014 PW3a FR-3a.19, FR-3a.20 (train W-ENH014c): the five experiment routes left with `manage_wsp_experiment`
    # and `import_wsp_candidate(experiment_id=…)`.
    **_routes(R_WSP_UI, "GET /wsp/bundles", "GET /wsp/editor-endpoints"),
    **_routes(R_WSP_SERVICE, "GET /wsp/bundles/{id}", "GET /wsp/bundles/{id}/sensitivity",
              "GET /wsp/bundles/{id}/files/{name}", "POST /wsp/score"),
    **_routes(R_WSP_OPERATOR, "POST /wsp/sensitivity-marks", "GET /wsp/sensitivity"),
    **_routes(R_BLEND_BYTES, "GET /probe-monitors/blend-reports/{id}/report.json"),
    **_routes(R_FAMILY_ZIP, "GET /probe-monitors/behaviours/{k}/family/export"),
    **_routes(R_CODE_RULE_DECIDE, "POST /code-rules/{sha}/revoke", "POST /code-rules/{sha}/approve"),
    **_routes(R_CODE_RULE_READ, "GET /code-rules/{sha}"),
    **_routes(R_JLENS_GATE_OPERATOR, "POST /jlens/gate"),
    **_routes(R_JLENS_SERVICE_EXPORTS, "GET /jlens/handoffs/{id}/document", "GET /jlens/handoffs/{id}/lens"),
    **_routes(R_CLUSTER_CONSTANTS, "GET /steering/cluster-constants"),
}

HTTP = {"get", "post", "put", "patch", "delete"}


def _served(app=None) -> set[tuple[str, str]]:
    if app is None:
        from src.main import app
    return {
        (method.upper(), normalise(path))
        for path, operations in app.openapi()["paths"].items()
        for method in operations
        if method in HTTP
    }


@pytest.fixture(scope="module")
def served() -> set[tuple[str, str]]:
    return _served()


@pytest.fixture(scope="module")
def covered() -> dict[tuple[str, str], set[str]]:
    mp = pytest.MonkeyPatch()
    try:
        # ENH-014 D11a (train W-7): the DEPLOYED set, every switch read from `k8s/base/mcp.yaml`. This forced
        # `MCP_STEERING_APPROVAL=true` ("a route is covered if ANY deployable build reaches it"), and counted every
        # category, `admin` included, which no deployment enabled.
        registered = deployed_tools(mp)
    finally:
        mp.undo()
    return called_routes(registered, "miworkbench", API)


def uncovered(served, covered) -> set[tuple[str, str]]:
    return {key for key in served if key not in covered and key not in MIWORKBENCH_ROUTE_EXEMPT}


class TestTheProbeCanSee:
    """A blind probe agrees with everything: each half must see a known-true value first."""

    def test_the_served_table_is_populated_and_has_the_new_route(self, served):
        assert len(served) > 300, len(served)
        assert ("GET", f"{API}/probe-monitors/datasets/{{}}") in served

    def test_known_tools_map_to_their_routes(self, covered):
        assert "list_probe_monitors" in covered[("GET", f"{API}/probe-monitors/probes")]
        assert "start_probe_training_run" in covered[("POST", f"{API}/probe-monitors/runs")]
        # Through a helper that receives the path as an argument:
        assert "steer_sweep" in covered[("POST", f"{API}/steering/async/sweep")]
        # The approval reader (in `read` since MCP gap G10, so it needs no steering switch) is reached:
        assert "get_approval_status" in covered[("GET", f"{API}/mcp/approvals/{{}}")]

    def test_every_client_call_path_was_readable(self):
        assert unreadable_calls() == []

    def test_only_the_howto_tool_calls_nothing(self):
        silent = sorted(name for name, routes in tool_routes().items() if not routes)
        assert silent == ["miworkbench_howto"], silent


class TestEveryServedRouteIsAccountedFor:
    def test_every_served_route_has_a_tool_or_a_reasoned_exemption(self, served, covered):
        missing = sorted(uncovered(served, covered))
        assert not missing, (
            f"{len(missing)} SERVED miWorkbench routes have no registered MCP tool and no exemption. "
            "Add a tool, or a reason in MISTUDIO_ROUTE_EXEMPT:\n  "
            + "\n  ".join(f"{m} {p}" for m, p in missing)
        )

    def test_no_exemption_names_a_route_nobody_serves(self, served):
        stale = sorted(key for key in MIWORKBENCH_ROUTE_EXEMPT if key not in served)
        assert not stale, f"exemptions for routes the app does not serve: {stale}"

    def test_no_route_is_both_called_and_exempted(self, covered):
        both = sorted(set(MIWORKBENCH_ROUTE_EXEMPT) & set(covered))
        assert not both, (
            f"exempted routes a registered tool now calls — remove the exemption: "
            f"{[(k, sorted(covered[k])) for k in both]}"
        )

    def test_every_exemption_has_a_reason(self):
        thin = [key for key, reason in MIWORKBENCH_ROUTE_EXEMPT.items() if len(reason.strip()) < 40]
        assert not thin, thin

    def test_every_covered_route_is_served(self, served, covered):
        """The other direction (test_mcp_tools_call_real_routes.py checks it over every module;
        this checks it over the REGISTERED set the parity is computed from)."""
        dangling = sorted((k, sorted(v)) for k, v in covered.items() if k not in served)
        assert not dangling, dangling


#: 050 FR-050.32 (FTASKS 8.5): every route the J-lens gate feature added, and the ONE tool that must reach it. The
#: generic guard above passes when ANY tool reaches a route; this pins the right one, so a route re-pointed to another
#: tool, or a tool dropped from its category, fails by name.
JLENS_GATE_ROUTES = {
    ("POST", f"{API}/jlens/gate-requests"): "record_jlens_gate",
    ("GET", f"{API}/jlens/artifacts/{{}}/gate"): "get_jlens_gate",
    ("POST", f"{API}/jlens/overrides"): "request_jlens_override",
    ("POST", f"{API}/jlens/overrides/{{}}/revoke"): "revoke_jlens_override",
    ("GET", f"{API}/jlens/overrides"): "list_jlens_overrides",
    ("POST", f"{API}/jlens/replication-runs"): "start_jlens_replication_run",
    ("POST", f"{API}/jlens/pass-at-k"): "start_jlens_pass_at_k",
    ("GET", f"{API}/jlens/watchlists"): "list_jlens_watchlists",
    ("GET", f"{API}/jlens/watchlists/{{}}"): "get_jlens_watchlist",
    ("POST", f"{API}/jlens/watchlists/{{}}/versions"): "new_jlens_watchlist_version",
    ("POST", f"{API}/jlens/watchlists/{{}}/calibrate"): "calibrate_jlens_watchlist",
    ("POST", f"{API}/jlens/swap-demos"): "save_jlens_swap_demo",
    ("GET", f"{API}/jlens/swap-demos"): "list_jlens_swap_demos",
    ("POST", f"{API}/jlens/swap-demos/{{}}/runs"): "run_jlens_swap_demo",
    ("POST", f"{API}/jlens/annotations/import-labels"): "import_jlens_annotation_labels",
    ("DELETE", f"{API}/jlens/annotations/verdicts"): "remove_jlens_annotation_verdicts",
    ("GET", f"{API}/jlens/artifacts/{{}}/replication-reports"): "list_jlens_replication_reports",
    ("GET", f"{API}/jlens/reports/replication"): "get_jlens_replication_report",
}


class TestTheJLensGateRoutesHaveTheirTools:
    def test_each_new_route_is_served_and_reached_by_its_tool(self, served, covered):
        for key, tool in JLENS_GATE_ROUTES.items():
            assert key in served, key
            assert tool in covered.get(key, set()), (key, tool, sorted(covered.get(key, set())))

    def test_the_operators_gate_route_is_the_only_exempt_one(self, served):
        # Besides the operator's gate route, only BR-135's two service exports (refused to every agent) are exempt.
        jlens_exempt = sorted(k for k in MIWORKBENCH_ROUTE_EXEMPT if k[1].startswith(f"{API}/jlens/"))
        assert jlens_exempt == [("GET", f"{API}/jlens/handoffs/{{}}/document"), ("GET", f"{API}/jlens/handoffs/{{}}/lens"),
                                ("POST", f"{API}/jlens/gate")], jlens_exempt


def test_a_route_with_no_tool_IS_reported():
    """Negative control baked in: a served route nobody calls must surface as uncovered."""

    class _App:
        @staticmethod
        def openapi():
            return {"paths": {f"{API}/__parity_dummy": {"get": {}}}}

    assert uncovered(_served(_App), {}) == {("GET", f"{API}/__parity_dummy")}
