"""Route → tool parity for miServer: every route miServer's LIVE app serves is called by a REGISTERED
`millm_*` tool, or carries a written reason it is not (MCP gap closure, 2026-10-18).  (p9: keep, rename history)

CROSS-REPO. The served half is miServer's own `create_app().openapi()["paths"]`, built by miServer's
interpreter in miServer's checkout (`MISERVER_REPO`, else the `miServer` sibling of this repo; interpreter
`MISERVER_PYTHON`, else `<miServer>/venv/bin/python`). Never a scrape of miServer's router files: a scrape
reads what the source says, the app serves what it registered. When the sibling or its
interpreter is absent this SKIPS LOUDLY, and FAILS under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` —
an unverified parity is not a verified one.

The covered half is the same as miWorkbench's parity guard: the routes REGISTERED tools call
(`src/mcp_server/route_map.py`), membership from the built server's `list_tools()`.

Controls (recorded in the 2026-10-19 hand-back; restored from saved bytes):
  C3 drop `miserver_probes` from MISERVER_CATEGORY_MODULES → test 1 red (the probe routes)
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from tests.support.live_registry import called_routes, normalise, deployed_tools
from tests.support.sibling_repos import miserver_repo, miserver_package, miserver_python
from tests.support.cross_repo import require_cross_repo

# ── reasons ──────────────────────────────────────────────────────────────────────────────────

M_WEIGHTS = ("miServer Feature 31 D26: /api/weights/* is miForge's weight-attachment and step-barrier "
             "protocol, not an MCP surface; miserver_status reports the `weights` block")
M_CHECKPOINTS = ("miServer Feature 32 non-goal (§9): no MCP tools for checkpoint save/load/lineage — "
                 "they replace the served weights with a hash-verified checkpoint")
M_ADAPTERS = "miServer Feature 33 D16: adapter serving has neither an admin UI control nor MCP tools"
M_HF_TOKEN = ("credentials never via MCP (decision D1): the HuggingFace token is saved and cleared on miServer's "
              "Settings page only (miServer refuses an agent's save or clear, contract v1.35) and downloads use it "
              "server-side; agents check it with miserver_test_hf_token (ENH-014 PW1), so the test route is not "
              "exempt")
M_SAES = ("the attachment reads, one SAE's metadata and its compatibility check are admin-UI reads (miserver_list_saes "
          "carries the attachment), and POST /api/saes/monitoring is the deprecated alias of "
          "POST /api/monitoring/configure (PW1 Q-E1: COVERED through miserver_monitoring). Download, preview, cancel, "
          "delete (miserver_sae) and global steering (miserver_steering) have tools since ENH-014 PW1, as listing, "
          "attaching and detaching do since v1.34, so those routes are not exempt")
M_MONITORING = ("the activation history and per-feature statistics reads are an admin-UI dashboard (and the "
                "sensing tools are the agent-facing detection surface); configure, enable, clearing, resetting and "
                "the top features have miserver_monitoring since ENH-014 PW1, so those routes are not exempt")
M_HEALTH = ("liveness/readiness, Prometheus metrics, version, GPU and breaker telemetry for "
            "orchestrators and dashboards; miserver_status (/api/health/detailed) is the agent's "
            "one-call status and the gate probes liveness itself")
# ENH-014 PW1 (train PW1r): the breaker reset (miserver_reset_breaker), the model lock (miserver_model_lock) and the
# per-cluster dial (miserver_set_intensity cluster_id) have tools, so M_BREAKER_RESET, M_LOCK and M_CLUSTER_ADMIN went.
M_PROFILES_CRUD = ("the one-row and active-profile reads: miserver_list_profiles lists every row and miserver_status "
                   "names the active one. Creating, saving the current steering, importing and exporting have "
                   "miserver_profile since ENH-014 PW1, as editing and deleting do since v1.34")
M_OPENAI_MODELS = ("the OpenAI-compatible model listing; miserver_list_models reads the management "
                   "view with residency, quantization, served names and the actual context")
M_FILES_ADMIN = ("batch-file and batch listing reads (list, read metadata); the batch tools track the ids they "
                 "create and page results with miserver_batch_results. Deleting a file has miserver_delete_batch_file "
                 "since ENH-014 PW1")


M_SESSIONS = ("ENH-005 / miServer 036 recorded probe sessions hold users' prompt and reply text; they "
              "are read by miWorkbench's backend for session spot-checks (038, services/miserver_read.py), "
              "not exposed to agents; deleting one is miserver_delete_probe_session since ENH-014 PW1 (it waits for "
              "the operator in miServer, decision D7). Agents start "
              "and read spot-checks with the probe spot-check tools. The session LIST (metadata only) is "
              "read by miserver_probe_sessions (O11, operator 2026-11-28), so it is not exempt")
# ENH-006 D54 (2026-10-24): the M_PROBE_CAPACITY exemptions are GONE — `miserver_probe_capacity` reads,
# `millm_request_probe_limits` and `millm_measure_probe_capacity` proxy the two writes behind miWorkbench's operator
# approval (`mcp_server/tools/miserver_behaviours.py`).


M_APPROVAL_DECISIONS = ("ENH-008 (D1, OSD-56 applied in miServer): approving or rejecting a request is the "
                        "OPERATOR's, in miServer's Approvals page; miServer refuses either route to any caller "
                        "sending X-miLLM-Agent (403 approval_operator_only), and every request miWorkbench's "
                        "client sends carries that header. Agents read the queue with miserver_list_approvals "
                        "and miserver_get_approval_status")


M_APPROVAL_ACTIONS = ("ENH-008: not a tool of its own — every relayed tool reads it FIRST through "
                      "tools/miserver_approvals.ApprovalQueueCheck (fail closed: a miServer without the queue is "
                      "refused and sent nothing). The AST walk follows helpers in the tool's own module only; "
                      "the call, its order and its count are asserted in test_miserver_approvals_relay.py")


def _routes(reason: str, *pairs: str) -> dict[tuple[str, str], str]:
    out = {}
    for pair in pairs:
        method, path = pair.split(" ", 1)
        out[(method, normalise(path))] = reason
    return out


M_ENV_WRITES = ("ENH-003 D5 / ENH-006 D75-D76 (miServer contract v1.23): the per-key writes are the "
                "operator's, on miServer's Settings page. An agent's write of a telemetry key is gated "
                "in miServer (telemetry_write) and reached through miserver_set_telemetry, which calls "
                "PUT /api/environment with TELEMETRY_* keys only; agents read every setting with "
                "miserver_get_environment / miserver_get_environment_history")

M_WEIGHTS_UPLOAD = ("069 / miServer 055 FR-055.24: the weights file is streamed miWorkbench → miServer by "
                    "`miserver_upload_probe_weights`, which calls miWorkbench's send-weights route; tensor "
                    "bytes never pass through an agent, so no tool calls miServer's PUT directly")

M_CODING_AGENTS = ("ENH-020 058, 059: the endpoints a coding agent (Claude Code, Codex) uses AS its model, as "
                   "/v1/chat/completions serves chat clients. An MCP agent generates with miserver_generate; what "
                   "coding agents asked for is read with miserver_agent_endpoints_status (counts only)")


MISERVER_ROUTE_EXEMPT: dict[tuple[str, str], str] = {
    **_routes(M_CODING_AGENTS, "POST /v1/messages", "POST /v1/messages/count_tokens",
             "POST /v1/responses"),
    **_routes(M_WEIGHTS_UPLOAD, "PUT /api/probes/{probe_id}/weights"),
    **_routes(M_ENV_WRITES, "PUT /api/environment/{key}", "DELETE /api/environment/{key}"),
    **_routes(M_APPROVAL_DECISIONS, "POST /api/approvals/{id}/approve", "POST /api/approvals/{id}/reject",
             "POST /api/approvals/approve-batch"),  # ENH-006 D79/D81: operator-only, like a single approve
    **_routes(M_APPROVAL_ACTIONS, "GET /api/approvals/actions"),
    **_routes(M_WEIGHTS, "POST /api/weights/attach", "POST /api/weights/detach",
              "POST /api/weights/heartbeat", "POST /api/weights/quiesce",
              "POST /api/weights/resume", "POST /api/weights/commit-begin",
              "POST /api/weights/commit-end", "POST /api/weights/clear-stale",
              "GET /api/weights/status"),
    **_routes(M_CHECKPOINTS, "POST /api/weights/save", "POST /api/weights/load",
              "GET /api/weights/lineage"),
    **_routes(M_ADAPTERS, "POST /api/weights/adapter/load", "POST /api/weights/adapter/unload",
              "GET /api/weights/adapter"),
    **_routes(M_HF_TOKEN, "GET /api/settings/hf-token", "PUT /api/settings/hf-token",
              "DELETE /api/settings/hf-token"),
    **_routes(M_SAES, "GET /api/saes/attachment", "GET /api/saes/attachments", "POST /api/saes/monitoring",
              "GET /api/saes/{id}", "GET /api/saes/{id}/compatibility"),
    **_routes(M_MONITORING, "GET /api/monitoring/history", "GET /api/monitoring/statistics"),
    # `GET /api/health/gpus` is no longer exempt: gpu_preflight reads it (MCP gap G9, 2026-10-21).
    **_routes(M_HEALTH, "GET /api/health", "GET /api/health/ready",
              "GET /api/health/circuits", "GET /api/health/metrics",
              "GET /api/health/metrics/prometheus", "GET /api/health/version"),
    **_routes(M_PROFILES_CRUD, "GET /api/profiles/active", "GET /api/profiles/{id}"),
    **_routes(M_OPENAI_MODELS, "GET /v1/models", "GET /v1/models/{id}"),
    **_routes(M_FILES_ADMIN, "GET /v1/files", "GET /v1/files/{id}", "GET /v1/batches"),
    **_routes(M_SESSIONS, "GET /api/probes/sessions/{id}", "POST /api/probes/sessions/sample",
              "GET /api/probes/sessions/{id}/transcript"),
}

#: Feature 039 (X3, TI9): routes a registered tool calls that FastAPI serves OUTSIDE `paths` — so
#: they can never appear in `create_app().openapi()["paths"]`. Consulted ONLY by
#: `test_every_miserver_route_a_tool_calls_is_served`; `test_the_outside_paths_allowance_is_exact`
#: holds it to exactly this path, actually called by a registered tool.
MISERVER_CALLED_OUTSIDE_PATHS: dict[tuple[str, str], str] = {
    ("GET", "/openapi.json"): (
        "FastAPI serves its own OpenAPI document outside `paths`; miserver_recalibrate_probe reads it "
        "to detect which identity fields miServer's ProbeRecalibrationRequest takes (039 D3 (a), "
        "the miserver_read.OPENAPI pattern), cached per process"
    ),
}

#: Read by miServer's interpreter in miServer's checkout. `-B`: never write bytecode into a sibling.
def _dump(pkg: str) -> str:
    """The script, for miServer's package `pkg` (`millm`, or `miserver` after its P8 rename)."""  # p9: keep, miServer's package before P8 (either spelling is read)
    return (
        "import json\n"
        f"from {pkg}.main import create_app\n"
        "paths = create_app().openapi()['paths']\n"
        "print('@@ROUTES@@' + json.dumps(sorted([m.upper(), p] for p, ops in paths.items() "
        "for m in ops if m in ('get', 'post', 'put', 'patch', 'delete'))))\n"
    )


def _absent(reason: str) -> None:
    if require_cross_repo():
        pytest.fail("MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1 but the miServer parity guard cannot run: "
                    + reason)
    pytest.skip("CROSS-REPO, SKIPPED LOUDLY: " + reason)


@pytest.fixture(scope="module")
def miserver_served() -> set[tuple[str, str]]:
    repo = miserver_repo()
    python = miserver_python(repo)
    pkg = miserver_package(repo)
    if pkg is None:
        _absent(f"no miServer checkout at {repo} (set MISERVER_REPO)")
    if not python.is_file():
        _absent(f"no miServer interpreter at {python} (set MISERVER_PYTHON)")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DATABASE_URL", "PYTHONPATH"))}
    proc = subprocess.run(
        [str(python), "-B", "-c", _dump(pkg)], cwd=repo, env=env, capture_output=True, text=True,
        timeout=240,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("@@ROUTES@@")]
    if proc.returncode != 0 or not lines:
        # The checkout and interpreter exist, so a failure to build the app is a real failure,
        # not an absence: report it rather than skip.
        pytest.fail(f"miServer's app did not build (rc={proc.returncode}):\n{proc.stderr[-2000:]}")
    return {(m, normalise(p)) for m, p in json.loads(lines[0][len("@@ROUTES@@"):])}


@pytest.fixture(scope="module")
def covered() -> dict[tuple[str, str], set[str]]:
    mp = pytest.MonkeyPatch()
    try:
        registered = deployed_tools(mp)
    finally:
        mp.undo()
    return called_routes(registered, "miserver")


def uncovered(served, covered) -> set[tuple[str, str]]:
    return {key for key in served if key not in covered and key not in MISERVER_ROUTE_EXEMPT}


def test_the_probe_can_see(miserver_served, covered):
    assert len(miserver_served) > 100, len(miserver_served)
    assert ("POST", "/v1/completions") in miserver_served
    assert "miserver_score_completion" in covered[("POST", "/v1/completions")]
    assert "miserver_embeddings" in covered[("POST", "/v1/embeddings")]


def test_every_served_miserver_route_has_a_tool_or_a_reasoned_exemption(miserver_served, covered):
    missing = sorted(uncovered(miserver_served, covered))
    assert not missing, (
        f"{len(missing)} routes miServer SERVES have no registered millm_* tool and no exemption. "
        "Add a tool, or a reason in MILLM_ROUTE_EXEMPT:\n  "
        + "\n  ".join(f"{m} {p}" for m, p in missing)
    )


def test_every_miserver_route_a_tool_calls_is_served(miserver_served, covered):
    dangling = sorted((k, sorted(v)) for k, v in covered.items()
                      if k not in miserver_served and k not in MISERVER_CALLED_OUTSIDE_PATHS)
    assert not dangling, f"millm_* tools call routes miServer does not serve: {dangling}"


def test_no_exemption_is_stale_or_contradicted(miserver_served, covered):
    stale = sorted(k for k in MISERVER_ROUTE_EXEMPT if k not in miserver_served)
    assert not stale, f"exemptions for routes miServer does not serve: {stale}"
    both = sorted(set(MISERVER_ROUTE_EXEMPT) & set(covered))
    assert not both, f"exempted routes a tool now calls — remove the exemption: {both}"


def test_every_exemption_has_a_reason():
    thin = [key for key, reason in MISERVER_ROUTE_EXEMPT.items() if len(reason.strip()) < 40]
    assert not thin, thin


def test_a_route_with_no_tool_IS_reported():
    assert uncovered({("GET", "/api/__parity_dummy")}, {}) == {("GET", "/api/__parity_dummy")}


def test_the_outside_paths_allowance_is_exact(covered):
    """X3/TI9: the allowance names exactly `GET /openapi.json`, with a reason, and a REGISTERED tool
    actually calls it — a stale allowance would excuse a route nothing reads."""
    assert set(MISERVER_CALLED_OUTSIDE_PATHS) == {("GET", "/openapi.json")}
    assert all(len(reason.strip()) >= 40 for reason in MISERVER_CALLED_OUTSIDE_PATHS.values())
    for key in MISERVER_CALLED_OUTSIDE_PATHS:
        assert key in covered, f"no registered tool calls {key}: the allowance is stale"
    assert "miserver_recalibrate_probe" in covered[("GET", "/openapi.json")]
