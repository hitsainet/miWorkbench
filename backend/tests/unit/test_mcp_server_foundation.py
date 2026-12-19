"""Unit tests for the MCP server foundation (Feature 010 Phase 5/6)."""

import anyio
import httpx
import pytest

from src.mcp_server.client import BackendError, MiWorkbenchClient
from src.mcp_server.config import MCPSettings
from src.mcp_server.server import build_server, wrap_tool_with_audit


def make_settings(**overrides) -> MCPSettings:
    defaults = dict(auth_token="secret-token", _env_file=None)
    defaults.update(overrides)
    return MCPSettings(**defaults)


class TestConfig:
    def test_default_categories_exclude_admin(self):
        cats = make_settings().enabled_categories()
        assert "admin" not in cats
        # An EXACT set, deliberately: widening the default surface should be a
        # decision someone makes, not something a new module does by existing.
        # `models` is here because those tools talk only to miWorkbench's own API,
        # and an opt-in category is unreachable for any agent that does not
        # already know to ask for it.
        # `probe_monitors` (033) is on by default: four of its five tools are reads, and the two
        # writes go through the evidence gate — a build below rung 2 is refused without an
        # acknowledgement, and publishing resolves its credential server-side. An opt-in category
        # is unreachable for any agent that does not already know to ask for it, which for an
        # export surface means the probes nobody can serve.
        # `wsp` (ENH-010 044): its two tools start nothing without the operator — each files an approval its
        # route spends — so being on by default exposes requests, never unapproved work.
        # `saes` (ENH-014 PW3a), `presets` and `settings` (PW3b): on by default by the PW3 FPRD's decision Q-D1 (a); each
        # gated action waits for the operator in its route (Q-C1 (a)), and each delete needs its acknowledgement.
        assert {"read", "groups", "steering", "labeling", "experiments",
                "profiles", "circuits", "jlens", "jobs", "models",
                "probe_monitors", "wsp", "saes", "presets", "settings"} == cats
        # Unified MCP categories are opt-in only
        assert not any(c.startswith(("millm_", "miserver_")) for c in cats)

    def test_an_unknown_category_is_dropped_not_honoured(self):
        """Fail-closed is preserved: an unrecognised name enables NOTHING.

        This is the half that must never change. Whether the server crashes or
        continues, a category it does not recognise must not turn tools on.
        """
        cats = make_settings(tool_categories="read,bogus").enabled_categories()
        assert cats == {"read"}
        assert "bogus" not in cats

    def test_an_unknown_category_no_longer_crashes_the_server(self):
        """It used to raise, which made every category addition a guaranteed
        crashloop window.

        The manifest and the image ship on DIFFERENT SCHEDULES — ArgoCD syncs
        k8s/base/mcp.yaml in minutes, the backend image takes about nine — so
        in that gap the new manifest runs against an image whose
        VALID_CATEGORIES predates it. Adding `models` and `miserver_models` did
        exactly that: six restarts, and only the rolling update kept a healthy
        pod serving. A config that becomes valid on its own in minutes must not
        be able to take the server down.

        Nothing is lost: a typo in the DEPLOYED manifest is caught in CI by
        test_every_deployed_category_is_VALID, so the crash was a redundant
        second line of defence with an outage attached.
        """
        make_settings(tool_categories="read,bogus").enabled_categories()

    def test_the_unknown_name_is_reported_rather_than_silent(self):
        """The alternative to crashing must not be saying nothing — that is how
        a whole category goes missing unnoticed, which this repo has done."""
        settings = make_settings(tool_categories="read,bogus")
        assert settings.unknown_categories() == {"bogus"}
        assert settings.requested_categories() == {"read", "bogus"}

    def test_a_wholly_unknown_list_yields_no_categories(self):
        """Not an exception, but not a full tool surface either."""
        assert make_settings(tool_categories="bogus,nonsense").enabled_categories() == set()

    def test_admin_is_retired(self):
        """ENH-014 D11 (train W-7): `admin` is no category any more; a list naming it is warned about and the name
        dropped, like any unknown name. Its two deletes are in `read` and `experiments`, behind an approval."""
        settings = make_settings(tool_categories="read,admin")
        assert settings.enabled_categories() == {"read"}
        assert settings.unknown_categories() == {"admin"}


class TestStartupGuard:
    def test_empty_token_refuses_startup(self):
        with pytest.raises(SystemExit, match="MCP_AUTH_TOKEN is required"):
            build_server(make_settings(auth_token=""))

    def test_anonymous_flag_does_NOT_allow_an_empty_token_over_http(self):
        """MIS-E2E-150. This test PINNED the defect.

        It asserted that `MCP_ALLOW_ANONYMOUS` alone satisfies the startup guard
        — which is exactly the hole. `__main__.py` then adds
        `BearerAuthMiddleware` only when a token is set, otherwise it logs a
        warning and serves on `settings.host`, default `0.0.0.0`. So an operator
        following the manual's own troubleshooting remedy got a LAN-reachable
        UNAUTHENTICATED MCP server exposing `delete_circuit`, GPU steering and
        label write-back.

        Both the manual ("bearer token always required") and the guard's own
        error message ("for local stdio development only") stated the rule.
        Nothing enforced it, and this test certified the unenforced version.
        """
        with pytest.raises(SystemExit, match="stdio"):
            build_server(make_settings(auth_token="", allow_anonymous=True))

    def test_anonymous_flag_allows_an_empty_token_over_stdio(self):
        """The case the flag exists for, and the only one it now covers."""
        mcp, _client = build_server(
            make_settings(auth_token="", allow_anonymous=True), stdio=True
        )
        assert mcp is not None

    def test_stdio_allows_empty_token(self):
        mcp, client = build_server(make_settings(auth_token=""), stdio=True)
        assert mcp is not None


class TestCategoryGating:
    def _tool_names(self, settings: MCPSettings) -> set[str]:
        mcp, _ = build_server(settings)

        async def collect():
            return {t.name for t in await mcp.list_tools()}

        return anyio.run(collect)

    def test_default_catalog(self):
        names = self._tool_names(make_settings())
        assert "search_features" in names
        assert "compute_feature_groups" in names
        assert "steer_sweep" in names
        assert "update_feature_label" in names
        # ENH-014 D11 (train W-7): the two unrecoverable deletes are on by default, in their domains, each behind an
        # operator approval on every call (test_unrecoverable_deletes_wait.py), no longer behind an off category.
        assert {"delete_extraction", "delete_experiment"} <= names
        # G10 (2026-10-21): the approval READ is registered whatever the approval flags say —
        # probe-run and model-load approvals exist with steering approval off.
        assert "get_approval_status" in names

    def test_read_only_exposure(self):
        names = self._tool_names(make_settings(tool_categories="read"))
        assert "get_feature" in names
        assert "steer_compare" not in names
        assert "update_feature_label" not in names

    def test_the_deletes_and_the_approval_reader_are_in_read_and_experiments(self):
        names = self._tool_names(make_settings(tool_categories="read,experiments"))
        assert {"delete_extraction", "delete_experiment", "get_approval_status"} <= names
        assert "delete_experiment" not in self._tool_names(make_settings(tool_categories="read"))

    def test_audit_wrapper_preserves_tools(self):
        mcp, _ = build_server(make_settings())
        wrap_tool_with_audit(mcp)

        async def collect():
            return await mcp.list_tools()

        tools = anyio.run(collect)
        assert len(tools) > 30


class TestClientErrorPassthrough:
    def _client_with_response(self, status_code: int, json_body=None, text=""):
        def handler(request: httpx.Request) -> httpx.Response:
            if json_body is not None:
                return httpx.Response(status_code, json=json_body)
            return httpx.Response(status_code, text=text)

        client = MiWorkbenchClient("http://backend:8000")
        client._http = httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://backend:8000/api/v1"
        )
        return client

    def test_503_detail_passed_verbatim(self):
        client = self._client_with_response(
            503, json_body={"detail": "No model loaded on labeling endpoint"}
        )

        async def call():
            with pytest.raises(BackendError) as exc_info:
                await client.get("/labeling/models/available")
            return exc_info.value

        err = anyio.run(call)
        assert err.status_code == 503
        assert "No model loaded" in str(err)

    def test_structured_409_detail_preserved(self):
        detail = {"code": "PROTECTED_LABEL", "message": "protected", "hint": "override"}
        client = self._client_with_response(409, json_body={"detail": detail})

        async def call():
            with pytest.raises(BackendError) as exc_info:
                await client.patch("/features/x", json_body={})
            return exc_info.value

        err = anyio.run(call)
        assert err.detail == detail
        assert "PROTECTED_LABEL" in str(err)

    def test_success_returns_json(self):
        from tests.support.fake_clients import workbench_answer

        body = workbench_answer("GET", "/api/v1/extractions", {"data": []})  # the route's own shape (046 7.3)
        client = self._client_with_response(200, json_body=body)

        async def call():
            return await client.get("/extractions")

        assert anyio.run(call) == body


class TestBearerMiddleware:
    @pytest.fixture()
    def app_client(self):
        from starlette.applications import Starlette
        from starlette.responses import JSONResponse
        from starlette.routing import Route

        from src.mcp_server.server import BearerAuthMiddleware

        async def ok(request):
            return JSONResponse({"ok": True})

        async def health(request):
            return JSONResponse({"status": "ok"})

        app = Starlette(routes=[Route("/mcp", ok, methods=["GET"]), Route("/health", health)])
        app.add_middleware(BearerAuthMiddleware, token="secret-token")
        transport = httpx.ASGITransport(app=app)
        return httpx.AsyncClient(transport=transport, base_url="http://test")

    def test_missing_token_401(self, app_client):
        async def call():
            return await app_client.get("/mcp")

        assert anyio.run(call).status_code == 401

    def test_wrong_token_401(self, app_client):
        async def call():
            return await app_client.get("/mcp", headers={"Authorization": "Bearer nope"})

        assert anyio.run(call).status_code == 401

    def test_correct_token_ok(self, app_client):
        async def call():
            return await app_client.get(
                "/mcp", headers={"Authorization": "Bearer secret-token"}
            )

        assert anyio.run(call).status_code == 200

    def test_health_exempt(self, app_client):
        async def call():
            return await app_client.get("/health")

        assert anyio.run(call).status_code == 200


class TestSteeringSlotRelease:
    """Regression: in-flight slots must release on the backend's real terminal
    states (nested status.status of success/failure/revoked), not the
    non-existent flat 'completed' — the old check leaked slots until the
    concurrency guardrail locked out all steering (2026-07-14)."""

    def _run_tool(self, mcp, name, args):
        import anyio

        async def call():
            return await mcp.call_tool(name, args)

        return anyio.run(call)

    def _poll(self, monkeypatch, task_id, body):
        """`get_steering_result` over the real client and a per-route fake (046 FTASKS 3.4: no mock client)."""
        from src.mcp_server.server import build_server
        from tests.support import mcp_drive

        from tests.support.fake_clients import workbench_answer

        body = workbench_answer("GET", f"/api/v1/steering/async/result/{task_id}", body)  # its contract's shape
        backend = mcp_drive.RouteBackend().answer("GET", "/api/v1/steering/async/result/{}", body)
        with mcp_drive.patched_routes(monkeypatch, backend):
            mcp, _client = build_server(make_settings(tool_categories="steering"))
            self._run_tool(mcp, "get_steering_result", {"task_id": task_id})
        assert [p for m, p, _b in backend.calls if m == "GET" and "steering" in p] == [
            f"/api/v1/steering/async/result/{task_id}"]

    def test_terminal_poll_releases_slot(self, monkeypatch):
        from src.mcp_server.tools import steering as steering_tools

        steering_tools._inflight.clear()
        steering_tools._inflight.add("task-x")
        self._poll(monkeypatch, "task-x", {"task_id": "task-x", "status": {"status": "success"}, "result": {}})
        assert "task-x" not in steering_tools._inflight

    def test_non_terminal_poll_keeps_slot(self, monkeypatch):
        from src.mcp_server.tools import steering as steering_tools

        steering_tools._inflight.clear()
        steering_tools._inflight.add("task-y")
        self._poll(monkeypatch, "task-y", {"task_id": "task-y", "status": {"status": "started"}, "result": None})
        assert "task-y" in steering_tools._inflight
        steering_tools._inflight.clear()
