"""Unit tests for the unified-MCP miServer integration (miServer Feature 9,
cross-repo): envelope-unwrapping client, health gate, tool smoke tests with a
mocked client, and the deployment-topology matrix."""

from unittest.mock import AsyncMock, MagicMock, patch

import anyio
import httpx
import pytest

from src.mcp_server.client import BackendError
from src.mcp_server.config import MCPSettings
from src.mcp_server.health_gate import HealthGate, gated
from src.mcp_server.miserver_client import MiServerClient
from src.mcp_server.server import build_server
from tests.support.cross_repo import require_cross_repo
from tests.support.external_ctx import make_ctx
from tests.support.mcp_drive import OffContractTransport
from tests.support.miserver_fakes import complete_def
from tests.support.sibling_repos import miserver_repo

#: 046 WT3: the client tests' fakes are deliberately outside the routes' contracts (not judged).
CLIENT_MECHANICS = "the client's own mechanics (headers, the envelope unwrap, errors) over arbitrary bodies; each route's answer shape is proven by test_relay_output_schemas.py with miServer's recorded answers"


def make_settings(**overrides) -> MCPSettings:
    defaults = dict(auth_token="secret-token", _env_file=None)
    defaults.update(overrides)
    return MCPSettings(**defaults)


def make_client(handler) -> MiServerClient:
    client = MiServerClient("http://millm:8000")
    client._http = httpx.AsyncClient(
        transport=OffContractTransport(handler, CLIENT_MECHANICS), base_url="http://millm:8000"
    )
    return client


# =============================================================================
# MiServerClient — envelope unwrap (contract §2)
# =============================================================================


class TestMiServerClient:
    def test_success_envelope_returns_data_only(self):
        def handler(request):
            return httpx.Response(200, json={
                "success": True, "data": {"clusters": [1, 2]}, "error": None})

        result = anyio.run(make_client(handler).get, "/api/clusters")
        assert result == {"clusters": [1, 2]}  # no {"success": …} leak

    def test_error_envelope_raises_backend_error_with_code(self):
        def handler(request):
            return httpx.Response(422, json={
                "success": False, "data": None,
                "error": {"code": "VALIDATION_ERROR",
                          "message": "meaningless steering",
                          "details": {"d_sae": 100}}})

        with pytest.raises(BackendError) as exc:
            anyio.run(make_client(handler).post, "/api/clusters/x/activate")
        assert exc.value.detail["code"] == "VALIDATION_ERROR"
        assert "meaningless" in exc.value.detail["message"]

    def test_error_envelope_authoritative_even_on_200(self):
        """miServer's house style returns some caps as 200 + success=false."""
        def handler(request):
            return httpx.Response(200, json={
                "success": False, "data": None,
                "error": {"code": "PAYLOAD_TOO_LARGE", "message": "too big"}})

        with pytest.raises(BackendError) as exc:
            anyio.run(make_client(handler).post, "/api/clusters/import")
        assert exc.value.detail["code"] == "PAYLOAD_TOO_LARGE"

    def test_raw_get_bypasses_envelope(self):
        """Cluster export IS the artifact — no envelope, returned verbatim."""
        def handler(request):
            return httpx.Response(200, json={
                "kind": "mistudio.cluster-definition", "schema_version": "1"})

        result = anyio.run(make_client(handler).raw_get,
                           "/api/clusters/prof_x/export")
        assert result["kind"] == "mistudio.cluster-definition"

    def test_unreachable_raises_backend_error(self):
        def handler(request):
            raise httpx.ConnectError("refused")

        with pytest.raises(BackendError, match="unreachable"):
            anyio.run(make_client(handler).get, "/api/health/detailed")

    def test_repo_id_slash_not_double_encoded(self):
        seen = {}

        def handler(request):
            seen["path"] = request.url.path
            return httpx.Response(200, json={"success": True, "data": [],
                                             "error": None})

        anyio.run(make_client(handler).get,
                  "/api/clusters/hub/org/pack/definitions")
        assert seen["path"] == "/api/clusters/hub/org/pack/definitions"


# =============================================================================
# HealthGate (contract §3)
# =============================================================================


class TestHealthGate:
    @staticmethod
    def _stub_http(gate, responder):
        """Replace the gate's long-lived probe client (built in __init__)."""
        stub = MagicMock()
        stub.get = responder
        gate._http = stub

    def test_2xx_is_available_even_degraded(self):
        gate = HealthGate(product_urls={"miserver": "http://millm:8000"})
        self._stub_http(gate, AsyncMock(return_value=httpx.Response(
            200, json={"status": "degraded"})))
        ok, reason = anyio.run(gate.check, "miserver")
        assert ok is True and reason == "ok"

    def test_unhealthy_body_refuses(self):
        """Contract: available <=> 2xx AND status != 'unhealthy' (R1 fix)."""
        gate = HealthGate(product_urls={"miserver": "http://millm:8000"})
        self._stub_http(gate, AsyncMock(return_value=httpx.Response(
            200, json={"status": "unhealthy"})))
        ok, reason = anyio.run(gate.check, "miserver")
        assert ok is False and "unhealthy" in reason

    def test_3xx_refuses(self):
        """An ingress redirect fronting a dead backend is NOT available."""
        gate = HealthGate(product_urls={"miserver": "http://millm:8000"})
        self._stub_http(gate, AsyncMock(return_value=httpx.Response(
            307, headers={"location": "http://elsewhere"})))
        ok, reason = anyio.run(gate.check, "miserver")
        assert ok is False and "307" in reason

    def test_connection_failure_refuses_with_reason(self):
        gate = HealthGate(product_urls={"miserver": "http://millm:8000"})
        self._stub_http(gate, AsyncMock(
            side_effect=httpx.ConnectError("refused")))
        ok, reason = anyio.run(gate.check, "miserver")
        assert ok is False
        assert "ConnectError" in reason and "/api/health" in reason

    def test_ttl_caches_probe(self):
        gate = HealthGate(ttl_s=60.0, product_urls={"miserver": "http://millm:8000"})
        calls = []

        async def get(url):
            calls.append(url)
            return httpx.Response(200, json={"status": "healthy"})

        self._stub_http(gate, get)

        async def run():
            await gate.check("miserver")
            await gate.check("miserver")

        anyio.run(run)
        assert len(calls) == 1  # second check served from cache

    def test_miworkbench_product_probes_v1_system_health(self):
        gate = HealthGate(workbench_url="http://backend:8000")
        seen = []

        async def get(url):
            seen.append(url)
            return httpx.Response(200, json={"status": "healthy"})

        self._stub_http(gate, get)
        ok, _ = anyio.run(gate.check, "miworkbench")
        assert ok is True
        assert seen == ["http://backend:8000/api/v1/system/health"]

    def test_unconfigured_url_refuses(self):
        gate = HealthGate(product_urls={"miserver": ""})
        ok, reason = anyio.run(gate.check, "miserver")
        assert ok is False and "MISERVER_API_URL" in reason

    def test_gated_decorator_returns_structured_unavailable(self):
        gate = HealthGate(product_urls={"miserver": ""})

        @gated(gate, "miserver")
        async def tool():
            return {"data": 1}

        result = anyio.run(tool)
        assert result == {"unavailable": "miserver",
                          "reason": "MISERVER_API_URL is not configured"}


# =============================================================================
# Tool smoke tests (mocked client; gate open)
# =============================================================================


class _OpenGate(HealthGate):
    def __init__(self):
        super().__init__("http://millm:8000")

    async def check(self, product):
        return True, "ok"


def _cluster_document() -> dict:
    """A cluster definition every field of whose schema is filled (`docs/schemas/cluster-definition-v1.json`)."""
    import json
    from pathlib import Path

    from tests.support.answer_samples import sample

    schema = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "cluster-definition-v1.json")
                        .read_text(encoding="utf-8"))
    return sample(schema, schema)


def _register_and_get(module, tool_name, jlens_status=None):
    """The real client on per-route fakes in miServer's contract shapes (046 FTASKS 3.4), each verb recorded."""
    from mcp.server.mcpserver import MCPServer

    from tests.support.mcp_drive import RouteBackend, recorded_client
    from tests.support.miserver_fakes import answer

    backend = RouteBackend()
    for key in ("POST /api/clusters/import", "POST /api/clusters/hub/import", "PUT /api/clusters/active/intensity",
                "POST /api/sensing/{profile_id}/enable", "GET /api/sensing/events",
                "POST /api/profiles/{profile_id}/activate", "PUT /api/sensing/{profile_id}/config"):
        method, path = key.split(" ", 1)
        backend.answer(method, path, answer(key))
    backend.answer("GET", "/api/health/detailed", complete_def("DetailedHealthResponse", {"status": "healthy"}))
    backend.answer("GET", "/api/clusters/{}/export", _cluster_document())
    if jlens_status is not None:  # (status, body) for miServer's GET /api/jlens/status (contract v1.37)
        backend.answer("GET", "/api/jlens/status", jlens_status[1], status=jlens_status[0])
    mcp = MCPServer("test")
    miserver = recorded_client(MiServerClient("http://millm:8000"), backend, "http://millm:8000")
    module.register(mcp, miserver, _OpenGate(), make_ctx())
    tool = mcp._tool_manager._tools[tool_name]  # noqa: SLF001
    return tool, miserver


class TestToolSmoke:
    def test_import_xor_validation(self):
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters, "miserver_import_cluster")
        both = anyio.run(lambda: tool.run({"definition": {"kind": "x"},
                                           "repo_id": "org/pack"}, context=None))
        neither = anyio.run(lambda: tool.run({}, context=None))
        assert "exactly one source" in str(both)
        assert "exactly one source" in str(neither)
        miserver.post.assert_not_called()

    def test_import_inline_posts_document(self):
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters, "miserver_import_cluster")
        anyio.run(lambda: tool.run({"definition": {"kind": "d"},
                                    "activate": True}, context=None))
        args, kwargs = miserver.post.call_args
        assert args[0] == "/api/clusters/import"
        assert kwargs["json_body"] == {"kind": "d"}
        assert kwargs["activate"] == "true"

    def test_import_hub_requires_filename(self):
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters, "miserver_import_cluster")
        result = anyio.run(lambda: tool.run({"repo_id": "org/pack"}, context=None))
        assert "filename" in str(result)

    def test_status_hits_detailed_health(self):
        from src.mcp_server.tools import miserver_runtime

        tool, miserver = _register_and_get(miserver_runtime, "miserver_status", jlens_status=(404, {"detail": "no"}))
        out = anyio.run(lambda: tool.run({}, context=None))
        # 051 (contract v1.37): exactly two reads, health then the J-Lens block; a miServer without it (404) leaves
        # the block out.
        assert [c.args for c in miserver.get.calls] == [("/api/health/detailed",), ("/api/jlens/status",)]
        assert "jlens" not in out

    def test_status_passes_the_jlens_block_through(self):
        from src.mcp_server.tools import miserver_runtime

        from tests.support.miserver_fakes import answer

        sample = answer("GET /api/jlens/status")
        tool, miserver = _register_and_get(miserver_runtime, "miserver_status", jlens_status=(200, sample))
        out = anyio.run(lambda: tool.run({}, context=None))
        assert out["jlens"] == sample.get("data", sample) and out["status"] == "healthy"
        assert {"served_identity", "weights_may_change", "lenses"} <= set(out["jlens"])
        assert len(miserver.get.calls) == 2

    def test_status_jlens_block_unreadable_says_error(self):
        from src.mcp_server.tools import miserver_runtime

        tool, _ = _register_and_get(miserver_runtime, "miserver_status", jlens_status=(500, {"detail": "boom"}))
        out = anyio.run(lambda: tool.run({}, context=None))
        assert set(out["jlens"]) == {"error"}

    def test_set_intensity_puts_active_route(self):
        from src.mcp_server.tools import miserver_runtime

        tool, miserver = _register_and_get(miserver_runtime, "miserver_set_intensity")
        anyio.run(lambda: tool.run({"intensity": 1.2}, context=None))
        miserver.put.assert_awaited_once_with(
            "/api/clusters/active/intensity",
            json_body={"intensity": 1.2, "reapply": True})

    def test_export_uses_raw_get(self):
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters, "miserver_export_cluster")
        anyio.run(lambda: tool.run({"cluster_id": "prof_x"}, context=None))
        miserver.raw_get.assert_awaited_once_with("/api/clusters/prof_x/export")

    def test_sensing_tools_routes(self):
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_enable")
        anyio.run(lambda: tool.run({"profile_id": "prof_x"}, context=None))
        miserver.post.assert_awaited_once_with("/api/sensing/prof_x/enable")


# =============================================================================
# Topology matrix (FR-9.4)
# =============================================================================


class TestTopology:
    def _tool_names(self, mcp):
        return {t.name for t in mcp._tool_manager.list_tools()}  # noqa: SLF001

    def test_both_products(self, monkeypatch):
        monkeypatch.setenv("MISERVER_API_URL", "http://millm:8000")
        mcp, _ = build_server(make_settings(
            tool_categories="read,miserver_runtime,miserver_clusters,miserver_sensing"))
        names = self._tool_names(mcp)
        assert "miserver_status" in names and "miserver_import_cluster" in names
        assert any(not n.startswith("miserver_") for n in names)  # miWorkbench too

    def test_miworkbench_only_url_unset_skips_categories(self, monkeypatch):
        monkeypatch.delenv("MILLM_API_URL", raising=False)
        monkeypatch.delenv("MISERVER_API_URL", raising=False)
        mcp, _ = build_server(make_settings(
            tool_categories="read,miserver_runtime"))
        names = self._tool_names(mcp)
        assert not any(n.startswith(("millm_", "miserver_")) for n in names)
        assert len(names) > 0  # miWorkbench tools unaffected

    def test_miserver_down_structured_unavailable(self, monkeypatch):
        """Registered but unreachable: tools answer, with the gate refusal."""
        monkeypatch.setenv("MISERVER_API_URL", "http://127.0.0.1:1")  # nothing there
        mcp, _ = build_server(make_settings(tool_categories="miserver_runtime"))
        tool = mcp._tool_manager._tools["miserver_status"]  # noqa: SLF001
        result = anyio.run(lambda: tool.run({}, context=None))
        text = str(result)
        assert "unavailable" in text and "miserver" in text

    def test_default_categories_exclude_miserver(self):
        cats = make_settings().enabled_categories()
        assert not any(c.startswith(("millm_", "miserver_")) for c in cats)


class TestRound1Fixes:
    """009 R1 regression pins."""

    def test_activate_profile_sends_required_body(self):
        """R1 #1 (confirmed): a body-less POST 422s on the real route."""
        from src.mcp_server.tools import miserver_runtime

        tool, miserver = _register_and_get(miserver_runtime,
                                        "miserver_activate_profile")
        anyio.run(lambda: tool.run({"profile_id": "prof_x"}, context=None))
        args, kwargs = miserver.post.call_args
        assert args[0] == "/api/profiles/prof_x/activate"
        assert kwargs["json_body"] == {"apply_steering": True}

    def test_set_intensity_null_reapply_means_true(self):
        from src.mcp_server.tools import miserver_runtime

        tool, miserver = _register_and_get(miserver_runtime, "miserver_set_intensity")
        anyio.run(lambda: tool.run({"intensity": 1.2, "reapply": None}, context=None))
        kwargs = miserver.put.call_args.kwargs
        assert kwargs["json_body"]["reapply"] is True

    def test_import_empty_dict_definition_reaches_miserver(self):
        """R1 #10: presence, not truthiness — {} goes to the real validator."""
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters,
                                        "miserver_import_cluster")
        anyio.run(lambda: tool.run({"definition": {}}, context=None))
        miserver.post.assert_awaited_once()

    def test_import_on_conflict_passthrough_and_validation(self):
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters,
                                        "miserver_import_cluster")
        result = anyio.run(lambda: tool.run({"definition": {"kind": "x"},
                                             "on_conflict": "explode"}, context=None))
        assert "on_conflict" in str(result)
        miserver.post.assert_not_called()
        anyio.run(lambda: tool.run({"definition": {"kind": "x"},
                                    "on_conflict": "fail"}, context=None))
        assert miserver.post.call_args.kwargs["on_conflict"] == "fail"

    def test_sensing_events_passes_since(self):
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_events")
        anyio.run(lambda: tool.run({"since": "2026-07-16T00:00:00Z"}, context=None))
        assert miserver.get.call_args.kwargs["since"] == "2026-07-16T00:00:00Z"

    def test_raw_get_envelope_error_is_structured(self):
        def handler(request):
            return httpx.Response(404, json={
                "success": False, "data": None,
                "error": {"code": "PROFILE_NOT_FOUND", "message": "gone"}})

        with pytest.raises(BackendError) as exc:
            anyio.run(make_client(handler).raw_get,
                      "/api/clusters/ghost/export")
        assert exc.value.detail["code"] == "PROFILE_NOT_FOUND"

    def test_health_route_reports_products(self, monkeypatch):
        monkeypatch.setenv("MISERVER_API_URL", "http://127.0.0.1:1")
        # keep the 'unit' test off the network (a live backend on :8000
        # made the mistudio probe environment-dependent: 009 R2)  # p9: keep, a dated review finding
        monkeypatch.setenv("MIWORKBENCH_API_URL", "http://127.0.0.1:1")
        mcp, _ = build_server(make_settings(tool_categories="read"))

        async def run():
            import httpx as _httpx

            app = mcp.streamable_http_app()
            transport = _httpx.ASGITransport(app=app)
            async with _httpx.AsyncClient(transport=transport,
                                          base_url="http://t") as http:
                return await http.get("/health")

        response = anyio.run(run)
        body = response.json()
        # snapshot semantics (009 R2): /health never blocks — the first hit
        # may report null (not probed yet) and kicks a background refresh
        assert body["products"]["miserver"]["available"] in (False, None)
        assert "miworkbench" in body["products"]
        # reasons are sanitized categories, never internal URLs
        for product in body["products"].values():
            assert "http" not in (product["reason"] or "")


class TestTheProductTableDrivesTheGateAndHealth:
    """Feature 034 FR-1/FR-7 (tasks 1.4, 1.5). The gate and `/health` read the product table, so
    a second product is gated, named and listed without another hand-written branch."""

    def test_the_not_configured_reason_names_the_products_OWN_variable(self):
        gate = HealthGate(product_urls={"dataworks": ""})
        ok, reason = anyio.run(gate.check, "dataworks")
        assert ok is False and "MIDATAWORKS_API_URL" in reason, reason
        ok, reason = anyio.run(HealthGate().check, "miserver")
        assert ok is False and "MISERVER_API_URL" in reason, reason

    def test_the_positional_millm_url_is_gone(self):  # p9: keep, retired name, tested as gone
        """042 FTDD §6.5 (FTASKS 12.8): the pre-034 positional `millm_url` is removed; a product is named by its  (p9: keep, retired name, tested as gone)
        row. A positional URL is now refused rather than silently filed under a key no row carries."""
        import inspect

        assert "millm_url" not in inspect.signature(HealthGate).parameters
        with pytest.raises(TypeError):
            HealthGate("http://old:1", 10.0, "http://wb", "extra")  # type: ignore[call-arg]
        gate = HealthGate(product_urls={"miserver": "http://millm:8000/"})
        assert gate._urls["miserver"] == "http://millm:8000"  # noqa: SLF001
        assert "millm" not in gate._urls  # noqa: SLF001

    def test_the_gate_probes_a_new_product_at_its_table_path(self):
        seen = []

        def handler(request):
            seen.append(str(request.url))
            return httpx.Response(200, json={"status": "healthy"})

        gate = HealthGate(product_urls={"dataworks": "http://dw:8000"})
        gate._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))  # noqa: SLF001
        ok, _ = anyio.run(gate.check, "dataworks")
        assert ok is True and seen == ["http://dw:8000/api/health"]

    def _health(self, monkeypatch, categories):
        monkeypatch.setenv("MIWORKBENCH_API_URL", "http://127.0.0.1:1")
        mcp, _ = build_server(make_settings(tool_categories=categories))

        async def run():
            import httpx as _httpx

            app = mcp.streamable_http_app()
            transport = _httpx.ASGITransport(app=app)
            async with _httpx.AsyncClient(transport=transport, base_url="http://t") as http:
                return await http.get("/health")

        return anyio.run(run).json()

    def test_health_lists_a_CONFIGURED_product(self, monkeypatch):
        """Configured but no category requested: still listed — an operator who set the URL
        wants to see whether it answers."""
        monkeypatch.delenv("MILLM_API_URL", raising=False)
        monkeypatch.delenv("MISERVER_API_URL", raising=False)
        monkeypatch.setenv("MIDATAWORKS_API_URL", "http://127.0.0.1:1")
        body = self._health(monkeypatch, "read")
        assert set(body["products"]) == {"miworkbench", "dataworks"}

    def test_health_omits_an_unconfigured_unrequested_product(self, monkeypatch):
        monkeypatch.delenv("MILLM_API_URL", raising=False)
        monkeypatch.delenv("MISERVER_API_URL", raising=False)
        monkeypatch.delenv("MIDATAWORKS_API_URL", raising=False)
        body = self._health(monkeypatch, "read")
        assert set(body["products"]) == {"miworkbench"}

    def test_health_lists_a_REQUESTED_but_unset_product_as_not_configured(self, monkeypatch):
        monkeypatch.delenv("MILLM_API_URL", raising=False)
        monkeypatch.delenv("MISERVER_API_URL", raising=False)
        body = self._health(monkeypatch, "read,miserver_runtime")
        assert "miserver" in body["products"]

    def test_one_warning_per_unset_product_naming_its_variable(self, monkeypatch, caplog):
        import logging

        monkeypatch.delenv("MILLM_API_URL", raising=False)
        monkeypatch.delenv("MISERVER_API_URL", raising=False)
        with caplog.at_level(logging.WARNING, logger="src.mcp_server.server"):
            build_server(make_settings(tool_categories="read,miserver_runtime,miserver_models"))
        warnings = [r.getMessage() for r in caplog.records if "is unset" in r.getMessage()]
        assert len(warnings) == 1 and "MISERVER_API_URL" in warnings[0], warnings


class TestRound2Fixes:
    """009 R2 pins."""

    def test_snapshot_never_blocks_and_sanitizes(self):
        gate = HealthGate(product_urls={"miserver": "http://millm-backend.millm.svc:8000"})
        available, reason = gate.snapshot("miserver")
        assert available is None and reason == "not probed yet"
        assert HealthGate.public_reason(
            "ConnectError: boom (http://internal.svc:8000/api/health)"
        ) == "unreachable"
        assert HealthGate.public_reason("MILLM_API_URL is not configured") \
            == "not configured"

    def test_cache_stamped_after_probe(self):
        """A slow probe must not eat into the TTL window (009 R2)."""
        import time as _time

        gate = HealthGate(ttl_s=10.0, product_urls={"miserver": "http://millm:8000"})

        async def slow_get(url):
            await __import__("anyio").sleep(0.05)
            return httpx.Response(200, json={"status": "healthy"})

        stub = MagicMock()
        stub.get = slow_get
        gate._http = stub
        anyio.run(gate.check, "miserver")
        stamped = gate._cache["miserver"][0]
        assert _time.monotonic() - stamped < 0.05  # post-probe stamp

    def test_single_flight_under_concurrency(self):
        gate = HealthGate(ttl_s=60.0, product_urls={"miserver": "http://millm:8000"})
        calls = []

        async def get(url):
            calls.append(url)
            await __import__("anyio").sleep(0.02)
            return httpx.Response(200, json={"status": "healthy"})

        stub = MagicMock()
        stub.get = get
        gate._http = stub

        async def run():
            import asyncio

            await asyncio.gather(*[gate.check("miserver") for _ in range(8)])

        anyio.run(run)
        assert len(calls) == 1  # no thundering herd (009 R2)

    def test_raw_get_2xx_non_json_is_structured(self):
        def handler(request):
            return httpx.Response(200, text="<html>splash</html>")

        with pytest.raises(BackendError, match="non-JSON"):
            anyio.run(make_client(handler).raw_get, "/api/clusters/x/export")

    def test_raw_get_non_envelope_4xx_stays_structured(self):
        def handler(request):
            return httpx.Response(422, json={"detail": [{"loc": ["query"]}]})

        with pytest.raises(BackendError) as exc:
            anyio.run(make_client(handler).raw_get, "/api/clusters/x/export")
        assert isinstance(exc.value.detail, dict)  # parsed, not re-stringified

    def test_hub_import_forwards_on_conflict(self):
        from src.mcp_server.tools import miserver_clusters

        tool, miserver = _register_and_get(miserver_clusters, "miserver_import_cluster")
        anyio.run(lambda: tool.run({"repo_id": "org/pack",
                                    "filename": "a.cluster.json",
                                    "on_conflict": "fail"}, context=None))
        body = miserver.post.call_args.kwargs["json_body"]
        assert body["on_conflict"] == "fail"

    def test_sensing_since_rejects_naive_timestamps(self):
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_events")
        result = anyio.run(lambda: tool.run({"since": "2026-07-16 09:00"}, context=None))
        assert "UTC offset" in str(result)
        miserver.get.assert_not_called()
        anyio.run(lambda: tool.run({"since": "2026-07-16T09:00:00Z"}, context=None))
        miserver.get.assert_awaited_once()

    def test_close_backend_clients_hook_exists(self):
        mcp, _ = build_server(make_settings(tool_categories="read"))
        assert callable(getattr(mcp, "close_backend_clients", None))
        anyio.run(mcp.close_backend_clients)


class TestRound3Fixes:
    """009 R3 pins."""

    def test_vendored_contracts_identical_across_repos(self):
        """The cross-product pipe rests on both repos vendoring the SAME
        frozen v1 schema — pin them to EACH OTHER, not just to their own
        mirrors (009 R3: regenerating one side passed its own sync test
        while silently drifting from the other)."""
        from pathlib import Path

        ours = Path(__file__).resolve().parents[3] / "backend" / "src"
        miworkbench_schema = None
        for candidate in (
            Path(__file__).resolve().parents[3] / "docs" / "schemas"
            / "cluster-definition-v1.json",
            Path(__file__).resolve().parents[2] / "docs" / "schemas"
            / "cluster-definition-v1.json",
        ):
            if candidate.exists():
                miworkbench_schema = candidate
                break
        miserver_schema = (
            miserver_repo()
            / "docs" / "schemas" / "cluster-definition-v1.json"
        )
        if miworkbench_schema is None or not miserver_schema.exists():
            # Like every other cross-repo check: a required check that cannot find miServer fails.
            if require_cross_repo():
                pytest.fail(
                    f"{miserver_schema} is absent and MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1"
                )
            pytest.skip(f"both repos not present in this environment ({miserver_schema})")
        assert miworkbench_schema.read_bytes() == miserver_schema.read_bytes()

    def test_public_reason_anchored_categories(self):
        assert HealthGate.public_reason(
            "HTTP 503 from http://millm-unhealthy.svc/api/health"
        ) == "error response"  # hostname must not trip the unhealthy branch
        assert HealthGate.public_reason(
            "status 'unhealthy' from http://x/api/health") == "unhealthy"
        assert HealthGate.public_reason("unknown product 'x'") \
            == "unknown product"
        assert HealthGate.public_reason(
            "timed out after 3.0s (http://x/api/health)") == "timed out"

    def test_request_non_envelope_4xx_raises(self):
        """R3 mutation pin: >=400 handling in request() (not just raw_get)."""
        def handler(request):
            return httpx.Response(422, json={"detail": [{"loc": ["query"]}]})

        with pytest.raises(BackendError) as exc:
            anyio.run(make_client(handler).get, "/api/sensing/events")
        assert exc.value.status_code == 422
        assert isinstance(exc.value.detail, dict)

    def test_timeout_labeled_as_timeout(self):
        def handler(request):
            raise httpx.ReadTimeout("boom")

        with pytest.raises(BackendError, match="timed out"):
            anyio.run(make_client(handler).get, "/api/health/detailed")

    def test_gated_mid_ttl_outage_is_structured_and_invalidates(self):
        """EC-9.3: an unreachable raised inside a fresh ok-window returns
        the structured unavailable NOW and expires the stale entry."""
        gate = HealthGate(ttl_s=60.0, product_urls={"miserver": "http://millm:8000"})
        gate._cache["miserver"] = (__import__("time").monotonic(), True, "ok")

        @gated(gate, "miserver")
        async def tool():
            raise BackendError(0, "miServer backend unreachable: refused")

        result = anyio.run(tool)
        assert result["unavailable"] == "miserver"
        assert "miserver" not in gate._cache  # invalidated

    def test_gated_normal_errors_still_raise(self):
        gate = HealthGate(ttl_s=60.0, product_urls={"miserver": "http://millm:8000"})
        gate._cache["miserver"] = (__import__("time").monotonic(), True, "ok")

        @gated(gate, "miserver")
        async def tool():
            raise BackendError(422, {"code": "VALIDATION_ERROR",
                                     "message": "bad"})

        with pytest.raises(BackendError):
            anyio.run(tool)

    def test_snapshot_background_refresh_lands(self):
        gate = HealthGate(ttl_s=60.0, product_urls={"miserver": "http://millm:8000"})

        async def get(url):
            return httpx.Response(200, json={"status": "healthy"})

        stub = MagicMock()
        stub.get = get
        gate._http = stub

        async def run():
            import asyncio

            available, reason = gate.snapshot("miserver")
            assert available is None  # not probed yet
            await asyncio.sleep(0.05)  # let the background refresh land
            return gate.snapshot("miserver")

        available, reason = anyio.run(run)
        assert available is True and reason == "ok"

    def test_audit_wrapped_miserver_tool_still_callable(self, monkeypatch):
        """R3: the gated+audit+MCPServer triple-wrap path was never executed."""
        from src.mcp_server.server import wrap_tool_with_audit

        monkeypatch.setenv("MISERVER_API_URL", "http://127.0.0.1:1")
        mcp, _ = build_server(make_settings(tool_categories="miserver_runtime"))
        wrap_tool_with_audit(mcp)
        tool = mcp._tool_manager._tools["miserver_status"]  # noqa: SLF001
        result = anyio.run(lambda: tool.run({}, context=None))
        assert "unavailable" in str(result)


class TestSensingConfigTool:
    """Enh R2: miserver_sensing_config pins (was unpinned; clear-on-omit)."""

    def test_set_min_k_routes(self):
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_config")
        anyio.run(lambda: tool.run({"profile_id": "prof_x", "min_k": 2}, context=None))
        miserver.put.assert_awaited_once_with(
            "/api/sensing/prof_x/config", json_body={"min_k": 2})

    def test_omitting_min_k_refused_not_cleared(self):
        """Calling without min_k must NOT silently wipe the override."""
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_config")
        result = anyio.run(lambda: tool.run({"profile_id": "prof_x"}, context=None))
        assert "provide" in str(result)
        miserver.put.assert_not_called()

    def test_explicit_reset_clears(self):
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_config")
        anyio.run(lambda: tool.run({"profile_id": "prof_x", "reset": True}, context=None))
        miserver.put.assert_awaited_once_with(
            "/api/sensing/prof_x/config", json_body={"min_k": None})


    def test_min_k_plus_reset_refused(self):
        """R3 #9: the contradictory combination must not silently reset."""
        from src.mcp_server.tools import miserver_sensing

        tool, miserver = _register_and_get(miserver_sensing, "miserver_sensing_config")
        result = anyio.run(lambda: tool.run({"profile_id": "p", "min_k": 3,
                                             "reset": True}, context=None))
        assert "contradictory" in str(result)
        miserver.put.assert_not_called()
