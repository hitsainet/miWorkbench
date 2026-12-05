"""ENH-015 units (FTDD 049): the origin table (coordinator decision, ENH015-O1), redirect rules, token formats,
constants equal to the vendored contract, the 401 header strings, and the encodings the leak scan looks for."""
from __future__ import annotations

import json

import pytest

from src.core import mcp_oauth_origins as origins
from src.mcp_server.oauth_resource import www_authenticate
from src.services.mcp_client_auth import redirects, service, tokens
from tests.support.sibling_repos import REPO_ROOT

CONTRACT = json.loads((REPO_ROOT / "docs/schemas/mistudio-mcp-client-approval-v1.json").read_text())


class TestOriginTable:
    def test_the_public_name_maps_to_its_https_origin(self):
        table = origins.load({})
        assert origins.origin_for("mcp-workbench.hitsai.net", table).issuer == "https://mcp-workbench.hitsai.net"
        assert origins.origin_for("MCP-Workbench.hitsai.net", table).resource == "https://mcp-workbench.hitsai.net/mcp"

    @pytest.mark.parametrize("host", ["mcp-workbench.hitsai.local", "k8s-miworkbench.hitsai.local", "localhost",
                                      "miworkbench-mcp:8765", None, ""])
    def test_the_lan_names_are_never_an_https_origin(self, host):
        """ENH015-O1 and the coordinator's decision: the plain-http .local hosts serve no flow."""
        assert origins.origin_for(host, origins.load({})) is None

    def test_the_default_table_is_exactly_one_origin(self):
        assert origins.DEFAULT_ORIGINS == {"mcp-workbench.hitsai.net": "https://mcp-workbench.hitsai.net"}
        assert not any(o.endswith(".local") for o in origins.DEFAULT_ORIGINS.values())

    @pytest.mark.parametrize("bad", ["http://mcp-workbench.hitsai.local", "https://x.example/mcp",
                                     "https://x.example/", "ftp://x.example", "http://192.168.244.52"])
    def test_an_http_non_loopback_or_pathed_origin_refuses_to_start(self, bad):
        with pytest.raises(origins.OriginTableError):
            origins.load({origins.ENV: f"h.example={bad}"})

    def test_loopback_http_is_allowed_for_tests(self):
        assert origins.load({origins.ENV: "localhost:9=http://localhost:9"})["localhost:9"].issuer == \
            "http://localhost:9"

    def test_forwarded_headers_are_never_read(self):
        import inspect

        from src.api import mcp_oauth
        from src.mcp_server import oauth_resource

        for module in (origins, oauth_resource):
            assert "forwarded" not in inspect.getsource(module).lower().replace("x-forwarded-*", "")
        # The backend reads X-Forwarded-For only as a display hint on the approval card, never for the origin.
        assert inspect.getsource(mcp_oauth.request_origin).count("forwarded") == 0


class TestRedirects:
    @pytest.mark.parametrize("uri", ["http://127.0.0.1:53682/callback", "http://localhost/callback",
                                     "http://[::1]:4000/cb", "https://claude.ai/api/mcp/auth_callback"])
    def test_accepted(self, uri):
        assert redirects.refusal(uri) is None

    @pytest.mark.parametrize("uri", ["http://evil.example/cb", "http://192.168.244.10:8080/callback",
                                     "com.example.app:/callback", "https://claude.ai/cb#frag", "https://u@claude.ai/cb",
                                     "https://*.example.com/cb", "https://x/" + "a" * 2000])
    def test_refused(self, uri):
        assert redirects.refusal(uri) is not None

    def test_loopback_port_is_ignored_host_and_path_are_not(self):
        reg = ["http://127.0.0.1:53682/callback"]
        assert redirects.matches(reg, "http://127.0.0.1:61001/callback")
        assert not redirects.matches(reg, "http://localhost:61001/callback")
        assert not redirects.matches(reg, "http://127.0.0.1:61001/other")
        assert not redirects.matches(reg, "https://127.0.0.1:61001/callback")
        assert not redirects.matches(["https://a.example/cb"], "https://a.example:444/cb")


class TestTokens:
    def test_formats_match_the_contract(self):
        import re

        defs = CONTRACT["$defs"]
        for kind in ("at", "rt", "ck"):
            assert re.match(defs["OpaqueToken"]["pattern"], tokens.new_token(kind))
        assert re.match(defs["AuthorizationCode"]["pattern"], tokens.new_token("ac"))
        assert re.match(defs["ClientId"]["pattern"], tokens.new_client_id())

    def test_pkce_vector(self):
        v = CONTRACT["constants"]["pkce"]["rfc7636_appendix_b"]
        assert tokens.s256(v["code_verifier"]) == v["code_challenge"]
        assert tokens.pkce_matches(v["code_verifier"], v["code_challenge"])
        assert not tokens.pkce_matches("A" * 43, v["code_challenge"])

    def test_lifetimes_and_limits_equal_the_contract(self):
        life, limits = CONTRACT["constants"]["lifetimes"], CONTRACT["constants"]["rate_limits"]
        assert service.ACCESS_TOKEN_SECONDS == life["access_token_seconds"]
        assert service.APPROVAL_PENDING_SECONDS == life["approval_pending_seconds"]
        assert service.AUTHORIZATION_CODE_SECONDS == life["authorization_code_seconds"]
        assert service.DENY_COOLDOWN_SECONDS == life["deny_cooldown_seconds"]
        assert service.LAST_USED_WRITE_INTERVAL_SECONDS == life["last_used_write_interval_seconds"]
        assert service.LEGACY_IN_USE_HORIZON_SECONDS == life["legacy_in_use_horizon_seconds"]
        assert service.REFRESH_TOKEN_IDLE_SECONDS == life["refresh_token_idle_seconds"]
        assert service.UNUSED_REGISTRATION_PRUNE_SECONDS == life["unused_registration_prune_seconds"]
        assert service.REGISTRATIONS_PER_SOURCE_PER_HOUR == limits["registrations_per_source_per_hour"]
        assert service.PENDING_APPROVALS_PER_SOURCE == limits["pending_approvals_per_source"]


def test_www_authenticate_strings_are_the_contracts():
    o = origins.Origin("https://mcp-workbench.hitsai.net")
    prm = o.prm_url
    wa = CONTRACT["www_authenticate"]
    assert www_authenticate("no_credential", o) == wa["no_credential"].replace("{prm_url}", prm)
    assert www_authenticate("invalid_token", o) == wa["invalid_token"].replace("{prm_url}", prm)
    assert www_authenticate("invalid_token", None) == wa["not_an_oauth_origin"].replace("{app_id}", "miworkbench")


def test_the_leak_scan_looks_for_every_encoding():
    from tests.unit.test_mcp_client_approval_conformance import _encodings

    value = tokens.new_token("at")
    import base64
    import urllib.parse

    found = _encodings(value)
    assert {value, base64.b64encode(value.encode()).decode(), base64.urlsafe_b64encode(value.encode()).decode(),
            urllib.parse.quote(value, safe="")} <= found


class TestReviewPins:
    """Independent review 2026-12-02 (M01, M24, M25; miForge F-1's class)."""

    REG = ["http://localhost:5000/cb", "http://127.0.0.1:5000/cb"]

    @pytest.mark.parametrize("presented", [
        "http://localhost:1@evil.example/cb",         # userinfo: the browser goes to evil.example
        "http://localhost:1@evil.example:5000/cb",
        "http://127.0.0.1:9@evil.example/cb",
        "http://localhost:5000/cb#frag",              # only `refusal` sees a fragment: pins matches()'s guard
    ])
    def test_a_presented_address_that_breaks_the_rules_never_matches(self, presented):
        assert not redirects.matches(self.REG, presented)

    def test_the_host_is_read_after_the_user_information(self):
        assert redirects._netloc_host("localhost:1@evil.example") == "evil.example"
        assert redirects._netloc_host("u@[::1]:4") == "[::1]"

    @pytest.mark.parametrize("value", ["https://mcp-a.example/mcp?x=1", "https://mcp-a.example/mcp#f"])
    def test_a_resource_with_a_query_or_fragment_is_not_ours(self, value):
        from src.core.mcp_oauth_origins import Origin
        from src.services.mcp_client_auth import service

        assert service._resource_matches("https://mcp-a.example/mcp", Origin("https://mcp-a.example"))
        assert not service._resource_matches(value, Origin("https://mcp-a.example"))

    @pytest.mark.parametrize("answer", [{}, {"active": "true"}, {"active": 1}, {"active": None}])
    async def test_the_pod_lets_through_only_an_explicit_active_true(self, answer):
        import httpx
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        from src.core.mcp_oauth_origins import Origin
        from src.mcp_server import oauth_resource as res

        class Fake:
            async def introspect(self, body):
                return answer

        inner = Starlette(routes=[Route("/mcp", lambda r: PlainTextResponse("served"), methods=["POST"])])
        app = res.OAuthBearerMiddleware(inner, token="legacy-" + "L" * 40, state=res.LegacyTokenState(True),
                                        client=Fake(), table={"mcp-a.example": Origin("https://mcp-a.example")})
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://mcp-a.example") as c:
            r = await c.post("/mcp", headers={"Authorization": "Bearer mwb_at_" + "A" * 43})
        assert r.status_code == 401, r.text


# ── ENH015-F7-CFIP, the suite address rule (src/core/mcp_client_source.py): every branch.
PROXIES, TUNNEL = "10.1.0.0/16", "192.168.244.10/32"
INGRESS, CLOUDFLARED, LAN, CF_CLIENT = "10.1.24.164", "192.168.244.10", "192.168.244.222", "203.0.113.7"


@pytest.mark.parametrize("peer, headers, expected", [
    # (a) fails: the peer is the source; every header ignored, a forged X-Real-IP included.
    (LAN, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}, LAN),
    (None, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}, "unknown"),
    ("not-an-ip", {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}, "not-an-ip"),
    # (a) holds, (b) fails: a LAN client through the ingress FORGES CF-Connecting-IP: the source is its X-Real-IP.
    (INGRESS, {"x-real-ip": LAN, "cf-connecting-ip": CF_CLIENT}, LAN),
    (INGRESS, {"x-real-ip": LAN}, LAN),
    # (a) and (b) hold: the tunnel's connection names the client.
    (INGRESS, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}, CF_CLIENT),
    (INGRESS, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": " 2001:db8::1 "}, "2001:db8::1"),
    # A malformed CF header from the tunnel: the tunnel host, never the garbage.
    (INGRESS, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": "not-an-address"}, CLOUDFLARED),
    (INGRESS, {"x-real-ip": CLOUDFLARED}, CLOUDFLARED),
    # No or malformed X-Real-IP from a trusted proxy: the peer, and CF is not consulted.
    (INGRESS, {"cf-connecting-ip": CF_CLIENT}, INGRESS),
    (INGRESS, {"x-real-ip": "garbage", "cf-connecting-ip": CF_CLIENT}, INGRESS),
    # X-Forwarded-For is never read.
    (INGRESS, {"x-real-ip": LAN, "x-forwarded-for": CF_CLIENT}, LAN),
])
def test_the_client_source_rule(monkeypatch, peer, headers, expected):
    from src.core.mcp_client_source import client_source

    monkeypatch.setenv("MCP_OAUTH_TRUSTED_PROXIES", PROXIES)
    monkeypatch.setenv("MCP_TUNNEL_PEERS", TUNNEL)
    assert client_source(peer, headers) == expected


def test_empty_lists_trust_nothing(monkeypatch):
    from src.core.mcp_client_source import client_source

    monkeypatch.delenv("MCP_OAUTH_TRUSTED_PROXIES", raising=False)
    monkeypatch.setenv("MCP_TUNNEL_PEERS", TUNNEL)
    assert client_source(INGRESS, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}) == INGRESS
    monkeypatch.setenv("MCP_OAUTH_TRUSTED_PROXIES", PROXIES)
    monkeypatch.delenv("MCP_TUNNEL_PEERS", raising=False)
    assert client_source(INGRESS, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}) == CLOUDFLARED
    monkeypatch.setenv("MCP_TUNNEL_PEERS", "bogus, " + TUNNEL)  # a bad entry is skipped, the rest still holds
    assert client_source(INGRESS, {"x-real-ip": CLOUDFLARED, "cf-connecting-ip": CF_CLIENT}) == CF_CLIENT


@pytest.mark.parametrize("headers, expected", [
    ({"X-Real-IP": CLOUDFLARED, "CF-Connecting-IP": CF_CLIENT}, CF_CLIENT),
    ({"X-Real-IP": LAN, "CF-Connecting-IP": CF_CLIENT}, LAN),
])
async def test_the_mcp_pod_reports_the_rule_address(monkeypatch, headers, expected):
    """The MCP pod's bearer check sends the rule's address to introspection ("last seen from") and records it for the
    legacy token. The harness peer is 127.0.0.1, so the trust list names it."""
    import httpx
    from starlette.applications import Starlette
    from starlette.responses import PlainTextResponse
    from starlette.routing import Route

    from src.core.mcp_oauth_origins import Origin
    from src.mcp_server import oauth_resource as res

    monkeypatch.setenv("MCP_OAUTH_TRUSTED_PROXIES", "127.0.0.1/32")
    monkeypatch.setenv("MCP_TUNNEL_PEERS", TUNNEL)
    seen = []

    class Fake:
        async def introspect(self, body):
            seen.append(body)
            return {"active": True}

    legacy = "legacy-" + "L" * 40
    state = res.LegacyTokenState(True)
    inner = Starlette(routes=[Route("/mcp", lambda r: PlainTextResponse("served"), methods=["POST"])])
    app = res.OAuthBearerMiddleware(inner, token=legacy, state=state, client=Fake(),
                                    table={"mcp-a.example": Origin("https://mcp-a.example")})
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://mcp-a.example") as c:
        r = await c.post("/mcp", headers={"Authorization": "Bearer mwb_at_" + "A" * 43, **headers})
        assert r.status_code == 200, r.text
        r = await c.post("/mcp", headers={"Authorization": "Bearer " + legacy, **headers})
        assert r.status_code == 200, r.text
    assert len(seen) == 1 and seen[0]["source_address"] == expected
    assert [k[0] for k in state.pending] == [expected]
