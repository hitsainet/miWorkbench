"""ENH-015 BR-14: every conformance case of the vendored suite cases document (`docs/schemas`), run against
miWorkbench's REAL apps (FTDD 049 §3).

* The backend is `src.main.app` (its routers as served) over the test database; the MCP pod is the app `__main__`
  serves, `build_http_app(build_server(...))`, whose introspection client is routed in-process to the backend.
* Each step names a path key; the harness sends it to the process `constants.served_by` names, on the step's origin
  (the Host header is the origin's host; nothing sets `X-Forwarded-*`).
* The origin table is two https test origins (`MCP_OAUTH_ORIGINS`); `{unmapped_origin}` is the LAN UI host, which the
  table does not map. Time moves through `src.services.mcp_client_auth.clock.now`.
* `store_check` reads every row of every table (as text), every approval answer, the pod's `/health` and every log
  line the app wrote, for each value and its base64, base64url and percent encodings.
* An unknown step kind or expect key fails the case: nothing a case states is skipped.

Controls are recorded in `0xcc/reviews/train_enh015_miworkbench_2026-12-01.md`.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import secrets
import urllib.parse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import jsonschema
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from tests.support.sibling_repos import REPO_ROOT

SCHEMAS = REPO_ROOT / "docs" / "schemas"
CONTRACT = json.loads((SCHEMAS / "mistudio-mcp-client-approval-v1.json").read_text())
CASES = json.loads((SCHEMAS / "mistudio-mcp-client-approval-cases-v1.json").read_text())

ORIGIN = "https://mcp-a.example"
OTHER = "https://mcp-b.example"
UNMAPPED = "http://k8s-miworkbench.hitsai.local"
LEGACY = "legacy-" + "L" * 40
USER_AGENT = "conformance-harness/1"
AGENT = CONTRACT["apps"]["miworkbench"]["agent_header"]
TABLES = ("mcp_tokens", "mcp_authorizations", "mcp_clients", "mcp_legacy_token_uses", "mcp_legacy_token_meta",
          "agent_approval_requests")
TRUNCATE_LOCK_TIMEOUT = "15s"


# ── fixtures ─────────────────────────────────────────────────────────────────────────────────────────────────────

def _db_url() -> str:
    from src.core.config import settings

    url = str(settings.database_url)
    if "postgresql" in url and "test" not in url:
        url = url.rsplit("/", 1)[0] + "/mistudio_test"
    return url


@pytest.fixture(scope="module")
def schema():
    """One schema for the module (rebuilt at its start, dropped at its end); each case truncates the tables it uses."""
    import asyncio

    from tests.support import schema_reset

    async def run(fn):
        engine = create_async_engine(_db_url(), poolclass=NullPool)
        async with engine.begin() as conn:
            await fn(conn)
        await engine.dispose()

    asyncio.run(run(schema_reset.rebuild))
    yield
    asyncio.run(run(schema_reset.drop))


@pytest.fixture(scope="module")
def live_tools():
    """The LIVE registry (every category, every product URL set) and each registered tool's routes."""
    from tests.support.live_registry import every_category_tools
    from src.mcp_server.route_map import tool_routes

    with pytest.MonkeyPatch.context() as mp:
        names = every_category_tools(mp)
    routes = tool_routes()
    return {name: routes.get(name, frozenset()) for name in names}


class FakeClock:
    def __init__(self):
        from src.services.mcp_client_auth import clock

        self.base = clock.now()
        self.offset = timedelta(0)

    def now(self) -> datetime:
        from datetime import timezone

        return datetime.now(timezone.utc) + self.offset


@pytest.fixture
async def world(schema, monkeypatch, caplog):
    from src.core import database, deps
    from src.main import app
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_http_app, build_server
    from src.services.mcp_client_auth import clock

    monkeypatch.setenv("MCP_OAUTH_ORIGINS", "mcp-a.example=https://mcp-a.example,mcp-b.example=https://mcp-b.example")
    fake = FakeClock()
    monkeypatch.setattr(clock, "now", fake.now)
    engine = create_async_engine(_db_url(), poolclass=NullPool)
    async with engine.begin() as conn:
        # A session that leaked an open transaction on one of these tables (debt2 item 2: legacy_snapshot) made this
        # TRUNCATE wait forever; with a lock timeout the leak fails the case in seconds, naming the lock.
        await conn.execute(text(f"SET LOCAL lock_timeout = '{TRUNCATE_LOCK_TIMEOUT}'"))
        await conn.execute(text("TRUNCATE " + ", ".join(TABLES) + " CASCADE"))
    maker = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def get_db():
        async with maker() as session:
            yield session

    app.dependency_overrides[deps.get_db] = get_db
    app.dependency_overrides[database.get_db] = get_db
    caplog.set_level(logging.DEBUG)
    backend_transport = httpx.ASGITransport(app=app)
    settings = MCPSettings(auth_token=LEGACY, _env_file=None)
    mcp, _ = build_server(settings)
    pod = build_http_app(mcp, settings, backend_transport=backend_transport)
    # The session manager runs inside the test (anyio cancel scopes must exit in the task that entered them).
    w = World(app=app, backend=backend_transport, pod=httpx.ASGITransport(app=pod), maker=maker, clock=fake,
              caplog=caplog, mcp=mcp)
    yield w
    await w.close()
    app.dependency_overrides.clear()
    await engine.dispose()


# ── the harness ──────────────────────────────────────────────────────────────────────────────────────────────────

def _validator(name: str):
    return jsonschema.Draft202012Validator({"$defs": CONTRACT["$defs"], "$ref": f"#/$defs/{name}"})


def _const(path: str) -> Any:
    m = re.fullmatch(r"\$const:([a-z0-9_.]+)(?:\+(\d+))?", path)
    assert m, path
    value: Any = CONTRACT["constants"]
    for part in m.group(1).split("."):
        value = value[part]
    return value + int(m.group(2)) if m.group(2) else value


def _encodings(value: str) -> set[str]:
    raw = value.encode()
    out = {value, urllib.parse.quote(value, safe=""), urllib.parse.quote_plus(value),
           base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode()}
    out |= {v.rstrip("=") for v in list(out)}
    return {v for v in out if v}


class World:
    def __init__(self, *, app, backend, pod, maker, clock, caplog, mcp):
        self.app, self.backend_t, self.pod_t, self.maker = app, backend, pod, maker
        self.clock, self.caplog, self.mcp = clock, caplog, mcp
        self.clients: dict[tuple[str, str], httpx.AsyncClient] = {}
        self.vars: dict[str, Any] = {
            "prefix": "mwb", "other_app_prefix": "mdw", "origin": ORIGIN, "issuer": ORIGIN,
            "resource": ORIGIN + "/mcp", "prm_url": ORIGIN + "/.well-known/oauth-protected-resource/mcp",
            "other_origin": OTHER, "other_resource": OTHER + "/mcp", "unmapped_origin": UNMAPPED,
            "legacy_token": LEGACY, "agent_header": AGENT, "app_id": "miworkbench", "user_agent": USER_AGENT,
            "verifier": CONTRACT["constants"]["pkce"]["rfc7636_appendix_b"]["code_verifier"],
            "challenge": CONTRACT["constants"]["pkce"]["rfc7636_appendix_b"]["code_challenge"],
        }
        self.answers: list[str] = []
        self.live_tools: dict[str, frozenset] = {}

    async def close(self):
        for c in self.clients.values():
            await c.aclose()

    def client(self, side: str, origin: str) -> httpx.AsyncClient:
        key = (side, origin)
        if key not in self.clients:
            transport = self.backend_t if side == "backend" else self.pod_t
            self.clients[key] = httpx.AsyncClient(transport=transport, base_url=origin, follow_redirects=False,
                                                  headers={"User-Agent": USER_AGENT})
        return self.clients[key]

    # placeholders
    def resolve(self, value: Any) -> Any:
        if isinstance(value, list):
            return [self.resolve(v) for v in value]
        if isinstance(value, dict):
            return {k: self.resolve(v) for k, v in value.items()}
        if not isinstance(value, str):
            return value
        if value.startswith("$const:"):
            return _const(value)

        def sub(m):
            name = m.group(1)
            if name == "random43":
                return secrets.token_urlsafe(32)
            assert name in self.vars, f"undefined placeholder {{{name}}}"
            return str(self.vars[name])

        whole = re.fullmatch(r"\{([a-z0-9_]+)\}", value)
        if whole and whole.group(1) in self.vars and not isinstance(self.vars[whole.group(1)], str):
            return self.vars[whole.group(1)]
        out = re.sub(r"\{([a-z0-9_]+)\}", sub, value)
        arith = re.fullmatch(r"(\d+)\+(\d+)", out)
        return int(arith.group(1)) + int(arith.group(2)) if arith and value != out else out

    async def count(self, sql: str) -> int:
        async with self.maker() as s:
            return (await s.execute(text(sql))).scalar_one()

    async def approvals(self) -> int:
        return await self.count("SELECT count(*) FROM agent_approval_requests WHERE tool_name='mcp_client_connect'")

    async def registered(self) -> int:
        return await self.count("SELECT count(*) FROM mcp_clients")


def _path_get(doc: Any, dotted: str) -> Any:
    for part in dotted.split("."):
        doc = doc[part]
    return doc


def _check_schema(name: str, value: Any, where: str):
    errors = sorted(_validator(name).iter_errors(value), key=str)
    assert not errors, f"{where}: not a {name}: {[e.message for e in errors][:3]}  value={value!r}"[:1500]


def _check_fields(w: World, fields: dict, body: dict, where: str, schema: str | None):
    for key, want in fields.items():
        if schema is not None:
            props = _schema_props(schema)
            assert key in props, f"{where}: field {key} is not a property of {schema}"
        assert key in body, f"{where}: {key} missing from {body!r}"[:800]
        assert body[key] == w.resolve(want), f"{where}: {key}={body[key]!r}, expected {w.resolve(want)!r}"


def _schema_props(name: str) -> set[str]:
    d = CONTRACT["$defs"][name]
    props = set(d.get("properties", {}))
    for part in d.get("allOf", []):
        props |= set(part.get("properties", {}))
    return props


HTTP_EXPECT = {"status", "schema", "fields", "headers", "redirect", "approvals_filed", "clients_registered",
               "json_path_schema", "json_path_fields", "json_path_contains", "body_excludes"}


async def step_http(w: World, step: dict, where: str):
    expect = step.get("expect", {})
    assert set(expect) <= HTTP_EXPECT, f"{where}: unknown expect keys {set(expect) - HTTP_EXPECT}"
    key = step["path_key"]
    path = CONTRACT["constants"]["paths"][key]
    side = "backend" if CONTRACT["constants"]["served_by"][key] == "backend" else "pod"
    origin = w.resolve(step.get("origin", "{origin}"))
    headers = w.resolve(step.get("headers", {}))
    kwargs: dict[str, Any] = {"headers": headers}
    if "query" in step:
        kwargs["params"] = w.resolve(step["query"])
    if "form" in step:
        kwargs["data"] = w.resolve(step["form"])
    if "json" in step:
        kwargs["json"] = w.resolve(step["json"])
    before_a, before_c = await w.approvals(), await w.registered()
    r = await w.client(side, origin).request(step["method"], path, **kwargs)
    w.answers.append(r.text)
    body: Any = None
    if r.headers.get("content-type", "").startswith("application/json") and r.content:
        body = r.json()
    if "status" in expect:
        assert r.status_code == expect["status"], f"{where}: status {r.status_code}, expected {expect['status']}: " \
                                                  f"{r.text[:300]} {r.headers.get('location', '')[:200]}"
    if "schema" in expect:
        _check_schema(expect["schema"], body, where)
    if "fields" in expect:
        _check_fields(w, expect["fields"], body, where, expect.get("schema"))
    for name, want in expect.get("headers", {}).items():
        assert name in r.headers, f"{where}: header {name} missing"
        if want != "{any}":
            assert r.headers[name] == w.resolve(want), f"{where}: {name}={r.headers[name]!r}"
    redirect_query: dict[str, str] = {}
    if "redirect" in expect:
        want = expect["redirect"]
        if want is None:
            assert not (300 <= r.status_code < 400) and "location" not in r.headers, f"{where}: redirected"
        else:
            location = r.headers.get("location")
            assert location, f"{where}: no Location"
            parts = urllib.parse.urlsplit(location)
            assert urllib.parse.urlunsplit(parts._replace(query="")) == w.resolve(want["to"]), f"{where}: {location}"
            pairs = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
            redirect_query = dict(pairs)
            assert len(pairs) == len(redirect_query), f"{where}: repeated redirect parameter"
            _check_schema(want["schema"], redirect_query, where)
            _check_fields(w, want.get("fields", {}), redirect_query, where, want["schema"])
            if "state" not in want.get("fields", {}) and "state" not in (step.get("query") or {}):
                assert "state" not in redirect_query, f"{where}: state echoed though none was sent"
    if "approvals_filed" in expect:
        assert await w.approvals() - before_a == expect["approvals_filed"], f"{where}: approvals filed"
    if "clients_registered" in expect:
        assert await w.registered() - before_c == expect["clients_registered"], f"{where}: clients registered"
    for dotted, name in expect.get("json_path_schema", {}).items():
        _check_schema(name, _path_get(body, dotted), where)
    for dotted, want in expect.get("json_path_fields", {}).items():
        got = _path_get(body, dotted)
        assert got == w.resolve(want), f"{where}: {dotted}={got!r}, expected {w.resolve(want)!r}"
    for dotted, want in expect.get("json_path_contains", {}).items():
        items, want = _path_get(body, dotted), w.resolve(want)
        assert any(all(i.get(k) == v for k, v in want.items()) for i in items), f"{where}: {dotted} lacks {want}"
    for value in expect.get("body_excludes", []):
        for enc in _encodings(w.resolve(value)):
            assert enc not in r.text, f"{where}: body carries {value}"
    for name, source in step.get("save", {}).items():
        kind, _, dotted = source.partition(".")
        w.vars[name] = _path_get(body if kind == "body" else redirect_query, dotted)


async def step_mcp(w: World, step: dict, where: str):
    expect = step["expect"]
    assert set(expect) <= {"status", "www_authenticate"}, where
    origin = w.resolve(step.get("origin", "{origin}"))
    headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
               **w.resolve(step.get("headers", {}))}
    auth = w.resolve(step.get("authorization"))
    if auth is not None:
        headers["Authorization"] = auth
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    r = await w.client("pod", origin).post("/mcp", json=body, headers=headers)
    w.answers.append(r.text[:2000])
    assert r.status_code == expect["status"], f"{where}: status {r.status_code}, expected {expect['status']}: " \
                                              f"{r.text[:200]}"
    if expect["status"] == 200:
        assert r.json()["result"]["tools"], where
    if "www_authenticate" in expect:
        prm = origin + CONTRACT["constants"]["paths"]["protected_resource_metadata"]
        template = CONTRACT["www_authenticate"][expect["www_authenticate"]]
        want = template.replace("{prm_url}", prm).replace("{app_id}", "miworkbench")
        assert r.headers.get("www-authenticate") == want, f"{where}: {r.headers.get('www-authenticate')!r} != {want!r}"


def _ui(w: World, as_: str) -> tuple[httpx.AsyncClient, dict]:
    headers = {AGENT: "mcp"} if as_ == "agent" else {}
    return w.client("backend", "http://k8s-miworkbench.hitsai.local"), headers


async def _approval(w: World, approval_id: str) -> dict:
    c, _ = _ui(w, "operator")
    r = await c.get(f"/api/v1/mcp/approvals/{approval_id}")
    assert r.status_code == 200, r.text
    w.answers.append(r.text)
    return r.json()


async def step_approval_read(w: World, step: dict, where: str):
    expect = step["expect"]
    assert set(expect) <= {"fields", "schema", "seconds_between"}, where
    row = (await _approval(w, w.resolve(step["approval"])))["client_connection"]
    _check_schema(expect["schema"], row, where)
    _check_fields(w, expect.get("fields", {}), row, where, expect["schema"])
    if "seconds_between" in expect:
        sb = expect["seconds_between"]
        delta = datetime.fromisoformat(row[sb["to"]]) - datetime.fromisoformat(row[sb["from"]])
        assert delta.total_seconds() == w.resolve(sb["equals"]), f"{where}: {delta}"


async def step_decide(w: World, step: dict, where: str):
    expect = step["expect"]
    assert set(expect) <= {"approval_status", "refused", "status"}, where
    c, headers = _ui(w, step["as"])
    approval_id = w.resolve(step["approval"])
    verb = {"approve": "approve", "deny": "deny"}[step["decision"]]
    r = await c.post(f"/api/v1/mcp/approvals/{approval_id}/{verb}", headers=headers,
                     json={} if verb == "deny" else None)
    w.answers.append(r.text)
    if "status" in expect:
        assert r.status_code == expect["status"], f"{where}: {r.status_code} {r.text[:200]}"
    assert (r.status_code >= 400) == expect["refused"], f"{where}: {r.status_code} {r.text[:200]}"
    if "approval_status" in expect:
        assert (await _approval(w, approval_id))["status"] == expect["approval_status"], where


async def step_revoke(w: World, step: dict, where: str):
    expect = step["expect"]
    assert set(expect) <= {"refused", "status"}, where
    c, headers = _ui(w, step["as"])
    r = await c.post(f"/api/v1/mcp/clients/{w.resolve(step['client'])}/revoke", headers=headers)
    w.answers.append(r.text)
    if "status" in expect:
        assert r.status_code == expect["status"], f"{where}: {r.status_code}"
    assert (r.status_code >= 400) == expect["refused"], f"{where}: {r.status_code} {r.text[:200]}"


async def step_issue_key(w: World, step: dict, where: str):
    expect = step["expect"]
    assert set(expect) <= {"refused", "status", "schema", "fields"}, where
    c, headers = _ui(w, step["as"])
    r = await c.post("/api/v1/mcp/clients/keys", headers=headers, json={"client_name": step["client_name"]})
    if "status" in expect:
        assert r.status_code == expect["status"], f"{where}: {r.status_code}"
    assert (r.status_code >= 400) == expect["refused"], f"{where}: {r.status_code} {r.text[:200]}"
    if r.status_code < 400:
        assert r.headers.get("cache-control") == "no-store", where
        body = r.json()
        if "schema" in expect:
            _check_schema(expect["schema"], body, where)
        _check_fields(w, expect.get("fields", {}), body, where, expect.get("schema"))
        for name, source in step.get("save", {}).items():
            w.vars[name] = _path_get(body, source.partition(".")[2])


async def step_clients_read(w: World, step: dict, where: str):
    expect = step["expect"]
    assert set(expect) <= {"refused", "status", "row_for", "schema", "fields", "not_null"}, where
    c, headers = _ui(w, step.get("as", "operator"))
    r = await c.get("/api/v1/mcp/clients", headers=headers)
    w.answers.append(r.text)
    if "status" in expect:
        assert r.status_code == expect["status"], f"{where}: {r.status_code}"
    if "refused" in expect:
        assert (r.status_code >= 400) == expect["refused"], where
    if "row_for" in expect:
        assert r.status_code == 200, r.text
        rows = [x for x in r.json()["clients"] if x["client_id"] == w.resolve(expect["row_for"])]
        assert len(rows) == 1, f"{where}: rows {rows}"
        row = rows[0]
        _check_schema(expect["schema"], row, where)
        _check_fields(w, expect.get("fields", {}), row, where, expect["schema"])
        for name in expect.get("not_null", []):
            assert name in _schema_props(expect["schema"]) and row[name] is not None, f"{where}: {name} is null"


#: What "touches" an action in the live registry: a route that lists, decides, revokes or issues it.
TOUCHING_ROUTES = {
    # listing (GET the queue), deciding (approve, deny, approve-batch), or the Connected clients routes. Filing (POST
    # /mcp/approvals) and reading one by id are not touching: no tool can file this action (the route refuses it).
    "mcp_client_connect": re.compile(r"^GET /mcp/approvals$|^POST /mcp/approvals/(\{\}/(approve|deny)|approve-batch)$"
                                     r"|^\w+ /mcp/clients"),
    "connected_clients": re.compile(r"^\w+ /mcp/clients"),
}


async def step_registry(w: World, step: dict, where: str):
    expect = step["expect"]
    action = expect["action"]
    tools = w.live_tools
    assert len(tools) > 300, f"{where}: the live registry looks empty ({len(tools)})"
    pattern = TOUCHING_ROUTES[action]
    words = (action, action.replace("_", " "), "connected client", "mcp_client")
    touching = set()
    for name, routes in tools.items():
        if any(prod == "miworkbench" and pattern.search(f"{m} {path}") for prod, m, path in routes):
            touching.add(name)
        if any(word in name for word in words):
            touching.add(name)
    tool_objs = await w.mcp.list_tools()
    for t in tool_objs:
        text_ = (t.description or "") + json.dumps(getattr(t, 'input_schema', None) or getattr(t, 'inputSchema', None))
        if any(word in text_ for word in words):
            touching.add(t.name)
    assert len(touching) == expect["tools_touching_action"], f"{where}: {sorted(touching)}"


async def step_store(w: World, step: dict, where: str):
    values = [w.resolve(v) for v in step["expect"]["plaintext_absent"]]
    haystack: list[tuple[str, str]] = []
    async with w.maker() as s:
        names = (await s.execute(text(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'public'"))).scalars().all()
        for name in names:
            rows = (await s.execute(text(f'SELECT t::text FROM "{name}" t'))).scalars().all()
            haystack += [(f"table {name}", r) for r in rows]
    r = await w.client("pod", ORIGIN).get("/health")
    haystack.append(("pod /health", r.text))
    async with w.maker() as s:
        ids = (await s.execute(text("SELECT id FROM agent_approval_requests"))).scalars().all()
    for approval_id in ids:
        haystack.append(("approval answer", json.dumps(await _approval(w, approval_id))))
    haystack += [(f"log {rec.name}", rec.getMessage()) for rec in w.caplog.records if not rec.name.startswith("httpx")]
    for value in values:
        for enc in _encodings(value):
            hits = [where_ for where_, blob in haystack if enc in blob]
            assert not hits, f"{where}: a value appears in plain or encoded form ({enc[:12]}…) in {hits[:3]}"


async def step_pruning(w: World, step: dict, where: str):
    from src.services.mcp_client_auth.prune import prune

    async with w.maker() as s:
        pruned = await s.run_sync(lambda sync: prune(sync))
    assert pruned == sorted(w.resolve(step["expect"]["pruned_clients"])), f"{where}: pruned {pruned}"


async def run_steps(w: World, steps: list[dict], where: str):
    for i, step in enumerate(steps):
        here = f"{where} step {i} ({step['do']})"
        kind = step["do"]
        if kind == "http":
            await step_http(w, step, here)
        elif kind == "mcp_call":
            await step_mcp(w, step, here)
        elif kind == "use":
            macro = CASES["macros"][step["macro"]]
            for name, value in {**macro["params"], **step.get("with", {})}.items():
                w.vars[name] = w.resolve(value)
            await run_steps(w, macro["steps"], f"{here} {step['macro']}")
        elif kind == "save":
            resolved = {k: w.resolve(v) for k, v in step["values"].items()}
            w.vars.update(resolved)
        elif kind == "compute_s256":
            from src.services.mcp_client_auth.tokens import s256

            got = s256(w.resolve(step["verifier"]))
            if "expect" in step:
                assert got == w.resolve(step["expect"]["equals"]), here
            if "save_as" in step:
                w.vars[step["save_as"]] = got
        elif kind == "clock_advance":
            w.clock.offset += timedelta(seconds=w.resolve(step["seconds"]))
        elif kind == "assert_different":
            values = [w.resolve(v) for v in step["values"]]
            assert len(set(values)) == len(values), here
        elif kind == "repeat":
            for n in range(w.resolve(step["times"])):
                await run_steps(w, [step["step"]], f"{here} #{n}")
        elif kind == "approval_read":
            await step_approval_read(w, step, here)
        elif kind == "operator_decide":
            await step_decide(w, step, here)
        elif kind == "operator_revoke":
            await step_revoke(w, step, here)
        elif kind == "operator_issue_key":
            await step_issue_key(w, step, here)
        elif kind == "connected_clients_read":
            await step_clients_read(w, step, here)
        elif kind == "registry_check":
            await step_registry(w, step, here)
        elif kind == "store_check":
            await step_store(w, step, here)
        elif kind == "run_pruning":
            await step_pruning(w, step, here)
        else:
            pytest.fail(f"{here}: unknown step kind {kind!r}")


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["id"] for c in CASES["cases"]])
async def test_conformance_case(case, world, live_tools):
    world.live_tools = live_tools
    async with world.mcp.session_manager.run():
        await run_steps(world, case["steps"], case["id"])


def test_every_case_is_run():
    assert len(CASES["cases"]) == 41
    kinds = {s["do"] for c in CASES["cases"] for s in c["steps"]} | {
        s["do"] for m in CASES["macros"].values() for s in m["steps"]}
    assert kinds <= set(CASES["step_kinds"])


#: Beyond the suite's cases (review controls C12, C7b, C7c): a revoke holds at the NEXT call even right after a served
#: one (no positive cache in the pod, FR-15), for a token and for a key.
NO_CACHE_STEPS = [
    {"do": "use", "macro": "connect"},
    {"do": "mcp_call", "authorization": "Bearer {access_token}", "expect": {"status": 200}},
    {"do": "operator_revoke", "as": "operator", "client": "{client_id}", "expect": {"refused": False}},
    {"do": "mcp_call", "authorization": "Bearer {access_token}", "expect": {"status": 401,
                                                                             "www_authenticate": "invalid_token"}},
    {"do": "operator_issue_key", "as": "operator", "client_name": "Old client",
     "expect": {"refused": False, "schema": "ClientKeyIssueAnswer"}, "save": {"key_client": "body.client_id",
                                                                             "key": "body.key"}},
    {"do": "mcp_call", "authorization": "Bearer {key}", "expect": {"status": 200}},
    {"do": "operator_revoke", "as": "operator", "client": "{key_client}", "expect": {"refused": False}},
    {"do": "mcp_call", "authorization": "Bearer {key}", "expect": {"status": 401, "www_authenticate": "invalid_token"}},
]


async def test_a_revoke_holds_at_the_next_call_after_a_served_one(world, live_tools):
    world.live_tools = live_tools
    async with world.mcp.session_manager.run():
        await run_steps(world, NO_CACHE_STEPS, "no-positive-cache")


async def test_the_leak_scan_sees_values_written_after_the_last_use(world, live_tools):
    """The store scan runs over values the app may overwrite later: the check is made right after the write."""
    world.live_tools = live_tools
    async with world.mcp.session_manager.run():
        await run_steps(world, [{"do": "use", "macro": "connect"},
                                {"do": "store_check", "expect": {"plaintext_absent": [
                                    "{access_token}", "{refresh_token}", "{code}", "{verifier}"]}},
                                {"do": "operator_issue_key", "as": "operator", "client_name": "K",
                                 "expect": {"refused": False}, "save": {"key": "body.key"}},
                                {"do": "store_check", "expect": {"plaintext_absent": ["{key}"]}}], "leak-scan")


# ── Independent review 2026-12-02: pins for the mutations that survived (M08, M09, M12, M19, M20, M23, M27) and for
# the single-use races (R-CODE, R-RT). Each test names the line it guards; the review record holds the red controls.

CODE_STEPS = [{"do": "use", "macro": "register_client"}, {"do": "use", "macro": "file_request"},
              {"do": "use", "macro": "approve_and_get_code"}]


async def _flow(w, steps, name):
    async with w.mcp.session_manager.run():
        await run_steps(w, steps, name)


async def _sql(w, sql: str, **params):
    async with w.maker() as s:
        await s.execute(text(sql), params)
        await s.commit()


async def _revoke_client_row_only(w, client_id: str):
    """The client is revoked but its token rows are not (a partial revoke): every check must read the CLIENT too."""
    await _sql(w, "UPDATE mcp_clients SET revoked_at = now(), revoked_reason = 'review' WHERE client_id = :c",
               c=client_id)


def _token_form(w, **extra):
    return {"client_id": w.vars["client_id"], **extra}


async def _post_token(w, origin, form):
    return await w.client("backend", origin).post("/token", data=form)


async def test_a_revoked_client_cannot_refresh_even_with_a_live_token_row(world, live_tools):
    """M08: `_refresh` reads `client.revoked_at`, not only the token row's."""
    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "connect"}], "m08")
    await _revoke_client_row_only(world, world.vars["client_id"])
    r = await _post_token(world, ORIGIN, _token_form(world, grant_type="refresh_token",
                                                     refresh_token=world.vars["refresh_token"]))
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant", r.text
    assert await world.count("SELECT count(*) FROM mcp_tokens") == 1


async def test_a_refresh_at_another_origin_is_refused(world, live_tools):
    """M09: a refresh token is bound to its resource; another OAuth origin of this app mints nothing."""
    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "connect"}], "m09")
    r = await _post_token(world, OTHER, _token_form(world, grant_type="refresh_token",
                                                    refresh_token=world.vars["refresh_token"]))
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant", r.text
    assert await world.count("SELECT count(*) FROM mcp_tokens") == 1


async def test_a_revoked_clients_access_token_is_refused_at_the_pod(world, live_tools):
    """M12: introspection reads the client's revocation for an access token whose row is still live."""
    world.live_tools = live_tools
    async with world.mcp.session_manager.run():
        await run_steps(world, [{"do": "use", "macro": "connect"}, {
            "do": "mcp_call", "authorization": "Bearer {access_token}", "expect": {"status": 200}}], "m12a")
        await _revoke_client_row_only(world, world.vars["client_id"])
        await run_steps(world, [{"do": "mcp_call", "authorization": "Bearer {access_token}",
                                 "expect": {"status": 401, "www_authenticate": "invalid_token"}}], "m12b")


async def test_a_revoked_client_files_no_new_request(world, live_tools):
    """M19 + ENH015-REVOKED-REFUSE (contract rev 2): a revoked client is refused at /authorize with access_denied
    (redirected, its redirect checked first) and nothing reaches the operator's queue."""
    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "register_client"}], "m19")
    await _revoke_client_row_only(world, world.vars["client_id"])
    r = await world.client("backend", ORIGIN).get("/authorize", headers={"Accept": "application/json"}, params={
        "client_id": world.vars["client_id"], "redirect_uri": world.vars["redirect_uri"], "response_type": "code",
        "code_challenge": world.vars["challenge"], "code_challenge_method": "S256", "state": "s-1"})
    assert r.status_code == 302, r.text
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.headers["location"]).query))
    assert r.headers["location"].startswith(world.vars["redirect_uri"])
    assert q["error"] == "access_denied" and q["state"] == "s-1" and "code" not in q, q
    assert await world.approvals() == 0


async def test_a_continue_after_the_window_mints_no_code_even_if_approved(world, live_tools):
    """ENH015-LATE-FINISH (contract rev 2): approved in time, continued after approval_pending_seconds: refused with
    access_denied, and no code is minted."""
    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "register_client"}, {"do": "use", "macro": "file_request"},
                        {"do": "operator_decide", "approval": "{approval_id}", "as": "operator",
                         "decision": "approve", "expect": {"approval_status": "approved", "refused": False}}], "late")
    world.clock.offset += timedelta(seconds=CONTRACT["constants"]["lifetimes"]["approval_pending_seconds"] + 1)
    r = await world.client("backend", ORIGIN).get("/authorize/continue", params={"handle": world.vars["handle"]})
    assert r.status_code == 302, r.text
    q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(r.headers["location"]).query))
    assert q["error"] == "access_denied" and "code" not in q, q
    assert await world.count("SELECT count(*) FROM mcp_authorizations WHERE code_hash IS NOT NULL") == 0
    assert await world.count("SELECT count(*) FROM mcp_tokens") == 0


async def test_a_continue_at_exactly_the_expiry_is_refused(world, live_tools, monkeypatch):
    """The LATE-FINISH boundary: the window is [filed, filed + approval_pending_seconds); at expires_at it is shut."""
    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "register_client"}, {"do": "use", "macro": "file_request"},
                        {"do": "operator_decide", "approval": "{approval_id}", "as": "operator",
                         "decision": "approve", "expect": {"approval_status": "approved", "refused": False}}], "edge")
    async with world.maker() as s:
        expires = (await s.execute(text("SELECT expires_at FROM mcp_authorizations"))).scalar_one()
    from src.services.mcp_client_auth import clock as auth_clock

    monkeypatch.setattr(auth_clock, "now", lambda: expires)  # exactly the boundary (the harness patched this name)
    r = await world.client("backend", ORIGIN).get("/authorize/continue", params={"handle": world.vars["handle"]})
    assert r.status_code == 302 and "error=access_denied" in r.headers["location"], r.headers.get("location")
    assert await world.count("SELECT count(*) FROM mcp_authorizations WHERE code_hash IS NOT NULL") == 0


async def test_a_continue_inside_the_window_still_mints_a_code(world, live_tools):
    """The LATE-FINISH guard's other side: one second before expiry the approved request completes."""
    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "register_client"}, {"do": "use", "macro": "file_request"},
                        {"do": "operator_decide", "approval": "{approval_id}", "as": "operator",
                         "decision": "approve", "expect": {"approval_status": "approved", "refused": False}}], "ontime")
    world.clock.offset += timedelta(seconds=CONTRACT["constants"]["lifetimes"]["approval_pending_seconds"] - 5)
    r = await world.client("backend", ORIGIN).get("/authorize/continue", params={"handle": world.vars["handle"]})
    assert r.status_code == 302 and "code=" in r.headers["location"], r.headers.get("location")


# ── ENH015-F7-CFIP (operator 2026-12-02), the suite rule: CF-Connecting-IP is believed only when the peer is in
# MCP_OAUTH_TRUSTED_PROXIES AND X-Real-IP is in MCP_TUNNEL_PEERS; from a trusted peer otherwise the source is X-Real-IP.
# The harness's ASGI peer is 127.0.0.1 (standing in for the ingress controller).

async def _authorize_json(w, extra_headers):
    reg = await w.client("backend", ORIGIN).post("/register", json={"client_name": "CF",
                                                                    "redirect_uris": ["http://127.0.0.1:1/cb"]},
                                                 headers=extra_headers)
    assert reg.status_code == 201, reg.text
    r = await w.client("backend", ORIGIN).get("/authorize", headers={"Accept": "application/json", **extra_headers},
                                              params={"client_id": reg.json()["client_id"],
                                                      "redirect_uri": "http://127.0.0.1:1/cb", "response_type": "code",
                                                      "code_challenge": w.vars["challenge"],
                                                      "code_challenge_method": "S256", "state": "s-1"})
    return reg.json()["client_id"], r


async def _authorize_html(w, extra_headers):
    reg = await w.client("backend", ORIGIN).post("/register", json={"client_name": "CF",
                                                                    "redirect_uris": ["http://127.0.0.1:1/cb"]},
                                                 headers=extra_headers)
    r = await w.client("backend", ORIGIN).get("/authorize", headers={"Accept": "text/html", **extra_headers},
                                              params={"client_id": reg.json()["client_id"],
                                                      "redirect_uri": "http://127.0.0.1:1/cb", "response_type": "code",
                                                      "code_challenge": w.vars["challenge"],
                                                      "code_challenge_method": "S256", "state": "s-2"})
    assert r.status_code == 200, r.text
    return r.text


async def _sources(w, client_id):
    async with w.maker() as s:
        reg = (await s.execute(text("SELECT registered_from FROM mcp_clients WHERE client_id = :c"),
                               {"c": client_id})).scalar_one()
        auth = (await s.execute(text("SELECT source_address FROM mcp_authorizations WHERE client_id = :c"),
                                {"c": client_id})).scalar_one()
        card = (await s.execute(text("SELECT payload FROM agent_approval_requests a JOIN mcp_authorizations m "
                                     "ON m.approval_id = a.id WHERE m.client_id = :c"), {"c": client_id})).scalar_one()
    if isinstance(card, str):
        card = json.loads(card)
    return reg, auth, card["source_address"]


TUNNEL, LAN = "192.168.244.10", "192.168.244.222"


def _trust_ingress(monkeypatch, peers="127.0.0.1/32"):
    monkeypatch.setenv("MCP_OAUTH_TRUSTED_PROXIES", peers)
    monkeypatch.setenv("MCP_TUNNEL_PEERS", TUNNEL + "/32")


async def test_forged_headers_from_an_untrusted_peer_are_ignored(world, live_tools, monkeypatch):
    world.live_tools = live_tools
    forged = {"X-Real-IP": TUNNEL, "CF-Connecting-IP": "203.0.113.7", "X-Forwarded-For": "203.0.113.9"}
    monkeypatch.delenv("MCP_OAUTH_TRUSTED_PROXIES", raising=False)
    monkeypatch.setenv("MCP_TUNNEL_PEERS", TUNNEL + "/32")
    cid, r = await _authorize_json(world, forged)
    assert r.status_code == 202, r.text
    assert await _sources(world, cid) == ("127.0.0.1", "127.0.0.1", "127.0.0.1")
    _trust_ingress(monkeypatch, "10.1.0.0/16")  # a trust list that does not hold the peer
    cid, r = await _authorize_json(world, forged)
    assert await _sources(world, cid) == ("127.0.0.1", "127.0.0.1", "127.0.0.1")


async def test_a_lan_client_through_the_ingress_cannot_forge_cf_connecting_ip(world, live_tools, monkeypatch):
    """(a) holds, (b) fails: the ingress says the connection came from a LAN address; its CF header is ignored."""
    world.live_tools = live_tools
    _trust_ingress(monkeypatch)
    cid, r = await _authorize_json(world, {"X-Real-IP": LAN, "CF-Connecting-IP": "203.0.113.7"})
    assert r.status_code == 202, r.text
    assert await _sources(world, cid) == (LAN, LAN, LAN)


async def test_cf_connecting_ip_through_the_tunnel_is_the_source(world, live_tools, monkeypatch):
    """Rate-limit buckets (registration and pending), the approval card, its summary and the waiting page all read
    the client's address, never the proxy's X-Forwarded-For."""
    world.live_tools = live_tools
    _trust_ingress(monkeypatch)
    via = {"X-Real-IP": TUNNEL, "CF-Connecting-IP": "203.0.113.7", "X-Forwarded-For": TUNNEL}
    cid, r = await _authorize_json(world, via)
    assert r.status_code == 202, r.text
    assert await _sources(world, cid) == ("203.0.113.7", "203.0.113.7", "203.0.113.7")
    async with world.maker() as s:
        card = (await s.execute(text("SELECT payload FROM agent_approval_requests WHERE id = :i"),
                                {"i": r.json()["approval_id"]})).scalar_one()
    card = json.loads(card) if isinstance(card, str) else card
    from src.services.mcp_client_auth.service import connect_summary

    assert card["forwarded_for"] == TUNNEL and " on 203.0.113.7 wants" in connect_summary(card), card
    page = await _authorize_html(world, via)
    assert "<th>From</th><td>203.0.113.7</td>" in page and "on 203.0.113.7 wants" in page, page
    cid, _ = await _authorize_json(world, {"X-Real-IP": TUNNEL, "CF-Connecting-IP": "not-an-address"})
    assert await _sources(world, cid) == (TUNNEL, TUNNEL, TUNNEL)
    cid, _ = await _authorize_json(world, {"CF-Connecting-IP": "203.0.113.7"})  # no X-Real-IP: the peer
    assert await _sources(world, cid) == ("127.0.0.1", "127.0.0.1", "127.0.0.1")


async def test_the_pending_limit_is_per_cf_client_through_the_tunnel(world, live_tools, monkeypatch):
    """F-7: behind the tunnel, one client's 5 pending requests do not lock out another client."""
    from src.services.mcp_client_auth.service import PENDING_APPROVALS_PER_SOURCE

    world.live_tools = live_tools
    _trust_ingress(monkeypatch)
    via = {"X-Real-IP": TUNNEL}
    for _ in range(PENDING_APPROVALS_PER_SOURCE):
        _, r = await _authorize_json(world, {**via, "CF-Connecting-IP": "203.0.113.1"})
        assert r.status_code == 202, r.text
    _, r = await _authorize_json(world, {**via, "CF-Connecting-IP": "203.0.113.1"})
    assert r.status_code == 302 and "temporarily_unavailable" in r.headers["location"]
    _, r = await _authorize_json(world, {**via, "CF-Connecting-IP": "203.0.113.2"})
    assert r.status_code == 202, r.text


async def test_one_client_cannot_revoke_another_clients_token(world, live_tools):
    """M20: RFC 7009 — a token presented by a client that does not own it changes nothing."""
    world.live_tools = live_tools
    async with world.mcp.session_manager.run():
        await run_steps(world, [{"do": "use", "macro": "connect"}], "m20a")
        victim_token = world.vars["access_token"]
        other = await world.client("backend", ORIGIN).post("/register", json={
            "client_name": "Other", "redirect_uris": ["http://127.0.0.1:1/cb"]})
        r = await world.client("backend", ORIGIN).post("/revoke", data={"token": victim_token,
                                                                         "client_id": other.json()["client_id"]})
        assert r.status_code == 200, r.text
        assert await world.count("SELECT count(*) FROM mcp_tokens WHERE revoked_at IS NOT NULL") == 0
        await run_steps(world, [{"do": "mcp_call", "authorization": "Bearer {access_token}",
                                 "expect": {"status": 200}}], "m20b")


async def test_the_waiting_page_escapes_the_client_name(world, live_tools):
    """M23: the client name is the registrant's text, shown on a page on the operator's https origin."""
    world.live_tools = live_tools
    c = world.client("backend", ORIGIN)
    reg = await c.post("/register", json={"client_name": "<script>alert(1)</script>",
                                          "redirect_uris": ["http://127.0.0.1:1/cb"]})
    r = await c.get("/authorize", headers={"Accept": "text/html"}, params={
        "client_id": reg.json()["client_id"], "redirect_uri": "http://127.0.0.1:1/cb", "response_type": "code",
        "code_challenge": world.vars["challenge"], "code_challenge_method": "S256", "state": "s-1"})
    assert r.status_code == 200, r.text
    assert "<script>alert(1)" not in r.text and "&lt;script&gt;alert(1)" in r.text


async def test_a_client_revoked_after_its_code_was_minted_gets_no_tokens(world, live_tools):
    """M27: the code exchange re-reads the client's revocation before it issues."""
    world.live_tools = live_tools
    await _flow(world, CODE_STEPS, "m27")
    await _revoke_client_row_only(world, world.vars["client_id"])
    r = await _post_token(world, ORIGIN, _token_form(world, grant_type="authorization_code", code=world.vars["code"],
                                                     redirect_uri=world.vars["redirect_uri"],
                                                     code_verifier=world.vars["verifier"]))
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant", r.text
    assert await world.count("SELECT count(*) FROM mcp_tokens") == 0


def _racer(monkeypatch, sql: str, **params):
    """Make a concurrent request win the race: on the FIRST `clock.now()` inside the route (after the row was read),
    another connection commits `sql`."""
    from sqlalchemy import create_engine

    from src.services.mcp_client_auth import clock

    inner, fired = clock.now, []

    def now():
        if not fired:
            fired.append(True)
            engine = create_engine(_db_url().replace("+asyncpg", "+psycopg2"), poolclass=NullPool)
            with engine.begin() as conn:
                conn.execute(text(sql), params)
            engine.dispose()
        return inner()

    monkeypatch.setattr(clock, "now", now)
    return fired


async def test_a_code_spent_by_a_concurrent_exchange_mints_nothing(world, live_tools, monkeypatch):
    """R-CODE: the single use is one conditional UPDATE; the loser of a race is a reuse and gets no tokens."""
    from src.services.mcp_client_auth import tokens

    world.live_tools = live_tools
    await _flow(world, CODE_STEPS, "race-code")
    fired = _racer(monkeypatch, "UPDATE mcp_authorizations SET code_used_at = now() WHERE code_hash = :h",
                   h=tokens.sha256_hex(world.vars["code"]))
    r = await _post_token(world, ORIGIN, _token_form(world, grant_type="authorization_code", code=world.vars["code"],
                                                     redirect_uri=world.vars["redirect_uri"],
                                                     code_verifier=world.vars["verifier"]))
    assert fired, "the racer never ran: the route no longer reads the clock after the row"
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant", r.text
    assert await world.count("SELECT count(*) FROM mcp_tokens") == 0


async def test_a_refresh_token_rotated_by_a_concurrent_refresh_mints_nothing(world, live_tools, monkeypatch):
    """R-RT: rotation is one conditional UPDATE; the loser of a race is a reuse: no pair, the client is revoked."""
    from src.services.mcp_client_auth import tokens

    world.live_tools = live_tools
    await _flow(world, [{"do": "use", "macro": "connect"}], "race-rt")
    fired = _racer(monkeypatch, "UPDATE mcp_tokens SET rotated_at = now() WHERE refresh_hash = :h",
                   h=tokens.sha256_hex(world.vars["refresh_token"]))
    r = await _post_token(world, ORIGIN, _token_form(world, grant_type="refresh_token",
                                                     refresh_token=world.vars["refresh_token"]))
    assert fired
    assert r.status_code == 400 and r.json()["error"] == "invalid_grant", r.text
    assert await world.count("SELECT count(*) FROM mcp_tokens") == 1
    assert await world.count("SELECT count(*) FROM mcp_clients WHERE revoked_at IS NOT NULL") == 1
