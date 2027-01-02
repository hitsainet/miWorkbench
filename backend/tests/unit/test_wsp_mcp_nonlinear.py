"""ENH-019 071 FTASKS 6.5 (FR-071.11): an MLP probe's bundle through the LIVE MCP registry, against the REAL app.

The server is built as a deployment builds it (`build_server` with the `wsp` and `read` categories), and its own
`MiWorkbenchClient` talks to the real FastAPI app through an ASGI transport that records every request. So each test
crosses the registration, the tool, the client, the route, the kind map and the gate:

* `wsp_mlp_enabled` off → `build_wsp_bundle` answers the route's 409 `wsp_phase_not_enabled` with the setting named,
  from exactly one `POST /wsp/bundles` carrying `{probe_id}`; no bundle row, nothing queued;
* on → one `POST /wsp/bundles` with `{probe_id}`, one `mlp_probe` bundle row, one build task with its id;
* `get_environment_settings` answers both keys as runtime settings in the `probes` category, off by default: the
  operator turns them on in Settings → Environment (the tab renders every runtime key from this answer). They are
  not `manage_setting` keys: that tool writes the Settings page's stored, non-secret keys, never a runtime key, and
  miWorkbench has no agent write path for runtime settings (Feature 036 D5) — each enable is the operator's.

Control (`0xcc/reviews/071_implementation_controls_2026-12-28.md`): drop `wsp_bundles` from
`tools.CATEGORY_MODULES["wsp"]` → the tool is not registered → red.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from src.core import runtime_settings
from tests.support.wsp_world import FakeForgeUses, add_view, seed_probe, sync_db  # noqa: F401 (fixture)


@pytest.fixture(autouse=True)
def _fresh_overrides():
    runtime_settings.reset()
    yield
    runtime_settings.reset()


class _Recording(httpx.AsyncBaseTransport):
    """The app, behind a transport that records `(method, path, json body)` of every request but health checks."""

    def __init__(self, inner: httpx.AsyncBaseTransport):
        self.inner, self.requests = inner, []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        body = await request.aread()
        if not request.url.path.endswith("/health"):
            self.requests.append((request.method, request.url.path, json.loads(body) if body else None))
        return await self.inner.handle_async_request(request)


@pytest.fixture
async def live(async_session):
    """`(mcp server, recording transport)`: the deployed shape of the `wsp` + `read` categories over the real app."""
    from src.core.deps import get_db
    from src.main import app
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from tests.support.mcp_drive import placeholder_overrides

    async def _db():
        yield async_session

    app.dependency_overrides[get_db] = _db
    mcp, client = build_server(MCPSettings(tool_categories="wsp,read", allow_anonymous=True, _env_file=None,
                                           **placeholder_overrides()), stdio=True)
    transport = _Recording(httpx.ASGITransport(app=app))
    old = client._http  # noqa: SLF001 — the client's own base URL and agent header, over the app
    client._http = httpx.AsyncClient(base_url=old.base_url, headers=old.headers, transport=transport)  # noqa: SLF001
    await old.aclose()
    try:
        yield mcp, transport
    finally:
        app.dependency_overrides.pop(get_db, None)
        await client.close()


async def _call(mcp, name: str, arguments: dict):
    from mcp import Client

    async with Client(mcp) as session:
        return await session.call_tool(name, arguments)


@pytest.fixture
def queue(monkeypatch):
    from src.workers import wsp_tasks

    sent = []
    monkeypatch.setattr(wsp_tasks.build_wsp_bundle, "apply_async",
                        lambda kwargs, task_id: sent.append(kwargs) or SimpleNamespace(id=task_id))
    return sent


def _ready_mlp_probe(db):
    from src.models.wsp import WspActivationCapture
    from src.services.wsp_capture import calibration_arrays_sha256

    world = seed_probe(db, architecture="mlp", architecture_params={"hidden_widths": [8]})
    for role, digit in (("eval", "1"), ("calibration", "3")):
        view = add_view(db, world, role=role)
        parity = {"passed": True}
        if role == "calibration":
            parity.update(threshold_served=None, calibration_arrays_sha256=calibration_arrays_sha256(None, None, None))
        db.add(WspActivationCapture(probe_id=world.probe_id, dataset_id=view, role=role, layer=1, scope="all",
                                    status="ready", row_ids_sha256=digit * 64, rows=40, parity=parity))
    db.commit()
    return world


def _bundles(db, world):
    from src.models.wsp import WspBundle

    db.expire_all()
    return db.query(WspBundle).filter(WspBundle.probe_id == world.probe_id).all()


@pytest.mark.asyncio
async def test_the_tool_relays_the_gate_refusal_with_the_setting(live, sync_db, queue, monkeypatch):
    mcp, transport = live
    world = _ready_mlp_probe(sync_db)
    FakeForgeUses([]).install(monkeypatch)
    result = await _call(mcp, "build_wsp_bundle", {"probe_id": world.probe_id})
    assert result.is_error, result
    text = result.content[0].text
    assert "409" in text and "wsp_phase_not_enabled" in text and '"setting": "wsp_mlp_enabled"' in text, text[:400]
    assert transport.requests == [("POST", "/api/v1/wsp/bundles", {"probe_id": world.probe_id})]
    assert queue == [] and _bundles(sync_db, world) == []


@pytest.mark.asyncio
async def test_the_tool_queues_one_mlp_build(live, sync_db, queue, monkeypatch):
    mcp, transport = live
    world = _ready_mlp_probe(sync_db)
    FakeForgeUses([]).install(monkeypatch)
    runtime_settings.apply({"wsp_mlp_enabled": True})
    result = await _call(mcp, "build_wsp_bundle", {"probe_id": world.probe_id})
    assert not result.is_error, result.content[0].text[:400]
    answer = result.structured_content
    assert answer["status"] == "building", answer
    assert transport.requests == [("POST", "/api/v1/wsp/bundles", {"probe_id": world.probe_id})]
    rows = _bundles(sync_db, world)
    assert len(rows) == 1 and rows[0].bundle_kind == "mlp_probe" and rows[0].id == answer["bundle_id"]
    assert [k["bundle_id"] for k in queue] == [answer["bundle_id"]]


@pytest.mark.asyncio
async def test_both_keys_reach_the_agent_as_runtime_settings(live):
    mcp, transport = live
    result = await _call(mcp, "get_environment_settings", {})
    assert not result.is_error, result.content[0].text[:400]
    answer = result.structured_content
    settings = answer["settings"] if "settings" in answer else answer["result"]["settings"]
    for key in ("wsp_mlp_enabled", "wsp_barrier_enabled"):
        row = settings[key]
        assert (row["group"], row["category"], row["runtime_writable"], row["value"]) == ("runtime", "probes", True,
                                                                                           False), row
    assert transport.requests == [("GET", "/api/v1/environment", None)]


def test_runtime_keys_are_not_manage_setting_keys():
    """`manage_setting` writes the Settings page's stored keys; a runtime key there would bypass the operator's
    Environment tab (and its history). Its key enum is read from the live tool schema."""
    from tests.support import mcp_drive

    [tool] = [t for t in mcp_drive.wire_tools(mcp_drive.build_category("settings")) if t.name == "manage_setting"]
    schema = json.dumps(tool.input_schema)
    assert "wsp_mlp_enabled" not in schema and "wsp_barrier_enabled" not in schema
