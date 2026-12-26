"""The J-Lens WSP bundle's held-out sets are a build parameter (025 8.2's poetry rerun), not a code constant.

Each layer is driven for real: the service's choice check (`resolve_heldout_sets`), the worker's build writing the
choice into `heldout_ref` and the capture reading it back, the REST route forwarding it to the task (and omitting it
for the default, so a default build's task call is unchanged), the summary reading it from the manifest, and the MCP
tool's request body.

Controls (cp/cmp restore, recorded in the commit): drop the route's `extra["heldout_sets"] = ...` → the forwarding
test red; build_run iterating `ex.HELDOUT_SETS` instead of the choice → the build test red; the MCP tool's
`body["heldout_sets"] = ...` dropped → the tool test red.
"""
from __future__ import annotations

import asyncio
import types

import pytest

from src.services import jlens_wsp_export as ex
from tests.unit.test_jlens_wsp_reachability import _residuals, lens_world  # noqa: F401 - the fixture


def test_the_default_is_todays_constant_and_choices_are_checked():
    assert ex.resolve_heldout_sets(None) == ("multihop", "multilingual", "poetry_heldout")
    assert ex.resolve_heldout_sets(None) is ex.HELDOUT_SETS
    assert ex.heldout_choices() == ("multihop", "multilingual", "poetry_heldout")
    # canonical order, duplicates and the manifest's `jlens-` prefix folded
    assert ex.resolve_heldout_sets(["poetry_heldout", "jlens-multihop", "multihop"]) == ("multihop", "poetry_heldout")
    for names, code in ((["nope"], "heldout_sets_unknown"), (["poetry"], "heldout_set_is_practice"),
                        ([], "heldout_sets_empty")):
        with pytest.raises(ex.ExportRefused) as refused:
            ex.resolve_heldout_sets(names)
        assert refused.value.code == code and refused.value.status == 422
    with pytest.raises(ex.ExportRefused) as refused:
        ex.resolve_heldout_sets(["poetry_heldout", "bogus"])
    assert refused.value.detail()["unknown"] == ["bogus"]
    assert refused.value.detail()["known"] == ["multihop", "multilingual", "poetry_heldout"]


def test_the_build_records_the_choice_and_the_capture_follows_it(lens_world):
    w = lens_world
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals(),
                      heldout_sets=["poetry_heldout"])
    assert [s["name"] for s in w.bundle.manifest["heldout_ref"]["sets"]] == ["jlens-poetry_heldout"]
    cap = w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    assert cap["sets"] == ["jlens-poetry_heldout"]
    from src.api.v1.endpoints.jlens_wsp import summary

    w.bundle.created_at = None
    assert summary(w.bundle)["heldout_sets"] == ["poetry_heldout"]


def test_the_build_refuses_an_unknown_choice_before_any_capture(lens_world):
    w = lens_world
    residuals = _residuals()
    with pytest.raises(ex.ExportRefused):
        w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1], residuals=residuals,
                          heldout_sets=["typo"])
    assert residuals.calls == []


def _route_world(monkeypatch):
    from src.api.v1.endpoints import jlens, jlens_wsp

    monkeypatch.setattr(jlens, "_ref_by_slug", lambda slug: types.SimpleNamespace(slug="org--m"))
    monkeypatch.setattr(jlens, "_service", lambda: types.SimpleNamespace(fitted_layers=lambda r: [1, 2, 3]))

    async def model_for_lens(db, r):
        return types.SimpleNamespace(id="m_1")

    monkeypatch.setattr(jlens, "_model_for_lens", model_for_lens)
    monkeypatch.setattr(jlens_wsp, "resolve_gpu_request", lambda *a, **k: "auto")
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: None)
    added = []

    class Session:
        def add(self, row):
            row.id = "wsb_0123456789ab"
            added.append(row)

        def commit(self):
            pass

        def close(self):
            pass

    monkeypatch.setattr(jlens_wsp, "_session", Session)
    queued = []
    monkeypatch.setattr(jlens_wsp, "gpu_delay",
                        lambda t: (lambda **k: queued.append(k) or types.SimpleNamespace(id="t9")))
    return jlens_wsp, queued, added


def test_the_route_forwards_the_choice_and_refuses_unknown_names(monkeypatch):
    jlens_wsp, queued, added = _route_world(monkeypatch)
    body = jlens_wsp.JlensWspBundleRequest(layers=[2], heldout_sets=["poetry_heldout", "multihop"])
    asyncio.run(jlens_wsp.build_jlens_wsp_bundle("org--m", body, db=None))
    assert queued == [{"bundle_id": "wsb_0123456789ab", "layers": [2], "gpu_request": "auto",
                       "heldout_sets": ["multihop", "poetry_heldout"]}]
    asyncio.run(jlens_wsp.build_jlens_wsp_bundle("org--m", jlens_wsp.JlensWspBundleRequest(layers=[2]), db=None))
    assert "heldout_sets" not in queued[1]                       # the default's task call is unchanged
    with pytest.raises(Exception) as refused:
        asyncio.run(jlens_wsp.build_jlens_wsp_bundle(
            "org--m", jlens_wsp.JlensWspBundleRequest(layers=[2], heldout_sets=["poetry"]), db=None))
    assert refused.value.status_code == 422 and refused.value.detail["code"] == "heldout_set_is_practice"
    assert len(queued) == 2 and len(added) == 2                  # refused before a row or a task


def test_the_mcp_tool_sends_the_choice():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens_wsp
    from tests.support.mcp_drive import recorded_workbench

    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_wsp.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("build_jlens_wsp_bundle", {"slug": "org--m", "layers": [16],
                                                         "heldout_sets": ["poetry_heldout"]}))
    assert client.post.await_count == 1
    assert client.post.await_args.kwargs["json_body"] == {"layers": [16], "gpu": "auto",
                                                          "heldout_sets": ["poetry_heldout"]}
