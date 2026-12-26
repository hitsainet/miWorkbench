"""ENH-006 D79 in miWorkbench (decision ENH014-PW3B-D1, operator 2026-11-30; train W-ENH014b): "Approve all settings
changes (N)", as miServer, miDataworks and miForge build it.

`POST /api/v1/mcp/approvals/approve-batch` with `{"kind": "settings", "approval_ids": [...]}`, on the real app and the
test database, with requests filed the way agents file them (an agent's checkpoint-pruning write or delete through
`PUT /settings` / `DELETE /settings/{key}`, PW3b's route gate):

* every id is approved as a single approve would: its own row `approved`, `decided_by='operator'`, one shared
  `batch_id`; nothing is written yet; each agent's re-call with its id then writes exactly its own change, once;
* the WHOLE batch is checked first: an id of another kind (a code rule, a steering run), a decided id or an unknown
  id is named in a 409 and NOTHING is approved;
* operator-only: an agent's batch is refused 403 and nothing changes;
* the settings kind is exactly `SETTINGS_CHANGE_ACTIONS`, and every queued action is classified (the exact-set pin of
  `test_approvals_no_settings_change_requests.py` reads the same table).

Controls (record `0xcc/reviews/train_w-enh014b_2026-11-30.md`): the `settings` entry of `BATCH_KINDS` removed; the
pre-check skipped; only the first id approved; the agent refusal dropped.
"""
from __future__ import annotations

import httpx
import pytest
from sqlalchemy import select

AGENT = {"X-MiStudio-Agent": "mcp"}
HEADER = "X-MiStudio-Approval-Request"
BATCH = "/api/v1/mcp/approvals/approve-batch"


def _app():
    from src.main import app

    return app


async def _call(method, url, headers=None, **kwargs):
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(method, url, headers=headers or {}, **kwargs)


async def _fresh(query):
    from src.core.database import AsyncSessionLocal

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(query)).scalars().all()


async def _rows(ids) -> dict:
    from src.models.agent_approval import AgentApprovalRequest

    return {r.id: r for r in await _fresh(select(AgentApprovalRequest).where(AgentApprovalRequest.id.in_(ids)))}


async def _setting(key: str):
    from src.models.app_setting import AppSetting

    rows = await _fresh(select(AppSetting.value).where(AppSetting.key == key))
    return rows[0] if rows else None


def _put(key, value):
    return {"key": key, "value": value, "is_sensitive": False, "category": "general"}


async def _file_write(key: str, value: str) -> str:
    r = await _call("PUT", "/api/v1/settings", AGENT, json=_put(key, value))
    assert r.status_code == 202 and r.json()["action"] == "set_checkpoint_prune_policy", r.text[:300]
    return r.json()["approval_request_id"]


async def _file_delete(key: str) -> str:
    r = await _call("DELETE", f"/api/v1/settings/{key}", AGENT)
    assert r.status_code == 202 and r.json()["action"] == "set_checkpoint_prune_policy", r.text[:300]
    return r.json()["approval_request_id"]


async def _other(tool: str) -> str:
    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as s:
        row = AgentApprovalRequest(tool_name=tool, payload={"sae_id": "s", "prompt": "p"}, status="pending",
                                   requested_by="mcp")
        s.add(row)
        await s.commit()
        return row.id


def test_the_settings_kind_is_exactly_the_settings_changes():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, BATCH_KINDS, SETTINGS_CHANGE_ACTIONS

    assert BATCH_KINDS["settings"] == SETTINGS_CHANGE_ACTIONS == frozenset({"set_checkpoint_prune_policy"})
    assert SETTINGS_CHANGE_ACTIONS <= set(APPROVABLE_TOOLS)
    assert not BATCH_KINDS["settings"] & BATCH_KINDS["code_rules"], "a batch never mixes kinds"


async def test_every_id_is_approved_as_a_single_approve_would_then_each_recall_writes_its_own_change(async_session):
    assert (await _call("PUT", "/api/v1/settings", json=_put("checkpoint_prune_keep_last", "5"))).status_code == 200
    ids = [await _file_write("checkpoint_prune_enabled", "true"),
           await _file_write("checkpoint_prune_keep_best", "2"),
           await _file_delete("checkpoint_prune_keep_last")]
    out = await _call("POST", BATCH, json={"kind": "settings", "approval_ids": ids})
    assert out.status_code == 200, out.text
    body = out.json()
    batch_id = body["batch_id"]
    assert batch_id and body["kind"] == "settings"
    assert [(r["id"], r["status"]) for r in body["results"]] == [(i, "approved") for i in ids]
    rows = await _rows(ids)
    assert {(r.status, r.decided_by, r.batch_id) for r in rows.values()} == {("approved", "operator", batch_id)}
    # Approving marks; nothing is written until each agent calls again.
    assert await _setting("checkpoint_prune_enabled") is None and await _setting("checkpoint_prune_keep_last") == "5"

    assert (await _call("PUT", "/api/v1/settings", {**AGENT, HEADER: ids[0]},
                        json=_put("checkpoint_prune_enabled", "true"))).status_code == 200
    assert (await _call("PUT", "/api/v1/settings", {**AGENT, HEADER: ids[1]},
                        json=_put("checkpoint_prune_keep_best", "2"))).status_code == 200
    assert (await _call("DELETE", "/api/v1/settings/checkpoint_prune_keep_last",
                        {**AGENT, HEADER: ids[2]})).status_code == 204
    assert (await _setting("checkpoint_prune_enabled"), await _setting("checkpoint_prune_keep_best"),
            await _setting("checkpoint_prune_keep_last")) == ("true", "2", None)
    assert {r.status for r in (await _rows(ids)).values()} == {"consumed"}

    history = (await _call("GET", "/api/v1/mcp/approvals", params={"decided": "true"})).json()["approvals"]
    assert {h["id"]: h["batch_id"] for h in history if h["id"] in ids} == {i: batch_id for i in ids}


@pytest.mark.parametrize("tool", ["code_rule_approve", "steer_compare"])
async def test_a_mixed_kind_batch_is_refused_whole_before_anything_is_approved(async_session, tool):
    a = await _file_write("checkpoint_prune_enabled", "true")
    b = await _file_write("checkpoint_prune_dry_run", "false")
    other = await _other(tool)
    out = await _call("POST", BATCH, json={"kind": "settings", "approval_ids": [a, other, b]})
    assert out.status_code == 409, out.text
    detail = out.json()["detail"]
    assert detail["code"] == "approve_batch_refused"
    assert [r["id"] for r in detail["refused"]] == [other] and tool in detail["refused"][0]["why"]
    assert {(r.status, r.batch_id) for r in (await _rows([a, b, other])).values()} == {("pending", None)}


async def test_settings_changes_never_join_a_code_rule_batch(async_session):
    a = await _file_write("checkpoint_prune_enabled", "true")
    out = await _call("POST", BATCH, json={"kind": "code_rules", "approval_ids": [a]})
    assert out.status_code == 409 and out.json()["detail"]["refused"][0]["id"] == a, out.text
    assert (await _rows([a]))[a].status == "pending"


async def test_a_decided_or_unknown_id_is_named_and_nothing_is_approved(async_session):
    a = await _file_write("checkpoint_prune_enabled", "true")
    decided = await _file_write("checkpoint_prune_dry_run", "true")
    assert (await _call("POST", f"/api/v1/mcp/approvals/{decided}/deny", json={"reason": "no"})).status_code == 200
    out = await _call("POST", BATCH, json={"kind": "settings", "approval_ids": [a, decided, "no-such-request"]})
    assert out.status_code == 409, out.text
    refused = {r["id"]: r["why"] for r in out.json()["detail"]["refused"]}
    assert set(refused) == {decided, "no-such-request"}
    assert (await _rows([a]))[a].status == "pending"


@pytest.mark.parametrize("header", ["mcp", "miassist", ""])
async def test_an_agent_cannot_batch_approve_settings_changes(async_session, header):
    ids = [await _file_write("checkpoint_prune_enabled", "true"), await _file_write("checkpoint_prune_dry_run", "true")]
    out = await _call("POST", BATCH, {"X-MiStudio-Agent": header}, json={"kind": "settings", "approval_ids": ids})
    assert out.status_code == 403 and out.json()["detail"]["code"] == "approval_operator_only", out.text
    assert {r.status for r in (await _rows(ids)).values()} == {"pending"}
