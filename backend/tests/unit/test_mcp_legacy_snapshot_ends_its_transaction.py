"""debt2 item 2: `legacy_snapshot` ends the transaction its SELECT opened.

It used to return with the session still inside a transaction that held an ACCESS SHARE lock on
`mcp_legacy_token_uses`, so a TRUNCATE (the conformance fixture's, `test_mcp_client_approval_conformance`) or a
migration waited on the request's session forever. Here a second connection truncates the table, with a short lock
timeout, while the first session is still open: it must not wait.

Control (recorded in the debt2 report): delete the `await db.commit()` after the snapshot is built -> both asserts red
(the TRUNCATE fails with `lock_timeout`).
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import text

from src.services.mcp_client_auth import service


@pytest.mark.asyncio
async def test_legacy_snapshot_leaves_no_transaction_open(async_engine, async_session):
    now = datetime.now(timezone.utc)
    await service.record_legacy_uses(async_session, [{"source_address": "10.0.0.9", "user_agent": "ua/1", "count": 1,
                                                      "first_used_at": now, "last_used_at": now}])
    snapshot = await service.legacy_snapshot(async_session)
    assert snapshot["count"] == 1 and snapshot["sources"][0]["source_address"] == "10.0.0.9"

    assert not async_session.in_transaction(), "legacy_snapshot returned inside an open transaction"
    async with async_engine.connect() as other:
        async with other.begin():
            await other.execute(text("SET LOCAL lock_timeout = '2s'"))
            await other.execute(text("TRUNCATE mcp_legacy_token_uses"))
