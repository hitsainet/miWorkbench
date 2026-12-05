"""`GET /mcp/approvals` answers `total` = how many requests MATCHED, not the page's length (train W-5, debt 4).

`ApprovalListResponse.total` was `len(approvals)`, so with more matches than one page the count read as the page:
miAssist's overview reads `total` as the list's whole count (`tools/core._total`). Readers checked before the change:
the frontend store reads `approvals.length` only; no MCP tool reads the list; miAssist's pending cap pages on
`len(items)` and its overview on `total` (its fakes already answer `total=len(rows)` beside a sliced page).

Through the route, on the test database: filters (`status`, `decided`) count, `limit`/`offset` do not. Control:
`total=len(approvals)` restored → red (record `0xcc/reviews/train_w5_2026-11-29.md`).
"""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.core import runtime_settings
from src.models.agent_approval import AgentApprovalRequest

API = "/api/v1"


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    from src.api.v1.endpoints import mcp_approvals

    monkeypatch.setattr(mcp_approvals, "emit_progress", lambda **_: None)
    runtime_settings.reset()


async def _seed(session, pending: int, denied: int) -> None:
    now = datetime.now(timezone.utc)
    for i in range(pending):
        session.add(AgentApprovalRequest(tool_name="start_probe_training_run", payload={"i": i}, status="pending",
                                         requested_by="mcp"))
    for i in range(denied):
        session.add(AgentApprovalRequest(tool_name="start_probe_training_run", payload={"d": i}, status="denied",
                                         requested_by="mcp", resolved_at=now, decided_by="operator"))
    await session.commit()


@pytest.mark.parametrize("query, page, total", [
    ("status=pending&limit=3", 3, 7),
    ("status=pending&limit=3&offset=6", 1, 7),
    ("status=pending&limit=500", 7, 7),
    ("decided=true&limit=2", 2, 4),
    ("status=denied&limit=1&offset=1", 1, 4),
    ("limit=5&offset=10", 1, 11),
    ("status=approved", 0, 0),
])
async def test_total_counts_every_match_and_the_page_is_the_page(client, async_session, query, page, total):
    await _seed(async_session, pending=7, denied=4)
    response = await client.get(f"{API}/mcp/approvals?{query}")
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(body["approvals"]) == page, body
    assert body["total"] == total, body


def test_the_field_says_what_it_counts():
    from src.api.v1.endpoints.mcp_approvals import ApprovalListResponse

    description = ApprovalListResponse.model_fields["total"].description or ""
    assert "match" in description and "not this page's length" in description, description
