"""ENH-015 Connected clients (FR-14 – FR-17; FTDD 049 §2.5): the operator's list, revoke and per-client keys.

UI only (BR-10): no MCP tool calls these routes, and each refuses any request carrying `X-MiStudio-Agent` (403
`mcp_clients_operator_only`), recorded as OPERATOR_ONLY in `tests/support/parity/exemptions.py` with ENH-015 FR-17 as
the reason. Removing `api_router.include_router(mcp_clients.router)` fails `test_mcp_oauth_wiring.py` and the
conformance cases `operator-revokes-one-client`, `per-client-key` and `connected-clients-row`.
"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.ext.asyncio import AsyncSession

from src.core.deps import get_db
from src.services.mcp_client_auth import service

from .mcp_approvals import AGENT_HEADER

router = APIRouter(prefix="/mcp/clients", tags=["mcp-clients"])

REFUSAL_CODE = "mcp_clients_operator_only"


def refuse_agents(request: Request) -> None:
    """FR-17: listing, revoking and issuing keys are the operator's, in the UI. Any value of the header is refused."""
    if request.headers.get(AGENT_HEADER) is not None:
        raise HTTPException(
            status_code=403,
            detail={"code": REFUSAL_CODE,
                    "message": "Connected clients are the operator's, in miWorkbench's Connected clients page. "
                               "An agent cannot list, revoke or issue them."},
        )


class McpConnectedClientRow(BaseModel):
    client_id: str
    client_name: str
    kind: str
    redirect_uris: list[str]
    resource: Optional[str] = None
    approved_by: str
    approved_at: Optional[str] = None
    last_used_at: Optional[str] = None
    last_source_address: Optional[str] = None
    last_user_agent: Optional[str] = None
    status: str
    revoked_at: Optional[str] = None
    revoked_by: Optional[str] = None
    revoked_reason: Optional[str] = None


class McpConnectedClientsAnswer(BaseModel):
    clients: list[McpConnectedClientRow]


class McpIssueKeyRequest(BaseModel):
    client_name: str = Field(min_length=1, max_length=200)

    @field_validator("client_name")
    @classmethod
    def _named(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("name the client")
        return value.strip()


class McpClientKeyIssueAnswer(BaseModel):
    client_id: str
    client_name: str
    kind: str
    key: str
    shown_once: bool


@router.get("", response_model=McpConnectedClientsAnswer, dependencies=[Depends(refuse_agents)],
            summary="Connected clients: every approved client and per-client key, revoked ones kept")
async def list_clients(db: AsyncSession = Depends(get_db)):
    return {"clients": await service.connected_clients(db)}


@router.post("/{client_id}/revoke", response_model=McpConnectedClientRow, dependencies=[Depends(refuse_agents)],
             summary="Revoke a client: every token (or its key) stops working at the next call")
async def revoke_client(client_id: str, db: AsyncSession = Depends(get_db)):
    row = await service.operator_revoke(db, client_id)
    if row is None:
        raise HTTPException(404, detail={"code": "mcp_client_not_found", "message": f"no connected client {client_id}"})
    return row


@router.post("/keys", status_code=201, response_model=McpClientKeyIssueAnswer, dependencies=[Depends(refuse_agents)],
             summary="Add a client that cannot connect itself: a per-client key, shown once")
async def issue_key(body: McpIssueKeyRequest, response: Response, db: AsyncSession = Depends(get_db)):
    response.headers["Cache-Control"] = "no-store"
    return await service.issue_key(db, body.client_name)
