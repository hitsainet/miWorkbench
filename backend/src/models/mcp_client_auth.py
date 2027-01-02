"""ENH-015 MCP Client Approval: the authorization server's own tables (FTDD 049 §2.2; FPRD §5).

No token, code, verifier, key or handle is ever stored: only `sha256(value).hexdigest()` (contract
`constants.token_format.stored_as`). The approval itself lives in `agent_approval_requests`
(`tool_name = "mcp_client_connect"`).
"""
from sqlalchemy import Column, DateTime, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB

from ..core.database import Base


class McpClient(Base):
    """A registered client (DCR, kind `oauth`) or a per-client key (kind `key`, FR-16)."""

    __tablename__ = "mcp_clients"

    client_id = Column(String(40), primary_key=True)
    client_name = Column(String(200), nullable=False)
    kind = Column(String(8), nullable=False)  # oauth | key
    redirect_uris = Column(JSONB, nullable=False, default=list)
    key_hash = Column(String(64), nullable=True, unique=True)
    registered_at = Column(DateTime(timezone=True), nullable=False, index=True)
    registered_from = Column(String(64), nullable=True, index=True)
    approved_by = Column(String(64), nullable=True)
    approved_at = Column(DateTime(timezone=True), nullable=True)
    resource = Column(Text, nullable=True)
    last_used_at = Column(DateTime(timezone=True), nullable=True)
    last_source_address = Column(String(64), nullable=True)
    last_user_agent = Column(String(400), nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    revoked_by = Column(String(64), nullable=True)
    revoked_reason = Column(String(32), nullable=True)


class McpAuthorization(Base):
    """One `/authorize` request: its approval, its PKCE challenge and, once approved, its one code."""

    __tablename__ = "mcp_authorizations"

    id = Column(String(36), primary_key=True)
    handle_hash = Column(String(64), nullable=False, unique=True)
    client_id = Column(String(40), ForeignKey("mcp_clients.client_id", ondelete="CASCADE"), nullable=False,
                       index=True)
    approval_id = Column(String(36), nullable=False, index=True)
    issuer = Column(Text, nullable=False)
    redirect_uri = Column(Text, nullable=False)
    code_challenge = Column(String(43), nullable=False)
    resource = Column(Text, nullable=False)
    scope = Column(String(32), nullable=False)
    state = Column(String(500), nullable=False)
    source_address = Column(String(64), nullable=True, index=True)
    user_agent = Column(String(400), nullable=True)
    requested_at = Column(DateTime(timezone=True), nullable=False)
    expires_at = Column(DateTime(timezone=True), nullable=False)
    code_hash = Column(String(64), nullable=True, unique=True)
    code_expires_at = Column(DateTime(timezone=True), nullable=True)
    code_used_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)


class McpToken(Base):
    """One grant: an access token and its refresh token (rotated rows point at the row they replaced)."""

    __tablename__ = "mcp_tokens"

    id = Column(String(36), primary_key=True)
    client_id = Column(String(40), ForeignKey("mcp_clients.client_id", ondelete="CASCADE"), nullable=False,
                       index=True)
    authorization_id = Column(String(36), nullable=True, index=True)
    access_hash = Column(String(64), nullable=False, unique=True)
    refresh_hash = Column(String(64), nullable=False, unique=True)
    resource = Column(Text, nullable=False)
    issued_at = Column(DateTime(timezone=True), nullable=False)
    access_expires_at = Column(DateTime(timezone=True), nullable=False)
    refresh_last_used_at = Column(DateTime(timezone=True), nullable=False)
    rotated_from = Column(String(36), nullable=True)
    rotated_at = Column(DateTime(timezone=True), nullable=True)
    revoked_at = Column(DateTime(timezone=True), nullable=True)
    revoked_reason = Column(String(32), nullable=True)


class McpLegacyTokenUse(Base):
    """FR-18: uses of the static `MCP_AUTH_TOKEN`, per source address and User-Agent (pushed by the MCP pod)."""

    __tablename__ = "mcp_legacy_token_uses"

    source_address = Column(String(64), primary_key=True)
    user_agent = Column(String(400), primary_key=True)
    count = Column(Integer, nullable=False, default=0)
    first_used_at = Column(DateTime(timezone=True), nullable=False)
    last_used_at = Column(DateTime(timezone=True), nullable=False)


class McpLegacyTokenMeta(Base):
    """One row: since when FR-18's counts are kept."""

    __tablename__ = "mcp_legacy_token_meta"

    id = Column(Integer, primary_key=True)
    counting_since = Column(DateTime(timezone=True), nullable=False)
