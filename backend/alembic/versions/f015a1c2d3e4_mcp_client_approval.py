"""ENH-015 MCP Client Approval (FTDD 049 §2.2): clients, authorizations (codes), tokens, the legacy-token counter

Revision ID: f015a1c2d3e4
Revises: d8e3f1a2b4c6
Create Date: 2026-12-01

Five new tables, nothing existing changes: the client-connection approval itself is a row of
`agent_approval_requests` (`tool_name = "mcp_client_connect"`, 18 characters in a String(50)). No token, code,
verifier, key or handle is stored; only sha256 hex digests. Purely additive; the downgrade drops exactly what this adds.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "f015a1c2d3e4"
down_revision: Union[str, None] = "d8e3f1a2b4c6"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TS = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "mcp_clients",
        sa.Column("client_id", sa.String(40), primary_key=True),
        sa.Column("client_name", sa.String(200), nullable=False),
        sa.Column("kind", sa.String(8), nullable=False),
        sa.Column("redirect_uris", postgresql.JSONB(), nullable=False),
        sa.Column("key_hash", sa.String(64), nullable=True, unique=True),
        sa.Column("registered_at", TS, nullable=False),
        sa.Column("registered_from", sa.String(64), nullable=True),
        sa.Column("approved_by", sa.String(64), nullable=True),
        sa.Column("approved_at", TS, nullable=True),
        sa.Column("resource", sa.Text(), nullable=True),
        sa.Column("last_used_at", TS, nullable=True),
        sa.Column("last_source_address", sa.String(64), nullable=True),
        sa.Column("last_user_agent", sa.String(400), nullable=True),
        sa.Column("revoked_at", TS, nullable=True),
        sa.Column("revoked_by", sa.String(64), nullable=True),
        sa.Column("revoked_reason", sa.String(32), nullable=True),
    )
    op.create_index(op.f("ix_mcp_clients_registered_at"), "mcp_clients", ["registered_at"])
    op.create_index(op.f("ix_mcp_clients_registered_from"), "mcp_clients", ["registered_from"])
    op.create_table(
        "mcp_authorizations",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("handle_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("client_id", sa.String(40), sa.ForeignKey("mcp_clients.client_id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("approval_id", sa.String(36), nullable=False),
        sa.Column("issuer", sa.Text(), nullable=False),
        sa.Column("redirect_uri", sa.Text(), nullable=False),
        sa.Column("code_challenge", sa.String(43), nullable=False),
        sa.Column("resource", sa.Text(), nullable=False),
        sa.Column("scope", sa.String(32), nullable=False),
        sa.Column("state", sa.String(500), nullable=False),
        sa.Column("source_address", sa.String(64), nullable=True),
        sa.Column("user_agent", sa.String(400), nullable=True),
        sa.Column("requested_at", TS, nullable=False),
        sa.Column("expires_at", TS, nullable=False),
        sa.Column("code_hash", sa.String(64), nullable=True, unique=True),
        sa.Column("code_expires_at", TS, nullable=True),
        sa.Column("code_used_at", TS, nullable=True),
        sa.Column("completed_at", TS, nullable=True),
    )
    op.create_index(op.f("ix_mcp_authorizations_client_id"), "mcp_authorizations", ["client_id"])
    op.create_index(op.f("ix_mcp_authorizations_approval_id"), "mcp_authorizations", ["approval_id"])
    op.create_index(op.f("ix_mcp_authorizations_source_address"), "mcp_authorizations", ["source_address"])
    op.create_table(
        "mcp_tokens",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("client_id", sa.String(40), sa.ForeignKey("mcp_clients.client_id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("authorization_id", sa.String(36), nullable=True),
        sa.Column("access_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("refresh_hash", sa.String(64), nullable=False, unique=True),
        sa.Column("resource", sa.Text(), nullable=False),
        sa.Column("issued_at", TS, nullable=False),
        sa.Column("access_expires_at", TS, nullable=False),
        sa.Column("refresh_last_used_at", TS, nullable=False),
        sa.Column("rotated_from", sa.String(36), nullable=True),
        sa.Column("rotated_at", TS, nullable=True),
        sa.Column("revoked_at", TS, nullable=True),
        sa.Column("revoked_reason", sa.String(32), nullable=True),
    )
    op.create_index(op.f("ix_mcp_tokens_client_id"), "mcp_tokens", ["client_id"])
    op.create_index(op.f("ix_mcp_tokens_authorization_id"), "mcp_tokens", ["authorization_id"])
    op.create_table(
        "mcp_legacy_token_uses",
        sa.Column("source_address", sa.String(64), primary_key=True),
        sa.Column("user_agent", sa.String(400), primary_key=True),
        sa.Column("count", sa.Integer(), nullable=False),
        sa.Column("first_used_at", TS, nullable=False),
        sa.Column("last_used_at", TS, nullable=False),
    )
    op.create_table(
        "mcp_legacy_token_meta",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("counting_since", TS, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("mcp_legacy_token_meta")
    op.drop_table("mcp_legacy_token_uses")
    op.drop_index(op.f("ix_mcp_tokens_authorization_id"), table_name="mcp_tokens")
    op.drop_index(op.f("ix_mcp_tokens_client_id"), table_name="mcp_tokens")
    op.drop_table("mcp_tokens")
    op.drop_index(op.f("ix_mcp_authorizations_source_address"), table_name="mcp_authorizations")
    op.drop_index(op.f("ix_mcp_authorizations_approval_id"), table_name="mcp_authorizations")
    op.drop_index(op.f("ix_mcp_authorizations_client_id"), table_name="mcp_authorizations")
    op.drop_table("mcp_authorizations")
    op.drop_index(op.f("ix_mcp_clients_registered_from"), table_name="mcp_clients")
    op.drop_index(op.f("ix_mcp_clients_registered_at"), table_name="mcp_clients")
    op.drop_table("mcp_clients")
