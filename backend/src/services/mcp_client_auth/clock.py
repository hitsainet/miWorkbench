"""The one time source of the authorization server (FTDD 049 §2.3).

Every expiry, cooldown, rate window and last-used write reads `now()` through this module attribute, and the
`mcp_client_connect` approval rows take their times from it, so the conformance harness can move time
(`tests/unit/test_mcp_client_approval_conformance.py` patches `clock.now`).
"""
from datetime import datetime, timezone


def now() -> datetime:
    return datetime.now(timezone.utc)
