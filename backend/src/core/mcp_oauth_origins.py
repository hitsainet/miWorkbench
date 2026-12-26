"""The OAuth origin table of ENH-015 (contract `mistudio.mcp-client-approval/v1` `origins`; FTDD 049 §2.1).

Standard library only: the MCP pod imports it (`tests/unit/test_mcp_tools_stay_on_http.py` lists it as a leaf).

An OAuth origin is an external https MCP host with no path. Each request's `Host` header (lower-cased) is looked up
here; the origin names the issuer, the resource (`{origin}/mcp`), the PRM URL and every endpoint. `X-Forwarded-*` is
never read: a Host the table does not map is "not an OAuth origin" and gets no discovery, no flow.

COORDINATOR DECISION and ENH015-O1 (2026-12-01): only `mcp-workbench.hitsai.net` maps, to
`https://mcp-workbench.hitsai.net`. The plain-http LAN hosts (`mcp-workbench.hitsai.local`,
`k8s-miworkbench.hitsai.local`) are NEVER an https origin: they keep the static token (and per-client keys) and serve
no flow; LAN clients use the public https name. Until tunnel rule #24 stops rewriting the public Host to the LAN name
(P0 O-2), a public request arrives as `mcp-workbench.hitsai.local` and is therefore not an OAuth origin either.
Pinned by `tests/unit/test_mcp_oauth_units.py::TestOriginTable`.

`MCP_OAUTH_ORIGINS` (`host=origin,host=origin`) replaces the table (tests, another installation). An origin that is
not `https://host[:port]`, or `http://` on a loopback host, or that carries a path, is refused at load: an app refuses
to start with an http non-loopback OAuth origin (contract `origins.description`).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Optional

ENV = "MCP_OAUTH_ORIGINS"
APP_ID = "miworkbench"
TOKEN_PREFIX = "mwb"

DEFAULT_ORIGINS: dict[str, str] = {
    "mcp-workbench.hitsai.net": "https://mcp-workbench.hitsai.net",
}

#: The contract's `$defs/Origin` pattern.
ORIGIN_RE = re.compile(r"^(https://[a-z0-9.-]+(:[0-9]{1,5})?|http://(127\.0\.0\.1|localhost|\[::1\])(:[0-9]{1,5})?)$")

PRM_PATH = "/.well-known/oauth-protected-resource/mcp"
PRM_ALIAS_PATH = "/.well-known/oauth-protected-resource"


@dataclass(frozen=True)
class Origin:
    issuer: str

    @property
    def resource(self) -> str:
        return self.issuer + "/mcp"

    @property
    def prm_url(self) -> str:
        return self.issuer + PRM_PATH


class OriginTableError(ValueError):
    pass


def parse(text: str) -> dict[str, str]:
    table: dict[str, str] = {}
    for item in (part.strip() for part in text.split(",")):
        if not item:
            continue
        host, sep, origin = item.partition("=")
        if not sep:
            raise OriginTableError(f"{ENV}: {item!r} is not host=origin")
        table[host.strip().lower()] = origin.strip()
    return table


def validate(table: dict[str, str]) -> dict[str, Origin]:
    out: dict[str, Origin] = {}
    for host, origin in table.items():
        if not ORIGIN_RE.match(origin):
            raise OriginTableError(
                f"OAuth origin {origin!r} (for Host {host!r}) must be https://host[:port] with no path, or http:// on "
                "a loopback host for tests; refusing to start")
        out[host] = Origin(origin)
    return out


def load(env: Optional[dict[str, str]] = None) -> dict[str, Origin]:
    """The table in force: `MCP_OAUTH_ORIGINS` when set, else `DEFAULT_ORIGINS`. Raises on a bad origin."""
    source = os.environ if env is None else env
    raw = source.get(ENV)
    return validate(parse(raw) if raw else dict(DEFAULT_ORIGINS))


def origin_for(host: Optional[str], table: Optional[dict[str, Origin]] = None) -> Optional[Origin]:
    """The OAuth origin of a request's `Host` header, or None (not an OAuth origin)."""
    if not host:
        return None
    return (load() if table is None else table).get(host.strip().lower())
