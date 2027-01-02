"""Redirect URI rules (contract `redirect_uri_rules`; FR-4, FR-6; RFC 8252 §7.3)."""
from __future__ import annotations

from typing import Optional
from urllib.parse import urlsplit

LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
MAX_URIS = 10
MAX_LENGTH = 2000


def _split(uri: str):
    try:
        parts = urlsplit(uri)
        port = parts.port  # raises on a bad port
    except ValueError:
        return None
    return parts, port


def _netloc_host(netloc: str) -> str:
    """The host as written (lower-cased), `[::1]` kept bracketed, no port, no user information.

    Review 2026-12-02 (miForge F-1's class): `http://localhost:1@evil.example/cb` was read as host `localhost` (split at
    its last `:`), so a loopback match rested on `refusal` alone. The host is what follows the last `@`."""
    netloc = netloc.rpartition("@")[2]
    if netloc.startswith("["):
        return netloc[: netloc.find("]") + 1].lower()
    return netloc.rsplit(":", 1)[0].lower() if ":" in netloc else netloc.lower()


def refusal(uri: object) -> Optional[str]:
    """Why a redirect URI is refused, or None when it is accepted."""
    if not isinstance(uri, str) or not uri:
        return "not a string"
    if len(uri) > MAX_LENGTH:
        return "longer than 2000 characters"
    if "#" in uri:
        return "carries a fragment"
    if "*" in uri:
        return "carries a wildcard"
    split = _split(uri)
    if split is None:
        return "malformed"
    parts, _ = split
    if "@" in parts.netloc:
        return "carries user information"
    if not parts.netloc:
        return "has no host"
    host = _netloc_host(parts.netloc)
    if parts.scheme == "https":
        return None
    if parts.scheme == "http" and host in LOOPBACK_HOSTS:
        return None
    if parts.scheme == "http":
        return "http on a host that is not loopback"
    return "scheme is neither https nor loopback http"


def is_loopback(uri: str) -> bool:
    split = _split(uri)
    if split is None:
        return False
    parts, _ = split
    return parts.scheme == "http" and _netloc_host(parts.netloc) in LOOPBACK_HOSTS


def _without_port(uri: str) -> Optional[tuple]:
    split = _split(uri)
    if split is None:
        return None
    parts, _ = split
    return (parts.scheme, _netloc_host(parts.netloc), parts.path, parts.query)


def matches(registered: list[str], presented: str) -> bool:
    """Exact string match, except that a loopback host's port is ignored (host, path and query still exact)."""
    if not isinstance(presented, str) or refusal(presented) is not None:
        return False
    if presented in registered:
        return True
    if not is_loopback(presented):
        return False
    want = _without_port(presented)
    return any(is_loopback(r) and _without_port(r) == want for r in registered)
