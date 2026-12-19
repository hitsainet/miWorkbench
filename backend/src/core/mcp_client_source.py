"""The client address behind the ingress and the Cloudflare tunnel (ENH015-F7-CFIP, operator 2026-12-02).

The suite-wide rule (miWorkbench, miDataworks and miForge share it):

1. The socket peer must be in `MCP_OAUTH_TRUSTED_PROXIES` (the ingress controller, e.g. the pod network
   10.1.0.0/16). If it is not, the source is the peer and every forwarded header is ignored.
2. From a trusted proxy, `X-Real-IP` (which ingress-nginx sets from the connection IT accepted; it overwrites any
   client copy) is the address that reached the ingress. If it is not a valid address, the source is the peer.
3. Only when that address is in `MCP_TUNNEL_PEERS` (the cloudflared host, e.g. 192.168.244.10/32) is
   `CF-Connecting-IP` believed. Otherwise the source is the `X-Real-IP` address: a LAN client that reaches the same
   ingress cannot pick its own address by sending `CF-Connecting-IP`.

`X-Forwarded-For` is never believed. Standard library only: the MCP pod imports this module too.
"""
from __future__ import annotations

import ipaddress
import logging
import os
from typing import Mapping, Optional

logger = logging.getLogger(__name__)

TRUSTED_PROXIES_ENV = "MCP_OAUTH_TRUSTED_PROXIES"
TUNNEL_PEERS_ENV = "MCP_TUNNEL_PEERS"
X_REAL_IP = "x-real-ip"
CF_CONNECTING_IP = "cf-connecting-ip"


def networks(env_name: str) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    """Comma-separated addresses or CIDRs from `env_name`. Empty (the default) trusts nothing. Read per request."""
    nets = []
    for part in os.environ.get(env_name, "").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            nets.append(ipaddress.ip_network(part, strict=False))
        except ValueError:
            logger.warning("%s: ignoring %r (not an address or CIDR)", env_name, part)
    return nets


def _address(value: Optional[str]) -> Optional[str]:
    try:
        return str(ipaddress.ip_address((value or "").strip()))
    except ValueError:
        return None


def _within(address: str, env_name: str) -> bool:
    addr = ipaddress.ip_address(address)
    return any(addr in net for net in networks(env_name))


def client_source(peer: Optional[str], headers: Mapping[str, str]) -> str:
    """The address for the per-source limits, the approval card and "last seen from". `headers` is case-insensitive
    (Starlette's `Headers`) or lower-cased."""
    peer_address = _address(peer)
    # ⚠ GATE (a): a peer outside the proxy list is the source; its headers are ignored.
    if peer_address is None or not _within(peer_address, TRUSTED_PROXIES_ENV):
        return peer or "unknown"
    real = _address(headers.get(X_REAL_IP))
    if real is None:
        return peer_address
    # ⚠ GATE (b): only the tunnel host's connections may name the client with CF-Connecting-IP.
    if _within(real, TUNNEL_PEERS_ENV):
        return _address(headers.get(CF_CONNECTING_IP)) or real
    return real
