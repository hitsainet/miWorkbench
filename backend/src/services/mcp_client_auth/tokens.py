"""Opaque credentials (contract `constants.token_format`; FR-10, D8): `<prefix>_<kind>_<43 base64url>`, stored only as
the lower-case hex sha256 of the whole string and compared in constant time."""
from __future__ import annotations

import base64
import hashlib
import hmac
import re
import secrets

from src.core.mcp_oauth_origins import TOKEN_PREFIX

KINDS = ("ac", "at", "rt", "ck")
RANDOM_BYTES = 32

TOKEN_RE = {kind: re.compile(rf"^{TOKEN_PREFIX}_{kind}_[A-Za-z0-9_-]{{43}}$") for kind in KINDS}
CLIENT_ID_RE = re.compile(rf"^{TOKEN_PREFIX}_cl_[A-Za-z0-9_-]{{22}}$")
VERIFIER_RE = re.compile(r"^[A-Za-z0-9._~-]{43,128}$")
CHALLENGE_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")
HANDLE_RE = re.compile(r"^[A-Za-z0-9_-]{43}$")


def new_token(kind: str) -> str:
    if kind not in KINDS:
        raise ValueError(kind)
    return f"{TOKEN_PREFIX}_{kind}_{secrets.token_urlsafe(RANDOM_BYTES)}"


def new_client_id() -> str:
    return f"{TOKEN_PREFIX}_cl_{secrets.token_urlsafe(16)}"


def new_handle() -> str:
    return secrets.token_urlsafe(RANDOM_BYTES)


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def equal_hashes(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("ascii"), b.encode("ascii"))


def s256(verifier: str) -> str:
    """BASE64URL(SHA256(ASCII(code_verifier))) without padding (RFC 7636 §4.2)."""
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def pkce_matches(verifier: str, challenge: str) -> bool:
    """THE PKCE check (FR-10): removing it is a recorded control."""
    return hmac.compare_digest(s256(verifier).encode("ascii"), challenge.encode("ascii"))
