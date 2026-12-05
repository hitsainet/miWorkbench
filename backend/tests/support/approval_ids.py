"""Well-formed sibling approval ids for fakes (train CL).

The vendored answer contracts publish each producer's approval id `pattern` (miServer and miForge
`^apr_[0-9a-f]{32}$`, miDataworks `^apr_[0-9a-f]{24}$`), and the fake check holds every fake answer to its
contract, so a hand-made `apr_tel` is refused. miWorkbench's own approval requests are not `apr_` ids of that form
and are not checked here.
"""
from __future__ import annotations

import hashlib


def _hex(seed: int | str, width: int) -> str:
    if isinstance(seed, int):
        return f"{seed:0{width}x}"
    return hashlib.sha256(seed.encode()).hexdigest()[:width]


def miserver_approval_id(seed: int | str = 1) -> str:
    """A miServer (or miForge) approval id: `apr_` and 32 lower-case hex digits."""
    return "apr_" + _hex(seed, 32)


def dataworks_approval_id(seed: int | str = 1) -> str:
    """A miDataworks approval id: `apr_` and 24 lower-case hex digits."""
    return "apr_" + _hex(seed, 24)
