"""SHA-256 of a file on disk, remembered while the file is unchanged (ENH-019 069/070 debt).

WHY. Three readers hash large probe files again and again: the v2 weights route checks the weights file against the
document before every download (069), the probe list asks whether each barrier probe can steer (070: the acceptance a
build would carry is chosen by the stored head's SHA-256), and the report asks the same. A wide head is hundreds of
megabytes, so hashing it per request is seconds of disk per click.

THE KEY IS THE FILE'S IDENTITY ON DISK: resolved path, device, inode, size and modification time in nanoseconds. Every
writer here replaces a file by a rename (a new inode) or rewrites it (a new mtime), so any change makes a new key and
the file is hashed again. What a cache cannot see is a change that keeps all five (a byte flipped in place with the
mtime restored); the checks that guard against tampering in transit (miServer's own SHA-256 on receipt) are unaffected.

Bounded (`MAX_ENTRIES`, least recently used out first) and per process.
"""
from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Tuple, Union

MAX_ENTRIES = 256
CHUNK_BYTES = 1 << 20

_lock = threading.Lock()
_cache: "OrderedDict[Tuple[str, int, int, int, int], str]" = OrderedDict()


def _key(path: Path) -> Tuple[str, int, int, int, int]:
    resolved = Path(path).resolve()
    st = os.stat(resolved)
    return (str(resolved), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


def hash_file(path: Union[str, Path]) -> str:
    """The SHA-256 of the file's bytes, read in 1 MiB chunks (never whole)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_cached(path: Union[str, Path]) -> str:
    """`hash_file(path)`, remembered under the file's identity (path, device, inode, size, mtime_ns).

    Raises `OSError` (e.g. `FileNotFoundError`) as `open` would."""
    key = _key(Path(path))
    with _lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            return hit
    value = hash_file(key[0])
    # The file may have changed while it was read: remember the value only under the identity it still has.
    if _key(Path(path)) == key:
        with _lock:
            _cache[key] = value
            _cache.move_to_end(key)
            while len(_cache) > MAX_ENTRIES:
                _cache.popitem(last=False)
    return value


def clear() -> None:
    """Forget every remembered digest (tests)."""
    with _lock:
        _cache.clear()
