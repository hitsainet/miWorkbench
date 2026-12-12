"""The record of a lens's Hub publications (ENH-016 051 FR-051.6; TQ7, PD-051-15).

`publications.json` in the artifact directory: a list, newest last, rewritten atomically by the publish task after
the upload returns. Each record names what was actually uploaded (the outbox) and both digests of that moment:
`local_lens_sha256` (this installation's file) and `shipped_lens_sha256` (the bytes now on the Hub; miServer verifies a
mounted file against it). A commit of a new lens archives the directory to `.superseded`, and the record with it.
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

FILENAME = "publications.json"
RECORD_FIELDS = ("repo", "revision", "path_in_repo", "files", "local_lens_sha256", "shipped_lens_sha256",
                 "published_at", "published_by")


def list_for(directory: Path) -> List[Dict[str, Any]]:
    path = Path(directory) / FILENAME
    if not path.is_file():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")))


def latest(directory: Path) -> Optional[Dict[str, Any]]:
    records = list_for(directory)
    return records[-1] if records else None


def record(directory: Path, outcome: Dict[str, Any], published_by: Optional[str]) -> Dict[str, Any]:
    """Append one record from `publish_artifact`'s result; never carries a token."""
    entry = {
        "repo": outcome["repo"],
        "revision": outcome["revision"],
        "path_in_repo": outcome["path_in_repo"],
        "files": list(outcome["files"]),
        "local_lens_sha256": outcome["local_lens_sha256"],
        "shipped_lens_sha256": outcome["shipped_lens_sha256"],
        "published_at": datetime.now(timezone.utc).isoformat(),
        "published_by": published_by,
    }
    records = list_for(directory) + [entry]
    directory = Path(directory)
    fd, tmp = tempfile.mkstemp(prefix=".publications.", dir=directory)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=1)
    os.replace(tmp, directory / FILENAME)
    return entry
