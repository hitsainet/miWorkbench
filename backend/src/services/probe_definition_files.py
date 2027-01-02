"""The files of a built probe definition: the document and, for v2, its weights file (069 FR-069.12, FR-069.20).

One reader for the weights route, the export zip, the publisher and the send to miServer, so every path refuses the
same way:

* `definition_weights_absent` (404): a v1 (linear) definition carries its head inline and has no file; an unbuilt
  definition has neither; a v2 document whose file is gone from disk.
* `definition_weights_mismatch` (409): the file on disk does not hash to the SHA-256 its document states (a later
  build's file under an earlier document, or damage). Never served: a consumer would refuse it anyway, after the bytes.

⚠ NOTHING HERE READS A WEIGHTS FILE WHOLE (FR-069.20). The check's hash is `file_digest.sha256_cached` (1 MiB blocks,
remembered while the file's identity on disk is unchanged, so a second download of an unchanged head does not read it
twice; any rebuild replaces the file by a rename, a new inode, and is hashed again); the zip is written by `zipfile`
from the path (it copies in blocks) into a temporary file the route streams and then deletes.
"""
from __future__ import annotations

import json
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from ..core.config import settings
from ..ml.safetensors_stream import sha256_of_file
from . import file_digest

V2_KIND = "mistudio.probe-definition/v2"


class DefinitionFileRefused(Exception):
    def __init__(self, code: str, status: int, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.status = status
        self.message = message

    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message}


@dataclass(frozen=True)
class DefinitionFiles:
    json_path: Path
    document: Dict[str, Any]
    #: None for a v1 document.
    weights_path: Optional[Path]
    weights_ref: Optional[Dict[str, Any]]
    #: 070 (D070-14): a steerable barrier's steer-parity sidecar, pinned in `steering.parity_file`; None otherwise.
    parity_path: Optional[Path] = None
    parity_ref: Optional[Dict[str, Any]] = None

    @property
    def is_v2(self) -> bool:
        return self.weights_ref is not None


def definition_files(probe: Any) -> Optional[DefinitionFiles]:
    """The built definition's files, or None when there is no built definition (or its JSON is gone)."""
    if not getattr(probe, "definition_path", None):
        return None
    json_path = settings.resolve_data_path(probe.definition_path)
    if not json_path.exists():
        return None
    with open(json_path, "rb") as handle:  # the document is small (no tensor in the JSON, D18)
        document = json.load(handle)
    if document.get("kind") != V2_KIND:
        return DefinitionFiles(json_path, document, None, None)
    ref = (document.get("head") or {}).get("weights_file") or {}
    # A bare file name beside the document (the schema refuses a path), so this never leaves the directory.
    weights_path = json_path.parent / Path(str(ref.get("path", ""))).name
    parity_ref = ((document.get("steering") or {}).get("parity_file")) or None
    parity_path = json_path.parent / Path(str(parity_ref.get("path", ""))).name if parity_ref else None
    return DefinitionFiles(json_path, document, weights_path, ref, parity_path, parity_ref)


def _check_file(probe: Any, path: Path, ref: Dict[str, Any]) -> None:
    if not path.exists():
        raise DefinitionFileRefused(
            "definition_weights_absent", 404,
            f"probe {probe.id}'s definition names {path.name} and the file is gone; build again",
        )
    actual = file_digest.sha256_cached(path)
    if actual != ref.get("sha256"):
        raise DefinitionFileRefused(
            "definition_weights_mismatch", 409,
            f"{path.name} hashes to {actual} but the definition states {ref.get('sha256')}; build again",
        )


def verified_weights(probe: Any) -> DefinitionFiles:
    """The v2 definition's files with the weights file checked against the document's SHA-256, or a refusal."""
    files = definition_files(probe)
    if files is None:
        raise DefinitionFileRefused(
            "definition_weights_absent", 404,
            f"probe {probe.id} has no built definition; POST /probe-monitors/probes/{probe.id}/definition",
        )
    if not files.is_v2:
        raise DefinitionFileRefused(
            "definition_weights_absent", 404,
            f"probe {probe.id}'s definition is mistudio.probe-definition/v1: its head is inline in the document and "
            f"there is no weights file",
        )
    _check_file(probe, files.weights_path, files.weights_ref)
    # 070: the steer-parity sidecar travels with the head everywhere the head goes, under the same two refusals.
    if files.parity_ref is not None:
        _check_file(probe, files.parity_path, files.parity_ref)
    return files


def verified_parity(probe: Any) -> DefinitionFiles:
    """The v2 definition's files with a steer-parity sidecar present and checked (070); 404
    `definition_weights_absent` when the definition carries no `steering` block (no acceptance qualified, or not a
    barrier)."""
    files = verified_weights(probe)
    if files.parity_ref is None:
        raise DefinitionFileRefused(
            "definition_weights_absent", 404,
            f"probe {probe.id}'s definition carries no steering block, so there is no steer-parity file",
        )
    return files


def export_zip(probe: Any) -> Dict[str, Any]:
    """A v2 export (I69-D4): a temporary zip holding `<stem>.probe.json` and `<stem>.weights.safetensors` (and, for a
    steerable barrier, `<stem>.steer-parity.safetensors`, 070).

    Returns `{path, filename, definition_sha256, weights_sha256}`; the caller streams the file and deletes it.
    """
    files = verified_weights(probe)
    stem = probe.id
    fd, tmp = tempfile.mkstemp(prefix=f".{stem}.", suffix=".zip.tmp", dir=str(files.json_path.parent))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w") as archive:
            archive.write(files.json_path, f"{stem}.probe.json", compress_type=zipfile.ZIP_DEFLATED)
            # Stored, not deflated: float32 noise does not compress, and stored keeps the copy a block copy.
            archive.write(files.weights_path, files.weights_path.name, compress_type=zipfile.ZIP_STORED)
            if files.parity_path is not None:
                archive.write(files.parity_path, files.parity_path.name, compress_type=zipfile.ZIP_STORED)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return {
        "path": Path(tmp),
        "filename": f"{stem}.probe.zip",
        "definition_sha256": sha256_of_file(files.json_path),
        "weights_sha256": files.weights_ref["sha256"],
        "parity_sha256": files.parity_ref["sha256"] if files.parity_ref is not None else None,
    }
