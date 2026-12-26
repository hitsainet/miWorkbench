"""Publish a handoff's intervention profiles and watchlists to the Hugging Face Hub beside its lens (operator
2026-12-18, "Hub profiles"). miServer imports them from there (`GET /api/jlens/hub-documents`,
`POST /api/jlens/hub-documents/import`).

Layout, under the lens's published directory (`publications.json`'s `path_in_repo`, `<model>/jlens/<dataset>`):

    documents-index.json        kind miworkbench.jlens-hub-documents/v1: every file, its SHA-256 and the shipped lens
                                digest it binds to
    profiles/<profile_id>.json  one miworkbench.jlens-intervention-profile/v1 document, exactly as in the handoff
    watchlists/<name>.json      one handoff watchlist entry, `{document, scoring}`, exactly as in the handoff

REFUSED BEFORE ANYTHING IS UPLOADED: a stale handoff (its lens file or its publication moved on), and a Hub whose lens
file is absent or is not the shipped bytes the handoff binds (`jlens_hub_lens_mismatch`): a profile beside another lens
would import into miServer against bytes it was not built for.

THE TOKEN is used for the Hub calls and nothing else: it is not logged, not stored, not returned, and not part of any
refusal. One commit carries every file and the index, so the recorded revision names all of them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .jlens_handoff_builder import handoff_refusal

INDEX_FILE = "documents-index.json"
INDEX_KIND = "miworkbench.jlens-hub-documents/v1"
RECORD_FILE = "hub_documents.json"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def _bytes(obj: Any) -> bytes:
    return json.dumps(obj, indent=1, sort_keys=True).encode("utf-8")


def _safe_name(raw: Optional[str], fallback: str) -> str:
    # miServer's FILE_RE: the first character is a letter or digit, at most 128 characters before `.json`.
    name = _SAFE.sub("-", (raw or "").strip()).strip("-._")[:100]
    return name or fallback


def lens_file_of(publication: Dict[str, Any]) -> str:
    """The one `*_jacobian_lens.pt` the publication uploaded."""
    files = [f for f in publication.get("files") or [] if str(f).endswith("_jacobian_lens.pt")]
    if len(files) != 1:
        raise handoff_refusal(409, "jlens_publication_stale",
                              "The publication records no single lens file, so the bytes on the Hub cannot be named; "
                              "publish the lens again.", {"files": publication.get("files")})
    return str(files[0]).rsplit("/", 1)[-1]


def plan(document: Dict[str, Any], *, include_profiles: bool, include_watchlists: bool) -> List[Dict[str, Any]]:
    """The files to upload: `{file, kind, id, name, data}` for each chosen document of the handoff."""
    lens = document.get("lens") or {}
    shipped = (lens.get("publication") or {}).get("shipped_lens_sha256")
    out: List[Dict[str, Any]] = []
    taken: set[str] = set()

    def add(folder: str, kind: str, ident: str, name: Optional[str], obj: Any) -> None:
        base = _safe_name(ident, kind)
        stem, n = base, 2
        while f"{folder}/{stem}.json" in taken:
            stem, n = f"{base}-{n}", n + 1
        file = f"{folder}/{stem}.json"
        taken.add(file)
        out.append({"file": file, "kind": kind, "id": ident, "name": name, "data": _bytes(obj),
                    "lens_sha256": shipped})

    if include_profiles:
        for p in document.get("profiles") or []:
            add("profiles", "profile", p.get("profile_id") or "profile", None, p)
    if include_watchlists:
        for w in document.get("watchlists") or []:
            name = (w.get("document") or {}).get("name")
            add("watchlists", "watchlist", name or "watchlist", name, w)
    return out


def build_index(document: Dict[str, Any], entries: Sequence[Dict[str, Any]],
                previous: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The index after this publish: the new entries, plus earlier entries of the SAME lens not replaced now. An entry
    for another lens is dropped (it would bind bytes no longer at the lens path)."""
    lens = document.get("lens") or {}
    publication = lens.get("publication") or {}
    shipped = publication.get("shipped_lens_sha256")
    now = {e["file"] for e in entries}
    kept = []
    if previous and previous.get("kind") == INDEX_KIND:
        kept = [e for e in previous.get("documents") or []
                if isinstance(e, dict) and e.get("lens_sha256") == shipped and e.get("file") not in now]
    fresh = [{"file": e["file"], "kind": e["kind"], "id": e["id"], "name": e["name"],
              "sha256": hashlib.sha256(e["data"]).hexdigest(), "lens_sha256": shipped,
              "handoff_id": document.get("handoff_id")} for e in entries]
    return {
        "kind": INDEX_KIND,
        "lens": {"slug": lens.get("slug"), "shipped_lens_sha256": shipped,
                 "path_in_repo": publication.get("path_in_repo"), "lens_revision": publication.get("revision")},
        "documents": sorted(kept + fresh, key=lambda e: e["file"]),
    }


class HubClient:
    """The three Hub calls the publish makes; a seam so tests run without the network."""

    def __init__(self, token: str) -> None:
        from huggingface_hub import HfApi

        self._api = HfApi(token=token)

    def head(self, repo: str) -> str:
        """The commit `main` is at now; the lens is checked and the documents committed on top of exactly it."""
        return str(self._api.model_info(repo, revision="main").sha)

    def lens_sha256(self, repo: str, path: str, revision: str = "main") -> Optional[str]:
        """SHA-256 of the file at `path` (LFS-tracked, as every published lens is), or None when absent."""
        infos = self._api.get_paths_info(repo, [path], revision=revision, repo_type="model")
        for info in infos:
            lfs = getattr(info, "lfs", None)
            if lfs is not None:
                return getattr(lfs, "sha256", None)
        return None

    def read(self, repo: str, path: str) -> Optional[bytes]:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        try:
            local = hf_hub_download(repo_id=repo, filename=path, revision="main", token=self._api.token)
        except EntryNotFoundError:
            return None
        return Path(local).read_bytes()

    def commit(self, repo: str, files: Dict[str, bytes], message: str, parent: Optional[str] = None) -> str:
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=p, path_or_fileobj=data) for p, data in files.items()]
        return str(self._api.create_commit(repo_id=repo, repo_type="model", operations=ops,
                                           commit_message=message, parent_commit=parent).oid)


def publish(directory: Path, document: Dict[str, Any], *, stale_reasons: Sequence[str], token: Optional[str],
            include_profiles: bool = True, include_watchlists: bool = False, published_by: Optional[str] = None,
            client_factory: Callable[[str], Any] = HubClient) -> Dict[str, Any]:
    """Upload the chosen documents and the index in one commit, then record the publication. Returns the record."""
    handoff_id = document.get("handoff_id")
    if stale_reasons:
        raise handoff_refusal(409, "jlens_publication_stale",
                              "This handoff no longer describes the lens (" + ", ".join(stale_reasons) + "); export a "
                              "new one and publish that.", {"handoff_id": handoff_id,
                                                            "stale_reasons": list(stale_reasons)})
    entries = plan(document, include_profiles=include_profiles, include_watchlists=include_watchlists)
    if not entries:
        raise handoff_refusal(422, "jlens_hub_nothing_to_publish",
                              "The handoff carries none of the documents asked for.",
                              {"handoff_id": handoff_id, "include_profiles": include_profiles,
                               "include_watchlists": include_watchlists})
    publication = (document.get("lens") or {}).get("publication") or {}
    shipped = publication.get("shipped_lens_sha256")
    for p in (document.get("profiles") or []) if include_profiles else []:
        if (p.get("lens") or {}).get("shipped_lens_sha256") != shipped:
            raise handoff_refusal(422, "jlens_handoff_invalid",
                                  "A profile binds another lens than the handoff's publication.",
                                  {"rule": "profile_lens", "profile_id": p.get("profile_id")})
    if not token:
        raise handoff_refusal(400, "jlens_hub_token_missing",
                              "Publishing to the Hub needs a token with write access; give one or configure one.",
                              {"handoff_id": handoff_id})
    repo, base = publication.get("repo"), str(publication.get("path_in_repo") or "").strip("/")
    lens_path = f"{base}/{lens_file_of(publication)}"
    client = client_factory(token)
    # Pinned: the lens is checked at one commit and the documents are committed with it as parent, so a lens
    # republished in between makes the commit fail rather than land beside other bytes.
    head = client.head(repo)
    on_hub = client.lens_sha256(repo, lens_path, head)
    if on_hub != shipped:
        raise handoff_refusal(409, "jlens_hub_lens_mismatch",
                              "The lens on the Hub is not the file this handoff binds" +
                              (" (it is absent)." if on_hub is None else " (it was published again since).") +
                              " Publish the lens and export a new handoff.",
                              {"repo": repo, "path": lens_path, "hub_lens_sha256": on_hub,
                               "shipped_lens_sha256": shipped})
    previous_raw = client.read(repo, f"{base}/{INDEX_FILE}")
    try:
        previous = json.loads(previous_raw) if previous_raw else None
    except ValueError:
        previous = None
    index = build_index(document, entries, previous if isinstance(previous, dict) else None)
    index_bytes = _bytes(index)
    files = {f"{base}/{e['file']}": e["data"] for e in entries}
    files[f"{base}/{INDEX_FILE}"] = index_bytes
    revision = client.commit(repo, files, f"Publish J-Lens documents of handoff {handoff_id}", head)
    entry = {
        "repo": repo, "revision": revision, "path_in_repo": base, "handoff_id": handoff_id,
        "lens_sha256": shipped,
        "files": [{"file": e["file"], "kind": e["kind"], "sha256": hashlib.sha256(e["data"]).hexdigest()}
                  for e in entries],
        "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
        "published_at": datetime.now(timezone.utc).isoformat(),
        "published_by": published_by,
    }
    record(directory, entry)
    return entry


def list_for(directory: Path, handoff_id: Optional[str] = None) -> List[Dict[str, Any]]:
    path = Path(directory) / RECORD_FILE
    if not path.is_file():
        return []
    records = list(json.loads(path.read_text(encoding="utf-8")))
    return [r for r in records if handoff_id is None or r.get("handoff_id") == handoff_id]


def record(directory: Path, entry: Dict[str, Any]) -> None:
    """Append one record, written beside and renamed (atomic). Never carries a token."""
    records = list_for(directory) + [entry]
    fd, tmp = tempfile.mkstemp(prefix=".hub_documents.", dir=Path(directory))
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(records, fh, indent=1)
    os.replace(tmp, Path(directory) / RECORD_FILE)
