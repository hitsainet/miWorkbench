"""Where 054's rows come from: swap-demo pairs, watchlist-calibration rows, annotation-label rows (054 FR-2, FR-4,
FR-5).

Three source kinds, one shape:

* ``{"kind": "inline", "rows": [...]}`` — the rows themselves (scripts, tests, an agent that already holds them);
* ``{"kind": "dataset", "dataset_id": ..., "split": ...}`` — a DOWNLOADED miWorkbench dataset of the same columns,
  read from disk (standalone: no sibling needed);
* ``{"kind": "midataworks", "version_id": ..., "split": ...}`` — a miDataworks dataset version, read through 052's
  reader (``midataworks_reader.get_manifest``, the vendored manifest validator) and then from its DOWNLOAD here at the
  publish commit. Refused, in order: ``midataworks_not_connected`` / ``midataworks_unreachable`` /
  ``midataworks_not_found``; ``jlens_manifest_invalid``; ``jlens_version_unpublished``; the split not marked with a
  set kind the caller reads (``jlens_source_set_kind_wrong``) or several marked and none named
  (``jlens_dataset_ambiguous``); ``jlens_version_not_downloaded`` (``next: download_dataset``);
  ``jlens_version_rows_mismatch``. Never a silent empty set.

A source is also DIGESTED: the sorted row ids' SHA-256, which is what a record keeps (never row text).
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, Iterable, List, Optional, Sequence

#: The most rows one source may yield. A calibration scores every row on a card; a set past this is several runs.
MAX_ROWS = 20_000


class SourceRefused(ValueError):
    """A refusal before dispatch, with a registered code and its facts. `status` is the HTTP status when the code's
    registry entry is not 400 (the miDataworks reads); None keeps the caller's default."""

    def __init__(self, code: str, message: str, *, status: Optional[int] = None, **facts: Any) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.facts = facts

    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), **self.facts}


def row_ids_sha256(ids: Iterable[Any]) -> str:
    return hashlib.sha256("\u0000".join(sorted(str(i) for i in ids)).encode("utf-8")).hexdigest()


def require_columns(rows: Sequence[Dict[str, Any]], columns: Sequence[str]) -> None:
    missing = sorted({c for c in columns for r in rows if c not in r or r[c] in (None, "")})
    if missing:
        raise SourceRefused("jlens_pair_columns_missing",
                            f"rows lack the columns {missing}; each row needs {list(columns)}", missing=missing)


def _midataworks_configured() -> bool:
    try:
        from ..core.config import settings

        return bool((getattr(settings, "midataworks_api_url", "") or "").strip())
    except Exception:  # noqa: BLE001
        return False


def read_rows(source: Dict[str, Any], *, sync_db: Any = None,
              set_kinds: Sequence[str] = ()) -> List[Dict[str, Any]]:
    """The rows of `source`, refused with a code when they cannot be read. `set_kinds` are the miDataworks split marks
    the caller reads (`minimal_pairs`, `watchlist_calibration`, `annotation_labels`); a `midataworks` source must name
    a split carrying one of them."""
    kind = (source or {}).get("kind")
    if kind == "inline":
        rows = list(source.get("rows") or [])
    elif kind == "dataset":
        rows = _dataset_rows(source, sync_db)
    elif kind == "midataworks":
        if not _midataworks_configured():
            raise SourceRefused("midataworks_not_connected",
                                "miDataworks is not configured here; name an inline or dataset source instead",
                                status=503,
                                next=[{"tool": "list_datasets", "why": "a downloaded dataset of the same columns"}])
        rows = _midataworks_rows(source, set_kinds)
    else:
        raise SourceRefused("jlens_source_kind_unknown", f"source kind must be inline, dataset or midataworks, "
                            f"not {kind!r}", kind=kind)
    if not rows:
        raise SourceRefused("jlens_source_empty", "the source holds no rows")
    if len(rows) > MAX_ROWS:
        raise SourceRefused("jlens_source_too_large", f"{len(rows)} rows; the limit is {MAX_ROWS}",
                            rows=len(rows), limit=MAX_ROWS)
    return [dict(r) for r in rows]


def _dataset_rows(source: Dict[str, Any], sync_db: Any) -> List[Dict[str, Any]]:
    from ..core.database import get_sync_db
    from ..models.dataset import Dataset
    from . import probe_dataset_rows as dataset_rows
    from .probe_monitor_service import resolve_dataset_path

    dataset_id = source.get("dataset_id")
    with get_sync_db() as db:
        dataset = db.query(Dataset).filter(Dataset.id == dataset_id).first()
        raw_path: Optional[str] = str(dataset.raw_path) if dataset is not None and dataset.raw_path else None
    if dataset is None:
        raise SourceRefused("jlens_source_unknown", f"no dataset {dataset_id!r}", dataset_id=dataset_id)
    path = resolve_dataset_path(raw_path)
    out: List[Dict[str, Any]] = []
    offset = 0
    while len(out) <= MAX_ROWS:
        page = dataset_rows.download_rows(path, split=source.get("split"), offset=offset, limit=200, columns=None)
        rows = page.get("rows") or []
        out.extend(r["values"] for r in rows)
        if page.get("next_offset") is None:
            break
        offset = page["next_offset"]
    return out


def _midataworks_rows(source: Dict[str, Any], set_kinds: Sequence[str]) -> List[Dict[str, Any]]:
    """A miDataworks version's marked split, read from its download at the publish commit (module docstring).

    Runs in a worker thread (every caller uses `run_in_threadpool`), so the async reader runs on its own loop here."""
    import asyncio

    from . import dataset_version_manifest as manifests
    from . import midataworks_reader as reader

    version_id = str(source.get("version_id") or "").strip()
    if not version_id:
        raise SourceRefused("jlens_source_unknown", "a midataworks source names its `version_id`")
    try:
        document = asyncio.run(reader.get_manifest(version_id))
    except reader.MidataworksUnavailable as exc:
        raise SourceRefused(exc.code, exc.message, status=exc.status, version_id=version_id, **exc.facts) from None
    try:
        facts = manifests.validate(document)
    except manifests.ManifestInvalid as invalid:
        raise SourceRefused("jlens_manifest_invalid", str(invalid), status=422, path=invalid.path,
                            version_id=version_id) from None
    commit = facts.fact("commit")
    if facts.fact("publication_state") != "published" or not commit:
        raise SourceRefused("jlens_version_unpublished", f"miDataworks version {version_id} is not published with a "
                            "commit", status=409, version_id=version_id)
    kinds = {s: facts.split_fact(s, "jlens_set_kind") for s in facts.split_names()}
    split = source.get("split")
    if split is None:
        marked = [s for s, k in kinds.items() if k in set_kinds]
        if len(marked) != 1:
            raise SourceRefused(
                "jlens_dataset_ambiguous" if marked else "jlens_source_set_kind_wrong",
                f"miDataworks version {version_id} has the splits {kinds}; name one marked {list(set_kinds)} with "
                f"`split`" if marked else
                f"miDataworks version {version_id} has no split marked {list(set_kinds)} (it has {kinds})",
                status=422, version_id=version_id, set_kinds=kinds, field="split")
        split = marked[0]
    elif kinds.get(split) not in set_kinds:
        raise SourceRefused("jlens_source_set_kind_wrong",
                            f"split {split!r} of miDataworks version {version_id} is marked {kinds.get(split)!r}, "
                            f"not one of {list(set_kinds)}", status=422, version_id=version_id, set_kinds=kinds,
                            split=split)
    repository = facts.repository()
    dataset_id = _downloaded_view(repository, split, commit)
    if dataset_id is None:
        from . import jlens_next

        raise SourceRefused("jlens_version_not_downloaded",
                            f"miDataworks version {version_id} ({repository} split {split!r} at {commit[:12]}) is not "
                            "downloaded here", status=409, version_id=version_id, repo_id=repository, split=split,
                            revision=commit, next=[jlens_next.next_download_version(repository, split, commit)])
    rows = _dataset_rows({"dataset_id": dataset_id, "split": None}, None)
    expected = facts.row_count(split)
    if expected is not None and len(rows) != expected:
        raise SourceRefused("jlens_version_rows_mismatch",
                            f"the download holds {len(rows)} rows; the manifest says {expected}", status=409,
                            version_id=version_id, split=split, rows=len(rows), manifest_rows=expected)
    return rows


def _downloaded_view(repository: Optional[str], split: str, commit: str) -> Optional[str]:
    """The id of the download of `repository`'s `split` at `commit` (the same view identity as
    `DatasetService.get_dataset_by_view`), or None."""
    if not repository:
        return None
    from ..core.database import get_sync_db
    from ..models.dataset import Dataset
    from .dataset_view_identity import view_key, view_key_of_metadata

    wanted = view_key(repository, None, split, commit)
    with get_sync_db() as db:
        for row in (db.query(Dataset).filter(Dataset.hf_repo_id == repository)
                    .order_by(Dataset.created_at.asc()).all()):
            if view_key_of_metadata(repository, row.extra_metadata, row.revision) == wanted:
                return str(row.id)
    return None
