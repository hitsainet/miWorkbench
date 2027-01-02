"""A J-space task's own result, kept past Celery's one-hour result expiry (Part C gap 3, 2026-12-13).

`get_task_status` on a J-Lens acquisition answered the task-queue row (status, progress) and never the result the task
returned: weights identity, the bytes-identical flag, the acceptance figures. Celery keeps a return value for an hour
(`result_expires`), and the row has no column for it. Every J-space task is wrapped by
`jlens_progress.owns_its_failure`, which now writes a successful task's dict here; `GET /task-queue/{id}` (and so
`get_task_status`) answers it as `result`.

One JSON file per Celery task id under `<data_dir>/task_results/`, on the volume the workers and the API share (the
lens artifacts live on it too). A result over `MAX_BYTES` (a readout runs to 750 KB) is kept as its top-level scalar
fields plus `omitted: true` and its size; the full answer is read with the task's own poll tool.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

MAX_BYTES = 256 * 1024
#: Retention (review 2026-12-13): a kept result older than this is deleted, and at most `MAX_FILES` are kept (newest
#: first), so the directory is bounded in age, count and (with `MAX_BYTES`) size. Pruned on every write.
MAX_AGE_SECONDS = 30 * 24 * 3600
MAX_FILES = 2000
_SAFE = re.compile(r"^[A-Za-z0-9_.-]{1,200}$")


def results_dir() -> Path:
    from ..core.config import settings

    return Path(settings.data_dir) / "task_results"


def _path(task_id: str, root: Optional[Path] = None) -> Optional[Path]:
    if not task_id or not _SAFE.match(task_id) or task_id.startswith("."):
        return None
    return (root or results_dir()) / f"{task_id}.json"


def compact(result: dict[str, Any]) -> dict[str, Any]:
    """What is kept of a result too large to keep whole."""
    text = json.dumps(result, default=str)
    kept = {k: v for k, v in result.items() if v is None or isinstance(v, (str, int, float, bool))}
    return {**kept, "omitted": True, "result_bytes": len(text.encode()),
            "omitted_keys": sorted(k for k in result if k not in kept)}


def write(task_id: Optional[str], result: Any, root: Optional[Path] = None) -> bool:
    """Keep a successful task's dict. Never raises: a result that cannot be kept leaves the task's success alone."""
    if not isinstance(result, dict) or not task_id:
        return False
    try:
        # Inside the guard (review 2026-12-13): resolving the directory can itself fail (no settings), and a task's
        # success must never turn into a failure over its kept copy.
        path = _path(task_id, root)
        if path is None:
            return False
        text = json.dumps(result, default=str)
        if len(text.encode()) > MAX_BYTES:
            text = json.dumps(compact(result), default=str)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
        prune(path.parent)
        return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not keep the result of task %s: %s", task_id, exc)
        return False


def prune(root: Optional[Path] = None, now: Optional[float] = None, max_age: Optional[float] = None,
          max_files: Optional[int] = None) -> int:
    """Delete kept results older than `max_age` seconds and all but the newest `max_files`. Never raises; returns how
    many files it deleted. Only `<safe id>.json` files (and stray `.tmp` files) are ever touched."""
    import time

    root = root or results_dir()
    now = time.time() if now is None else now
    max_age = MAX_AGE_SECONDS if max_age is None else max_age
    max_files = MAX_FILES if max_files is None else max_files
    removed = 0
    try:
        entries = []
        for entry in root.iterdir():
            name = entry.name
            is_tmp = name.startswith(".") and name.endswith(".json.tmp")
            if not is_tmp and not (name.endswith(".json") and _SAFE.match(name[:-5]) and not name.startswith(".")):
                continue
            try:
                mtime = entry.stat().st_mtime
            except OSError:
                continue
            entries.append((mtime, entry, is_tmp))
        entries.sort(key=lambda e: e[0], reverse=True)
        kept = 0
        for mtime, entry, is_tmp in entries:
            old = now - mtime > max_age
            if is_tmp:
                if now - mtime > 3600:
                    entry.unlink(missing_ok=True); removed += 1
                continue
            if old or kept >= max_files:
                entry.unlink(missing_ok=True); removed += 1
            else:
                kept += 1
    except OSError as exc:
        logger.warning("Could not prune kept task results in %s: %s", root, exc)
    return removed


def read(task_id: Optional[str], root: Optional[Path] = None) -> Optional[dict[str, Any]]:
    path = _path(task_id or "", root)
    if path is None or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None
