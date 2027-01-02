"""AUTOMATIC grouped fit (ENH-016 053, D-053-A, PD-053-11; FTASKS 4.4, 5.3).

When the capacity plan answers `groups`, ONE fit call dispatches every layer group as its own GPU task (the same
`fit_jlens_artifact` task, the same `gpu_job` placement, each group kept as a part under `<slug>.parts/<label>/` with
`chunk_n_inputs` pinned to the one-pass layer count). A PARENT task-queue row, under an id no Celery task carries,
narrates the whole: its progress is the mean of the groups' rows, and cancelling it cancels every group.

THE LAST FINISHER MERGES. Each group, once its part is kept, checks whether every group's part exists; a group that
sees them all tries to create the claim file with `O_CREAT | O_EXCL`. Exactly one caller wins (two groups finishing
together both see every part, and the filesystem decides), and the winner runs the SAME merge `merge_jlens_parts`
runs (`jlens_merge.merge_parts`), so the automatic and manual paths stage the same artifact.

A FAILED GROUP keeps whatever it saved (its checkpoint, or its kept part), and the parent fails naming the group, its
label and how to resume it. The manual path (`part_label`, `resume_from_part`, `merge_jlens_parts`) is unchanged.
"""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)

#: The parent row's `retry_params` key holding the groups: [{index, label, layers, task_id}].
GROUPS_KEY = "fit_groups"
#: Prefix of a parent id; not a Celery id (no task carries it), so the parent is narrated only by its groups.
PARENT_PREFIX = "jlfit-"


def new_parent_id() -> str:
    return f"{PARENT_PREFIX}{uuid.uuid4().hex[:16]}"


def group_label(parent_id: str, index: int) -> str:
    """A part label unique to this run (matches `PART_LABEL_RE`): `auto-<8 hex>-gNN`."""
    return f"auto-{parent_id[-8:]}-g{index:02d}"


def group_spec(parent_id: str, repo_id: str, labels: Sequence[str], index: int, *, variant: Optional[str]) -> Dict:
    """What a group task carries to find its parent and siblings (`auto_group`)."""
    return {"parent": parent_id, "repo_id": repo_id, "labels": list(labels), "index": int(index), "variant": variant}


def group_task_ids(retry_params: Optional[Dict[str, Any]]) -> List[str]:
    groups = (retry_params or {}).get(GROUPS_KEY) or []
    return [g["task_id"] for g in groups if isinstance(g, dict) and g.get("task_id")]


def claim_path(service, repo_id: str, parent_id: str) -> Path:
    """The exclusive merge claim: dot-named in the parts directory, so neither discovery nor `list_parts` sees it."""
    from .jlens_merge import parts_dir

    return parts_dir(service, repo_id) / f".merge-claim-{parent_id}"


def try_claim(path: Path) -> bool:
    """Create the claim file atomically; True for exactly one caller."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, str(os.getpid()).encode())
    finally:
        os.close(fd)
    return True


def merge_if_last(service, spec: Dict[str, Any]):
    """Called by a group once its part is kept. Returns the merge outcome when THIS caller is the last finisher and
    won the claim; None otherwise (a part is still missing, or another group holds the claim)."""
    from .jlens_merge import merge_parts, part_ref

    repo_id, labels = spec["repo_id"], list(spec["labels"])
    if any(part_ref(service, repo_id, label) is None for label in labels):
        return None
    if not try_claim(claim_path(service, repo_id, spec["parent"])):
        return None
    return merge_parts(service, repo_id, labels, variant=spec.get("variant"))


# ── the parent row ───────────────────────────────────────────────────────────────────────────────────────────────


def _rows(task_ids: Sequence[str]):
    from ..core.database import get_sync_db
    from ..models.task_queue import TaskQueue

    with get_sync_db() as db:
        rows = db.query(TaskQueue).filter(TaskQueue.task_id.in_(list(task_ids))).all()
        return {r.task_id: (r.status, float(r.progress or 0.0), r.retry_params) for r in rows}


def record_groups(parent_id: str, groups: List[Dict[str, Any]]) -> bool:
    """Write the dispatched groups (with their task ids) into the parent row's `retry_params`. Never raises."""
    from ..core.database import get_sync_db
    from ..models.task_queue import TaskQueue

    try:
        with get_sync_db() as db:
            row = db.query(TaskQueue).filter(TaskQueue.task_id == parent_id).first()
            if row is None:
                return False
            row.retry_params = {**(row.retry_params or {}), GROUPS_KEY: [dict(g) for g in groups]}
            db.commit()
            return True
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record the groups of %s: %s", parent_id, exc)
        return False


def parent_groups(parent_id: str) -> List[Dict[str, Any]]:
    found = _rows([parent_id]).get(parent_id)
    return list(((found[2] if found else None) or {}).get(GROUPS_KEY) or [])


def read_grouped(parent_id: str) -> Optional[Dict[str, Any]]:
    """The parent and every group as the UI and `get_jlens_fit_groups` show them; None for an unknown parent."""
    from ..core.database import get_sync_db
    from ..models.task_queue import TaskQueue
    from . import task_results

    with get_sync_db() as db:
        parent = db.query(TaskQueue).filter(TaskQueue.task_id == parent_id).first()
        if parent is None:
            return None
        groups = list((parent.retry_params or {}).get(GROUPS_KEY) or [])
        rows = {r.task_id: r for r in db.query(TaskQueue).filter(
            TaskQueue.task_id.in_([g.get("task_id") for g in groups if g.get("task_id")])).all()} if groups else {}
        out = {"task_id": parent_id, "status": parent.status, "progress": float(parent.progress or 0.0),
               "error_message": parent.error_message, "grouped": bool(groups), "groups": []}
        for g in groups:
            row = rows.get(g.get("task_id"))
            out["groups"].append({**g, "status": row.status if row else "unknown",
                                  "progress": float(row.progress or 0.0) if row else 0.0,
                                  "error_message": row.error_message if row else None})
    out["result"] = task_results.read(parent_id) if out["status"] == "completed" else None
    return out


def aggregate_progress(parent_id: str) -> Optional[float]:
    """The mean of the groups' progress (a finished group counts 100). None when the parent has no groups."""
    groups = parent_groups(parent_id)
    if not groups:
        return None
    rows = _rows([g["task_id"] for g in groups])
    values = []
    for g in groups:
        status, progress, _ = rows.get(g["task_id"], ("queued", 0.0, None))
        values.append(100.0 if status == "completed" else progress)
    return sum(values) / len(values)


def refresh_parent(parent_id: str) -> None:
    """Write the groups' mean progress to the parent, `running`; never over a terminal parent. Never raises."""
    from ..workers import jlens_progress

    try:
        progress = aggregate_progress(parent_id)
        if progress is not None:
            # Below 100 until the merge lands: the merge is the parent's last step.
            jlens_progress.write_unless_terminal(parent_id, status="running", progress=min(progress, 99.0))
    except Exception as exc:  # noqa: BLE001 - narration must not break the fit
        logger.warning("Could not refresh grouped fit %s: %s", parent_id, exc)


def fail_parent(parent_id: str, message: str) -> None:
    """Fail the parent row. Never raises (debt 2026-12-15): a group calls it from its own end, and from the worker's
    exception path, so a bookkeeping error here must neither fail a group whose part is kept nor mask its exception."""
    from ..workers import jlens_progress

    try:
        jlens_progress.write_unless_terminal(parent_id, status="failed", error_message=message)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not fail grouped fit %s (%s): %s", parent_id, message, exc)


def group_failed(spec: Dict[str, Any], task_id: str, reason: str) -> None:
    """A group did not keep its part: the parent fails NAMING it, and says how to resume it."""
    label = spec["labels"][spec["index"]]
    fail_parent(spec["parent"], (
        f"Layer group {spec['index'] + 1} of {len(spec['labels'])} (part {label!r}, task {task_id}) did not finish: "
        f"{reason}. What it saved is kept: re-run that group with part_label={label!r} (it recovers from its "
        "checkpoint), then merge every group's part with merge_jlens_parts."
    ))


def group_finished(spec: Dict[str, Any], task_id: str, result: Dict[str, Any], *, service=None) -> Optional[Dict]:
    """A group task's end. A cancelled or failed result fails the parent naming the group; a kept part refreshes the
    parent's progress and, for the last finisher, merges and completes the parent. Returns the merge answer when this
    group merged. Never raises: the group's own result stands whatever the parent's bookkeeping does."""
    parent = spec["parent"]
    status = result.get("status") if isinstance(result, dict) else None
    if status in ("cancelled", "failed", "skipped") or not (isinstance(result, dict) and result.get("part_label")):
        group_failed(spec, task_id, f"{status or 'no part kept'}: {result.get('detail') if isinstance(result, dict) else ''}")
        return None
    refresh_parent(parent)
    try:
        if service is None:
            from ..core.config import settings
            from .jlens_artifact_service import JLensArtifactService

            service = JLensArtifactService(settings.jlens_artifacts_dir)
        outcome = merge_if_last(service, spec)
    except Exception as exc:  # noqa: BLE001 - recorded on the parent, the parts stay
        fail_parent(parent, (f"Every layer group finished, but the automatic merge was refused: {exc}. The parts are "
                             f"kept ({', '.join(spec['labels'])}); merge them with merge_jlens_parts."))
        return None
    if outcome is None:
        return None
    try:
        return _complete_parent(spec, result, outcome)
    except Exception as exc:  # noqa: BLE001 - debt 2026-12-15: the merge is staged; the parent must not stay running
        # This caller holds the claim, so no other group will ever complete the parent: fail it, naming what WAS done.
        fail_parent(parent, (f"Every layer group finished and the merge was staged (slug {outcome.ref.slug!r}, parts "
                             f"{', '.join(spec['labels'])}), but recording the result failed: {exc}. Publish the "
                             "staged lens with revalidate_jlens_artifact."))
        return None


def _complete_parent(spec: Dict[str, Any], result: Dict[str, Any], outcome) -> Dict[str, Any]:
    """Write the merge answer to the parent and complete it (the merging group's last step)."""
    from ..workers import jlens_progress
    from .jlens_artifact_service import lens_dir_name, with_variant
    from . import task_results

    parent = spec["parent"]
    answer = {
        "model_id": result.get("model_id"), "repo_id": spec["repo_id"], "grouped": True, "staged": True,
        "published": False, "gate_state": "none", "slug": outcome.ref.slug,
        "lens_id": lens_dir_name(with_variant(spec["repo_id"], spec.get("variant"))),
        "layers": outcome.layers, "lens_sha256": outcome.lens_sha256, "parts": list(spec["labels"]),
        "unpublished_reason": ("Merged automatically from the layer groups into the staging directory; publish it "
                               "with revalidate_jlens_artifact (a semantic_probe is needed), then record its gate."),
    }
    task_results.write(parent, answer)
    jlens_progress.finish_row(parent)
    return answer
