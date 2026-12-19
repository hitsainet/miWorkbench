"""The overlap check run against a real lens and real evaluation sets (052 FR-052.9 to FR-052.11).

`jlens_overlap` is pure (hashes, check, report files); this module reads the lens's directory, the evaluation sets'
rows and, when the lens was fitted from a miDataworks version, miDataworks' own overlap block. It is what the
replication route and task, `POST /jlens/overlap-checks` and 054's calibration and demonstration paths call.

Sync on purpose (the callers run it in a thread or a worker); the one async read, miDataworks' block, is fetched by the
caller and passed in, so a standalone install never reaches it.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import jlens_overlap

logger = logging.getLogger(__name__)


def corpus_facts(directory: Path) -> Dict[str, Any]:
    """`corpus` (the recipe's name) and `corpus_source` (052's record, or None) from the lens's config.yaml."""
    from .jspace_documents import read_config

    config = read_config(Path(directory) / "config.yaml")
    source = config.get("corpus_source")
    try:
        record = json.loads(source) if source and source != "null" else None
    except ValueError:
        record = None
    return {"corpus": config.get("corpus"), "corpus_source": record if isinstance(record, dict) else None}


def _rederive_whole_dataset(parsed: Dict[str, Any]) -> Optional[List[str]]:
    """PD-052-15, conservatively: every text row of the named dataset (all splits), a SUPERSET of the rows the old
    sample drew. Its `min_chars` was never recorded in the name, so the exact sample cannot be re-drawn; a superset can
    only over-report an overlap, never miss one. None when no dataset of that name is here."""
    from datasets import load_from_disk

    from ..core.database import get_sync_db
    from ..models.dataset import Dataset

    with get_sync_db() as session:
        row = session.query(Dataset).filter(Dataset.name == parsed["name"]).order_by(Dataset.created_at.asc()).first()
        raw_path = row.raw_path if row is not None else None
    if not raw_path or not Path(raw_path).is_dir():
        return None
    try:
        ds = load_from_disk(raw_path)
    except Exception:  # noqa: BLE001 - unreadable is "cannot re-derive", never "no overlap"
        return None
    splits = [ds[k] for k in ds.keys()] if hasattr(ds, "keys") else [ds]
    out: List[str] = []
    for split in splits:
        column = "text" if "text" in split.column_names else None
        if column is None:
            return None
        out.extend(str(v or "").strip() for v in split[column])
    return out


def lens_fit_hashes(directory: Path) -> jlens_overlap.FitHashes:
    facts = corpus_facts(directory)
    return jlens_overlap.fit_hashes(Path(directory), facts["corpus"], rederive=_rederive_whole_dataset)


def eval_rows(record: Any) -> jlens_overlap.EvalRows:
    """One pinned evaluation set's `prompt` texts: the vendored copy, or the downloaded dataset/version."""
    get = (lambda k: record.get(k)) if isinstance(record, dict) else (lambda k: getattr(record, k, None))
    name, source = get("name"), get("source")
    if source == "vendored":
        from . import jlens_eval_sets

        items = jlens_eval_sets.load_items(name)
    else:
        from ..workers.jlens_replication_tasks import load_set_items

        items = load_set_items(get("dataset_id"))
    return jlens_overlap.EvalRows(name=name, source=source, rows=[str(i.get("prompt") or "") for i in items],
                                  id=get("version_id") or get("dataset_id") or get("sha256"), commit=get("commit"))


def run(*, slug: str, directory: Path, lens_sha256: Optional[str], records: Sequence[Any],
        acknowledge: Optional[Dict[str, Any]] = None, midataworks_report: Optional[Dict[str, Any]] = None,
        save: bool = True, refuse: bool = True) -> Dict[str, Any]:
    """Check, store and return the report; with `refuse` raises `jlens_overlap.JLensEvalOverlap` (nothing stored)
    when blocked and not acknowledged."""
    sets, omitted = [], []
    for r in records:
        try:
            sets.append(eval_rows(r))
        except ValueError as exc:
            # A set whose rows cannot be read is not checked and not reported as clean: it is left out of the checked
            # sets, NAMED in the report's `omitted_sets` (debt 2026-12-15: it was only a log line), and the replication
            # run records that set as failed with this reason (train 2: this used to answer 500).
            get = (lambda k: r.get(k)) if isinstance(r, dict) else (lambda k: getattr(r, k, None))
            omitted.append({"name": get("name"), "source": get("source"), "reason": str(exc)})
            logger.warning("Overlap check for %s leaves out an unreadable set: %s", slug, exc)
    kwargs = dict(slug=slug, lens_sha256=lens_sha256, fit=lens_fit_hashes(directory),
                  sets=sets, acknowledge=acknowledge, midataworks_report=midataworks_report, omitted=omitted)
    if not refuse:
        # The check alone (FR-052.11) REPORTS a block rather than refusing: it gates nothing.
        try:
            report = jlens_overlap.check(**kwargs)
        except jlens_overlap.JLensEvalOverlap as overlap:
            report = overlap.report
    else:
        report = jlens_overlap.check(**kwargs)
    if save:
        jlens_overlap.save_report(directory, report)
    logger.info("Overlap check %s for %s: %s", report["id"], slug,
                {s["name"]: s["overlap"] for s in report["sets"]})
    return report


async def midataworks_report_for(directory: Path, records: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """FR-052.10: miDataworks' overlap block when the lens was fitted from a version and miDataworks is present;
    None otherwise or when it cannot answer (recorded as absent; it never refuses here, D36)."""
    from . import midataworks_reader

    record = corpus_facts(directory)["corpus_source"]
    if not record or record.get("kind") != "midataworks_version" or not midataworks_reader.is_present():
        return None
    eval_ids = [r.get("version_id") if isinstance(r, dict) else getattr(r, "version_id", None) for r in records]
    try:
        answer = await midataworks_reader.get_jlens_overlap(record["version_id"], [i for i in eval_ids if i] or None)
    except midataworks_reader.MidataworksUnavailable as exc:
        logger.info("miDataworks overlap block for %s unavailable: %s", record["version_id"], exc.code)
        return None
    return jlens_overlap.midataworks_block(answer)
