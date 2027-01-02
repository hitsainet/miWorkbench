"""The group split audit (feature 057, FR-057.33, X38; FTID section 9).

Before a probe run trains, every evaluation and calibration view is checked against the TRAINING split: no group key
and no exact text digest of a training row may appear in any of them. A calibration view that shares a contrastive
pair with training places its threshold on rows the probe memorised; an evaluation view that does measures recall of
a memorised passage. Either overlap refuses ``group_leak`` (409), naming the views and the counts.

Group key: the view's group column (``group_column``, the training view's first declared ``group_columns`` entry),
else ``pair_id``, else none (``group_key_source: "text_digest"``: text digests only, FTDD section 11).

⚠ PRIVACY (FPRD section 8). The audit is stored on the run and returned by the MCP server, so it holds COUNTS only:
no row text, no group value, no digest of a row. ``tests/unit/test_group_split_audit.py`` asserts no string field of
an audit equals any row text.
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set

#: The audit's own name and revision, stored with it.
METHOD = "group_split_audit/1"

_WHITESPACE = re.compile(r"\s+")


class GroupLeak(Exception):
    """An evaluation or calibration view shares a group or an exact text with the training split."""

    code = "group_leak"
    status = 409

    def __init__(self, audit: Dict[str, Any]):
        self.audit = audit
        leaking = {view_id: entry for view_id, entry in audit["views"].items() if not entry["passed"]}
        parts = [f"{entry.get('name') or view_id} ({entry['role']}): {entry['overlap_groups']} shared groups, "
                 f"{entry['overlap_digests']} shared texts" for view_id, entry in leaking.items()]
        super().__init__("views share rows with the training split: " + "; ".join(parts))
        self.views = sorted(leaking)

    def as_detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": str(self), "views": list(self.views), "split_audit": self.audit,
                "next": [{"tool": "register_probe_dataset",
                          "why": "register the views again without the rows they share with training"}]}


def _text(example: Any) -> str:
    messages = getattr(example, "messages", None) or []
    return "\n".join(str(m.get("content", "")) if isinstance(m, Mapping) else str(m) for m in messages)


def text_digest(text: str) -> str:
    """sha256 of the NFC-normalised text with every whitespace run collapsed to one space (FTID section 9)."""
    normal = _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()
    return hashlib.sha256(normal.encode("utf-8")).hexdigest()


def group_key(example: Any, group_key_source: str) -> Optional[str]:
    if group_key_source == "group_column":
        value = getattr(example, "group", None)
    elif group_key_source == "pair_id":
        value = getattr(example, "pair_id", None)
    else:
        return None
    return None if value is None else str(value)


def _source(train: Sequence[Any], group_column: Optional[str]) -> str:
    if group_column:
        return "group_column"
    if any(getattr(e, "pair_id", None) is not None for e in train):
        return "pair_id"
    return "text_digest"


def group_split_audit(train: Sequence[Any], views: Mapping[str, Sequence[Any]], *,
                      group_column: Optional[str], roles: Optional[Mapping[str, str]] = None,
                      names: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """key(e) = e.group (from group_column) or e.pair_id or None; digest(e) = sha256(NFC(collapse_ws(text))).

    Returns ``SplitAudit = {method, group_key_source, group_column, train_rows, train_groups,
    views: {view_id: {name, role, rows, overlap_groups, overlap_digests, passed}}, passed}``; overlaps are counts of
    the view's ROWS that share a group or a text with training. Never raises: ``require_disjoint`` does.
    """
    source = _source(train, group_column)
    train_groups: Set[str] = {k for k in (group_key(e, source) for e in train) if k is not None}
    train_digests: Set[str] = {text_digest(_text(e)) for e in train}
    out: Dict[str, Any] = {}
    for view_id, rows in views.items():
        overlap_groups = 0
        overlap_digests = 0
        for example in rows:
            key = group_key(example, source)
            if key is not None and key in train_groups:
                overlap_groups += 1
            if text_digest(_text(example)) in train_digests:
                overlap_digests += 1
        out[str(view_id)] = {
            "name": (names or {}).get(view_id),
            "role": (roles or {}).get(view_id, "eval"),
            "rows": len(rows),
            "overlap_groups": overlap_groups,
            "overlap_digests": overlap_digests,
            "passed": overlap_groups == 0 and overlap_digests == 0,
        }
    return {
        "method": METHOD,
        "group_key_source": source,
        "group_column": group_column if source == "group_column" else None,
        "train_rows": len(train),
        "train_groups": len(train_groups),
        "views": out,
        "passed": all(entry["passed"] for entry in out.values()),
    }


def require_disjoint(audit: Dict[str, Any]) -> Dict[str, Any]:
    """The audit, or ``GroupLeak`` when any view overlaps training."""
    if not audit["passed"]:
        raise GroupLeak(audit)
    return audit


# ── The run's views, read without a tokenizer (the audit needs no GPU and no render) ──────────────────────────────

def _view_examples(view: Any, raw_path: Optional[str], *, role: str, max_rows: Optional[int], sample_seed: Optional[int],
                   group_column: Optional[str]) -> List[Any]:
    from .probe_monitor_run import subsample_indices
    from .probe_monitor_service import (
        ResolvedColumns,
        build_view,
        load_columns,
        open_split,
        resolve_dataset_path,
    )

    path = resolve_dataset_path(raw_path)
    inputs, raw_labels, pairs, _total = load_columns(
        path, ResolvedColumns(input_column=view.input_column, label_column=view.label_column,
                              pair_column=view.pair_column), split=view.split)
    groups: Optional[List[Any]] = None
    if group_column:
        data = open_split(path, view.split)
        groups = list(data[group_column]) if group_column in data.column_names else [None] * len(inputs)
    keep = subsample_indices(len(inputs), max_rows, sample_seed or 0) if max_rows is not None else None
    if keep is not None:
        inputs = [inputs[i] for i in keep]
        raw_labels = [raw_labels[i] for i in keep]
        pairs = [pairs[i] for i in keep] if pairs else pairs
        groups = [groups[i] for i in keep] if groups is not None else None
    built = build_view(inputs, raw_labels, dict(view.label_mapping or {}), keyword_filter=view.keyword_filter,
                       pair_values=pairs, role=role)
    if groups is not None:
        for example in built.examples:
            value = groups[example.index]
            example.group = None if value is None else str(value)
    return list(built.examples)


def audit_run_views(train_view: Any, eval_views: Iterable[Any], calibration_view: Optional[Any],
                    config: Mapping[str, Any], raw_paths: Mapping[str, Optional[str]]) -> Dict[str, Any]:
    """The audit of one run's views, from its config: the training split (``split_rows`` with the run's seed and
    ``val_fraction``) against every evaluation view (sampled as the run samples it) and the calibration view (its
    ``calibration_max_rows`` sample). ``raw_paths`` maps each view's ``dataset_id`` to its download (sync: it reads
    the files; call it in a threadpool)."""
    from .probe_monitor_inputs import split_rows
    from .probe_monitor_run import LEGACY_CALIBRATION_MAX_ROWS, preparation_role, sample_seed_for

    declared = list(getattr(train_view, "group_columns", None) or [])
    group_column = str(declared[0]) if declared else None
    seed = int(config.get("seed", 0) or 0)
    train_all = _view_examples(train_view, raw_paths.get(train_view.dataset_id), role="train", max_rows=None, sample_seed=None, group_column=group_column)
    train, _validation = split_rows(train_all, val_fraction=float(config["val_fraction"]), seed=seed)
    views: Dict[str, List[Any]] = {}
    roles: Dict[str, str] = {}
    names: Dict[str, str] = {}
    eval_rows = config.get("eval_max_rows")
    for view in eval_views:
        views[view.id] = _view_examples(
            view, raw_paths.get(view.dataset_id), role=preparation_role(view), max_rows=eval_rows,
            sample_seed=sample_seed_for(view.id, eval_rows) if eval_rows else None, group_column=group_column)
        roles[view.id], names[view.id] = view.role, view.name
    if calibration_view is not None:
        # The run's own calibration sample (`_prepare_calibration_rows`): its recorded size, else the legacy size.
        cal_rows = int(config.get("calibration_max_rows") or LEGACY_CALIBRATION_MAX_ROWS)
        views[calibration_view.id] = _view_examples(
            calibration_view, raw_paths.get(calibration_view.dataset_id), role="calibration", max_rows=cal_rows,
            sample_seed=seed,
            group_column=group_column)
        roles[calibration_view.id], names[calibration_view.id] = "calibration", calibration_view.name
    return group_split_audit(train, views, group_column=group_column, roles=roles, names=names)

