"""Barrier concept columns (070 FR-070.2, FTID §4, I70-D4): which concepts a barrier run trains, read from the
training view's STORED column snapshot (never a second read of the dataset column), with the unsafe rows per value.

A concept column sets K: one barrier per concept value carried by a labelled row of the training view. A value with
no unsafe (positive) row is refused `barrier_concept_without_rows` before dispatch: its barrier would never see an
unsafe token, so `independent` mode could not train it and `joint` mode would carry a barrier nobody constrained.
A column that is not one of the view's snapshots is refused `barrier_concept_column_unknown`.

Concept codes per row are the snapshot's codes indexed by the row's SPLIT POSITION (`Example.index`), the alignment
`services/probe_breakdown.py` uses, remapped to the run's concept order (`concepts`, the names stored on the head).
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

#: The code a row gets when its value is not one of the run's concepts (an excluded-only value). Only an UNSAFE
#: token's concept is ever read by the loss, and every unsafe row's value is a concept by construction.
NO_CONCEPT = -1


class BarrierConceptRefused(Exception):
    """A coded refusal (422) with its detail, raised before any row or dispatch."""

    status_code = 422

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.detail = {"code": code, "message": message, **details}


def concept_name(value: Any) -> str:
    """A snapshot value as a concept name: strings as they are, anything else as its JSON."""
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True)


def load_snapshot(view: Any, column: str) -> Any:
    """The view's stored snapshot of `column`, or `barrier_concept_column_unknown`."""
    from .view_columns import SnapshotBroken, load

    declared = getattr(view, "column_snapshots", None) or {}
    if column not in declared:
        raise BarrierConceptRefused(
            "barrier_concept_column_unknown",
            f"column {column!r} is not a stored column snapshot of training view {view.id}; declared: "
            f"{sorted(declared)}",
            column=column, declared=sorted(declared), view_id=view.id,
        )
    try:
        return load(declared[column], column)
    except SnapshotBroken as exc:
        raise BarrierConceptRefused(
            "barrier_concept_column_unknown",
            f"the snapshot of column {column!r} on view {view.id} cannot be read ({exc.check}): {exc}",
            column=column, declared=sorted(declared), view_id=view.id, check=exc.check,
        ) from None


def census(codes: np.ndarray, values: Sequence[Any], labels: Sequence[Optional[str]]) -> List[Dict[str, Any]]:
    """Per value carried by a labelled row: `{value, concept, rows, unsafe_rows}`, in snapshot dictionary order.
    `labels` are the view's mapped labels per split position ("positive" | "negative" | "excluded" | None)."""
    codes = np.asarray(codes).reshape(-1)
    if len(labels) != codes.shape[0]:
        raise ValueError(f"{len(labels)} labels for a {codes.shape[0]}-row snapshot")
    rows = np.zeros(len(values), dtype=np.int64)
    unsafe = np.zeros(len(values), dtype=np.int64)
    for code, label in zip(codes.tolist(), labels):
        if label == "positive":
            rows[code] += 1
            unsafe[code] += 1
        elif label == "negative":
            rows[code] += 1
    return [
        {"value": values[code], "concept": concept_name(values[code]), "rows": int(rows[code]),
         "unsafe_rows": int(unsafe[code])}
        for code in range(len(values)) if rows[code] > 0
    ]


def refuse_without_rows(column: str, entries: Sequence[Dict[str, Any]]) -> None:
    empty = [e["concept"] for e in entries if e["unsafe_rows"] == 0]
    if empty:
        raise BarrierConceptRefused(
            "barrier_concept_without_rows",
            f"concept value(s) {empty} of column {column!r} have no unsafe row in the training view: their "
            f"barriers would never see an unsafe token",
            column=column, concepts=empty, census=list(entries),
        )
    if not entries:
        raise BarrierConceptRefused(
            "barrier_concept_without_rows", f"column {column!r} has no value on a labelled row of the training view",
            column=column, concepts=[], census=[],
        )


async def resolve_concepts(db: Any, config: Any, view: Any) -> Optional[List[Dict[str, Any]]]:
    """For a `barrier_mlp` run naming a concept column: refuse unknown columns and concepts without unsafe rows, then
    write K and the concept names into `config.architecture.params` (resolved again, so the stored row carries
    them). Returns the census (None when the run is not a barrier or names no column). Raises `BarrierConceptRefused`.
    """
    from starlette.concurrency import run_in_threadpool

    from ..ml.probe_architectures import resolve
    from .probe_monitor_inputs import map_label
    from .view_columns import _dataset_of, _read_split_columns

    arch = config.architecture
    if arch.type != "barrier_mlp":
        return None
    column = (arch.params or {}).get("concept_column")
    if not column:
        return None
    snapshot = load_snapshot(view, column)
    dataset = await _dataset_of(db, view)
    read, _n = await run_in_threadpool(_read_split_columns, dataset, view, [view.label_column])
    mapping = dict(view.label_mapping or {})
    labels = [map_label(v, mapping) for v in read[view.label_column]]
    entries = census(snapshot.codes, snapshot.values, labels)
    refuse_without_rows(column, entries)
    names = [e["concept"] for e in entries]
    params = {**dict(arch.params), "k": len(names), "concepts": names}
    arch.params = resolve({"type": "barrier_mlp", "params": params})[1].model_dump()
    return entries


def row_concepts(snapshot: Any, positions: Sequence[int], concepts: Sequence[str]) -> List[int]:
    """Each row's concept index in the run's concept order, from the snapshot code at its split position."""
    index = {name: i for i, name in enumerate(concepts)}
    lookup = [index.get(concept_name(v), NO_CONCEPT) for v in snapshot.values]
    codes = np.asarray(snapshot.codes).reshape(-1)
    return [lookup[int(codes[int(p)])] for p in positions]
