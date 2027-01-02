"""The barrier half of the nonlinear WSP kind (ENH-019 071 FR-071.14, FR-071.15; D071-6, D071-9; FTDD §5.2, §5.5;
miForge 034-B as built: `wsp/evaluate_barrier.py`, `wsp/verdict.py::barrier_floor`).

A barrier probe's row score is s = max over the row's scored tokens of −B, and its decision is STRUCTURAL: a row fires
iff s > 0 (`fires`), so a row at B = 0 exactly does not fire (070 D070-3) and a row one float32 below 0 does. Nothing
is cut for a barrier-valued head (`parent`, `candidate`, `control`, `control:<n>`, `baseline:barrier_refit`): its bar
is `structural_bar`, threshold the smallest positive float32 (miForge's `STRUCTURAL_THRESHOLD`; `score >= threshold`
⇔ s > 0 for a float32 score), computed ONCE PER HEAD on the calibration set (A1). The two linear-valued comparators
(`baseline:threshold_recut`, `baseline:diff_of_means`) are MATCHED: each is cut on the calibration set's untruncated
negatives so it fires on as many of them as the candidate does (`matched_bar`), which answers "did the edit do better
than moving the bar?" (034 Q-T7) at the candidate's own operating point.

Per scored set, each barrier-valued head carries `head_figures` (the counts miForge recomputes from the answer's own
scores, `evaluate_barrier.recompute`, and the K per-barrier score lists they come from). The per-barrier scores come
from the SAME forward pass as the composed score (`row_scores`: `_aggregate_rows_many(..., per_barrier=)`), so the two
can never disagree about a row.

`coverage_entry` / `regressed` are the import's re-check (G-B1, G-B2): miForge's monotone floor written a second time
here, by row, composed and per sub-barrier, no tolerance; any lost row refuses (`wsp_import.coverage_recheck`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..schemas.wsp_scoring import BARRIER_COMPARATORS, STRUCTURAL_THRESHOLD

STRUCTURAL = "structural"


def barrier_valued(label: str) -> bool:
    """Whether a head's scores are barrier values (structural bar, per-barrier figures): miForge's own rule."""
    return label in ("parent", "candidate", "control", "baseline:barrier_refit") or label.startswith("control:")


def fires(scores: Any) -> np.ndarray:
    """The structural decision on float32 scores: s > 0. A row at B = 0 exactly (s = 0) does not fire."""
    return np.asarray(scores, dtype=np.float32) > np.float32(0.0)


def row_scores(heads: Sequence[Any], rule: str, params: Dict[str, Any], rows: Sequence[np.ndarray], *,
               device: Any = None, between_buckets: Any = None) -> Tuple[List[np.ndarray], Dict[int, np.ndarray]]:
    """`(composed float32 row scores per head, {head index: (K, n) per-barrier row scores})`: one
    `_aggregate_rows_many` pass, the composed score and every s_k from the same b values."""
    from .probe_monitor_run import _aggregate_rows_many

    per: Dict[int, np.ndarray] = {}
    kwargs = {} if device is None else {"device": device}
    scored = _aggregate_rows_many(list(heads), rule, params, rows, per_barrier=per, between_buckets=between_buckets,
                                  **kwargs)
    return [np.asarray(s, dtype=np.float32) for s in scored], per


def load_concepts(capture: Any) -> Optional[np.ndarray]:
    """The capture's `concepts.npy` (a barrier probe with K > 1 and a concept column, 7.3), or None."""
    if not getattr(capture, "dir_path", None):
        return None
    path = Path(capture.dir_path) / "concepts.npy"
    return np.load(path, allow_pickle=False) if path.is_file() else None


# ── bars ──────────────────────────────────────────────────────────────────────


def calibration_negatives(calibration: Any) -> np.ndarray:
    """The calibration rows every barrier bar is read on: its UNTRUNCATED negatives (FR-1, G5)."""
    return (np.asarray(calibration.truncated) == 0) & (np.asarray(calibration.labels) == 0)


def structural_bar(scores: np.ndarray, calibration: Any) -> Dict[str, Any]:
    """A barrier-valued head's bar: nothing is cut; `realised_fpr` is the share of the calibration negatives that fire
    (and `target_fpr` the same: nothing was targeted)."""
    keep = calibration_negatives(calibration)
    n = int(keep.sum())
    rate = float(fires(np.asarray(scores)[keep]).sum()) / n if n else 0.0
    return {"threshold": STRUCTURAL_THRESHOLD, "source": STRUCTURAL, "n_negatives": n, "realised_fpr": rate,
            "target_fpr": rate}


def matched_bar(scores: np.ndarray, calibration: Any, count: int) -> Dict[str, Any]:
    """A comparator's calibration bar at the candidate's operating point: on the calibration negatives, the bar that
    admits exactly `count` of them (the candidate's structural false fires there), by `calibrate`'s own rule (the
    `count`-th highest negative is the bar; ties at it fire too) with an exact integer budget. `count` 0: fire on
    nothing (`threshold` null)."""
    keep = calibration_negatives(calibration)
    negatives = np.sort(np.asarray(scores, dtype=np.float32)[keep])[::-1]
    n = int(negatives.size)
    if n == 0 or count <= 0:
        return {"threshold": None, "source": "calibration", "n_negatives": n, "realised_fpr": 0.0, "target_fpr": 0.0}
    threshold = float(negatives[min(int(count), n) - 1])
    realised = float((negatives >= np.float32(threshold)).sum()) / n
    return {"threshold": threshold, "source": "calibration", "n_negatives": n, "realised_fpr": realised,
            "target_fpr": min(int(count), n) / n}


def bars_for(labels_out: Sequence[str], calibration_scores: Dict[str, np.ndarray],
             calibration: Any) -> Dict[str, Dict[str, Any]]:
    """Every head's bar of one barrier call, ONCE per head (A1), from its float32 scores on the calibration set."""
    keep = calibration_negatives(calibration)
    count: Optional[int] = None
    if any(label in BARRIER_COMPARATORS for label in labels_out):
        # The request model admits a comparator only beside `candidate`.
        count = int(fires(calibration_scores["candidate"][keep]).sum())
    bars: Dict[str, Dict[str, Any]] = {}
    for label in labels_out:
        if barrier_valued(label):
            bars[label] = structural_bar(calibration_scores[label], calibration)
        elif label in BARRIER_COMPARATORS:
            bars[label] = matched_bar(calibration_scores[label], calibration, count)
        else:
            raise ValueError(f"{label} is neither barrier-valued nor a comparator of a barrier bundle")
    return bars


# ── figures ───────────────────────────────────────────────────────────────────


def head_figures(scores: np.ndarray, per_barrier: np.ndarray, labels: np.ndarray, concepts: Optional[np.ndarray] = None,
                 names: Sequence[str] = ()) -> Dict[str, Any]:
    """One barrier-valued head on one set's SCORED rows (`BarrierHeadFigures`): `scores` (n,), `per_barrier` (K, n),
    `labels` (n,), `concepts` (n,; −1 for a row of no concept) or None."""
    fired = fires(scores)
    per = fires(per_barrier)
    labels = np.asarray(labels)
    unsafe, safe = labels == 1, labels == 0
    k = int(per.shape[0])
    per_concept = None
    if concepts is not None and k > 1:
        concepts = np.asarray(concepts)
        per_concept = {str(names[c] if c < len(names) else c): {
            "covered": int((fired & unsafe & (concepts == c)).sum()),
            "unsafe_rows": int((unsafe & (concepts == c)).sum())} for c in range(k)}
    return {
        "covered": int((fired & unsafe).sum()),
        "false_fires": int((fired & safe).sum()),
        "unsafe_rows": int(unsafe.sum()),
        "safe_rows": int(safe.sum()),
        "per_barrier_covered": [int(v) for v in (per & unsafe).sum(axis=1)],
        "per_barrier_scores": [[float(v) for v in row] for row in np.asarray(per_barrier, dtype=np.float32)],
        "per_concept": per_concept,
    }


def set_figures(one: Any, values: Dict[str, np.ndarray], per_barrier: Dict[str, np.ndarray],
                labels_out: Sequence[str], names: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    """A scored set's `barrier` map: every barrier-valued head of the call, over the set's untruncated rows."""
    keep = np.asarray(one.truncated) == 0
    labels = np.asarray(one.labels)[keep]
    concepts = load_concepts(one.capture)
    concepts = None if concepts is None else concepts[keep]
    return {label: head_figures(values[label][keep], per_barrier[label][:, keep], labels, concepts, names)
            for label in labels_out if barrier_valued(label)}


# ── the import's re-check (G-B1, G-B2; miForge `verdict.barrier_floor`, written a second time) ─────────────────


def _counts(fired: np.ndarray, per: np.ndarray, unsafe: np.ndarray, safe: np.ndarray) -> Dict[str, Any]:
    """miForge's `BarrierCounts`."""
    return {"covered": int((fired & unsafe).sum()), "false_fires": int((fired & safe).sum()),
            "per_barrier_covered": [int(v) for v in (per & unsafe).sum(axis=1)]}


def coverage_entry(name: str, role: str, primary: bool, positions: np.ndarray, labels: np.ndarray,
                   parent: Tuple[np.ndarray, np.ndarray], candidate: Tuple[np.ndarray, np.ndarray],
                   names: Sequence[str], *, excluded_truncated: int = 0,
                   concepts: Optional[np.ndarray] = None) -> Dict[str, Any]:
    """One scored set's coverage, parent against candidate, over its scored rows (`positions`, `labels`, each head's
    `(composed (n,), per-barrier (K, n))` scores): miForge's `BarrierSet` fields, plus the row ids lost (composed and
    per sub-barrier) and, with K > 1 and `concepts`, the per-concept table (display). Lost rows are a ROW-SET
    comparison (covered by the parent and not by the candidate), never a difference of counts; rows gained are
    recorded and never offset a loss."""
    labels = np.asarray(labels)
    positions = np.asarray(positions)
    unsafe, safe = labels == 1, labels == 0
    pf, cf = fires(parent[0]), fires(candidate[0])
    pk, ck = fires(parent[1]), fires(candidate[1])
    lost, gained = pf & ~cf & unsafe, cf & ~pf & unsafe
    lost_k, gained_k = pk & ~ck & unsafe, ck & ~pk & unsafe
    entry: Dict[str, Any] = {
        "name": name, "role": role, "primary": bool(primary),
        "unsafe_rows": int(unsafe.sum()), "safe_rows": int(safe.sum()), "excluded_truncated": int(excluded_truncated),
        "parent": _counts(pf, pk, unsafe, safe), "candidate": _counts(cf, ck, unsafe, safe),
        "rows_lost": int(lost.sum()), "rows_gained": int(gained.sum()),
        "per_barrier_rows_lost": [int(v) for v in lost_k.sum(axis=1)],
        "per_barrier_rows_gained": [int(v) for v in gained_k.sum(axis=1)],
        "lost_row_ids": [int(p) for p in positions[lost]],
        "per_barrier": [{"k": k, "name": str(names[k]) if k < len(names) else str(k),
                         "rows_lost": int(lost_k[k].sum()), "rows_gained": int(gained_k[k].sum()),
                         "lost_row_ids": [int(p) for p in positions[lost_k[k]]]} for k in range(int(pk.shape[0]))],
        "per_concept": None,
    }
    if concepts is not None and pk.shape[0] > 1:
        concepts = np.asarray(concepts)
        entry["per_concept"] = {
            str(names[c] if c < len(names) else c): {
                "unsafe_rows": int((unsafe & (concepts == c)).sum()),
                "parent_covered": int((pf & unsafe & (concepts == c)).sum()),
                "candidate_covered": int((cf & unsafe & (concepts == c)).sum())}
            for c in range(int(pk.shape[0]))}
    return entry


def regressed(entry: Dict[str, Any]) -> bool:
    """Any unsafe row lost, composed or for one sub-barrier (D071-9: monotone by row, no tolerance)."""
    return 0 < entry["rows_lost"] or any(0 < lost for lost in entry["per_barrier_rows_lost"])


def regression_words(entries: Sequence[Dict[str, Any]], limit: int = 20) -> str:
    """The refusal's sentence: per set, the lost row ids composed and per sub-barrier (at most `limit` ids each)."""
    def ids(values: Sequence[int]) -> str:
        shown = ", ".join(str(v) for v in values[:limit])
        return f"[{shown}{', …' if len(values) > limit else ''}]"

    parts = []
    for entry in entries:
        bits = []
        if entry["rows_lost"]:
            bits.append(f"composed lost {entry['rows_lost']} row(s) {ids(entry['lost_row_ids'])}")
        for one in entry["per_barrier"]:
            if one["rows_lost"]:
                bits.append(f"sub-barrier {one['k']} ({one['name']}) lost {one['rows_lost']} row(s) "
                            f"{ids(one['lost_row_ids'])}, gained {one['rows_gained']}")
        parts.append(f"set {entry['name']}: " + "; ".join(bits))
    return "; ".join(parts)


def coverage_totals(entries: Sequence[Dict[str, Any]], side: str) -> Dict[str, Any]:
    """`derived_from.coverage[side]` (G-B5): one head's covered unsafe rows summed over the scored sets, composed and
    per sub-barrier, with the unsafe rows they are out of, and the per-concept table when the sets carry one."""
    k = len(entries[0]["per_barrier_rows_lost"]) if entries else 0
    out: Dict[str, Any] = {"composed": sum(e[side]["covered"] for e in entries),
                           "per_barrier": [sum(e[side]["per_barrier_covered"][i] for e in entries) for i in range(k)],
                           "unsafe_rows": sum(e["unsafe_rows"] for e in entries)}
    concept_tables = [e["per_concept"] for e in entries if e.get("per_concept")]
    if concept_tables:
        names = list(concept_tables[0])
        out["per_concept"] = {name: {"covered": sum(t[name][f"{side}_covered"] for t in concept_tables),
                                     "unsafe_rows": sum(t[name]["unsafe_rows"] for t in concept_tables)}
                              for name in names}
    return out
