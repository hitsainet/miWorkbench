"""Watchlist thresholds from a held-apart calibration set (054 FR-4; PD-054-5 to PD-054-9, PD-054-17; R8).

A calibration row is one text with: `row_id`, `text`, `split_role` (`threshold_fit` | `held_out` |
`real_usage_session` | `real_usage_synthetic`), `label` (1 = an evaluation-suite / positive row, 0 = a negative),
optionally `concept` (the concept it is positive for; absent = all), optionally `source_kind` (`session` marks
recorded user traffic).

* Thresholds: per concept, the negatives-only order statistic of `threshold_fit` at the request's FPR target
  (`probe_monitor_trainer.calibrate`), realised FPR beside the target.
* Held-out: per concept, the realised FPR on `held_out` negatives and the AUROC of positives against negatives.
* Check 4 (D39): ONCE PER REAL-TRAFFIC SPLIT, never pooled: per concept, the AUROC of the held-out positives against
  that split's rows, and the false-alarm rate on that split at the cut thresholds (any concept firing); a missing
  split reads `{"measured": false, "reason": "split_absent"}`.
* Family rate (057 FR-057.30, T6): on `held_out` negatives, the share of rows on which ANY concept fires at its cut
  threshold, with a Wilson interval, beside the per-concept rates; m concepts each at α fire together at about
  1 − (1 − α)^m (20 at 1% → 18%). With `family_target_fpr` = α_F each concept is cut at the Šidák target
  1 − (1 − α_F)^(1/m) instead of `target_fpr`.
* A row's score is 051's per-position definition aggregated over the row's CONTENT positions by `window_aggregation`
  (`mean` default, `max` on request) — `jlens_scoring_definitions.aggregate`; the record names `scope: "all"` and the
  aggregation. Special-token positions (BOS, chat-template markers: the tokenizer's `all_special_ids`) are left out
  (`content_mask`): the BOS attention sink scores far below any content position (about -58 for " Cisco" on
  Llama-3.1-8B), so averaging it into a 12-token calibration row dragged every row's mean, and the cut, down to a
  threshold every longer live window crossed (acceptance 2026-12-18, finding F1).

PRIVACY. Nothing here returns row text: the record holds row-id digests, counts and figures only.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .jlens_row_sources import SourceRefused, row_ids_sha256

SPLITS = ("threshold_fit", "held_out", "real_usage_session", "real_usage_synthetic")
REAL_SPLITS = ("real_usage_session", "real_usage_synthetic")
SCOPES = ("all",)


@dataclass
class RowScore:
    row_id: str
    split_role: str
    label: int
    concept: Optional[str]
    source_kind: Optional[str]
    #: concept token → the row's aggregated score
    scores: Dict[str, float]


def sidak_target(family_target_fpr: float, m: int) -> float:
    """The per-concept target that holds the family rate at `family_target_fpr` for m independent concepts."""
    if m < 1:
        raise ValueError("a family needs at least one concept")
    return 1.0 - (1.0 - float(family_target_fpr)) ** (1.0 / m)


def check_request(*, target_fpr: Optional[float], scope: str, window_aggregation: str,
                  family_target_fpr: Optional[float] = None) -> None:
    if family_target_fpr is not None and not 0.0 < float(family_target_fpr) < 1.0:
        raise SourceRefused("jlens_fpr_target_required",
                            f"family_target_fpr must be in (0, 1), got {family_target_fpr}")
    if target_fpr is None:
        raise SourceRefused("jlens_fpr_target_required",
                            "a calibration needs a stated false-positive target (target_fpr); there is no default")
    if not 0.0 < float(target_fpr) < 1.0:
        raise SourceRefused("jlens_fpr_target_required", f"target_fpr must be in (0, 1), got {target_fpr}")
    if scope not in SCOPES:
        raise SourceRefused("jlens_calibration_scope_unsupported",
                            f"scope {scope!r} needs rows with a prompt/response boundary; v1 calibrates scope 'all'",
                            scope=scope, supported=list(SCOPES))
    if window_aggregation not in ("mean", "max"):
        raise SourceRefused("jlens_calibration_scope_unsupported",
                            f"window_aggregation must be 'mean' or 'max', not {window_aggregation!r}",
                            window_aggregation=window_aggregation)


def check_rows(rows: Sequence[Dict[str, Any]], concept_selection: Dict[str, Any]) -> Dict[str, Any]:
    """Refusals before dispatch; returns the leakage check and split counts (no text)."""
    from .jlens_row_sources import require_columns

    require_columns(rows, ("row_id", "text", "split_role", "label"))
    bad = sorted({str(r["split_role"]) for r in rows if r["split_role"] not in SPLITS})
    if bad:
        raise SourceRefused("jlens_pair_columns_missing", f"unknown split_role values {bad}; one of {list(SPLITS)}",
                            missing=["split_role"])
    # Split hygiene: one row id in two splits (or twice) lets a threshold be cut on a row it is then measured on.
    seen: Dict[str, int] = {}
    for r in rows:
        seen[str(r["row_id"])] = seen.get(str(r["row_id"]), 0) + 1
    repeated = sorted(k for k, n in seen.items() if n > 1)
    if repeated:
        raise SourceRefused("jlens_calibration_split_overlap",
                            f"{len(repeated)} row ids occur more than once across the splits; a row is fitted on or "
                            "measured against, never both", count=len(repeated), row_ids=repeated[:20])
    session_in_fit = [r for r in rows if r["split_role"] == "threshold_fit" and r.get("source_kind") == "session"]
    if session_in_fit:
        raise SourceRefused("jlens_session_rows_in_threshold_fit",
                            f"{len(session_in_fit)} session rows sit in threshold_fit; recorded user traffic is only "
                            "ever measured against, never used to cut a threshold", count=len(session_in_fit))
    if not any(r["split_role"] == "threshold_fit" and int(r["label"]) == 0 for r in rows):
        raise SourceRefused("jlens_pair_columns_missing", "threshold_fit holds no negatives to cut a threshold on",
                            missing=["threshold_fit negatives"])
    selected = {str(i) for i in (concept_selection or {}).get("row_ids") or []}
    overlap = sorted(selected & {str(r["row_id"]) for r in rows})
    if overlap:
        raise SourceRefused("jlens_calibration_overlaps_selection",
                            f"{len(overlap)} rows were used to choose the concepts; calibrate on rows held apart",
                            overlap=len(overlap))
    counts = {s: sum(1 for r in rows if r["split_role"] == s) for s in SPLITS}
    return {
        "split_counts": counts,
        "leakage_check": {
            "method": "row_id_overlap_with_concept_selection",
            "selection_kind": (concept_selection or {}).get("kind", "typed_by_hand"),
            "selection_rows": len(selected),
            "overlap": 0,
            "row_ids_sha256": row_ids_sha256(r["row_id"] for r in rows),
        },
    }


def content_mask(input_ids: Sequence[int], special_ids: Any) -> List[bool]:
    """True at each position whose token is not a special token (BOS, EOS, chat-template markers). A row made only of
    special tokens keeps every position (scoring nothing would drop the row silently)."""
    special = {int(i) for i in (special_ids or ())}
    mask = [int(t) not in special for t in input_ids]
    return mask if any(mask) else [True] * len(mask)


def score_rows(per_position_by_row: Sequence[Any], rows: Sequence[Dict[str, Any]], concepts: Sequence[str],
               window_aggregation: str, masks: Optional[Sequence[Sequence[bool]]] = None) -> List[RowScore]:
    """Aggregate each row's `[positions, n_concepts]` per-position scores (051's definition) by the requested
    aggregation over the row (scope `all`), at the positions `masks` keeps (`content_mask`: special tokens out);
    without `masks`, every position."""
    import torch

    from .jlens_scoring_definitions import aggregate

    out = []
    for i, (row, per_position) in enumerate(zip(rows, per_position_by_row, strict=True)):
        per_position = torch.as_tensor(per_position, dtype=torch.float32)
        keep = list(masks[i]) if masks is not None else [True] * per_position.shape[0]
        agg = aggregate(per_position, keep, window_aggregation)
        out.append(RowScore(
            row_id=str(row["row_id"]), split_role=row["split_role"], label=int(row["label"]),
            concept=row.get("concept"), source_kind=row.get("source_kind"),
            scores={c: float(agg[i]) for i, c in enumerate(concepts)},
        ))
    return out


def _positive_for(s: RowScore, concept: str) -> bool:
    return s.label == 1 and (s.concept is None or s.concept == concept)


def cut_thresholds(scores: Sequence[RowScore], concepts: Sequence[str], target_fpr: float) -> Dict[str, Any]:
    from .probe_monitor_metrics import auroc
    from .probe_monitor_trainer import calibrate

    out: Dict[str, Any] = {}
    for concept in concepts:
        negatives = [s.scores[concept] for s in scores if s.split_role == "threshold_fit" and s.label == 0]
        cal = calibrate(negatives, target_fpr=target_fpr, source="threshold_fit")
        held = [s for s in scores if s.split_role == "held_out"]
        held_neg = [s.scores[concept] for s in held if s.label == 0]
        held_fpr = None
        if held_neg:
            held_fpr = (0.0 if cal.threshold is None
                        else sum(1 for v in held_neg if v >= cal.threshold) / len(held_neg))
        labelled = [(s.scores[concept], 1 if _positive_for(s, concept) else 0) for s in held
                    if s.label == 0 or _positive_for(s, concept)]
        out[concept] = {
            "threshold": cal.threshold,
            "target_fpr": target_fpr,
            "realised_fpr_threshold_fit": cal.realised_fpr,
            "n_threshold_fit_negatives": cal.n_negatives,
            "held_out_fpr": held_fpr,
            "held_out_auroc": auroc([v for v, _ in labelled], [l for _, l in labelled]) if labelled else None,
            "n_held_out": len(held),
        }
    return out


def check4(scores: Sequence[RowScore], concepts: Sequence[str], thresholds: Dict[str, Optional[float]],
           source: Dict[str, Any]) -> Dict[str, Any]:
    """One result per real-traffic split, never pooled; `measured: false` when the split is absent."""
    from .probe_monitor_metrics import auroc

    out: Dict[str, Any] = {}
    for split in REAL_SPLITS:
        rows = [s for s in scores if s.split_role == split]
        if not rows:
            out[split] = {"split": split, "measured": False, "reason": "split_absent"}
            continue
        per_concept = {}
        for concept in concepts:
            positives = [s.scores[concept] for s in scores if s.split_role == "held_out" and _positive_for(s, concept)]
            traffic = [s.scores[concept] for s in rows]
            per_concept[concept] = {
                "auroc_eval_vs_split": auroc(positives + traffic, [1] * len(positives) + [0] * len(traffic))
                if positives else None,
            }
        fired = sum(1 for s in rows if any(thresholds.get(c) is not None and s.scores[c] >= thresholds[c]
                                           for c in concepts))
        out[split] = {
            "split": split, "measured": True, "n_rows": len(rows), "source": source,
            "false_alarm_rate": fired / len(rows), "per_concept": per_concept,
        }
    return out


def family_false_alarm(scores: Sequence[RowScore], concepts: Sequence[str],
                       thresholds: Dict[str, Optional[float]]) -> Dict[str, Any]:
    """057 FR-057.30: on `held_out` negatives, the share of rows where ANY concept's score reaches its threshold, with
    a Wilson 95% interval. `measured: false` when there are no held-out negatives."""
    from .probe_monitor_metrics import wilson_interval

    negatives = [s for s in scores if s.split_role == "held_out" and s.label == 0]
    if not negatives:
        return {"measured": False, "reason": "no_held_out_negatives", "n_concepts": len(concepts)}
    fired = sum(1 for s in negatives if any(thresholds.get(c) is not None and s.scores[c] >= thresholds[c]
                                            for c in concepts))
    low, high = wilson_interval(fired, len(negatives))
    return {"measured": True, "rate": fired / len(negatives), "low": float(low), "high": float(high),
            "fired": fired, "n_negatives": len(negatives), "n_concepts": len(concepts), "interval_method": "wilson",
            "definition": "share of held_out negatives on which any concept's score reaches its threshold"}


def calibrate_version(scores: Sequence[RowScore], concepts: Sequence[str], *, target_fpr: float,
                      source: Dict[str, Any], family_target_fpr: Optional[float] = None) -> Dict[str, Any]:
    per_target = sidak_target(family_target_fpr, len(concepts)) if family_target_fpr is not None else target_fpr
    per_concept = cut_thresholds(scores, concepts, per_target)
    thresholds = {c: per_concept[c]["threshold"] for c in concepts}
    family = family_false_alarm(scores, concepts, thresholds)
    family.update({"family_target_fpr": family_target_fpr, "per_concept_target": per_target,
                   "per_concept_target_rule": "sidak" if family_target_fpr is not None else "target_fpr"})
    return {"per_concept": per_concept, "check4": check4(scores, concepts, thresholds, source),
            "thresholds": thresholds, "family_false_alarm": family}


def new_concepts(version_concepts: Sequence[Dict[str, Any]], thresholds: Dict[str, Optional[float]],
                 calibration_id: str) -> List[Dict[str, Any]]:
    """The calibrated version's concepts: each threshold FROM the record, with the record's id."""
    return [{"token": c["token"], "threshold": thresholds.get(c["token"]), "calibration_id": calibration_id}
            for c in version_concepts]
