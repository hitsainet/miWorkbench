"""Ranking of the steering-concept proposals (055, operator 2026-12-17): evidence that exists without bands.

Before this, `propose_jlens_steering_concepts` answered the first `limit` features in index order with no score, so on
a lens without a band report (every `workspace_class` `unknown`) the operator had nothing to choose by. The ranking
uses only what the annotation rows store, or what is cheap to recompute from them:

- ``concentration`` -- the percentile of the row's ``lens_kurtosis`` among the candidates. Excess kurtosis of the
  feature's decoder direction read through the lens measures how few vocabulary tokens dominate the readout, i.e. how
  sharply the feature writes one concept (the readout statistic of the J-lens recipe; ENH-016
  ``research/RECIPE_reference_replication.md``). A percentile, not the raw value, so no scale or threshold is tied to
  a model. It is RELATIVE: the most concentrated candidate gets 1.0, so `min_score` is a relative cut. Non-finite
  kurtosis is absent. High kurtosis is NOT workspace alignment (``jlens_annotation.WorkspaceClass``: a motor feature has it too);
  it is used here only as readout strength, never to infer a band.
- ``lens_agreement`` -- Jaccard overlap of the row's top tokens with the SAME feature's logit-lens decoder row, when
  one is stored. The recipe's gate compares the lens against the logit lens (multihop pass@10, R9); a concept both
  readouts name is corroborated by two independent readouts. Absent when no logit-lens row exists.
- ``label_agreement`` -- 1 minus ``label_disagreement`` between the feature's label (as compared) and the top tokens,
  recomputed so an empty label counts as absent rather than as perfect agreement.
- ``single_token`` -- a multiplier: a multi-token concept cannot be steered as one vocabulary token, so it is halved;
  unknown (tokenizer unreadable) leaves the score alone.

score = (weighted mean of the PRESENT components among concentration 0.5, lens_agreement 0.25, label_agreement 0.25)
x single-token factor. Order: score descending, then feature_index ascending (stable tie-break). When the rows carry
bands (any workspace_class other than unknown) the band-aware order is kept: workspace first, then motor, outside,
unknown, each group by score; ``ranking.uses_bands`` says which applied. No rule names a layer or a model.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

METHOD = "jlens_readout_evidence_v1"
WEIGHTS: Dict[str, float] = {"concentration": 0.5, "lens_agreement": 0.25, "label_agreement": 0.25}
MULTI_TOKEN_FACTOR = 0.5
CLASS_ORDER = {"workspace": 0, "motor": 1, "outside": 2, "unknown": 3}


def _norm(tokens: Iterable[Any]) -> set:
    return {str(t).strip().lower() for t in tokens or [] if str(t).strip()}


def _jaccard(a: Iterable[Any], b: Iterable[Any]) -> Optional[float]:
    left, right = _norm(a), _norm(b)
    if not left or not right:
        return None
    return len(left & right) / len(left | right)


def _percentiles(values: Sequence[Optional[float]]) -> List[Optional[float]]:
    """Mid-rank percentile in [0, 1] of each present value among the present values; ties share one."""
    present = sorted(v for v in values if v is not None)
    n = len(present)
    out: List[Optional[float]] = []
    for v in values:
        if v is None:
            out.append(None)
            continue
        if n == 1:
            out.append(1.0)
            continue
        below = sum(1 for p in present if p < v)
        equal = sum(1 for p in present if p == v)
        out.append((below + (equal - 1) / 2) / (n - 1))
    return out


def _finite(value: Any) -> Optional[float]:
    """A stored kurtosis that is NaN or infinite is absent evidence, never a rank (or a JSON value)."""
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def uses_bands(rows: Sequence[Any]) -> bool:
    return any(str(getattr(r, "workspace_class", "") or "").lower() not in ("", "unknown") for r in rows)


def rank(rows: Sequence[Any], *, logit_tops: Dict[int, Sequence[Any]],
         single_token: Callable[[str], Optional[bool]],
         label_words: Callable[[Optional[str]], List[str]]) -> Dict[str, Any]:
    """Score and order the Jacobian-lens rows (each with top_tokens). Returns {items, ranking}; items are unlimited."""
    candidates = [r for r in rows if r.top_tokens]
    banded = uses_bands(candidates)
    kurtoses = [_finite(getattr(r, "lens_kurtosis", None)) for r in candidates]
    concentration = _percentiles(kurtoses)
    items = []
    for row, conc, kurt in zip(candidates, concentration, kurtoses):
        token = str(row.top_tokens[0])
        index = int(row.feature_index)
        logit = logit_tops.get(index)
        words = label_words(getattr(row, "compared_label", None))
        lens_agree = _jaccard(row.top_tokens, logit) if logit else None
        label_agree = _jaccard(words, row.top_tokens) if words else None
        single = single_token(token)
        parts = {"concentration": conc, "lens_agreement": lens_agree, "label_agreement": label_agree}
        present = {k: v for k, v in parts.items() if v is not None}
        weight = sum(WEIGHTS[k] for k in present)
        base = sum(WEIGHTS[k] * v for k, v in present.items()) / weight if weight else 0.0
        factor = MULTI_TOKEN_FACTOR if single is False else 1.0
        workspace_class = str(getattr(row, "workspace_class", "") or "unknown").lower()
        evidence = {
            "concentration": {"value": conc, "lens_kurtosis": kurt,
                              "weight": WEIGHTS["concentration"]},
            "lens_agreement": {"value": lens_agree, "logit_lens_top_tokens": list(logit) if logit else None,
                               "weight": WEIGHTS["lens_agreement"]},
            "label_agreement": {"value": label_agree, "compared_label": getattr(row, "compared_label", None),
                                "weight": WEIGHTS["label_agreement"]},
            "single_token": {"value": single, "factor": factor},
            "workspace_class": {"value": workspace_class, "used": banded},
            "top_tokens": [str(t) for t in row.top_tokens],
        }
        items.append({"token": token, "feature_index": index, "single_token": single,
                      "score": round(base * factor, 6), "evidence": evidence, "evidence_coverage": len(present),
                      "_class": workspace_class})
    items.sort(key=lambda i: ((CLASS_ORDER.get(i["_class"], 3) if banded else 0), -i["score"], i["feature_index"]))
    for n, item in enumerate(items, start=1):
        item.pop("_class")
        item["rank"] = n
    return {"items": items, "ranking": {
        "method": METHOD, "uses_bands": banded,
        "components": [{"name": k, "weight": w} for k, w in WEIGHTS.items()]
        + [{"name": "single_token", "factor_when_false": MULTI_TOKEN_FACTOR}]
        + ([{"name": "workspace_class", "order": list(CLASS_ORDER)}] if banded else []),
        "tie_break": "feature_index ascending"}}
