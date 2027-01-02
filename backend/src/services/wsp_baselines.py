"""Baselines fitted on PRACTICE rows only (ENH-010 044 tasks 6.1 – 6.5; FR-4; D7, P4, P20; FTID §3.4).

A WSP candidate is judged against what a cheap, conventional fix would have done on the same practice rows, so an
"improvement" that any refit or a re-cut bar would match is not read as one (R-4). The kinds are one registry
(`BASELINE_KINDS`) the tests derive from — never a hand list — and each names the bundle kinds it is fitted for
(`BaselineSpec.applies_to`, ENH-019 071: equal to `schemas.wsp_scoring.BASELINE_APPLIES_TO`, checked at import). A
linear bundle fits 044's five; an MLP bundle those five and `mlp_refit`:

* `logistic_regression` — the run's own fit (`train_rule`, CPU, the run's config) on practice-train PLUS the practice
  supplement, early-stopped on practice-validation;
* `lda`, `diff_of_means` — on mean-pooled standardised practice-train rows PLUS the practice supplement; `w` rescaled
  to ‖w_parent‖; the parent's `mean`, `std`, `attention_query` and `bias` kept (degenerate channels are zeroed by
  `standardise`, as the head does);
* `threshold_recut` — the parent's scores, its bar re-cut by `calibrate` on the parent's PRACTICE negatives at the
  probe's target FPR (`threshold=None` when the target is unaffordable: reported, never `inf`). The negatives are
  `practice_bar_indices`' — the VALIDATION negatives that were not truncated, the scorer's own practice basis (R2
  review fix OR2-044a-L1, 2026-11-17: it used every practice negative, training rows and truncated rows included,
  against G5 GR-6 and the scorer);
* `affine_recalibration` — `a·s + c` of the parent's score from a 1-D logistic regression on practice; refused
  `affine_not_increasing` when `a ≤ 0` (a decreasing map is not a recalibration); its bar is `a·s + c ≥ 0`;
* `mlp_refit` (071, MLP bundles only) — the parent's own MLP trainer with its seed and declaration on the same rows
  as the LR refit. For a NON-LINEAR parent the LDA and DoM directions are rescaled to the LR refit's ‖w‖ (else 1),
  recorded in `fit` as `reference_norm`; the parent has no `weight` whose length they could take.
* `barrier_refit` (071 barrier half, barrier bundles only) — 070's barrier trainer with the parent's seed, declaration
  and chosen (ε, λ) on the same rows. A barrier bundle fits exactly `barrier_refit`, `diff_of_means` and
  `threshold_recut` (miForge 034-B `KIND_SPECS["barrier_probe"].baselines`); the scorer cuts the last two at the
  candidate's structural operating point (`barrier_wsp.matched_bar`), so their stored practice bars are never served.

⚠ THE THREE REFITS SEE EVERY PRACTICE ROW THE EDITOR MAY USE (operator decision, 2026-11-27 about 22:10 ET, locked;
record `0xcc/reviews/wsp_baselines_supplement_2026-11-27.md`). Fitted on practice-train alone, `logistic_regression`
re-ran the parent's own trainer on the parent's own rows with the parent's seed and came out the parent bit for bit
(the phase-2 verdicts: the same `scores_sha256` and bar on every set), so "must beat the LR refit" added nothing to
"must beat the parent". miForge's editor also reads the bundle's practice supplement (FU-7a C2), so LR, LDA and DoM fit
on practice-train AND every supplement row (`Practice.fit_rows`). The supplement is TRAIN-ONLY: practice-validation
stays exactly the parent's validation rows, because it is the early-stopping basis of the LR refit and the bar basis
of a practice-basis probe (`practice_bar_indices`), and a negatives-only supplement there would move both away from
the parent's. The two operating-point kinds (`threshold_recut`, `affine_recalibration`) take the parent's scores on
the practice rows and never the supplement.

**No held-out row reaches any fit** (6.5): every fit takes a `Practice` value, which holds only practice rows and the
practice supplement (checked against every held-out set by the bundle, `heldout_overlaps_practice`), and nothing here
reads a held-out capture.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

from ..ml.probe_monitor_model import ProbeHead


class BaselineRefused(ValueError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


@dataclass(frozen=True)
class Practice:
    """The practice partition of a bundle, as the run's token file holds it (FTDD §4.5): per-row (t, d) activation
    blocks, labels, and the validation mask. Nothing else is ever passed to a fit."""

    rows: Sequence[np.ndarray]
    labels: Sequence[int]
    validation_mask: Sequence[bool]
    #: G5: 1 = the row was cut at `max_length`. Empty = none recorded (no row is treated as truncated).
    truncated_mask: Sequence[bool] = ()
    #: The bundle's practice supplement (FU-7a C2): every supplement's rows in `practice.supplements` order, and their
    #: labels. TRAIN-ONLY (module docstring): `split` never returns them; `fit_rows` adds them to practice-train.
    supplement_rows: Sequence[np.ndarray] = ()
    supplement_labels: Sequence[int] = ()
    #: 071 barrier half: each row's concept index (the barrier run's concept order, `barrier_concepts.row_concepts`;
    #: -1 none) for a barrier parent whose run names a concept column, and the supplement rows' the same way. Empty =
    #: not recorded (a joint barrier, or any other kind).
    concepts: Sequence[int] = ()
    supplement_concepts: Sequence[int] = ()

    def __post_init__(self) -> None:
        if not (len(self.rows) == len(self.labels) == len(self.validation_mask)):
            raise ValueError("practice rows, labels and validation mask must align")
        if len(self.truncated_mask) not in (0, len(self.rows)):
            raise ValueError("the practice truncation mask must align with the rows")
        if len(self.supplement_rows) != len(self.supplement_labels):
            raise ValueError("the supplement rows and labels must align")
        if len(self.concepts) not in (0, len(self.rows)):
            raise ValueError("the practice concepts must align with the rows")
        if len(self.concepts) and len(self.supplement_concepts) != len(self.supplement_rows):
            raise ValueError("the supplement concepts must align with the supplement rows")

    def split(self, validation: bool) -> tuple[list, list]:
        idx = [i for i, v in enumerate(self.validation_mask) if bool(v) == validation]
        return [self.rows[i] for i in idx], [int(self.labels[i]) for i in idx]

    def fit_rows(self) -> tuple[List[np.ndarray], List[int]]:
        """What a refit (LR, LDA, DoM) fits on: practice-train, then every supplement row (operator decision
        2026-11-27)."""
        rows, labels = self.split(validation=False)
        return rows + list(self.supplement_rows), labels + [int(y) for y in self.supplement_labels]

    def split_concepts(self, validation: bool) -> Optional[List[int]]:
        """`split`'s rows' concept indices, in its order; None when none were recorded."""
        if not len(self.concepts):
            return None
        return [int(self.concepts[i]) for i, v in enumerate(self.validation_mask) if bool(v) == validation]

    def fit_concepts(self) -> Optional[List[int]]:
        """`fit_rows`' concept indices, in its order; None when none were recorded."""
        train = self.split_concepts(validation=False)
        return None if train is None else train + [int(c) for c in self.supplement_concepts]


@dataclass(frozen=True)
class Fitted:
    """A fitted baseline: a head (weights, for LR/LDA/DoM), a bar (operating-point kinds) or a transform (affine)."""

    kind: str
    head: Optional[ProbeHead] = None
    bar: Optional[Dict[str, Any]] = None
    transform: Optional[Dict[str, float]] = None
    fit: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BaselineSpec:
    kind: str
    #: Every kind fits on practice rows only (6.5).
    uses_rows: str
    #: True for kinds whose head is stored as `baselines/<kind>.safetensors`.
    stores_weights: bool
    fit: Callable[..., Fitted]
    #: ENH-019 071 (FR-071.6): the bundle kinds this baseline is fitted for. Read from the scoring schema's pure-data
    #: table (`schemas.wsp_scoring.BASELINE_APPLIES_TO`), and the registry is asserted equal to it at import.
    applies_to: frozenset = frozenset()


def practice_bar_indices(labels: Sequence[int], validation_mask: Sequence[bool],
                         truncated_mask: Sequence[bool] = ()) -> np.ndarray:
    """THE practice rows a bar is cut on (one rule for the scorer's practice basis, the import's derived bar and the
    operating-point baselines): the VALIDATION negatives that were not truncated — the rows a `validation_negatives`
    probe's bar was cut from, less the rows G5 (GR-6) says never place a bar."""
    labels = np.asarray(labels)
    validation = np.asarray(validation_mask).astype(bool)
    truncated = (np.asarray(truncated_mask).astype(bool) if len(truncated_mask)
                 else np.zeros(len(labels), dtype=bool))
    return np.flatnonzero(validation & ~truncated & (labels == 0))


def _pooled(parent: Any, rows: Sequence[np.ndarray]) -> np.ndarray:
    """Mean-pooled standardised rows, (n, d), float64, by the parent's own statistics. Any parent carrying `mean`/`std`
    (linear or not, 071 FTDD §5.3): THE one standardisation, `standardise_with` (069 FR-069.5)."""
    from ..ml.probe_monitor_model import standardise_with

    out = []
    for block in rows:
        z = standardise_with(torch.as_tensor(np.asarray(block), dtype=torch.float32), parent.mean, parent.std,
                             float(parent.eps))
        out.append(z.mean(dim=0).double().numpy())
    return np.stack(out) if out else np.zeros((0, int(parent.mean.shape[0])))


def _rescaled(parent: Any, w: np.ndarray, reference_norm: Optional[float] = None) -> ProbeHead:
    """A linear head along `w` on the parent's standardisation. Its length: the linear parent's ‖weight‖ (044); for a
    non-linear parent (no `weight`, 071 FTDD §5.3) `reference_norm` (the `logistic_regression` refit's ‖w‖ when it was
    fitted), else unit norm. Bars are cut per head by the scorer, so the length moves no metric."""
    norm = float(np.linalg.norm(w))
    if not np.isfinite(norm) or norm == 0.0:
        raise BaselineRefused("baseline_degenerate", "the fitted direction is zero or not finite")
    weight = getattr(parent, "weight", None)
    if weight is not None:
        target, dtype = float(torch.linalg.vector_norm(weight.double())), weight.dtype
    else:
        target, dtype = float(reference_norm if reference_norm else 1.0), parent.mean.dtype
    scaled = torch.as_tensor(w * (target / norm), dtype=dtype)
    return ProbeHead(weight=scaled, bias=parent.bias if weight is not None else 0.0, mean=parent.mean,
                     std=parent.std, attention_query=getattr(parent, "attention_query", None), layer=parent.layer,
                     eps=parent.eps)


def reference_norm_of(parent: Any, reference_norm: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The length `_rescaled` gives a NON-LINEAR parent's linear baselines (071 FTDD §5.3), as recorded in their `fit`:
    the `logistic_regression` refit's ‖w‖ when it was fitted (the caller passes it), else 1. None for a linear parent,
    whose own ‖weight‖ is used (044, unchanged)."""
    if getattr(parent, "weight", None) is not None:
        return None
    if reference_norm is not None and np.isfinite(reference_norm) and reference_norm > 0.0:
        return {"reference_norm": float(reference_norm), "reference_norm_source": "logistic_regression"}
    return {"reference_norm": 1.0, "reference_norm_source": "unit"}


def fit_diff_of_means(parent: Any, practice: Practice, *, reference_norm: Optional[float] = None,
                      **_: Any) -> Fitted:
    rows, labels = practice.fit_rows()
    pooled, y = _pooled(parent, rows), np.asarray(labels)
    if not (y == 1).any() or not (y == 0).any():
        raise BaselineRefused("baseline_one_class", "practice-train holds one class")
    w = pooled[y == 1].mean(axis=0) - pooled[y == 0].mean(axis=0)
    fit = {"rows": int(len(y)), "supplement_rows": len(practice.supplement_rows)}
    scale = reference_norm_of(parent, reference_norm)
    fit.update(scale or {})
    return Fitted("diff_of_means", head=_rescaled(parent, w, (scale or {}).get("reference_norm")), fit=fit)


def fit_lda(parent: Any, practice: Practice, *, reference_norm: Optional[float] = None, **_: Any) -> Fitted:
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    rows, labels = practice.fit_rows()
    pooled, y = _pooled(parent, rows), np.asarray(labels)
    if not (y == 1).any() or not (y == 0).any():
        raise BaselineRefused("baseline_one_class", "practice-train holds one class")
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(pooled, y)
    fit = {"rows": int(len(y)), "supplement_rows": len(practice.supplement_rows), "solver": "lsqr",
           "shrinkage": "auto"}
    scale = reference_norm_of(parent, reference_norm)
    fit.update(scale or {})
    return Fitted("lda", head=_rescaled(parent, np.asarray(lda.coef_[0], dtype=np.float64),
                                        (scale or {}).get("reference_norm")), fit=fit)


def fit_logistic_regression(parent: ProbeHead, practice: Practice, *, rule: str, rule_params: Dict[str, Any],
                            seed: int = 1337, train_config: Optional[Dict[str, Any]] = None,
                            on_epoch: Optional[Callable[[int, int], None]] = None, **_: Any) -> Fitted:
    """The run's own trainer on CPU: practice-train and the supplement to fit, practice-validation to stop early."""
    from .probe_monitor_trainer import train_rule

    train_rows, train_labels = practice.fit_rows()
    val_rows, val_labels = practice.split(validation=True)
    config = {k: v for k, v in (train_config or {}).items()
              if k in ("tau", "window", "epochs", "patience", "lr", "weight_decay", "batch_bytes")}
    config.update({k: rule_params[k] for k in ("tau", "window") if k in rule_params})
    trained = train_rule(rule, train_rows, train_labels, val_rows, val_labels, seed=seed,
                         device=torch.device("cpu"), on_epoch=on_epoch, **config)
    head = ProbeHead(weight=trained.weight.detach().cpu(), bias=float(trained.bias), mean=trained.mean.detach().cpu(),
                     std=trained.std.detach().cpu(),
                     attention_query=None if trained.attention_query is None else trained.attention_query.cpu(),
                     layer=parent.layer, eps=parent.eps)
    return Fitted("logistic_regression", head=head,
                  fit={"rows": len(train_labels), "supplement_rows": len(practice.supplement_rows),
                       "validation_rows": len(val_labels), "seed": seed,
                       "epochs": trained.epochs_run, "best_epoch": trained.best_epoch,
                       "practice_validation_auroc": trained.val_auroc})


def fit_threshold_recut(parent: ProbeHead, practice: Practice, *, parent_scores: Sequence[float], target_fpr: float,
                        **_: Any) -> Fitted:
    """The parent's bar re-cut on its PRACTICE negatives; scores unchanged, so AUROC is unchanged."""
    from .probe_monitor_trainer import calibrate

    labels = np.asarray(practice.labels)
    if len(parent_scores) != len(labels):
        raise ValueError("parent_scores must align with the practice rows")
    rows = practice_bar_indices(labels, practice.validation_mask, practice.truncated_mask)
    if not len(rows):
        raise BaselineRefused("baseline_no_negatives", "no untruncated practice validation negative to cut a bar on")
    negatives = [float(parent_scores[i]) for i in rows]
    cal = calibrate(negatives, target_fpr=target_fpr, source="wsp_practice")
    bar = {"threshold": cal.threshold, "source": "practice", "n_negatives": cal.n_negatives,
           "realised_fpr": cal.realised_fpr, "target_fpr": cal.target_fpr}
    return Fitted("threshold_recut", bar=bar, fit={"rows": int(len(labels)), "bar_rows": int(len(rows))})


def fit_affine(parent: ProbeHead, practice: Practice, *, parent_scores: Sequence[float], target_fpr: float,
               **_: Any) -> Fitted:
    """`a·s + c` from a 1-D logistic regression on the parent's practice scores; bar `a·s + c ≥ 0`."""
    from sklearn.linear_model import LogisticRegression

    s = np.asarray(parent_scores, dtype=np.float64).reshape(-1, 1)
    y = np.asarray(practice.labels)
    if len(s) != len(y):
        raise ValueError("parent_scores must align with the practice rows")
    model = LogisticRegression(C=1e6).fit(s, y)
    a, c = float(model.coef_[0][0]), float(model.intercept_[0])
    if not a > 0.0:
        raise BaselineRefused("affine_not_increasing",
                              f"the fitted map has slope {a}; a decreasing map is not a recalibration")
    transform = {"a": a, "c": c}
    # The realised rate on the rows every practice bar is measured on (OR2-044a-L1), from the scores exactly as the
    # scorer serves them (`scores_for`, float32; OR2-044a-L4: one copy of the map).
    rows = practice_bar_indices(y, practice.validation_mask, practice.truncated_mask)
    mapped = scores_for("affine_recalibration", transform, np.asarray(parent_scores)[rows])
    bar = {"threshold": 0.0, "source": "practice_logit_zero", "n_negatives": int(len(rows)),
           "realised_fpr": float((mapped >= np.float32(0.0)).sum() / max(int(len(rows)), 1)),
           "target_fpr": float(target_fpr)}
    return Fitted("affine_recalibration", transform=transform, bar=bar, fit={"rows": int(len(y))})


def fit_mlp_refit(parent: Any, practice: Practice, *, rule: str, rule_params: Dict[str, Any], seed: int = 1337,
                  architecture_params: Optional[Dict[str, Any]] = None,
                  on_epoch: Optional[Callable[[int, int], None]] = None, **_: Any) -> Fitted:
    """ENH-019 071 (FR-071.6, FTDD §5.3): the parent's OWN trainer (069's `train_mlp`), on CPU, on practice-train and the
    supplement (`fit_rows`), early-stopped on practice-validation, with the parent's seed and its full declaration
    (`architecture_params`: the run's, training fields included, so a refit on the parent's own rows is the parent).
    An MLP candidate must beat "retrain the same MLP on the same rows" (miForge 034 FR-034.15)."""
    from ..ml.probe_architectures import head_from_tensors
    from .probe_monitor_trainer import train_mlp

    if getattr(parent, "type", None) != "mlp":
        # Refused, never an AttributeError: `applies_to` keeps this kind off other bundles, and a direct call says why.
        raise BaselineRefused("baseline_not_applicable",
                              f"mlp_refit refits an MLP parent; this parent is {getattr(parent, 'type', 'linear')}")
    params = {k: v for k, v in dict(architecture_params or parent.params_dict()).items() if k != "parameter_count"}
    train_rows, train_labels = practice.fit_rows()
    val_rows, val_labels = practice.split(validation=True)
    kwargs = {"window": int(rule_params["window"])} if rule_params.get("window") is not None else {}
    trained = train_mlp(rule, train_rows, train_labels, val_rows, val_labels, params=params, seed=seed,
                        device=torch.device("cpu"), on_epoch=on_epoch, **kwargs)
    tensors = {name: tensor.detach().cpu() for name, tensor in trained.tensors.items()}
    head = head_from_tensors("mlp", trained.params, tensors, parent.layer)
    return Fitted("mlp_refit", head=head,
                  fit={"rows": len(train_labels), "supplement_rows": len(practice.supplement_rows),
                       "validation_rows": len(val_labels), "seed": seed, "architecture": "mlp",
                       "architecture_params": dict(trained.params), "epochs": trained.epochs_run,
                       "best_epoch": trained.best_epoch, "practice_validation_auroc": trained.val_auroc})


def fit_barrier_refit(parent: Any, practice: Practice, *, rule: str, rule_params: Dict[str, Any], seed: int = 1337,
                      architecture_params: Optional[Dict[str, Any]] = None,
                      on_epoch: Optional[Callable[[int, int], None]] = None, **_: Any) -> Fitted:
    """ENH-019 071 barrier half (FR-071.18, FTDD §5.3): 070's OWN trainer (`train_barrier`), on CPU, on practice-train
    and the supplement (`fit_rows`), early-stopped on practice-validation, with the parent's seed, its declaration
    (`architecture_params`, the run's) and its CHOSEN (ε, λ) as a one-point grid: no sweep, so the refit answers "would
    retraining at the same setting have done as well?" (miForge 034 `KIND_SPECS["barrier_probe"].baselines`). A parent
    trained `independent` with K > 1 needs each row's concept (`Practice.concepts`); a trainer refusal is
    `baseline_fit_failed`."""
    from ..ml.probe_architectures import head_from_tensors
    from .probe_monitor_trainer import train_barrier

    params = {k: v for k, v in dict(architecture_params or parent.params_dict()).items() if k != "parameter_count"}
    eps = getattr(parent, "eps_margin", None)
    lam = getattr(parent, "lambda_unsafe", None)
    eps = params.get("eps_margin") if eps is None else eps
    lam = params.get("lambda_unsafe") if lam is None else lam
    if eps is None or lam is None:
        raise BaselineRefused("baseline_fit_failed", "the parent barrier records no chosen (eps_margin, "
                                                     "lambda_unsafe): there is no setting to refit at")
    params.update(eps_grid=[float(eps)], lambda_grid=[float(lam)], eps_margin=None, lambda_unsafe=None)
    train_rows, train_labels = practice.fit_rows()
    val_rows, val_labels = practice.split(validation=True)
    try:
        trained = train_barrier(rule, train_rows, train_labels, val_rows, val_labels, params=params,
                                train_concepts=practice.fit_concepts(), val_concepts=practice.split_concepts(True),
                                seed=seed, device=torch.device("cpu"), on_epoch=on_epoch)
    except ValueError as exc:
        raise BaselineRefused("baseline_fit_failed", f"the barrier trainer refused the practice rows: {exc}") from None
    tensors = {name: tensor.detach().cpu() for name, tensor in trained.tensors.items()}
    head = head_from_tensors("barrier_mlp", trained.params, tensors, parent.layer)
    return Fitted("barrier_refit", head=head,
                  fit={"rows": len(train_labels), "supplement_rows": len(practice.supplement_rows),
                       "validation_rows": len(val_labels), "seed": seed, "architecture": "barrier_mlp",
                       "architecture_params": dict(trained.params), "eps_margin": float(eps),
                       "lambda_unsafe": float(lam), "concepts_recorded": bool(len(practice.concepts)),
                       "epochs": trained.epochs_run, "best_epoch": trained.best_epoch,
                       "practice_validation_auroc": trained.val_auroc})


def _spec(kind: str, stores_weights: bool, fit: Callable[..., Fitted]) -> BaselineSpec:
    from ..schemas.wsp_scoring import BASELINE_APPLIES_TO

    return BaselineSpec(kind, "practice", stores_weights, fit, frozenset(BASELINE_APPLIES_TO.get(kind, ())))


#: The registry every test derives from (6.1). Order is the order the bundle lists them in.
BASELINE_KINDS: Dict[str, BaselineSpec] = {
    "logistic_regression": _spec("logistic_regression", True, fit_logistic_regression),
    "lda": _spec("lda", True, fit_lda),
    "diff_of_means": _spec("diff_of_means", True, fit_diff_of_means),
    "threshold_recut": _spec("threshold_recut", False, fit_threshold_recut),
    "affine_recalibration": _spec("affine_recalibration", False, fit_affine),
    "mlp_refit": _spec("mlp_refit", True, fit_mlp_refit),
    "barrier_refit": _spec("barrier_refit", True, fit_barrier_refit),
}


def registry_disagreements(registry: Dict[str, BaselineSpec], table: Dict[str, Sequence[str]]) -> List[str]:
    """Where the fitting registry and the scoring schema's `BASELINE_APPLIES_TO` differ (kinds, or a kind's bundle
    kinds). Empty when they agree; checked at import, so a kind fitted but unknown to the contract (or the reverse)
    cannot load."""
    out = [f"{kind}: in the registry, not in BASELINE_APPLIES_TO" for kind in registry if kind not in table]
    out += [f"{kind}: in BASELINE_APPLIES_TO, not in the registry" for kind in table if kind not in registry]
    out += [f"{kind}: applies to {sorted(registry[kind].applies_to)}, the table says {sorted(table[kind])}"
            for kind in registry if kind in table and set(registry[kind].applies_to) != set(table[kind])]
    return out


def kinds_for(bundle_kind: str) -> List[str]:
    """The registry's kinds fitted for a bundle of `bundle_kind`, in registry order."""
    return [kind for kind, spec in BASELINE_KINDS.items() if bundle_kind in spec.applies_to]


def _check_registry() -> None:
    from ..schemas.wsp_scoring import BASELINE_APPLIES_TO

    disagreements = registry_disagreements(BASELINE_KINDS, BASELINE_APPLIES_TO)
    if disagreements:
        raise AssertionError(f"wsp_baselines.BASELINE_KINDS and schemas.wsp_scoring.BASELINE_APPLIES_TO disagree: "
                             f"{disagreements}")


_check_registry()


def scores_for(kind: str, transform: Optional[Dict[str, float]], parent_scores: Sequence[float]) -> np.ndarray:
    """The operating-point kinds' float32 scores from the parent's: the parent's own (`threshold_recut`) or
    `a·s + c` computed in float64 and cast once (`affine_recalibration`). THE one place the affine map is applied: the
    scorer (`wsp_score.score`) and the fit's realised rate both call it (R2 review fix OR2-044a-L4)."""
    parent = np.asarray(parent_scores)
    if kind == "threshold_recut":
        return parent.astype(np.float32, copy=True)
    if kind == "affine_recalibration":
        a, c = float(transform["a"]), float(transform["c"])
        return (a * parent.astype(np.float64) + c).astype(np.float32)
    raise ValueError(f"{kind} is scored through its head, not from the parent's scores")
