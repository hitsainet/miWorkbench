"""
The workspace band report and the Phase-0 gate (BR-002, BR-003).

TWO PRODUCT RULES LIVE HERE AND BOTH ARE STRUCTURAL RATHER THAN POLICY.

1. BANDS ARE EARNED. `BandReport.boundaries` is `None` unless this model's own
   measured profile supports a split. There is no default, no fallback, and no
   constant anywhere in this module or in the frontend — the published ~L38-92
   figures were measured on one specific model, and BR-002 requires that porting
   them be impossible BY CONSTRUCTION. A `boundaries` field that could fall back
   to a default would be those figures under another name.

2. A NO-GO IS A RESULT. `GateDecision.NO_GO` is a first-class value that stores,
   renders and exports. A gate that can only conclude "yes" is not a gate, and
   the BRD is explicit that a NO-GO produces a publishable negative result
   rather than a blocked project.

NEXT-TOKEN AGREEMENT IS DESCRIBED, NEVER SCORED (BR-004). It appears in the
per-layer profile because the profile describes the model. It appears in no
gate condition, no ranking, and no threshold — the J-lens is deliberately worse
on it than the logit lens through most of the network, so a gate that rewarded
it would fail good models and pass bad ones. Enforced by an AST guard in
`test_jlens_band_report.py`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence

from ..ml.jlens_metrics import LayerProfile, derive_boundaries, paper_depth_pct, paper_subsample

logger = logging.getLogger(__name__)


class GateDecision(str, Enum):
    GO = "go"
    NO_GO = "no_go"
    GO_AT_LARGER_SCALE = "go_at_larger_scale"


@dataclass
class BandReport:
    """One model's measured profile, and the boundaries it does or does not support."""

    model_id: str
    profiles: List[LayerProfile]
    cross_layer_cka: Dict[int, Dict[int, float]] = field(default_factory=dict)
    control_seed: Optional[int] = None
    # None means NO BAND REPORT BOUNDARIES for this model. Consumers draw
    # nothing; they never substitute a default.
    boundaries: Optional[Dict[str, int]] = None
    derivation: str = ""
    #: TWO LABELLED SETS (053 FR-9, D12): `every_layer` (the top-level `boundaries`, kept for older readers) and
    #: `paper_25_point` (the paper's 25 evenly spaced points, depth 0-100), or null with `coincide: true` at 25
    #: layers or fewer. Labels are fixed keys, never positions, so the two cannot be read swapped.
    layer_sets: Dict[str, object] = field(default_factory=dict)

    @property
    def has_bands(self) -> bool:
        return self.boundaries is not None


def build_band_report(
    model_id: str,
    profiles: Sequence[LayerProfile],
    control_seed: int,
    cross_layer_cka: Optional[Dict[int, Dict[int, float]]] = None,
) -> BandReport:
    """Assemble a report and derive this model's own boundaries.

    `control_seed` is required, not defaulted: the excess-FVE and autocorrelation
    figures in the profiles are defined against controls, and a report whose
    controls cannot be reconstructed cannot be checked by anyone else.
    """
    boundaries = derive_boundaries(profiles)
    if boundaries is None:
        derivation = (
            "No boundaries derived: this model's kurtosis profile does not "
            "support a three-way split. Bands are not shown. Boundaries "
            "measured on another model do not transfer."
        )
    else:
        derivation = (
            "Derived from this model's own excess-kurtosis profile: workspace "
            f"begins at the first sustained rise above the layer median "
            f"(L{boundaries['workspace_start']}), motor at the peak "
            f"(L{boundaries['motor_start']})."
        )

    return BandReport(
        model_id=model_id,
        profiles=list(profiles),
        cross_layer_cka=cross_layer_cka or {},
        control_seed=control_seed,
        boundaries=boundaries,
        derivation=derivation,
        layer_sets=layer_sets(profiles, boundaries),
    )


def layer_sets(profiles: Sequence[LayerProfile], every_layer_boundaries: Optional[Dict[str, int]]) -> Dict[str, object]:
    """The report's two labelled layer sets (053 FR-9): boundaries from EVERY analysed layer, and from the paper's
    25-point subsample (each derived by the same rule from this model's own profile; neither is a default)."""
    layers = sorted(p.layer for p in profiles)
    sub = paper_subsample(layers)
    coincide = sub == layers
    paper = None
    if not coincide:
        chosen = set(sub)
        paper = {
            "label": "paper_25_point",
            "layers": sub,
            "depth_pct": paper_depth_pct(len(sub)),
            "boundaries": derive_boundaries([p for p in profiles if p.layer in chosen]),
        }
    return {
        "every_layer": {"label": "every_layer", "layers": layers, "boundaries": every_layer_boundaries},
        "paper_25_point": paper,
        "coincide": coincide,
    }


@dataclass
class GateRecord:
    """The Phase-0 decision, with the evidence that produced it (BR-003)."""

    model_id: str
    decision: GateDecision
    rationale: str
    band_report: BandReport
    replication_report_id: Optional[str] = None

    def is_blocking(self) -> bool:
        """Only NO-GO blocks (ENH-016 D18, operator 2026-12-09; 050 FR-050.1).

        GO-AT-LARGER-SCALE opens use like GO; what keeps it distinct from a
        softened GO is that every result made under it says so (BR-136: the
        gate block's `decision` and `note`). A fold is the one exception and
        needs exactly GO (D48): that is miForge's check, not this method's.

        THE ONE PLACE A DECISION IS READ AS BLOCKING. Enforcement
        (`services/jlens_gate.py`) rebuilds a record and asks this method; a
        test fails if `GateDecision.GO` is compared anywhere else in `src/`.
        """
        return self.decision is GateDecision.NO_GO


def decision_for(claim_set_replicated: bool, larger_scale_indicated: bool) -> GateDecision:
    """The decision two findings produce. One function, so the route's checks before queuing (050 FR-050.4) and the
    record itself cannot disagree about which decision a request makes."""
    if claim_set_replicated:
        return GateDecision.GO
    if larger_scale_indicated:
        return GateDecision.GO_AT_LARGER_SCALE
    return GateDecision.NO_GO


def decide_gate(
    model_id: str,
    band_report: BandReport,
    claim_set_replicated: bool,
    larger_scale_indicated: bool,
    rationale: str,
    replication_report_id: Optional[str] = None,
) -> GateRecord:
    """Record the GO / NO-GO / GO-AT-LARGER-SCALE decision.

    THE INPUTS ARE FINDINGS, NOT SCORES. `claim_set_replicated` is the question
    BR-003 actually asks — whether the full workspace claim set replicates —
    and it is supplied by the analysis rather than thresholded here. There is
    deliberately no numeric criterion in this function: a threshold on any
    single metric would become the definition of the gate, and the one metric
    most likely to be reached for is next-token agreement, which BR-004
    forbids.

    A rationale is mandatory. A recorded decision without its reasoning is not
    a record.
    """
    if not rationale.strip():
        raise ValueError(
            "a gate decision requires a rationale; a decision without its "
            "reasoning cannot be reviewed, and BR-003 requires the decision be "
            "recorded with its evidence"
        )

    decision = decision_for(claim_set_replicated, larger_scale_indicated)

    logger.info(
        "Phase-0 gate for %s: %s (bands=%s)",
        model_id,
        decision.value,
        "derived" if band_report.has_bands else "none",
    )

    return GateRecord(
        model_id=model_id,
        decision=decision,
        rationale=rationale,
        band_report=band_report,
        replication_report_id=replication_report_id,
    )
