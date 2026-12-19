"""Gate thresholds by reference, with their sources (feature 057 FR-057.40; 058 FTID section 6 shape; IC-6).

Every entry names the module and attribute that hold the live value; ``value(entry)`` reads it at call time, so this
file never holds a copy of a number. ``attribute`` may be a dotted path through module-level mappings
(``FRAMEWORK_DEFAULTS.topk.default_top_k``).

Feature 057 creates this register with the FPRD section 10 constants that exist in code today. Phase B added the λ
advice and warning bars and the dead window (``aux_k`` is a rule, not a constant). Constants that later
057 phases introduce (edge ``min_prompts`` and α, the steering
bound, the non-unit decoder flag, faithfulness ``n_prompts``, the golden tolerances) are added by the phase that
names them as attributes. 058 adds ``GATE_MODULES`` scanning, the route, the tool and the table.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal, Mapping, Optional

SourceKind = Literal["paper", "operator_decision", "to_be_measured"]
SOURCE_KINDS: tuple[str, ...] = ("paper", "operator_decision", "to_be_measured")


@dataclass(frozen=True)
class Threshold:
    name: str
    module: str
    attribute: str
    gate: str
    source_kind: SourceKind
    source_ref: str
    evidence_ref: Optional[str] = None

    @property
    def source(self) -> dict:
        return {"kind": self.source_kind, "ref": self.source_ref, "evidence": self.evidence_ref}


def value(entry: Threshold) -> Any:
    """The live value: import the module and walk the attribute path (attributes, then mapping keys)."""
    obj: Any = importlib.import_module(entry.module)
    for part in entry.attribute.split("."):
        obj = obj[part] if isinstance(obj, Mapping) else getattr(obj, part)
    return obj


_RUNG2 = "rung2-null-simulation"
_CLUSTER = "cluster-law-refit"
_ALLOC = "src.services.cluster_allocation_service"
_RUNG = "src.services.probe_monitor_rung"
_EDGES = "src.services.circuit_intervention_service"
_CAPTURE = "src.services.circuit_capture_service"
_NAMES = "src.core.math_names"
_BRD = "BRD-ENH-018 "
_Q_OP_23 = "approved by name by the operator (Q-OP-23, operator, 2026-12-16)"

THRESHOLDS: tuple[Threshold, ...] = (
    # 057 FR-057.1 (phase B): the default is ANTHROPIC_NUMERATOR / d_model, so the register holds the numerator.
    Threshold("standard_anthropic_l1_default", "src.core.l1_advice", "ANTHROPIC_NUMERATOR",
              "default sparsity weight (standard_anthropic), over d_model",
              "operator_decision", _BRD + "E9", "to_be_measured: l1-sweep-standard-anthropic"),
    Threshold("edge_null_percentile", "src.services.circuit_validation_math", "DEFAULT_NULL_PERCENTILE",
              "rung-2 effect gate", "to_be_measured", _RUNG2),
    Threshold("edge_null_samples", _EDGES, "DEFAULT_NULL_SAMPLES", "rung-2 null size", "to_be_measured", _RUNG2),
    Threshold("edge_k", _EDGES, "DEFAULT_K", "rung-2 edges per run", "to_be_measured", _RUNG2),
    Threshold("edge_window", _EDGES, "WINDOW", "rung-2 token window", "to_be_measured", _RUNG2),
    Threshold("cluster_law_a", _ALLOC, "DEFAULT_CONSTANTS.a", "cluster budget intercept", "to_be_measured", _CLUSTER),
    Threshold("cluster_law_b", _ALLOC, "DEFAULT_CONSTANTS.b", "cluster budget slope", "to_be_measured", _CLUSTER),
    Threshold("cluster_law_m", _ALLOC, "DEFAULT_CONSTANTS.m", "cluster budget floor", "to_be_measured", _CLUSTER),
    Threshold("cluster_law_M", _ALLOC, "DEFAULT_CONSTANTS.M", "cluster budget ceiling", "to_be_measured", _CLUSTER),
    Threshold("cluster_law_gamma", _ALLOC, "DEFAULT_CONSTANTS.gamma", "cluster gain exponent", "to_be_measured",
              _CLUSTER),
    Threshold("cluster_cohesion_gate", _ALLOC, "DEFAULT_CONSTANTS.cohesion_gate", "solo baselines below cohesion",
              "to_be_measured", _CLUSTER),
    Threshold("cluster_g_floor", _ALLOC, "G_FLOOR", "cluster gain floor", "to_be_measured", _CLUSTER),
    Threshold("probe_rung1_chance", _RUNG, "CHANCE", "probe rung 1 (CI_low(AUROC) above)", "to_be_measured",
              "probe-rung1-recall-floor"),
    Threshold("probe_everyday_fpr_factor", _RUNG, "DEFAULT_EVERYDAY_FPR_FACTOR", "probe rung 2 everyday false alarms",
              "to_be_measured", "probe-rung2-binomial-bound"),
    Threshold("probe_everyday_min_rows", _RUNG, "DEFAULT_EVERYDAY_MIN_ROWS", "probe rung 2 everyday rows",
              "to_be_measured", "probe-rung2-binomial-bound"),
    Threshold("probe_nonsense_fpr_factor", _RUNG, "DEFAULT_NONSENSE_FPR_FACTOR", "probe rung 2 nonsense false alarms",
              "to_be_measured", "probe-rung2-binomial-bound"),
    Threshold("probe_nonsense_min_rows", _RUNG, "DEFAULT_NONSENSE_MIN_ROWS", "probe rung 2 nonsense rows",
              "to_be_measured", "probe-rung2-binomial-bound"),
    Threshold("probe_rung2_min_recall", _RUNG, "DEFAULT_RUNG2_MIN_RECALL", "probe rung 2 catch rate",
              "to_be_measured", "probe-rung2-min-recall"),
    Threshold("capture_epsilon", _CAPTURE, "DEFAULT_EPSILON", "capture/sensing ε", "to_be_measured",
              "sensing-floor-study", "owned by miServer 049"),
    Threshold("capture_floor", _CAPTURE, "DEFAULT_THETA_FLOOR", "capture/sensing floor", "to_be_measured",
              "sensing-floor-study", "owned by miServer 049"),
    Threshold("paired_resamples", _NAMES, "PAIRED_RESAMPLES", "paired interval resamples", "operator_decision",
              _BRD + "E10"),
    Threshold("paired_alpha", _NAMES, "PAIRED_ALPHA", "paired interval α", "operator_decision", _BRD + "E10"),
    Threshold("paired_seed", _NAMES, "PAIRED_SEED", "paired interval seed", "operator_decision", _BRD + "E10"),
    Threshold("control_seeds", _NAMES, "CONTROL_SEEDS", "random-control seeds (at least two)", "paper",
              "arXiv 2612.08118"),
    # 057 phase B (FR-057.1, .4): λ advice and its warning bars, the AuxK dead window.
    Threshold("l1_saelens_base_alpha", "src.core.l1_advice", "SAELENS_BASE_ALPHA",
              "default sparsity weight (standard_saelens, skip, transcoder) at 16,384 latents", "paper",
              "SAELens baseline", "to_be_measured: l1-sweep-standard-saelens (findings N1)"),
    Threshold("l1_warn_below_factor", "src.core.l1_advice", "WARN_BELOW_FACTOR", "λ advice: warn below",
              "operator_decision", "057 FPRD FR-057.1"),
    Threshold("l1_warn_above_factor", "src.core.l1_advice", "WARN_ABOVE_FACTOR", "λ advice: warn above",
              "operator_decision", "057 FPRD FR-057.1"),
    Threshold("topk_dead_window_tokens", "src.ml.sparse_autoencoder", "DEFAULT_DEAD_WINDOW_TOKENS",
              "AuxK dead latent: silent for this many input vectors", "paper", "arXiv 2406.04093"),
    # 057 FR-057.15 (parent 7.0): the rung-2 prompt minimum and family alpha.
    Threshold("edge_min_prompts", "src.services.circuit_validation_math", "DEFAULT_MIN_PROMPTS",
              "rung-2 prompts per edge (minimum)", "operator_decision", _BRD + "E10"),
    # 057 FTASKS 9.6 (OQ-5 closed): α and Holm carry the operator's by-name approval (BR-004).
    Threshold("edge_alpha", "src.services.circuit_validation_math", "DEFAULT_EDGE_ALPHA",
              "rung-2 Holm family alpha", "operator_decision", _BRD + "E10; " + _Q_OP_23),
    Threshold("edge_correction", "src.services.circuit_validation_math", "CORRECTION",
              "rung-2 family correction (Holm step-down)", "operator_decision", _BRD + "E10; " + _Q_OP_23),
)

# 058 fills these (FTID 058 section 6); empty until its scan lands.
GATE_MODULES: tuple[str, ...] = ()
NOT_A_GATE: dict[str, str] = {}
NOT_GATE_MODULES: dict[str, str] = {}

#: Entries whose live value is a named choice, not a number (057 FTASKS 9.6).
CATEGORICAL: frozenset[str] = frozenset({"edge_correction"})

BY_NAME: Mapping[str, Threshold] = {t.name: t for t in THRESHOLDS}
assert len(BY_NAME) == len(THRESHOLDS), "duplicate threshold name"
