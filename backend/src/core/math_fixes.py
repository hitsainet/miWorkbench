"""The ENH-018 fix registry (feature 057, FR-057.39, FTDD section 3).

Each fix names the findings it closes, the artifact kinds its producers stamp, the label an unstamped artifact
carries ("computed before ENH-018 fix 057.<name>"), the applicability rule of the re-run list, and the re-run tool.
Producers call ``services.math_fix_stamps.stamp`` with these ids; nothing is recomputed (E1).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class Rerun:
    """Where an operator re-runs an affected artifact: the interface action and the MCP tool (None = label only)."""

    interface: Optional[str]
    tools: tuple[str, ...]


@dataclass(frozen=True)
class MathFix:
    id: str
    findings: tuple[str, ...]
    kinds: tuple[str, ...]
    applies_to: str
    rerun: Rerun

    @property
    def label(self) -> str:
        return f"computed before ENH-018 fix {self.id}"


#: Every artifact kind a producer may stamp. A stamp of any other kind is refused.
ARTIFACT_KINDS: tuple[str, ...] = (
    "training", "activation_extraction", "feature_extraction", "circuit_capture", "circuit_run", "probe_run",
    "steering_experiment", "circuit_faithfulness", "attribution_pass", "circuit_edge", "cluster_profile",
    "steering_sample_set", "circuit", "jlens_publication", "jlens_handoff", "jlens_gate", "jlens_intervention",
    "watchlist_calibration",
)

_FIXES: tuple[MathFix, ...] = (
    MathFix("057.l1_default", ("M2b", "N1"), ("training",),
            "standard_anthropic with l1_alpha equal to 5.0",
            Rerun("Training page \"Train again\"", ("manage_sae_training",))),
    MathFix("057.topk_loss", ("M3a", "M3b", "M3c", "M3d", "M3e"), ("training",),
            "TopK or BatchTopK. Label only: loss curves are not comparable across hooks; the SAE is usable",
            Rerun(None, ())),
    MathFix("057.topk_encode", ("N2", "N3"),
            ("activation_extraction", "feature_extraction", "circuit_capture", "circuit_run", "probe_run",
             "steering_experiment"),
            "built on a native TopK SAE",
            Rerun("Extractions \"Run again\"", ("manage_feature_extraction", "start_circuit_capture",
                                                 "start_probe_training_run", "steer_compare"))),
    MathFix("057.faithfulness", ("M8a", "M8b", "N4"), ("circuit_faithfulness", "circuit_run"),
            "any", Rerun("Circuit page \"Faithfulness\"", ("run_circuit_faithfulness",))),
    MathFix("057.suppression_scale", ("N5", "N6"), ("circuit_run", "attribution_pass", "circuit_faithfulness"),
            "SAE normalize_activations not none, or baseline = corpus_mean",
            Rerun(None, ("validate_circuit_edges", "reproduce_validation", "run_attribution_pass"))),
    MathFix("057.rung2", ("T1", "N7"), ("circuit_run", "circuit_edge"),
            "any", Rerun(None, ("validate_circuit_edges",))),
    MathFix("057.steering_sign", ("N-4",), ("cluster_profile", "steering_sample_set", "circuit"),
            "a member with strength < 0 and sign = -1",
            Rerun("Profile editor \"Save\"; circuit editor \"Save\"",
                  ("manage_cluster_profile", "record_steering_samples", "update_circuit"))),
    MathFix("057.steering_range", ("F-09",), ("cluster_profile", "circuit"),
            "effective strength above 300", Rerun("Profile or circuit editor", ("manage_cluster_profile",
                                                                                "update_circuit"))),
    MathFix("057.cluster_alloc", ("T2", "N8"), ("cluster_profile",),
            "budget flagged default_budget with B = 10.0", Rerun(None, ("compute_cluster_allocation",))),
    MathFix("057.jlens_document", ("N9", "M12a"), ("jlens_publication", "jlens_handoff"),
            "target_layer was not in the source config",
            Rerun(None, ("publish_jlens_artifact", "export_jlens_handoff"))),
    MathFix("057.jlens_gate", ("T3",), ("jlens_gate",), "any",
            Rerun(None, ("start_jlens_pass_at_k", "record_jlens_gate"))),
    MathFix("057.jlens_control", ("T5",), ("jlens_intervention",), "any", Rerun(None, ("run_jlens_intervention",))),
    MathFix("057.watchlist_family", ("T6",), ("watchlist_calibration",),
            "any (label: family rate not reported)", Rerun(None, ("calibrate_jlens_watchlist",))),
    MathFix("057.probe_groups", ("X38",), ("probe_run",), "any (split audit not run; row interval)",
            Rerun(None, ("start_probe_training_run",))),
    MathFix("057.template_hash", ("BR-108",), ("probe_run",),
            "the model has a processor template that differs from the tokenizer's",
            Rerun(None, ("start_probe_training_run",))),
    MathFix("057.sensing_missing_max", ("M4b",), ("circuit_capture",),
            "epsilon > 0 (older manifests do not record which features had no probe maximum)",
            Rerun(None, ("start_circuit_capture",))),
)

FIXES: Mapping[str, MathFix] = {f.id: f for f in _FIXES}

assert len(FIXES) == len(_FIXES), "duplicate fix id"
assert all(k in ARTIFACT_KINDS for f in _FIXES for k in f.kinds), "a fix names an unknown artifact kind"
