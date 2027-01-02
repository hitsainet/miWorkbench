"""
Computing a band report from a live model (BR-002), and persisting the gate.

WHERE THE REPORT LIVES. Beside the artifact, in the mounted registry, as
`band-report.json` — not in a database table. Same reasoning as the artifact
itself (PADR IDL-46): the report describes a specific artifact's geometry, so it
travels WITH the artifact rather than in a table that can outlive or contradict
it. A mounted artifact carries its own provenance.

WHAT MAKES A REPORT HONEST. Two of the seven metrics are defined against null
controls, and the controls are part of the metric rather than a sanity extra:
top-1 autocorrelation is meaningless without a position-shuffled null, and
fraction-of-variance-explained is meaningless without a size-matched
random-direction control. The seed for the latter is recorded, because the
EXCESS is the finding and a control nobody can reconstruct cannot be checked.

WHAT IS NOT HERE. No band constant, no default boundaries, no fallback. When
this model's profile does not support a three-way split the report says so and
the product draws nothing (BR-002). And next-token agreement appears in the
per-layer profile as a DESCRIPTION and in no gate condition — the J-lens is
deliberately worse on that measure, so scoring it would fail good models.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from ..ml.jlens_metrics import (
    excess_fve,
    LayerProfile,
    cross_layer_cka,
    effective_dimensionality,
    excess_kurtosis,
    shuffled_null_autocorrelation,
    top1_autocorrelation,
)
from .jlens_band_report import BandReport, GateDecision, GateRecord, build_band_report

logger = logging.getLogger(__name__)

BAND_REPORT_FILENAME = "band-report.json"
GATE_FILENAME = "gate.json"


# A band report reads every layer at every position of every prompt, so its
# cost is the PRODUCT of three inputs that each look modest alone. Bounded as a
# product for the same reason the readout is: per-field limits do not bound it.
MAX_BAND_REPORT_CELLS = 2_000_000


def compute_band_report(
    readout_service: Any,
    prompts: Sequence[str],
    layers: Sequence[int],
    control_seed: int,
    model_id: str,
    jacobians: Optional[Dict[int, torch.Tensor]] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    on_layer: Optional[Callable[[int, int], None]] = None,
    on_cka_pair: Optional[Callable[[int, int], None]] = None,
) -> BandReport:
    """Measure this model's per-layer profile and derive its own boundaries.

    `control_seed` is a required parameter, not a default: the autocorrelation
    null is drawn from it and a report whose control cannot be reproduced is
    not evidence.

    `jacobians` supplies the LENS DICTIONARY when one exists. Effective
    dimensionality is a property of that dictionary, not of the residual
    stream; for the logit lens the dictionary is the identity, whose effective
    dimensionality is d_model at every layer and says nothing, so it is
    recorded as ABSENT rather than as a number that looks like a measurement.
    """
    if not prompts:
        raise ValueError("a band report needs at least one prompt")

    # top-1 id per (layer, position), accumulated across prompts.
    per_layer_top1: Dict[int, List[int]] = {layer: [] for layer in layers}
    per_layer_residuals: Dict[int, List[torch.Tensor]] = {layer: [] for layer in layers}

    # Kurtosis is measured on the READOUT DISTRIBUTION (BR-002), not on the
    # residual activations. Those are different quantities: the residual's
    # kurtosis describes the activation vector's shape, while the readout's
    # describes how SHARPLY the layer is pointing at particular tokens — which
    # is what "the distribution sharpens where reportable content appears"
    # means and what the boundary derivation keys on.
    per_layer_readout_kurtosis: Dict[int, List[float]] = {l: [] for l in layers}

    total_cells = 0
    for prompt_index, prompt in enumerate(prompts):
        # A HEARTBEAT, not decoration. This loop runs for tens of minutes on a
        # real model, and without a beat inside it the task's last reported
        # state is "profiling" from minute zero — indistinguishable from a task
        # whose worker died. That ambiguity let a job that had been dead for 40
        # minutes keep reading as in-progress.
        if on_progress is not None:
            on_progress(prompt_index, len(prompts))
        input_ids = readout_service.tokenizer(prompt, return_tensors="pt")["input_ids"]
        total_cells += int(input_ids.shape[-1]) * len(layers)
        if total_cells > MAX_BAND_REPORT_CELLS:
            raise ValueError(
                f"band report would read {total_cells} (position, layer) cells, "
                f"over the {MAX_BAND_REPORT_CELLS} bound. Shorten the corpus or "
                "select fewer layers — the cost is the product of prompts, "
                "positions and layers, and none of them is large alone."
            )

        captured = readout_service._capture_residuals(input_ids, layers)  # noqa: SLF001
        for layer in layers:
            residual = captured.by_layer[layer]
            # Kept on the CPU: the band's statistics stack every prompt's residuals.
            per_layer_residuals[layer].append(residual.cpu())
            normed = readout_service._normalize(residual)  # noqa: SLF001
            # ONE COMPUTE DTYPE, same as the readout's own ranking. This is a
            # SECOND implementation of "project through the unembedding", and it
            # carried the bug the first one had already fixed: a real checkpoint
            # keeps a bf16 residual while W_U is cast to fp32 once, and torch
            # raises rather than promoting — "expected m1 and m2 to have the
            # same dtype, but got: c10::BFloat16 != float", on the first real
            # band report ever run.
            logits = normed.to(readout_service.W_U.dtype) @ readout_service.W_U.T
            per_layer_top1[layer].extend(int(i) for i in logits.argmax(dim=-1).cpu().tolist())
            for row in logits:
                per_layer_readout_kurtosis[layer].append(excess_kurtosis(row))

    profiles: List[LayerProfile] = []
    representations: Dict[int, torch.Tensor] = {}
    for layer_index, layer in enumerate(layers):
        # Part C gap 7: this derivation (effective dimensionality and the excess-FVE control per layer) ran for about
        # an hour after the last prompt with no report; it now says which layer it is on.
        if on_layer is not None:
            on_layer(layer_index, len(layers))
        stacked = torch.cat(per_layer_residuals[layer], dim=0)
        representations[layer] = stacked

        top1 = per_layer_top1[layer]
        autocorr = top1_autocorrelation(top1) if len(top1) > 1 else None
        null = (
            shuffled_null_autocorrelation(top1, seed=control_seed)
            if len(top1) > 1
            else None
        )

        readout_kurtosis = per_layer_readout_kurtosis[layer]
        profiles.append(
            LayerProfile(
                layer=layer,
                kurtosis=(
                    sum(readout_kurtosis) / len(readout_kurtosis)
                    if readout_kurtosis
                    else None
                ),
                autocorrelation=autocorr,
                autocorrelation_null=null,
                # ABSENT for the logit lens: the identity's effective
                # dimensionality is d_model at every layer, which is a constant
                # dressed as a measurement.
                effective_dimensionality=(
                    effective_dimensionality(jacobians[layer])
                    if jacobians and layer in jacobians
                    else None
                ),
                # MIS-E2E-088: WIRED. `excess_fve` had no production caller, so
                # the random-direction control that `control_seed` exists to
                # make reproducible never ran — and the field was always None
                # while the schema documented the control as part of the report.
                #
                # Both inputs were already collected here: `stacked` is this
                # layer's residuals and `jacobians[layer]` its directions.
                # Nothing needed plumbing; the call was simply absent.
                #
                # The raw FVE is deliberately NOT published. Its own docstring
                # says why: any k directions explain some variance and k random
                # ones explain a surprising amount, so the figure means nothing
                # until it is stated as an excess over that control.
                excess_fve=(
                    excess_fve(stacked, jacobians[layer], control_seed=control_seed)
                    if jacobians and layer in jacobians
                    else None
                ),
            )
        )

    return build_band_report(
        model_id=model_id,
        profiles=profiles,
        control_seed=control_seed,
        cross_layer_cka=cross_layer_cka(representations, on_pair=on_cka_pair) if len(layers) > 1 else {},
    )


def _profile_dict(p: LayerProfile) -> Dict[str, Any]:
    """Serialise one layer, keeping ABSENT distinct from zero.

    A metric that could not be computed is written as null. Coercing it to 0.0
    would be averaged by any consumer and would silently understate — the same
    rule the per-layer applicability follows.
    """
    data = asdict(p)
    data["excess_autocorrelation"] = p.excess_autocorrelation
    return data


def profile_from_dict(data: Dict[str, Any]) -> LayerProfile:
    """The inverse of `_profile_dict`: rebuild a `LayerProfile` from a stored report's profile.

    `_profile_dict` writes the DERIVED `excess_autocorrelation` (a property, not a field) beside the fields, so a
    stored profile is not a constructor argument list. Only the dataclass's own fields are passed back; the derived
    value is recomputed by the property. Reading every key through `LayerProfile(**p)` crashed the gate record on
    every report written since the derived key was added (2026-12-14, task a47c6776).
    """
    from dataclasses import fields

    names = {f.name for f in fields(LayerProfile)}
    return LayerProfile(**{k: v for k, v in data.items() if k in names})


def save_band_report(directory: Path, report: BandReport, *, identity: Optional[Dict[str, Any]] = None,
                     provenance: Optional[Dict[str, Any]] = None, carried: Optional[Dict[str, Any]] = None) -> Path:
    """Write the report. `identity` is `jlens_gate.identity_fields(...)` for a report profiled through the lens
    (050 FR-050.22): `identity_check` and `identity_warning` are stored with it, so a report measured on a lens whose
    weights could not be checked says so wherever it is read. None (no lens used) stores both as null.

    `carried` (056 FR-3, a WSP partial re-gate): `{"layers", "from_slug", "from_band_report_sha256", ...}`. The rows of
    those layers were not re-measured; each says so (`carried_from`, the parent report's digest) and the block is
    stored beside them. Absent on every other report."""
    path = Path(directory) / BAND_REPORT_FILENAME
    identity = identity or {}
    carried_layers = {int(n) for n in (carried or {}).get("layers") or []}
    carried_from = (carried or {}).get("from_band_report_sha256")

    def row(p: LayerProfile) -> Dict[str, Any]:
        data = _profile_dict(p)
        if carried is not None:
            data["carried_from"] = carried_from if int(p.layer) in carried_layers else None
        return data

    extra = {"carried": dict(carried)} if carried is not None else {}
    path.write_text(
        json.dumps(
            {
                **extra,
                "model_id": report.model_id,
                "identity_check": identity.get("identity_check"),
                "identity_warning": identity.get("identity_warning"),
                "control_seed": report.control_seed,
                # NULL means no bands for this model. There is no default and
                # no fallback: boundaries measured on another model do not
                # transfer, and the product must make porting them impossible
                # by construction (BR-002).
                "boundaries": report.boundaries,
                "derivation": report.derivation,
                # 053 FR-9: the two labelled sets and the prompts' provenance.
                "layer_sets": report.layer_sets,
                "prompts_source": (provenance or {}).get("prompts_source"),
                "disjoint_from_fit_corpus": (provenance or {}).get("disjoint_from_fit_corpus", "unknown"),
                "profiles": [row(p) for p in report.profiles],
                "cross_layer_cka": {
                    str(i): {str(j): v for j, v in row.items()}
                    for i, row in report.cross_layer_cka.items()
                },
            },
            indent=2,
        )
    )
    return path


def load_band_report(directory: Path) -> Optional[Dict[str, Any]]:
    """Read a stored report, or None when this model has none.

    None is a first-class answer that the client renders as "no bands", never
    as an error and never as an empty band object.
    """
    path = Path(directory) / BAND_REPORT_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:  # noqa: BLE001 - reported
        logger.warning("Band report at %s is unreadable: %s", path, exc)
        return None


#: `gate.json`'s schema number (050 FR-050.2). A file without it was written before the gate was bound to what it
#: judged and reads as NO gate for enforcement (`legacy_unbound`, FR-050.3).
GATE_SCHEMA = 2

#: The keys of `bound` (050 FTDD 4.1). Every one is written; a `None` is a stated absence (a NO-GO that cites no
#: replication report), never an omitted key.
BOUND_KEYS = ("lens_sha256", "band_report_sha256", "replication_report_id", "identity")


def save_gate(
    directory: Path,
    record: GateRecord,
    *,
    bound: Dict[str, Any],
    decided_by: str,
    approval_id: Optional[str] = None,
    decided_in: Optional[str] = None,
    carried: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a BOUND gate (schema 2): the decision plus the lens file, band report, replication report and weights
    identity it judged (050 FR-050.2), when and by whom.

    `bound` and `decided_by` are required: an unbound gate survives a refit of the lens it judged, which is the
    defect this schema exists to end. Written atomically (temporary file, then `os.replace`), so a reader never sees
    half a decision.
    """
    import os
    from datetime import datetime, timezone

    missing = [k for k in BOUND_KEYS if k not in bound]
    if missing:
        raise ValueError(f"a gate must be bound to {list(BOUND_KEYS)}; missing {missing}")
    if not bound.get("lens_sha256") or not bound.get("band_report_sha256"):
        raise ValueError("a gate is bound to a lens file and a band report; both digests are required")
    if not decided_by:
        raise ValueError("a gate records who decided it")
    if carried is not None and decided_in is None:
        raise ValueError("a gate that carries rows names where it was decided (decided_in)")
    path = Path(directory) / GATE_FILENAME
    payload = {
        "schema": GATE_SCHEMA,
        "model_id": record.model_id,
        # NO_GO stores and reads back exactly like GO. A gate whose
        # negative outcome cannot be persisted is not a gate.
        "decision": record.decision.value,
        "rationale": record.rationale,
        "blocking": record.is_blocking(),
        "has_bands": record.band_report.has_bands,
        "replication_report_id": record.replication_report_id,
        "bound": {k: bound[k] for k in BOUND_KEYS},
        "decided_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "decided_by": decided_by,
        "approval_id": approval_id,
    }
    # 056 FR-3: a WSP partial re-gate says so, and names what it carried. Absent on every other gate (additive).
    if decided_in is not None:
        payload["decided_in"] = decided_in
    if carried is not None:
        payload["carried"] = dict(carried)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    os.replace(tmp, path)
    return path


def load_gate(directory: Path) -> Optional[Dict[str, Any]]:
    """The stored gate, or None when none was recorded.

    A file without `schema` (every gate written before 050) comes back with `legacy_unbound: True`: it is shown for
    reference and reads as NO gate for enforcement (FR-050.3), because nothing in it says which lens it judged.
    """
    path = Path(directory) / GATE_FILENAME
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:  # noqa: BLE001
        logger.warning("Gate record at %s is unreadable: %s", path, exc)
        return None
    # Round-trip through the enum so an unrecognised decision is caught here
    # rather than rendering as a plausible string in the UI.
    GateDecision(data["decision"])
    if data.get("schema") != GATE_SCHEMA:
        data["legacy_unbound"] = True
        return data
    bound = data.get("bound")
    if not isinstance(bound, dict) or any(k not in bound for k in BOUND_KEYS):
        # A schema-2 file that lost its binding is not a legacy file: it claims a binding it cannot show. Read as
        # unbound, never as bound to nothing.
        logger.warning("Gate record at %s says schema %s but its binding is incomplete", path, GATE_SCHEMA)
        data["legacy_unbound"] = True
        return data
    data["legacy_unbound"] = False
    return data
