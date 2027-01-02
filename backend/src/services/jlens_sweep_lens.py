"""The lens an annotation sweep reads through (055 route A, operator decision 2026-12-17).

The sweep used to annotate every feature through the LOGIT lens, whatever lens the model had: on gemma-2-2b, with both
of its gate overrides approved, 1,024 features came back `unknown` and the concept proposer then answered `items: []`
with no reason. A sweep now resolves ONE Jacobian lens (a lens id the caller names, or the model's default lens) and
refuses, with a registered code and a `next`, when none is usable. It never falls back to the logit lens.

Used twice: by the route, so the refusal arrives before anything is queued, and by the worker, which resolves the lens
again at run time and fails loudly if it vanished in between.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from . import jlens_next
from .jlens_gate import JLensRefusal

#: The new code (registered in `core/error_codes.py`).
NO_LENS = "jlens_sweep_no_lens"


@dataclass
class SweepLens:
    ref: Any
    lens_id: str
    layers: List[int]


def normalise_lens_id(lens_id: Optional[str]) -> Optional[str]:
    """Lens ids are lowercase directory names (`slug_for` lowercases); a mixed-case id an agent typed from a repo name
    named nothing and answered 404. Blank means none."""
    if lens_id is None:
        return None
    text = str(lens_id).strip()
    return text.lower() or None


def _no_lens(message: str, facts: Dict[str, Any], model_id: Optional[str]) -> JLensRefusal:
    nexts = [jlens_next.next_list_artifacts()]
    if model_id:
        nexts.append(jlens_next.next_refit(model_id))
    return JLensRefusal(409, NO_LENS, message + " An annotation sweep never falls back to the logit lens.", facts,
                        next=nexts)


def resolve(service: Any, model_row: Any, lens_id: Optional[str], layer: Optional[int]) -> SweepLens:
    """The usable Jacobian lens for `model_row` (its default when `lens_id` is None), or a `JLensRefusal`:

    * `jlens_artifact_unknown` (400) a lens id of another model or a malformed one; (404) a named lens that does not
      exist (an unknown variant is refused, never read as the default lens);
    * `jlens_sweep_no_lens` (409) the model has no default lens, the lens has no serviceable validation verdict for
      its current file, or it was not fitted at the SAE's layer.
    """
    from .jlens_artifact_service import lens_dir_name, lens_key_for

    repo_id = getattr(model_row, "repo_id", None) or getattr(model_row, "name", None)
    model_id = getattr(model_row, "id", None)
    lens_id = normalise_lens_id(lens_id)
    if not repo_id:
        raise _no_lens("The SAE's model records no repository, so it has no J-lens.", {"model_id": model_id},
                       model_id)
    try:
        key = lens_key_for(repo_id, lens_id)
    except ValueError as exc:
        raise JLensRefusal(400, "jlens_artifact_unknown", str(exc), {"artifact_id": lens_id},
                           next=[jlens_next.next_list_artifacts()]) from None
    ref = service.find(key)
    if ref is None:
        if lens_id is not None and lens_id != lens_dir_name(repo_id):
            raise JLensRefusal(404, "jlens_artifact_unknown",
                               f"No J-lens {lens_id!r} exists for {repo_id}; list_jlens_artifacts names its lenses.",
                               {"artifact_id": lens_id}, next=[jlens_next.next_list_artifacts()])
        raise _no_lens(f"The model {repo_id} has no default J-lens.", {"model_id": model_id, "artifact_id": lens_id},
                       model_id)
    stored = service.stored_report(ref)
    if stored is None or not stored.get("serviceable"):
        raise _no_lens(
            f"The lens {ref.slug!r} has no serviceable validation verdict for its current file.",
            {"model_id": model_id, "artifact_id": ref.slug, "validated": stored is not None}, model_id)
    layers = list(service.fitted_layers(ref))
    if layer is not None and layers and int(layer) not in layers:
        raise _no_lens(
            f"The lens {ref.slug!r} was not fitted at layer {int(layer)}, the SAE's layer (fitted: {layers}).",
            {"model_id": model_id, "artifact_id": ref.slug, "layer": int(layer), "fitted_layers": layers}, model_id)
    return SweepLens(ref=ref, lens_id=ref.slug, layers=layers)


def transport_for(service: Any, lens: SweepLens, layer: int) -> Any:
    """The `JacobianTransport` of `lens`, with its recorded scales and its binding (slug, file) for the rows."""
    from .jlens_readout_service import JacobianTransport

    payload = service._load_payload(lens.ref)  # noqa: SLF001 - same package concern
    if not isinstance(payload, dict) or not payload:
        raise ValueError(f"the lens {lens.lens_id!r} did not deserialize")
    jacobians = {int(k): v for k, v in payload.items()}
    if int(layer) not in jacobians:
        raise ValueError(f"the lens {lens.lens_id!r} holds no matrix for layer {int(layer)} "
                         f"(it holds {sorted(jacobians)}); refusing rather than reading the logit lens")
    transport = JacobianTransport(jacobians, scales=service.layer_scales(lens.ref))
    transport.lens_slug = lens.ref.slug
    transport.lens_path = lens.ref.lens_path
    return transport


def band_report_for(lens: SweepLens) -> Any:
    """The lens's stored band report in the shape `classify_behaviour` reads, or None (then `workspace_class` is
    `unknown`, which the sweep's result says)."""
    from .jlens_band_service import load_band_report

    stored = load_band_report(lens.ref.directory)
    if stored is None or stored.get("boundaries") is None:
        return None

    # Per-layer baseline readout kurtosis: what `measure_depth_profile` measures a direction against.
    baselines = {int(p["layer"]): float(p["kurtosis"]) for p in stored.get("profiles") or []
                 if isinstance(p, dict) and p.get("layer") is not None and p.get("kurtosis") is not None}

    class _Bands:
        pass

    _Bands.boundaries = stored["boundaries"]
    _Bands.baselines = baselines

    return _Bands()
