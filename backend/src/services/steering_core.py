"""Unified GPU steering-generation core (Steered Transcript Recorder increment).

The circuit, cluster, and feature steering paths are the SAME additive
residual-stream math — `residual += dial · strength · W_dec[:, idx]` — differing
only in HOW members and decoder weights are resolved. This module is the one
shared core: three resolvers turn each artifact type into a common
`resolved_members` list, and `build_steer_generator` turns that plus a loaded
model into `(gen_at(dial, prompt), baseline_at(prompt, seed))` closures.

Two conventions, fixed here and shared by every caller:
  * HOOK TARGET = the WHOLE decoder-layer output (resid_post) — the same point
    the live feature/cluster serving path steers at. Hardware E2E proved this is
    required: the discovered "residual" module is a post-attention RMSNorm on
    LFM2, and a vector added AT a normalization layer is renormalized away, so
    steering had zero effect at every normal dial. Adding at the layer output
    survives, so the transcript reflects real steering (and matches miServer).
  * The RECORDER owns the dial multiply: `effective = dial · base_strength`.
    (Feature/cluster strengths are otherwise terminal; only the circuit path
    threads a dial.)

The generation body is MOVED verbatim from
`CircuitCalibrationService._build_generation_fns` (Feature 20, 32-findings-
hardened): greedy/deterministic, Gemma-cache-aware, silent-drop-refusing. That
method now calls this core, so calibration behaviour is unchanged.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from . import steering_scope

logger = logging.getLogger(__name__)

#: One resolved circuit/cluster/feature member ready for the hook.
ResolvedMember = Tuple[int, int, float, Any]  # (layer, feature_idx, base_strength, W_dec)

#: Default greedy generation length (matches calibration's GEN_MAX_TOKENS).
DEFAULT_MAX_TOKENS = 80


class SteeringCoreError(RuntimeError):
    """A steering artifact could not be resolved or generated."""


# ── member resolvers (per artifact type) ─────────────────────────────────────

def layer_device(structure, layer: int, device):
    """The device of decoder layer ``layer`` — where its SAE and steering vector go.

    On a model split across cards (Multi-GPU Phase 2) each layer lives on its
    own card, and a W_dec put on the placement's first card sits on the wrong
    card for every layer accelerate mapped elsewhere. Falls back to ``device``
    with no structure (a single-card caller) or a layer the structure lacks.
    """
    if structure is None:
        return device
    from ..ml.model_devices import module_device

    layers = structure.layers_module
    if not 0 <= int(layer) < len(layers):
        return device
    return module_device(layers[int(layer)]) or device


def _load_wdec_by_layer(sae_ids_by_layer: Dict[int, str], db, device,
                        structure=None) -> Dict[int, Any]:
    """Resolve each layer's decoder weight [d_model, d_sae] onto that layer's device.

    ``structure`` is the loaded model's; without it every decoder goes to
    ``device``, as for a model on one card.

    THE SAE IS BUILT ON THE CPU AND ONLY ITS DECODER GOES TO THE CARD (review
    round 3). The core steers with W_dec alone, and it used to move the whole
    SAE (encoder, decoder, biases: twice the decoder) onto the layer's card
    first: a split then had to keep room there for an encoder it discards, and
    charging the whole SAE per layer refused OLMo-2-13B at FP16 with decoders
    beside layers 11-13 on the node's cards, which fits with the decoders alone.
    """
    from ..models.external_sae import ExternalSAE
    from .circuit_capture_service import _load_sae_sync
    from .sae_hook_support import refuse_non_residual
    from .steering_service import resolve_decoder_weight

    wdec: Dict[int, Any] = {}
    for L, sid in sae_ids_by_layer.items():
        if not sid:
            raise SteeringCoreError(f"Layer {L} has no SAE id — cannot steer it")
        sae_rec = db.query(ExternalSAE).filter(ExternalSAE.id == sid).first()
        if sae_rec is None:
            raise SteeringCoreError(f"SAE {sid} for layer {L} not found")
        # The core adds W_dec at the layer's output: an MLP or attention SAE's direction
        # belongs elsewhere (review R2-B). Refused before the SAE loads.
        refuse_non_residual(sae_rec.hook_type, "Steering", error=SteeringCoreError)
        decoder = resolve_decoder_weight(_load_sae_sync(sae_rec, "cpu"))
        if decoder is None:
            raise SteeringCoreError(f"SAE {sid} for layer {L} has no decoder weight")
        wdec[L] = decoder.detach().to(layer_device(structure, L, device))
    return wdec


def _wdec_for(sae_ids_by_layer, db, device, structure):
    # Only a split hands a structure in. Single-card callers keep the exact
    # three-argument call they always made.
    if structure is None:
        return _load_wdec_by_layer(sae_ids_by_layer, db, device)
    return _load_wdec_by_layer(sae_ids_by_layer, db, device, structure=structure)


def circuit_sae_ids_by_layer(circuit) -> Dict[int, str]:
    """{layer: SAE id} for a circuit, from ``circuit.saes``: the SAE its resolver
    loads onto each layer's card. One definition, for the resolution and for the
    split's per-layer allowance (calibration hands it to the loader)."""
    return {int(s["layer"]): s.get("mistudio_sae_id")
            for s in (circuit.saes or []) if s.get("layer") is not None}


def resolve_circuit_members(circuit, db, device,
                            structure=None) -> Tuple[str, List[ResolvedMember]]:
    """Resolve a circuit's members to (layer, idx, strength, W_dec).

    Members nest their strength at `member.feature.strength`; SAE refs come from
    `circuit.saes`. Refuses a member whose layer has no SAE (silent-drop class,
    Feature 20 R3) — a partial resolution would record a weaker circuit than is
    served.

    ``structure`` (optional): the loaded model's, so each layer's W_dec is put
    on that layer's device when the model is split across cards.
    """
    # 057 FR-057.17 "apply": refused before any decoder loads.
    steering_scope.check_members_range(circuit.members or [], getattr(circuit, "budget", None))
    sae_ids_by_layer = circuit_sae_ids_by_layer(circuit)
    wdec = _wdec_for(sae_ids_by_layer, db, device, structure)
    members: List[ResolvedMember] = []
    for m in (circuit.members or []):
        feat = m.get("feature") or {}
        L, idx = m.get("layer"), feat.get("feature_idx")
        # The v1 reading of the shared sign rule (FR-057.18): a circuit member's `sign` was ignored before.
        strength = steering_scope.effective_signed_strength(
            float(feat.get("strength") or 0.0), int(feat.get("sign", 1) or 1), version=1)
        if idx is None:
            continue
        if L not in wdec:
            raise SteeringCoreError(
                f"Member at layer {L} has no SAE decoder weight — the circuit "
                f"cannot be steered as it would be served (add an SAE ref for "
                f"layer {L}).")
        members.append((int(L), int(idx), strength, wdec[L]))
    if not members:
        raise SteeringCoreError("Circuit resolved to no steerable members")
    return circuit.model_id, members


def resolve_feature_members(feature_specs: List[Dict[str, Any]], model_id: str,
                            db, device, structure=None) -> Tuple[str, List[ResolvedMember]]:
    """Resolve an ad-hoc feature set: [{layer, feature_idx, strength, sae_id}].

    One SAE id per layer is required (all specs at a layer must name the same
    SAE — mixing SAEs at one layer is rejected as ambiguous). ``structure``: as
    for :func:`resolve_circuit_members`.
    """
    sae_ids_by_layer: Dict[int, str] = {}
    for spec in feature_specs:
        L = int(spec["layer"])
        sid = spec.get("sae_id")
        if L in sae_ids_by_layer and sae_ids_by_layer[L] != sid:
            raise SteeringCoreError(
                f"Layer {L} names two different SAEs ({sae_ids_by_layer[L]} vs "
                f"{sid}); one SAE per layer.")
        sae_ids_by_layer[L] = sid
    wdec = _wdec_for(sae_ids_by_layer, db, device, structure)
    members: List[ResolvedMember] = []
    for spec in feature_specs:
        L, idx = int(spec["layer"]), spec.get("feature_idx")
        if idx is None:
            continue
        members.append((L, int(idx), float(spec.get("strength") or 0.0), wdec[L]))
    if not members:
        raise SteeringCoreError("Feature set resolved to no steerable members")
    return model_id, members


def resolve_cluster_members(cluster_profile_id: str, db, device, structure=None
                            ) -> Tuple[str, List[ResolvedMember]]:
    """Resolve a cluster profile's PERSISTED tuned members to
    (layer, idx, sign·strength, W_dec). Does NOT re-run allocation — the profile
    already stores the strengths that were validated (CLUSTERS arc IDL-30).
    ``structure``: as for :func:`resolve_circuit_members`."""
    from ..models.cluster_profile import ClusterProfile

    prof = db.query(ClusterProfile).filter(
        ClusterProfile.id == cluster_profile_id).first()
    if prof is None:
        raise SteeringCoreError(f"Cluster profile {cluster_profile_id} not found")
    members_raw = prof.members or []
    # 057 FR-057.17 "apply": a stored profile above the bound stays readable but is not steered.
    steering_scope.check_members_range(members_raw, getattr(prof, "budget", None))
    # Resolve the SAE per layer. CLUSTERS-arc profiles are single-layer: they
    # store one profile-level `sae_id` and members carry only feature_idx +
    # strength (NO per-member layer). The layer lives on the SAE row, so read it
    # from there and apply it to layerless members.
    sae_ids_by_layer = _cluster_sae_ids_by_layer(prof, db)
    wdec = _wdec_for(sae_ids_by_layer, db, device, structure)
    # A single-layer profile has one layer; members with no `layer` inherit it.
    default_layer = (next(iter(sae_ids_by_layer)) if len(sae_ids_by_layer) == 1
                     else None)
    members: List[ResolvedMember] = []
    for m in members_raw:
        L, idx = m.get("layer"), m.get("feature_idx")
        if L is None:
            L = default_layer
        if L is None or idx is None:
            continue
        if L not in wdec:
            raise SteeringCoreError(
                f"Cluster member at layer {L} has no SAE decoder weight")
        # 057 FR-057.18 (N-4): the shared sign rule, not `sign x strength` (which turned (-50, -1) into +50).
        strength = steering_scope.effective_signed_strength(
            float(m.get("strength") or 0.0), int(m.get("sign", 1) or 1), version=1)
        members.append((int(L), int(idx), strength, wdec[L]))
    if not members:
        raise SteeringCoreError("Cluster profile resolved to no steerable members")
    return _cluster_model_id(prof, sae_ids_by_layer, db), members


def _cluster_sae_ids_by_layer(prof, db=None) -> Dict[int, str]:
    """Per-layer SAE ids for a cluster profile. Profiles may carry a per-layer
    `saes` list (multi-SAE), or a single `sae_id`/`mistudio_sae_id` whose layer
    lives on the SAE row (single-layer CLUSTERS-arc profiles, whose members have
    no per-member layer)."""
    # Per-layer saes list, if present (multi-SAE clusters).
    saes = getattr(prof, "saes", None) or []
    by_layer = {int(s["layer"]): s.get("mistudio_sae_id")
                for s in saes if isinstance(s, dict) and s.get("layer") is not None}
    if by_layer:
        return by_layer
    single = getattr(prof, "mistudio_sae_id", None) or getattr(prof, "sae_id", None)
    if not single:
        return {}
    # Layer from the members if they carry one, else from the SAE row itself.
    layers = {int(m["layer"]) for m in (prof.members or [])
              if m.get("layer") is not None}
    if not layers and db is not None:
        from ..models.external_sae import ExternalSAE
        sae = db.query(ExternalSAE).filter(ExternalSAE.id == single).first()
        if sae is not None and getattr(sae, "layer", None) is not None:
            layers = {int(sae.layer)}
    return {L: single for L in layers}


def _cluster_model_id(prof, sae_ids_by_layer=None, db=None):
    """The model a cluster profile steers. Profiles saved by the CLUSTERS arc
    persist `sae_id` but NOT `model_id` (it was derivable at serve time from the
    SAE), so fall back to the SAE's own model when the profile has none —
    otherwise the recorder cannot resolve a model for ANY existing profile."""
    direct = getattr(prof, "model_id", None) or getattr(prof, "mistudio_model_id", None)
    if direct:
        return direct
    # Derive from the profile's SAE(s): every ExternalSAE carries its model_id.
    if db is not None and sae_ids_by_layer:
        from ..models.external_sae import ExternalSAE
        for sae_id in sae_ids_by_layer.values():
            if not sae_id:
                continue
            sae = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
            if sae is not None and getattr(sae, "model_id", None):
                return sae.model_id
    raise SteeringCoreError(
        "Cluster profile has no model_id and none could be derived from its SAE — "
        "cannot resolve a model to steer")


# ── the generation core (moved verbatim from calibration) ────────────────────

def build_steer_generator(model, tokenizer, structure, resolved_members,
                          *, disable_cache: bool, max_tokens: int, scope: str = "all"):
    """Return (gen_at, baseline_at) closures over a loaded model.

    `gen_at(dial, prompt, arm=None, seed=None) -> str` applies `dial · base_strength · W_dec[:, idx]`
    additively at each member's decoder-layer output, at the positions `scope` selects (FR-057.16), and
    generates greedily. `arm` names a control arm (FR-057.22): the layer's summed vector v is replaced by
    `reversed_direction` (−v) or `random_direction_same_norm` (‖v‖ x a seeded unit Gaussian, `seed`).
    `baseline_at(prompt, seed) -> str` generates unsteered.

    Greedy + Gemma-cache-aware. Hook target is the WHOLE layer output (resid_post
    — see the module docstring for why the RMSNorm "residual" target was wrong).
    A hidden state that is not 3-D refuses `layout_not_supported` (FR-057.23).
    """
    import torch

    scope = steering_scope.check_scope(scope)
    # Group members by layer and resolve each layer's hook target once.
    by_layer: Dict[int, List[Tuple[int, float, Any]]] = {}
    for (L, idx, strength, wdec) in resolved_members:
        by_layer.setdefault(L, []).append((idx, strength, wdec))

    # HOOK TARGET = the WHOLE decoder-layer output (resid_post), the same point
    # the live feature/cluster serving path steers at. Hardware E2E proved this
    # is REQUIRED: hooking the discovered "residual" module returns a
    # post-attention RMSNorm on LFM2, and a vector added at a normalization layer
    # is renormalized AWAY — steered output was byte-identical to the baseline at
    # every normal dial (only leaking through at absurd dial 5.0). Adding at the
    # layer OUTPUT survives, so the recorded transcript matches what miServer serves.
    hook_layers: Dict[int, Any] = {}
    for L in by_layer:
        target = structure.layers_module[L]
        if target is None:
            raise SteeringCoreError(
                f"No hookable layer module for layer {L} on this model")
        hook_layers[L] = target

    def _make_hook(dial, arm: Optional[str] = None, seed: Optional[int] = None):
        def _hook_for(L):
            tracker = steering_scope.ScopeTracker(scope)

            def hook(module, inp, output):
                is_tuple = isinstance(output, tuple)
                hidden = output[0] if is_tuple else output
                steering_scope.check_layout(hidden)
                mask = tracker.mask(hidden)
                with torch.no_grad():
                    if arm is not None:
                        v = None
                        for (idx, strength, wdec) in by_layer[L]:
                            col = wdec[:, idx].to(dtype=torch.float32, device=hidden.device)
                            v = strength * col if v is None else v + strength * col
                        vec = steering_scope.control_arm_vector(arm, seed, dial * v, L)
                        steering_scope.add_scoped(hidden, vec.to(hidden.dtype), mask)
                        return output
                    for (idx, strength, wdec) in by_layer[L]:
                        # Match hidden's dtype AND device — the shared core can
                        # be handed W_dec resolved on a different device than the
                        # active hidden state (defensive; calibration always
                        # matches, but the recorder's resolvers may not).
                        vec = wdec[:, idx].to(dtype=hidden.dtype,
                                              device=hidden.device)
                        if mask is None:
                            hidden.add_(dial * strength * vec)   # scope all: today's exact expression (IC-4)
                        else:
                            steering_scope.add_scoped(hidden, dial * strength * vec, mask)
                return output
            hook.scope_tracker = tracker
            return hook
        return {L: _hook_for(L) for L in by_layer}

    from ..ml.model_devices import input_device

    def _generate(prompt: str, dial: float, gseed: int, arm: Optional[str] = None,
                  arm_seed: Optional[int] = None) -> str:
        torch.manual_seed(gseed)
        # The EMBEDDING's device, not `model.device` (the first parameter's).
        # On a split model those can be different cards, and the mismatch then
        # surfaces inside the embedding lookup, far from this line.
        inputs = tokenizer(prompt, return_tensors="pt").to(input_device(model))
        handles = []
        # MIS-E2E-065: `dial > 0` registered NO hooks for a negative dial and
        # returned unmodified baseline text — which the caller records as the
        # steered arm.
        #
        # Negative strength is canonical here, not an edge case: the
        # cluster-definition contract carries `sign ∈ {1, -1}` and a member's
        # negative strength IS its direction. So suppressive steering produced
        # baseline output labelled as steered, silently. In the transcript
        # recorder that writes `(dial, prompt, unsteered, steered)` rows whose
        # two arms are byte-identical — and the entire purpose of that artifact
        # is for a strong model to read the difference afterwards.
        #
        # `dial != 0` is the correct gate: zero is the baseline by definition,
        # and every other value is a real intervention.
        if dial != 0:
            prompt_len = int(inputs["input_ids"].shape[1])
            for L, hook in _make_hook(dial, arm, arm_seed).items():
                hook.scope_tracker.begin(prompt_len)   # trap T5: positions restart every generation
                handles.append(hook_layers[L].register_forward_hook(hook))
        gen_kwargs = dict(max_new_tokens=max_tokens, do_sample=False)
        if disable_cache:
            gen_kwargs["use_cache"] = False
        try:
            with torch.no_grad():
                out = model.generate(**inputs, **gen_kwargs)
        finally:
            for h in handles:
                h.remove()
        return tokenizer.decode(out[0, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)

    def gen_at(dial, prompt, arm: Optional[str] = None, seed: Optional[int] = None):
        return _generate(prompt, dial, 0, arm, seed)

    def baseline_at(prompt, s):
        return _generate(prompt, 0.0, s)

    return gen_at, baseline_at


def load_model_and_structure(model_id: str, db, device, placement=None,
                             sae_ids_by_layer=None):
    """Load a model by miWorkbench Model id onto ``device`` and discover its
    structure. Returns (model, tokenizer, structure, disable_cache, device).
    Shared by calibration and the recorder.

    ``device`` is the placed device from the task's ``place_job`` — never chosen
    here. A bare ``"cuda"`` put every calibration and recording on CUDA index 0,
    which became the 12 GB card when a second GPU was added.

    ``placement`` (optional): a SPLIT placement loads the model across its cards
    with its per-card budget and no CPU entry (the loader refuses anything
    mapped off the GPUs). A single-card placement, or none, loads onto
    ``device`` exactly as before.

    ``sae_ids_by_layer`` (optional, a split only): the SAE whose decoder the
    resolvers put on each layer's card. The split is mapped to hold each decoder,
    at the fp32 ``_load_sae_sync`` builds, beside its layer (``ml/split_load.py``):
    the decoder alone, because that is all :func:`_load_wdec_by_layer` moves there.
    """
    from ..core.config import settings
    from ..ml.layer_discovery import discover_transformer_structure
    from ..ml.model_loader import load_model_from_hf
    from ..models.model import Model, QuantizationFormat
    from .steering_service import _CACHE_INCOMPATIBLE_MARKERS

    model_rec = db.query(Model).filter(Model.id == model_id).first()
    if model_rec is None:
        raise SteeringCoreError(f"Model {model_id} not found — cannot generate")
    from .served_quantization import UnservedQuantization, refuse_unserved_quantization

    try:
        # The same rule as UI steering (`served_quantization`): transcripts or a usable band
        # measured on a Q2 load would describe a model nothing serves (review round 2, M1).
        refuse_unserved_quantization(model_rec.quantization, model_id)
    except UnservedQuantization as exc:
        raise SteeringCoreError(str(exc)) from exc
    resolved = (settings.resolve_data_path(model_rec.file_path)
                if model_rec.file_path else None)
    if placement is not None and placement.is_shard:
        from .circuit_devices import sae_mb_by_layer

        # The placement's own split strategy and per-card budget, passed
        # through, never spelled here (the core chose the strategy; see
        # `Placement.device_map`). Without `max_memory` accelerate would spread
        # the model over every visible card and may offload to the CPU. The
        # SAEs the resolvers put on each layer's card are mapped for too: the
        # budget keeps only SHARD_RESERVE_MB free per card.
        model, tokenizer, _c, _m = load_model_from_hf(
            repo_id=model_rec.repo_id,
            quant_format=QuantizationFormat(model_rec.quantization),
            cache_dir=resolved, device_map=placement.device_map,
            max_memory=placement.max_memory,
            extra_mb_by_layer=sae_mb_by_layer(db, sae_ids_by_layer or {}, decoder_only=True) or None,
            local_files_only=bool(resolved and resolved.exists()))
        device = placement.device
    else:
        model, tokenizer, _c, _m = load_model_from_hf(
            repo_id=model_rec.repo_id,
            quant_format=QuantizationFormat(model_rec.quantization),
            cache_dir=resolved, device_map=device,
            local_files_only=bool(resolved and resolved.exists()))
    model.eval()
    structure = discover_transformer_structure(model)
    _marker_hay = f"{model_rec.repo_id} {type(model).__name__}".lower()
    disable_cache = any(mk in _marker_hay for mk in _CACHE_INCOMPATIBLE_MARKERS)
    return model, tokenizer, structure, disable_cache, device
