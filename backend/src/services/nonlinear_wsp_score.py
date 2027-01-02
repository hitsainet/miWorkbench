"""The nonlinear WSP scoring kind (ENH-019 071 FR-071.7, FR-071.7a, FR-071.14; FTDD §5.2): heads on an `mlp_probe` or
`barrier_probe` bundle's held-out rows, for miForge's verdict (`miworkbench.nonlinear-wsp-score-request/v1` on
`POST /api/v1/wsp/score`).

The checks run in the probe kind's order (`wsp_score.score`), each with its contract code:

1. the bundle: found, ready, its digest, a kind this build scores and the request's, its settings gate
   (`wsp_phase_not_enabled`, naming the key, re-read at every call through `runtime_settings.effective()`);
2. `heldout_ref` exactly the bundle's; at most `min(NONLINEAR_MAX_HEADS_PER_CALL, wsp_score_max_heads)` heads;
3. the heads: `parent` and `baseline:*` carry no patch (`parent_tensors_not_accepted`), a baseline the bundle has
   fitted (`baseline_not_available`); `candidate`/`control*` carry one (`head_tensors_required`); a call that names
   `candidate` names every baseline the bundle fitted (`baseline_not_available`). A continuation call of a split run
   (`parent` and controls only) is scored as it is (suite decision 2026-12-28);
4. the RUN BINDING of the candidate (`candidate_not_the_registered_patch`, the first scorer to raise it): bound
   locally when the candidate patch IS the run's registered patch (`patch_sha256 == run_ref.patch_sha256`); otherwise
   miForge is asked (its run document names the candidate and the registered patch; the candidate's STORED
   `patch.json` must be that patch, and every tensor it edits must be the request candidate's tensor, bit for bit).
   miForge rebuilds a stored candidate's patch against the bundle before sending it (a chained or bundle-zeroed
   candidate's rebuilt manifest never has the stored digest), so the second path is the live one for those;
5. every patch applied to the bundle's own tensors (`wsp_patch.apply_patch`, the import's rules; a patch that does not
   apply is `head_shape_mismatch`) and held to the manifest's editable set and the run's entry limit
   (`candidate_outside_patch_limits`: `mean`/`std` are never editable);
6. the captures (sealed, ready, parity), the per-row head budget (`wsp_score.check_budget`), the placement (FR-071.7a:
   the most-free card that fits, by UUID, else the CPU; an evaluation's later call goes where its earlier call went,
   `prior_device`), the scores (`_aggregate_rows_many`), the bars and metrics
   (the probe kind's own helpers, `wsp_score.cut_bars` / `set_entries`), and the `WspScoreCall` row (its `arithmetic`
   names the device).

A `barrier_probe` bundle (071 barrier half; miForge 034-B as built) differs only in its bars and figures
(`barrier_wsp`): it is refused `calibration_set_missing` before anything is scored when it holds no calibration set;
its rule is `max` with no params (`wsp_bundle.rule_of`); one `_aggregate_rows_many` pass gives every barrier head's
composed score and its K per-barrier scores (`per_barrier=`); every barrier-valued head carries the structural bar and
the two comparators the bar matched to the candidate's false fires on the calibration set (`barrier_wsp.bars_for`,
once per head, A1); every scored set carries `barrier`, each barrier-valued head's figures (`set_figures`); and
`function.barrier` names the composition.

The route holds `wsp_score.SEMAPHORE`, watches the client and maps `ScoreRefused` to `{code, message}`.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import threading
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..core.runtime_settings import effective
from .wsp_score import Head, ScoreRefused

logger = logging.getLogger(__name__)

#: The bundle kinds this build scores with the nonlinear request (feature 071's barrier half adds `barrier_probe`).
SCORED_KINDS = frozenset({"mlp_probe", "barrier_probe"})
#: The scorer's code for every binding failure (FTDD §5.2).
NOT_BOUND = "candidate_not_the_registered_patch"
_NUMPY = {"float16": np.float16, "float32": np.float32, "float64": np.float64}


# ── the bundle ────────────────────────────────────────────────────────────────


def bundle_for(db: Any, request: Any) -> Any:
    from ..models.wsp import WspBundle
    from .wsp_bundle import BundleRefused, check_kind_enabled

    bundle = db.query(WspBundle).filter(WspBundle.id == request.bundle_id).first()
    if bundle is None:
        raise ScoreRefused("bundle_not_found", f"no bundle {request.bundle_id}")
    if bundle.status != "ready" or not bundle.manifest:
        raise ScoreRefused("bundle_not_ready", f"bundle {bundle.id} is {bundle.status}")
    if bundle.bundle_sha256 != request.bundle_sha256:
        raise ScoreRefused("bundle_sha256_mismatch", "bundle_sha256 is not this bundle's")
    if bundle.bundle_kind != request.bundle_kind or bundle.bundle_kind not in SCORED_KINDS:
        raise ScoreRefused("bundle_kind_unsupported",
                           f"bundle {bundle.id} is a {bundle.bundle_kind} bundle; this call names {request.bundle_kind}"
                           f" and this build scores {sorted(SCORED_KINDS)} with the nonlinear request")
    merge = (bundle.manifest.get("function") or {}).get("barrier", {}).get("merge", "lse")
    if bundle.bundle_kind == "barrier_probe" and merge != "lse":
        raise ScoreRefused("bundle_kind_unsupported", f"bundle {bundle.id} composes its barriers by {merge!r}; this "
                                                      f"build scores `lse` only")
    try:
        check_kind_enabled(bundle.bundle_kind)   # FR-071.9: re-read at every call (runtime overlay)
    except BundleRefused as refused:
        raise ScoreRefused("wsp_phase_not_enabled", refused.message, **refused.extra) from None
    return bundle


# ── the heads ─────────────────────────────────────────────────────────────────


@dataclasses.dataclass
class PatchHead:
    label: str
    patch: Any


def _arrays(tensors: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """WSP tensors (bits) as numpy arrays of their dtype, the bundle's own names."""
    return {name: np.ascontiguousarray(t.bits.view(_NUMPY[t.dtype])) for name, t in tensors.items()}


def resolve_heads(db: Any, request: Any, bundle: Any, cap: Optional[int] = None) -> Tuple[List[Head], List[PatchHead]]:
    """`(heads without a patch, heads with one)` in request order, each checked for what it must (not) carry; the
    baselines a candidate call must name, against the bundle's fitted set. A FULL candidate call (`cap` heads: miForge's
    `split_request` at a small per-call cap, e.g. 8 with an MLP's six baselines) may leave baselines to its
    continuation calls (`parent` plus the rest, no candidate), which are scored as they are (034-B review R3)."""
    from ..models.wsp import WspBaseline

    plain: List[Head] = []
    patched: List[PatchHead] = []
    for head in request.heads:
        label = head.label
        if label == "parent" or label.startswith("baseline:"):
            if head.patch is not None:
                raise ScoreRefused("parent_tensors_not_accepted",
                                   f"head {label} carries a patch; parent and baselines are the bundle's own")
            if label.startswith("baseline:"):
                kind = label.split(":", 1)[1]
                row = db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id,
                                                   WspBaseline.kind == kind).first()
                if row is None or (row.fit or {}).get("pending") or (row.fit or {}).get("refused"):
                    raise ScoreRefused("baseline_not_available",
                                       f"the bundle has no fitted {kind} baseline (pending, refused or never fitted)")
            plain.append(Head(label, {}))
            continue
        if head.patch is None:
            raise ScoreRefused("head_tensors_required", f"head {label} carries no patch")
        patched.append(PatchHead(label, head.patch))
    labels = {h.label for h in request.heads}
    if "candidate" in labels:
        fitted = [str(k) for k in bundle.manifest.get("baselines_available") or []]
        missing = [k for k in fitted if f"baseline:{k}" not in labels]
        if missing and not (cap is not None and len(request.heads) >= cap):
            raise ScoreRefused("baseline_not_available",
                               f"a call that names candidate names every baseline the bundle fitted; missing "
                               f"{['baseline:' + k for k in missing]}")
    return plain, patched


def apply_head(bundle: Any, base: Dict[str, Any], head: PatchHead, editable: Dict[str, bool],
               limit: int) -> Dict[str, Any]:
    """The head's tensors: the patch applied to the bundle's own (the import's rules), within the editable set and the
    entry limit. Returns WSP tensors (bits)."""
    from .jlens_wsp_score import patch_arrays
    from .wsp_patch import WspPatchRefused, apply_patch, check_limits

    data = patch_arrays(head.label, head.patch)
    try:
        manifest, tensors = apply_patch(head.patch.manifest, data, dict(base))
    except WspPatchRefused as exc:
        raise ScoreRefused("head_shape_mismatch", f"head {head.label}: {exc}") from exc
    try:
        check_limits(manifest, editable=[n for n, e in editable.items() if e], max_changed_entries=limit)
    except WspPatchRefused as exc:
        raise ScoreRefused("candidate_outside_patch_limits", f"head {head.label}: {exc}") from exc
    return tensors


# ── the run binding (FTDD §5.2; the first scorer to raise `candidate_not_the_registered_patch`) ─────────────────


def bound_locally(request: Any, candidate: PatchHead) -> bool:
    """The candidate's patch IS the run's registered patch: the digest the run names (`run_ref.patch_sha256`) is the
    patch's own (`patch_sha256`, recomputed when the patch is applied). A candidate call with no registered patch is
    never bound."""
    wanted = request.run_ref.patch_sha256
    if wanted is None:
        raise ScoreRefused(NOT_BOUND, "a call that names candidate names the run's registered patch "
                                      "(run_ref.patch_sha256); it is null")
    return candidate.patch.manifest.get("patch_sha256") == wanted


def bind_through_miforge(request: Any, candidate: PatchHead, tensors: Dict[str, Any]) -> str:
    """The candidate bound through miForge, for a patch rebuilt against the bundle (its digest is not the stored
    patch's): miForge's run document names the run's candidate and its registered patch; that candidate's STORED
    `patch.json` is the registered patch (digest recomputed), and every tensor it edits is the request candidate's,
    bit for bit. Returns the candidate id; anything else is `candidate_not_the_registered_patch` (miForge unset or
    unreachable included: an unbound candidate is never scored)."""
    from . import miforge_wsp_client
    from .wsp_patch import WspPatchRefused, validate_manifest

    wanted, run_id = request.run_ref.patch_sha256, request.run_ref.miforge_run_id
    try:
        forge = miforge_wsp_client.MiForgeWsp()
    except miforge_wsp_client.Unavailable as exc:
        raise ScoreRefused(NOT_BOUND, f"the candidate is not the patch run_ref names, and the run cannot be resolved: "
                                      f"{exc.reason}") from None
    try:
        run = forge.get_run(run_id)
        candidate_id = run.get("candidate_id")
        if run.get("patch_sha256") != wanted or not candidate_id:
            raise ScoreRefused(NOT_BOUND, f"miForge's run {run_id} registers patch {run.get('patch_sha256')} for "
                                          f"candidate {candidate_id}; the call names {wanted}")
        ref = candidate.patch.patch_ref
        if ref is not None and ref.candidate_id != candidate_id:
            raise ScoreRefused(NOT_BOUND, f"the candidate's patch_ref names {ref.candidate_id}; run {run_id}'s "
                                          f"candidate is {candidate_id}")
        stored = validate_manifest(json.loads(forge.get_patch(candidate_id, "patch.json")))
    except (miforge_wsp_client.Unavailable, miforge_wsp_client.Refused) as exc:
        reason = getattr(exc, "reason", None) or str(exc)
        raise ScoreRefused(NOT_BOUND, f"run {run_id}'s registered patch cannot be read from miForge: {reason}") from None
    except (WspPatchRefused, ValueError) as exc:
        raise ScoreRefused(NOT_BOUND, f"candidate {run.get('candidate_id')}'s stored patch.json is not a valid patch: "
                                      f"{exc}") from None
    finally:
        forge.close()
    if stored.get("patch_sha256") != wanted:
        raise ScoreRefused(NOT_BOUND, f"candidate {candidate_id}'s stored patch is {stored.get('patch_sha256')}, not "
                                      f"the run's registered {wanted}")
    for entry in stored.get("tensors") or []:
        held = tensors.get(entry.get("name"))
        if held is None or held.sha256 != entry.get("edited_sha256"):
            raise ScoreRefused(NOT_BOUND, f"the request's candidate {entry.get('name')} is not the tensor candidate "
                                          f"{candidate_id}'s registered patch makes")
    return str(candidate_id)


# ── placement (FR-071.7a, D33) ────────────────────────────────────────────────


def tensor_bytes(value: Any) -> int:
    """Every tensor's bytes in a head (any architecture's frozen dataclass, nested tuples of tensors)."""
    import torch

    if isinstance(value, torch.Tensor):
        return int(value.numel() * value.element_size())
    if isinstance(value, tuple):
        return sum(tensor_bytes(v) for v in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return sum(tensor_bytes(getattr(value, f.name)) for f in dataclasses.fields(value))
    return 0


def slot_words(d_model: int, widths: Sequence[int]) -> int:
    """The most float32 words one activation slot holds on the card at once (`_aggregate_rows_many`, one head at a
    time): the bucket, the linear group's standardised buffer, and then either `standardise_with`'s four tensors of
    `d_model` (the centred bucket, the quotient, the zeros and the result) or the standardised bucket with a hidden
    layer's input and output beside it (their masks and per-token figures are the half width and the 8).

    2026-12-31, live (`wspc_89026def39f6`): this counted two buckets where six are held, so a call was placed on a
    card that could not take it and ran out of memory. Measured by `test_the_plan_covers_what_a_pass_holds`."""
    d = int(d_model)
    return max(6 * d, 3 * d + 5 * max([1, *[int(w) for w in widths]]) // 2) + 8


def required_mb(heads: Sequence[Any], d_model: int, widths: Sequence[int]) -> float:
    """What one call holds on a card: every head it scores (the fitted baselines included) and one bucket's working
    set (`slot_words`, float32), with a quarter's margin."""
    from .probe_monitor_trainer import slots_for

    bucket = slots_for(int(d_model)) * slot_words(d_model, widths) * 4
    return (sum(tensor_bytes(h) for h in heads) + bucket) * 1.25 / 2 ** 20


#: How long after one of an evaluation's calls its next call is placed where that call ran (`prior_device`). miForge
#: sends an evaluation's split calls back to back, minutes apart; an hour holds every call of one evaluation (or a
#: rescore) without tying a later, unrelated evaluation of the same run to an old placement.
STICKY_PLACEMENT_S = 3600.0


def prior_device(db: Any, request: Any, heldout_ref_sha256: str) -> Optional[str]:
    """Where this evaluation's previous call scored: the newest `scored` call, within `STICKY_PLACEMENT_S`, of the same
    miForge run, patch and heldout_ref (a GPU UUID or `"cpu"`), else None.

    D31 (2026-12-29): the first of five split calls ran on the 3090 and the rest on the CPU, whose float32 sums differ
    in the last digits, so the parent's scores differed between calls and miForge refused the merged answer. One
    evaluation's calls on one device score every head with the same arithmetic."""
    from datetime import timedelta

    from ..core.clock import utc_now
    from ..models.wsp import WspScoreCall

    run = getattr(request, "run_ref", None)
    if run is None or not getattr(run, "miforge_run_id", None):
        return None
    since = utc_now() - timedelta(seconds=STICKY_PLACEMENT_S)
    query = db.query(WspScoreCall).filter(
        WspScoreCall.miforge_run_id == run.miforge_run_id,
        WspScoreCall.heldout_ref_sha256 == heldout_ref_sha256,
        WspScoreCall.status == "scored",
        WspScoreCall.created_at >= since,
    )
    query = query.filter(WspScoreCall.patch_sha256.is_(None) if run.patch_sha256 is None
                         else WspScoreCall.patch_sha256 == run.patch_sha256)
    row = query.order_by(WspScoreCall.created_at.desc()).first()
    device = (row.arithmetic or {}).get("device") if row is not None else None
    return str(device) if device else None


def place(need_mb: float, prefer: Optional[str] = None) -> Tuple[str, Any]:
    """`(device name, torch device or None)`: the card with the most free memory that holds `need_mb`, chosen among
    every card this process sees (1+n) and named by its UUID; the CPU (`"cpu"`, None) when none fits or none is
    visible.

    `prefer` (`prior_device`): an evaluation whose earlier call ran on the CPU stays on the CPU; one whose earlier call
    ran on a card goes to that card when it still holds `need_mb`, else is placed as above (miForge's merge tolerates
    the last-digit drift of a device change, so a full card never stalls the evaluation)."""
    from . import gpu_placement

    if prefer == "cpu":
        return "cpu", None
    cards = gpu_placement.list_cards()
    if not cards:
        return "cpu", None
    if prefer:
        try:
            card = gpu_placement.resolve_card(prefer, required_mb=need_mb, cards=cards)
            return card.uuid, gpu_placement.torch_device(card)
        except gpu_placement.GpuPlacementError:
            pass
    try:
        card = gpu_placement.resolve_card(gpu_placement.AUTO, required_mb=need_mb, cards=cards)
        return card.uuid, gpu_placement.torch_device(card)
    except gpu_placement.GpuPlacementError:
        return "cpu", None


def on_device(value: Any, device: Any) -> Any:
    """A head (any architecture's frozen dataclass, nested tuples of tensors) with every tensor on `device`."""
    import torch

    if device is None:
        return value
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, tuple):
        return tuple(on_device(v, device) for v in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return dataclasses.replace(value, **{f.name: on_device(getattr(value, f.name), device)
                                             for f in dataclasses.fields(value) if f.init})
    return value


# ── the call ──────────────────────────────────────────────────────────────────


def baseline_head(row: Any, layer: int, manifest: Dict[str, Any]) -> Any:
    """A fitted baseline's stored head (`wsp_bundle.load_baseline_head`)."""
    from .wsp_bundle import load_baseline_head

    return load_baseline_head(Path(row.weights_path), layer)


def nonlinear_heads_per_set() -> int:
    """The per-set read budget for a nonlinear call (071 D071-3): its own setting, never above the general one."""
    return min(int(effective().wsp_score_max_heads_per_set_nonlinear), int(effective().wsp_score_max_heads_per_set))


def release_cards() -> None:
    """Return this process's cached CUDA blocks to the driver on every card it sees, after a call.

    D31 rescore (2026-12-29): the first call scored on the 3090 and the API process kept about 3.5 GB in torch's
    allocator cache afterwards. Placement reads the driver's free memory, which counts that cache as used, so the
    evaluation's next four calls found the card full and scored on the CPU. A process that never touched CUDA has
    nothing to release and is left alone (no context is created). A failed release is logged, never raised: the call
    is already recorded."""
    import sys

    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_initialized():
        return
    from . import gpu_placement

    try:
        gpu_placement.empty_cache_on_cards([card.uuid for card in gpu_placement.list_cards()])
    except Exception:  # noqa: BLE001 - the call's answer stands; only the cache stays held
        logger.warning("WSP scoring: releasing the CUDA cache failed", exc_info=True)


def score_request(db: Any, request: Any, *, caller: Optional[Dict[str, Any]] = None,
                  stop: Optional[threading.Event] = None) -> Dict[str, Any]:
    """One nonlinear scoring call, start to record (the module docstring's order). The caller holds
    `wsp_score.SEMAPHORE`; `stop` set ends the call before its next bucket, recording nothing. Whatever the call
    leaves in the CUDA cache is released when it returns or fails (`release_cards`), so the evaluation's next call
    sees the card's real free memory."""
    try:
        try:
            return _score_request(db, request, caller=caller, stop=stop)
        except BaseException as exc:
            # The traceback holds the call's frames, and they hold its tensors: without this the release below finds
            # nothing free (2026-12-31, live: the API kept 6 GB of the one card after a call that ran out of memory).
            traceback.clear_frames(exc.__traceback__)
            if not card_ran_out(exc):
                raise
            logger.warning("WSP scoring: the card ran out of memory; the call starts again on the CPU: %s", exc)
        # Outside the handler, so nothing refers to the failed attempt. It recorded nothing; the rollback gives back
        # the read budget's advisory lock, which the second attempt takes again.
        db.rollback()
        release_cards()
        return _score_request(db, request, caller=caller, stop=stop, on_cpu=True)
    finally:
        release_cards()


def card_ran_out(exc: BaseException) -> bool:
    """Torch's CUDA out-of-memory: another process took the card's memory between the placement and the pass."""
    import torch

    return isinstance(exc, torch.cuda.OutOfMemoryError)


def _score_request(db: Any, request: Any, *, caller: Optional[Dict[str, Any]] = None,
                   stop: Optional[threading.Event] = None, on_cpu: bool = False) -> Dict[str, Any]:
    from ..core.clock import utc_now
    from ..models.wsp import WspBaseline, WspScoreCall, _wsc_id
    from ..schemas.wsp_scoring import (
        NONLINEAR_MAX_HEADS_PER_CALL,
        NONLINEAR_RESPONSE_KIND,
        NonlinearScoreResponse,
    )
    from . import barrier_wsp
    from . import wsp_score as ws
    from .probe_monitor_run import _aggregate_rows_many
    from .wsp_baselines import scores_for
    from .wsp_bundle import function_block, rule_of
    from .wsp_digests import head_tensors_sha256
    from .wsp_patch import jcs_sha256, read_safetensors

    deadline = ws._NOW() + float(effective().wsp_score_timeout_seconds)
    bundle = bundle_for(db, request)
    manifest = bundle.manifest
    request_ref = request.heldout_ref.model_dump(mode="json")
    if request_ref != manifest["heldout_ref"]:
        raise ScoreRefused("heldout_ref_mismatch",
                           "heldout_ref must equal the bundle's exactly (every set, in order); a subset is refused")
    cap = min(NONLINEAR_MAX_HEADS_PER_CALL, int(effective().wsp_score_max_heads))
    if len(request.heads) > cap:
        raise ScoreRefused("too_many_heads", f"{len(request.heads)} heads; at most {cap} per nonlinear call "
                                             f"(NONLINEAR_MAX_HEADS_PER_CALL, wsp_score_max_heads)")
    plain, patched = resolve_heads(db, request, bundle, cap)
    candidate = next((h for h in patched if h.label == "candidate"), None)
    locally = bound_locally(request, candidate) if candidate is not None else False

    base = read_safetensors((Path(bundle.dir_path) / "heads.safetensors").read_bytes())
    parent = ws._parent_arrays(bundle)
    editable = {t["name"]: bool(t["editable"]) for t in manifest["tensors"]}
    limit = ws.entries_limit(request.run_ref, parent, editable)
    arrays_of: Dict[str, Dict[str, np.ndarray]] = {}
    for head in patched:
        tensors = apply_head(bundle, base, head, editable, limit)
        if head is candidate and not locally:
            bind_through_miforge(request, head, tensors)
        arrays_of[head.label] = _arrays(tensors)
    heads: List[Head] = [*plain, *(Head(h.label, arrays_of[h.label], digest=head_tensors_sha256(arrays_of[h.label]))
                                   for h in patched)]
    asked = [h.label for h in request.heads]
    heads.sort(key=lambda h: asked.index(h.label))   # the request's order

    sets = ws.load_sets(db, bundle)
    kind, function = function_block(manifest)
    barrier = kind == "barrier_probe"
    calibration = next((s for s in sets if s.capture.role == "calibration"), None)
    if barrier and calibration is None:
        raise ScoreRefused("calibration_set_missing",
                           f"bundle {bundle.id} is a barrier_probe bundle with no calibration set: its structural bars "
                           f"and the comparators cut at the candidate's operating point are read on that set")
    layer, scope = int(function["layer"]), str(function["scope"])
    rule, params = rule_of(manifest)   # a barrier's rule is `max` with no params (miForge's `BarrierFn` has none)
    call_id = _wsc_id()
    budget = ws.check_budget(db, model=manifest["identity"]["model"], layer=layer, scope=scope, sets=sets,
                             heads=heads, call_id=call_id, ceiling=nonlinear_heads_per_set(),
                             setting="wsp_score_max_heads_per_set_nonlinear")

    d_model = int(parent["mean"].shape[0])
    baselines = {b.kind: b for b in db.query(WspBaseline).filter(WspBaseline.bundle_id == bundle.id).all()}
    weighted: Dict[str, Any] = {}
    for head in heads:
        if head.label.startswith("baseline:"):
            row = baselines[head.label.split(":", 1)[1]]
            if row.weights_path:
                weighted[head.label] = baseline_head(row, layer, manifest)
        elif head.label == "parent":
            weighted["parent"] = ws.to_head(parent, layer, manifest)
        else:
            weighted[head.label] = ws.to_head(head.arrays, layer, manifest)
    if "parent" not in weighted:
        weighted["parent"] = ws.to_head(parent, layer, manifest)   # the operating-point baselines read its scores
    need_mb = required_mb(list(weighted.values()), d_model, function.get("widths") or [])
    device_name, device = place(need_mb, prefer="cpu" if on_cpu else prior_device(db, request, jcs_sha256(request_ref)))
    weighted = {label: on_device(h, device) for label, h in weighted.items()}
    order = list(weighted)
    per_set: Dict[str, Dict[str, np.ndarray]] = {}
    per_barrier_of: Dict[str, Dict[str, np.ndarray]] = {}
    with ws.scorer_threads() as threads:
        for one in sets:
            # A barrier bundle: each barrier head's K per-barrier scores from the SAME pass (FTDD §5.2).
            per: Dict[int, np.ndarray] = {}
            scored = _aggregate_rows_many(
                [weighted[k] for k in order], rule, params, one.rows, device=device,
                between_buckets=lambda where=f"set {one.name}": ws.checkpoint(deadline, stop, where),
                **({"per_barrier": per} if barrier else {}))
            per_barrier_of[one.name] = {order[index]: values for index, values in per.items()}
            values = {label: ws._f32(s) for label, s in zip(order, scored, strict=True)}
            for head in heads:
                if head.label in ("baseline:threshold_recut", "baseline:affine_recalibration"):
                    k = head.label.split(":", 1)[1]
                    values[head.label] = scores_for(k, baselines[k].transform, values["parent"])
            per_set[one.name] = values
            ws.checkpoint(deadline, stop, f"set {one.name}")
        labels_out = [h.label for h in heads]
        if barrier:
            bars = barrier_wsp.bars_for(labels_out, per_set[calibration.name], calibration)
        else:
            bars = ws.cut_bars(db, bundle, sets, labels_out, per_set, weighted, baselines, rule, params,
                               lambda: ws.checkpoint(deadline, stop, "the practice bars"), device=device)
    ws.checkpoint(deadline, stop, "bars")

    response_sets = ws.set_entries(db, bundle, sets, per_set, bars, labels_out, request.report_identical_to_parent)
    if barrier:
        names = [str(n) for n in function["barriers"]]
        for one, entry in zip(sets, response_sets, strict=True):
            if one.capture.role != "calibration":
                entry["barrier"] = barrier_wsp.set_figures(one, per_set[one.name], per_barrier_of[one.name],
                                                           labels_out, names)
    from .wsp_bundle import ARCHITECTURE_OF_BUNDLE_KIND

    function_info = {"rule": rule, "params": dict(params) if barrier else dict(function["params"]), "layer": layer,
                     "scope": scope, "skip_template_prefix": bool(function["skip_template_prefix"]),
                     "architecture": ARCHITECTURE_OF_BUNDLE_KIND[kind], "activation": str(function["activation"]),
                     "widths": [int(w) for w in function["widths"]], "norm": str(function["norm"]),
                     "norm_eps": float(function["norm_eps"])}
    if barrier:
        function_info["barrier"] = {"barriers": [str(n) for n in function["barriers"]],
                                    "kappa": float(function["kappa"]), "delta": float(function["delta"]),
                                    "merge": str(function["merge"]), "score": str(function["score"])}
    response = {
        "kind": NONLINEAR_RESPONSE_KIND, "bundle_kind": kind, "bundle_sha256": bundle.bundle_sha256,
        "heldout_ref_sha256": jcs_sha256(request_ref),
        "function": function_info,
        "device": device_name,
        "sets": response_sets, "scored_at": utc_now().isoformat().replace("+00:00", "Z"), "call_id": call_id}
    NonlinearScoreResponse.model_validate(response)   # the published shape, or the call fails before it is recorded
    has_candidate = candidate is not None
    db.add(WspScoreCall(
        id=call_id, bundle_id=bundle.id, heldout_ref_sha256=response["heldout_ref_sha256"], labels=labels_out,
        miforge_run_id=request.run_ref.miforge_run_id, patch_sha256=request.run_ref.patch_sha256,
        candidate_tensors_sha256=next((h.digest for h in heads if h.label == "candidate"), None),
        heads=[{"label": h.label, "head_tensors_sha256": h.digest} for h in heads if h.digest is not None],
        caller=caller or {}, request_sha256=jcs_sha256(request.model_dump(mode="json")),
        response_sha256=jcs_sha256(response),
        candidate_scores_sha256=ws.candidate_scores_sha256(response_sets) if has_candidate else None,
        status="scored", arithmetic={**ws.arithmetic_record(threads), "device": device_name}))
    db.flush()
    ws.record_budget(db, budget)
    db.commit()   # releases the budget's advisory lock
    return response
