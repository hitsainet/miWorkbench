"""Import a verdicted WSP candidate as a NEW probe (ENH-010 044 FR-8; tasks 8.2 – 8.6; FTID §3.6).

miForge proposes a patch; miWorkbench decides whether it becomes a probe. Nothing miForge sends is trusted: the run
document is validated against the vendored schema and its `run_sha256` recomputed (P65), the patch is applied here
with numpy in miForge's published forms (`wsp_patch`, R1B-X4), and every edited tensor's hash is reproduced.

**Order of the checks** (FPRD FR-8; the first failing one is the answer, and nothing is written before the last):
1. schemas — the run document (`run_document_invalid`), then the patch manifest and its two digests
   (`patch_malformed`, `patch_hash_mismatch`); a run with no verdict (`run_not_evaluated`); the run's `run_sha256`
   recomputed from the document itself (`run_sha256_mismatch`); the patch is the run's (`patch_hash_mismatch`);
2. the bundle — one of this app's ready bundles, and the patch's `bundle_base_sha256` is that bundle's
   (`patch_base_mismatch`);
3. the verdict — `no_change` (or no candidate) → `nothing_to_import` (P22); anything but `improved` without an
   acknowledgement naming that verdict → `acknowledgement_required`; and an `improved` that reads
   `improved_unconfirmed` under miForge's standing rule (FU-7b, `wsp_standing`: no primary set that read `improved`
   was scored for the first time by this verdict) without an acknowledgement naming `improved_unconfirmed` →
   `acknowledgement_required` (2026-11-25);
4. the chain — a chained patch only on top of the imported patch it names, from the same bundle
   (`patch_chain_unresolved`, P21);
5. the patch — applied to the stored parent tensors; base hashes, edited hashes, change counts (`wsp_patch`);
6. the limits — frozen and non-editable tensors and the run's `max_changed_entries` (`patch_outside_limits`);
7. P23's reference — the score call of THIS run whose candidate is exactly the tensors applied here
   (`persistence_reference_missing`; found by run id AND `candidate_tensors_sha256`, R1A-W8).

Then: the new probe (created at rung 0, never selectable, window and length-band bars `null`; it earns its rung at
import, below), P23's bit-equality on the re-loaded head, re-scored on the device kind the score call recorded
(`persistence_mismatch` rolls the import back: never "imported but different"; when the score call's arithmetic record
differs from this host's, `persistence_mismatch_arithmetic_differs` names the field), the bar cut on the
calibration capture, an evaluation per held-out set from its capture (`metrics.source: "wsp_capture"`, the five G5
arrays) and `recompute_rung`.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

#: Refusal code → HTTP status. FTDD §5.3's codes, plus `run_document_invalid` and `run_not_evaluated`
#: (OVN-wsp-workbench-34: neither of §5.3's names says truthfully what is wrong with such a document).
REFUSALS: Dict[str, int] = {
    "run_document_invalid": 422,
    "patch_malformed": 422,
    "patch_hash_mismatch": 422,
    "run_not_evaluated": 409,
    "run_sha256_mismatch": 422,
    "patch_base_mismatch": 409,
    "nothing_to_import": 409,
    "acknowledgement_required": 409,
    "patch_chain_unresolved": 409,
    "patch_outside_limits": 422,
    "persistence_reference_missing": 409,
    "capture_not_ready": 409,
    "capture_changed": 409,
    "persistence_mismatch": 500,
    #: B5a follow-up (2026-11-24): P23 failed AND the score call's arithmetic record differs from this host's in a
    #: known field (`wsp_score.ARITHMETIC_FIELDS`). Not a server fault: re-scoring the candidate on this host fixes it.
    "persistence_mismatch_arithmetic_differs": 409,
    # 056 FR-3 (the J-Lens import, `jlens_wsp_import`): the run's bundle is not a ready `jlens_layers` bundle of this
    # app or its lens is gone; the lens changed since the bundle was cut; the derived lens id is taken; the repaired
    # lens fails validation; the parent's band report has no control seed and none was given.
    "jlens_wsp_bundle_unknown": 409,
    "jlens_wsp_parent_changed": 409,
    "jlens_wsp_derived_id_taken": 409,
    "jlens_wsp_validation_failed": 422,
    "jlens_band_report_seed_missing": 409,
    "jlens_wsp_model_missing": 409,
    # ENH-019 071 barrier half (FR-071.15, D071-9, G-B1): the candidate loses an unsafe held-out row its parent
    # covered, composed or for one sub-barrier (`coverage_recheck`; miForge's monotone floor, recomputed here).
    "coverage_regressed": 409,
}

#: R1A-W6: what a derived probe's bars are, in the words every surface shows.
BARS_NOTE = "global bar only; window and length-band bars were not re-cut"
#: `metrics.source` of an evaluation computed from WSP captures.
CAPTURE_SOURCE = "wsp_capture"
RUN_KIND = "miforge.wsp-run/v1"


class ImportRefused(Exception):
    def __init__(self, code: str, message: str, **extra: Any):
        if code not in REFUSALS:
            raise KeyError(f"{code} is not an import refusal")
        super().__init__(message)
        self.code, self.message, self.extra = code, message, extra
        self.status = REFUSALS[code]

    def detail(self) -> Dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.extra}


# ── the run document ──────────────────────────────────────────────────────────


def _run_schema() -> dict:
    from importlib import resources

    return json.loads(resources.files("src.schemas.vendored").joinpath("miforge-wsp-run-v1.json").read_text("utf-8"))


def run_sha256_of(document: dict) -> str:
    """miForge's `run_sha256` (P63, P65): RFC 8785 over the document WITHOUT `run_sha256` and `program_reruns`."""
    from .wsp_patch import jcs_sha256

    return jcs_sha256({k: v for k, v in document.items() if k not in ("run_sha256", "program_reruns")})


def validate_run_document(document: Any) -> dict:
    from jsonschema.exceptions import best_match
    from jsonschema.validators import validator_for

    schema = _run_schema()
    error = best_match(validator_for(schema)(schema).iter_errors(document))
    if error is not None:
        path = "$" + "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in error.absolute_path)
        raise ImportRefused("run_document_invalid", f"the run document is invalid at {path}: {error.message}",
                            path=path)
    return document


def decode_arrays(edit_npz_b64: str) -> bytes:
    try:
        return base64.b64decode(edit_npz_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImportRefused("patch_malformed", f"edit_npz_b64 is not base64: {exc}") from exc


# ── the checks (no writes) ────────────────────────────────────────────────────


@dataclass
class Checked:
    run: dict
    manifest: dict
    bundle: Any
    parent: Any
    #: The probe the patch applies to: the bundle's own probe, or the earlier derived probe a chained patch names.
    base_probe: Any
    edited: Dict[str, Any]
    call: Any
    candidate_digest: str
    heldout_uses: Dict[str, int] = field(default_factory=dict)


def _head_tensors(probe: Any) -> Dict[str, Any]:
    """A stored probe head as WSP tensors (bits), `bias` float64 `[1]` read exactly from the metadata."""
    from .wsp_bundle import head_arrays
    from .wsp_patch import from_array

    return {name: from_array(array) for name, array in head_arrays(probe).items()}


def _bundle_heads(bundle: Any) -> Dict[str, Any]:
    from .wsp_patch import read_safetensors

    return read_safetensors((Path(bundle.dir_path) / "heads.safetensors").read_bytes())


def _arrays(tensors: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """WSP tensors (bits) as arrays of their float dtype (float16/32/64; a probe head holds no bfloat16)."""
    out = {}
    for name, tensor in tensors.items():
        out[name] = tensor.bits.view({"float16": np.float16, "float32": np.float32,
                                      "float64": np.float64}[tensor.dtype])
    return out


def check_documents(run_document: Any, patch_manifest: Any) -> tuple:
    """FR-8 step 1 (shared with the J-Lens import, 056 FR-3): `(run, manifest)`, the run document and the patch
    manifest validated, the run evaluated, its `run_sha256` reproduced, the patch the run's own."""
    from .wsp_patch import WspPatchRefused, validate_manifest

    run = validate_run_document(run_document)
    try:
        manifest = validate_manifest(patch_manifest)
    except WspPatchRefused as refused:
        raise ImportRefused(refused.code, str(refused), **refused.details) from refused
    verdict = run.get("verdict")
    if verdict is None or run.get("run_sha256") is None:
        raise ImportRefused("run_not_evaluated", f"run {run['run_id']} has no verdict; only an evaluated candidate "
                                                 "is imported")
    if run_sha256_of(run) != run["run_sha256"]:
        raise ImportRefused("run_sha256_mismatch",
                            "run_sha256 does not reproduce from the document (RFC 8785, without run_sha256 and "
                            "program_reruns): the document was changed after its verdict")
    if run.get("patch_sha256") != manifest["patch_sha256"] or run.get("content_sha256") != manifest["content_sha256"]:
        raise ImportRefused("patch_hash_mismatch", f"the patch is not run {run['run_id']}'s (its patch_sha256 or "
                                                   "content_sha256 differs)")
    return run, manifest


def check_verdict(run: dict, acknowledgement: Optional[Dict[str, Any]]) -> None:
    """FR-8 step 3's acknowledgement rule (shared with the J-Lens import, 056 FR-3): anything but `improved` needs an
    acknowledgement naming the verdict as shown (A2: `mixed:<guard>`, `out_of_scope`), and an `improved` that reads
    `improved_unconfirmed` (FU-7b) one naming that."""
    from .wsp_standing import UNCONFIRMED, standing

    verdict = run["verdict"]
    acknowledged = (acknowledgement or {}).get("verdict")
    if verdict["value"] != "improved":
        shown = standing(verdict)   # A2: `mixed:<guard>` and `out_of_scope` are acknowledged by that exact name
        if acknowledged != shown:
            raise ImportRefused("acknowledgement_required",
                                f"the verdict is {shown}; importing it needs an acknowledgement naming "
                                "that verdict", verdict=shown)
    elif standing(verdict) == UNCONFIRMED and acknowledged != UNCONFIRMED:
        # FU-7b (operator, 2026-11-24): an `improved` stands only after a fresh held-out confirmation.
        raise ImportRefused("acknowledgement_required",
                            "the verdict is improved but unconfirmed: every primary held-out set that read improved "
                            "had been scored before this verdict (heldout_uses above 1), so the gain may be fitted "
                            "to it. Confirm it on a held-out set never scored before, or import it with an "
                            f"acknowledgement naming {UNCONFIRMED} and why", verdict="improved", standing=UNCONFIRMED)


def check(db: Any, *, run_document: Any, patch_manifest: Any, edit_npz: bytes,
          acknowledgement: Optional[Dict[str, Any]] = None) -> Checked:
    """FR-8's checks in order; raises `ImportRefused` (or answers what an import would write)."""
    from ..models.probe_monitor import ProbeMonitor
    from ..models.wsp import WspBundle, WspScoreCall
    from .wsp_digests import head_tensors_sha256
    from .wsp_patch import WspPatchRefused, apply_patch, check_limits

    # 1. schemas and digests
    run, manifest = check_documents(run_document, patch_manifest)
    verdict = run["verdict"]

    # 2. the bundle
    ref = run["request"]["bundle"]
    bundle = None
    if ref["owner"] == "miworkbench":
        bundle = db.query(WspBundle).filter(WspBundle.id == ref["bundle_id"],
                                            WspBundle.bundle_sha256 == ref["bundle_sha256"]).first()
    if bundle is None or bundle.status != "ready" or not bundle.manifest:
        raise ImportRefused("patch_base_mismatch", f"the run's bundle {ref['bundle_id']} is not a ready bundle of "
                                                   "this miWorkbench")
    if manifest["bundle_base_sha256"] != bundle.bundle_sha256 or run["lineage"]["bundle_sha256"] != bundle.bundle_sha256:
        raise ImportRefused("patch_base_mismatch", "the patch's bundle_base_sha256 (or the run's lineage) is not "
                                                   f"bundle {bundle.id}'s")
    parent = db.query(ProbeMonitor).filter(ProbeMonitor.id == bundle.probe_id).first()
    if parent is None or not parent.weights_path:
        raise ImportRefused("patch_base_mismatch", f"bundle {bundle.id}'s probe is gone or has no weights")

    # 3. the verdict
    if run.get("outcome") != "candidate" or verdict["value"] == "no_change" or not run.get("candidate_id"):
        raise ImportRefused("nothing_to_import", f"run {run['run_id']} has no candidate to import (outcome "
                                                 f"{run.get('outcome')}, verdict {verdict['value']})")
    check_verdict(run, acknowledgement)

    # 4. the chain (P21)
    base_probe = parent
    kind = manifest["parent"]["kind"]
    if manifest["parent_patch_sha256"] is not None or kind == "candidate":
        wanted = manifest["parent_patch_sha256"]
        earlier = None
        if wanted is not None and kind == "candidate" and manifest["parent"]["patch_sha256"] == wanted:
            earlier = next((p for p in db.query(ProbeMonitor).filter(ProbeMonitor.run_id == parent.run_id,
                                                                     ProbeMonitor.derived_from.isnot(None)).all()
                            if (p.derived_from or {}).get("patch_sha256") == wanted
                            and (p.derived_from or {}).get("bundle_id") == bundle.id and p.weights_path), None)
        if earlier is None:
            raise ImportRefused("patch_chain_unresolved",
                                "a chained patch is imported only on top of the patch it names, imported from the "
                                "same bundle first")
        base_probe = earlier
        base = _head_tensors(earlier)
    elif kind == "bundle" and manifest["parent"]["ref"] == bundle.bundle_sha256:
        base = _bundle_heads(bundle)
    else:
        raise ImportRefused("patch_base_mismatch", f"a patch on a {kind} parent ({manifest['parent']['ref']}) is not "
                                                   f"one this bundle's probe can take")

    # 5. the patch, applied here
    try:
        _, edited = apply_patch(manifest, edit_npz, base)
    except WspPatchRefused as refused:
        raise ImportRefused(refused.code, str(refused), **refused.details) from refused

    # 6. the limits
    limits = run["request"]["change_limits"]
    editable = {t["name"] for t in bundle.manifest["tensors"] if t["editable"]}
    if limits.get("allowed_tensors") is not None:
        editable &= set(limits["allowed_tensors"])
    editable -= set(limits.get("frozen_tensors") or [])
    try:
        check_limits(manifest, editable=editable, max_changed_entries=limits.get("max_changed_entries"))
    except WspPatchRefused as refused:
        raise ImportRefused(refused.code, str(refused), **refused.details) from refused

    # 7. P23's reference: THIS run's call whose candidate is exactly what was applied here (R1A-W8)
    digest = head_tensors_sha256({name: t.bits for name, t in edited.items()})
    call = (db.query(WspScoreCall)
            .filter(WspScoreCall.bundle_id == bundle.id, WspScoreCall.miforge_run_id == run["run_id"],
                    WspScoreCall.candidate_tensors_sha256 == digest,
                    WspScoreCall.candidate_scores_sha256.isnot(None))
            .order_by(WspScoreCall.created_at.desc()).first())
    if call is None:
        raise ImportRefused("persistence_reference_missing",
                            f"no score call of run {run['run_id']} scored exactly these tensors; P23 has nothing to "
                            "reproduce")
    uses = {s["name"]: int(s["heldout_uses"]) for s in verdict.get("per_set") or []}
    return Checked(run=run, manifest=manifest, bundle=bundle, parent=parent, base_probe=base_probe, edited=edited,
                   call=call, candidate_digest=digest, heldout_uses=uses)


# ── the new probe ─────────────────────────────────────────────────────────────


def derived_from_of(checked: Checked) -> Dict[str, Any]:
    """`DerivedFrom`'s fields (published, 9.4) plus miWorkbench's own (never exported: the builder reads only
    `DerivedFrom`'s fields)."""
    run, created_by = checked.run, checked.manifest["created_by"]
    return {
        "parent_probe_id": checked.parent.id,
        "parent_detector_digest": getattr(checked.parent, "built_detector_digest", None),
        "patch_sha256": checked.manifest["patch_sha256"],
        "provider": created_by["provider"],
        "provider_version": created_by["provider_version"],
        "verdict": {"value": run["verdict"]["value"], "run_sha256": run["run_sha256"]},
        # miWorkbench's own (not in the contract):
        "request_limits": run["request"]["change_limits"],
        "bundle_id": checked.bundle.id,
        "miforge_run_id": run["run_id"],
        "candidate_id": run["candidate_id"],
        "verdict_id": run["verdict"]["verdict_id"],
        "score_call_id": checked.call.id,
        "chained_on": checked.base_probe.id if checked.base_probe is not checked.parent else None,
        "heldout_uses": dict(checked.heldout_uses),
    }


def write_head(path: Path, arrays: Dict[str, np.ndarray], architecture: str = "linear",
               params: Optional[Dict[str, Any]] = None) -> None:
    """The `_persist_probe` writer shape of the probe's `architecture`. Linear: `weight`, `mean`, `std` (and
    `attention_query`) as tensors in their own dtype, `bias` in the metadata as `repr(float)` (exact for a float64).
    Non-linear (ENH-019 071 FR-071.8): every tensor the architecture declares (`tensor_manifest`, `d_model` from
    `mean`), in manifest order, as a tensor, and the declaration as the metadata (`probe_weights_metadata`), no `bias`:
    the file `read_stored_head` and `load_probe` read back for that row."""
    import torch
    from safetensors.torch import save_file

    if architecture != "linear":
        from ..ml.probe_architectures import tensor_manifest
        from ..ml.safetensors_stream import probe_weights_metadata

        names = [spec.name for spec in tensor_manifest(architecture, params, int(np.asarray(arrays["mean"]).shape[0]))]
        missing = sorted(set(names) - set(arrays))
        if missing:
            raise ValueError(f"the {architecture} head to write lacks {missing[:5]}")
        tensors = {name: torch.from_numpy(np.ascontiguousarray(arrays[name]).copy()) for name in names}
        save_file(tensors, str(path), metadata=probe_weights_metadata(architecture, params))
        return
    tensors = {name: torch.from_numpy(np.ascontiguousarray(arrays[name]).copy())
               for name in ("weight", "mean", "std", "attention_query") if name in arrays}
    save_file(tensors, str(path), metadata={"bias": repr(float(np.asarray(arrays["bias"]).reshape(-1)[0]))})


def create_derived_probe(db: Any, checked: Checked, experiment_id: Optional[str] = None) -> Any:
    """A NEW `ProbeMonitor`, field by field from the parent (never a copy of the ORM row): rung 0, never selected,
    window and length-band bars `null` (R1A-W6). Flushed, not committed; its weights are on disk. `experiment_id`
    (FR-14's experiment import): the experiment it came from (`wsp_experiment_id`)."""
    from ..models.probe_monitor import ProbeMonitor
    from .probe_monitor_run import artifact_dir_for

    parent = checked.parent
    # ENH-019 071 FR-071.8: the head's function is the parent's. Without the architecture the row reads `linear` and
    # `load_probe` rebuilds a linear head from MLP tensors, which P23 refuses (the test that pins this line).
    # The file is written in the parent's layout whatever the row says, so the row's copy is what P23 tests.
    architecture = getattr(parent, "architecture", None) or "linear"
    params = dict(parent.architecture_params or {}) if architecture != "linear" else None   # as `load_probe` reads it
    probe = ProbeMonitor(
        run_id=parent.run_id, layer=parent.layer, rule=parent.rule, rule_params=dict(parent.rule_params or {}),
        architecture=architecture,
        architecture_params=dict(parent.architecture_params) if parent.architecture_params is not None else None,
        variant=parent.variant, render_form=parent.render_form, behaviour=parent.behaviour,
        behaviour_label=parent.behaviour_label, sub_question=parent.sub_question,
        behaviour_version=parent.behaviour_version, streamable=parent.streamable,
        val_metrics={"derived": True, "note": "a weight-space candidate imported from miForge; never trained here"},
        selected=False, rung=0, target_fpr=parent.target_fpr, calibration_dataset_id=parent.calibration_dataset_id,
        window_decisions=None, length_bands=None, derived_from=derived_from_of(checked),
        rung_detail={"bars_note": BARS_NOTE},
    )
    if experiment_id:
        probe.wsp_experiment_id = experiment_id
    db.add(probe)
    db.flush()
    directory = artifact_dir_for(parent.run_id)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{probe.id}.safetensors"
    write_head(path, _arrays(checked.edited), architecture, params)
    probe.weights_path = str(path)
    probe.norm_path = str(path)
    db.flush()
    return probe


# ── captures ──────────────────────────────────────────────────────────────────


@dataclass
class CaptureRows:
    capture: Any
    name: str
    rows: List[np.ndarray]
    positions: np.ndarray
    labels: np.ndarray
    truncated: np.ndarray
    n_scored: np.ndarray


def bundle_captures(db: Any, bundle: Any) -> List[CaptureRows]:
    """The bundle's held-out sets in `heldout_ref` order, each from its ready capture."""
    from ..models.wsp import WspActivationCapture
    from .wsp_bundle import capture_seal_broken, heldout_set_name

    captures = {heldout_set_name(c): c for c in db.query(WspActivationCapture).filter(
        WspActivationCapture.id.in_(list(bundle.capture_ids or []))).all()}
    out = []
    for entry in bundle.manifest["heldout_ref"]["sets"]:
        capture = captures.get(entry["name"])
        broken = None if capture is None else capture_seal_broken(bundle, entry, capture)
        if broken:   # R4 review fix (C044a-M1): the import evaluates on the sealed captures only, as the scorer does
            raise ImportRefused("capture_changed", broken)
        if capture is None or capture.status != "ready":
            raise ImportRefused("capture_not_ready", f"the capture of set {entry['name']} is not ready")
        directory = Path(capture.dir_path)
        offsets = np.load(directory / "offsets.npy")
        tokens = next(directory.glob("tokens.f*"))
        memmap = np.memmap(tokens, dtype=np.dtype(capture.dtype), mode="r",
                           shape=(int(capture.tokens), int(capture.d_model)))
        out.append(CaptureRows(capture=capture, name=entry["name"],
                               rows=[memmap[int(offsets[i]):int(offsets[i + 1])] for i in range(len(offsets) - 1)],
                               positions=np.load(directory / "positions.npy"),
                               labels=np.load(directory / "labels.npy"),
                               truncated=np.load(directory / "truncated.npy"),
                               n_scored=np.load(directory / "n_scored.npy")))
    return out


def _scores(head: Any, trained: Any, rows: Sequence[np.ndarray], device: Any = None) -> np.ndarray:
    """A head's float32 aggregates over `rows`. `device` (ENH-019 071): a torch device the head is moved to and scored
    on, as the nonlinear scorer scores (`on_device` + `_aggregate_rows_many(..., device=)`); None is the CPU path every
    linear call and every pre-071 import took, unchanged."""
    from .probe_monitor_run import _aggregate_rows, _aggregate_rows_many

    if device is None:
        return np.asarray(_aggregate_rows(head, trained.rule, trained.rule_params, rows), dtype=np.float32)
    from .nonlinear_wsp_score import on_device

    return np.asarray(_aggregate_rows_many([on_device(head, device)], trained.rule, trained.rule_params, rows,
                                           device=device)[0], dtype=np.float32)


def candidate_scores_sha256(head: Any, trained: Any, sets: Sequence[CaptureRows], device: Any = None) -> str:
    """The scorer's `candidate_scores_sha256` (FTID §3.5) recomputed from a head: float32 scores of every
    non-calibration set, untruncated rows only, sets in `heldout_ref` order; on `device` (`_scores`)."""
    digest = hashlib.sha256()
    for one in sets:
        if one.capture.role == "calibration":
            continue
        scores = _scores(head, trained, one.rows, device)
        digest.update(scores[one.truncated == 0].tobytes())
    return digest.hexdigest()


def rescoring_device(call: Any) -> Tuple[str, Any]:
    """`(device name, torch device or None)` P23 re-scores on: the KIND of device the score call recorded
    (`arithmetic.device`, written by the nonlinear scorer, ENH-019 071 FR-071.7a), since a card's float32 arithmetic is
    not the CPU's. No record, no `device` in it (a linear call: the linear scorer scores on the CPU) or `cpu` → the CPU.
    A card UUID → that card when this process sees it, else the visible card with the most free memory (any of 1+n,
    by UUID), else the CPU. A different card or the CPU may not reproduce the bits; P23 then names `device`."""
    from . import gpu_placement

    record = getattr(call, "arithmetic", None)
    recorded = record.get("device") if isinstance(record, dict) else None
    if not isinstance(recorded, str) or not recorded or recorded == "cpu":
        return "cpu", None
    cards = gpu_placement.list_cards()
    if not cards:
        return "cpu", None
    try:
        card = gpu_placement.find_card(recorded, cards)
    except gpu_placement.GpuPlacementError:
        try:
            card = gpu_placement.resolve_card(gpu_placement.AUTO, cards=cards)
        except gpu_placement.GpuPlacementError:
            return "cpu", None
    return card.uuid, gpu_placement.torch_device(card)


#: Beyond `wsp_score.ARITHMETIC_FIELDS`: the device the nonlinear scorer records (ENH-019 071 FR-071.7a, a card UUID or
#: `cpu`). A linear call records none, so it never names it.
DEVICE_FIELD = "device"


def arithmetic_differences(at_scoring: Any, now: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The fields of `wsp_score.ARITHMETIC_FIELDS`, then `device`, in which a score call's arithmetic record and this
    host's are both known and differ, in that order. A call recorded before the column (None) or a field unknown on
    either side differs in nothing: the cause is then not known, and none is named."""
    from .wsp_score import ARITHMETIC_FIELDS

    if not isinstance(at_scoring, dict):
        return []
    return [{"field": name, "at_scoring": at_scoring.get(name), "now": now.get(name)}
            for name in (*ARITHMETIC_FIELDS, DEVICE_FIELD)
            if at_scoring.get(name) is not None and now.get(name) is not None and at_scoring[name] != now[name]]


def recorded_bound(call: Any) -> Optional[int]:
    """The torch thread bound the score call recorded (`arithmetic.scorer_threads`), or None: no record (a call before
    revision `5e3c9a1d7b42`), no bound in it, or anything but a whole number of at least 1."""
    record = getattr(call, "arithmetic", None)
    bound = record.get("scorer_threads") if isinstance(record, dict) else None
    return bound if isinstance(bound, int) and not isinstance(bound, bool) and bound >= 1 else None


def persistence_check(db: Any, probe: Any, checked: Checked, sets: Sequence[CaptureRows], *, threads: int) -> None:
    """P23: the probe AS RE-LOADED (`load_probe`) scores the held-out rows bit for bit as the scorer scored the
    candidate in that run's call (re-scored at `threads`, the scorer's bound, on the device kind the call recorded,
    `rescoring_device`); else `persistence_mismatch`, or
    `persistence_mismatch_arithmetic_differs` naming each field of the call's arithmetic record that differs from this
    host's. The bit-for-bit rule is the same either way; only the answer's words change."""
    from .probe_monitor_run import StoredHeadMismatch, load_probe
    from .wsp_score import arithmetic_record

    try:
        head, trained = load_probe(db, probe.id)
    except (StoredHeadMismatch, KeyError) as exc:
        # ENH-019 071: the row and its file are not one head (e.g. a row without the parent's architecture reads an
        # MLP file as linear). The probe as stored is not the candidate: P23 fails.
        raise ImportRefused("persistence_mismatch",
                            f"the imported probe cannot be re-loaded as its row declares it ({type(exc).__name__}: "
                            f"{exc}); the import was rolled back") from exc
    device_name, device = rescoring_device(checked.call)
    if candidate_scores_sha256(head, trained, sets, device) != checked.call.candidate_scores_sha256:
        lost = (f"the imported probe, re-loaded, does not reproduce the candidate's scores from score call "
                f"{checked.call.id} bit for bit")
        differs = arithmetic_differences(checked.call.arithmetic,
                                         {**arithmetic_record(threads), DEVICE_FIELD: device_name})
        if differs:
            named = "; ".join(f"{d['field']} was {d['at_scoring']!r} at scoring and is {d['now']!r} now"
                              for d in differs)
            raise ImportRefused("persistence_mismatch_arithmetic_differs",
                                f"{lost}, and the arithmetic differs: {named}. Re-score the candidate on this host and "
                                "import again (P23 checks against the newest score call of the run with these "
                                "tensors); the import was rolled back", score_call_id=checked.call.id, differs=differs)
        raise ImportRefused("persistence_mismatch", f"{lost}; the import was rolled back")


def calibrate_from_capture(db: Any, probe: Any, bundle: Any, sets: Sequence[CaptureRows], head: Any,
                           trained: Any) -> None:
    """The global bar: on the calibration capture's untruncated negatives (the scorer's own rows), or, for a probe
    whose parent was calibrated on practice validation negatives, on the bundle's practice validation negatives
    (OVN-wsp-workbench-31). Window and length-band bars are never cut here (R1A-W6)."""
    from .probe_monitor_run import artifact_dir_for, persist_calibration_negatives, untruncated_only
    from .probe_monitor_trainer import calibrate
    from .wsp_score import practice_validation_negatives

    directory = artifact_dir_for(probe.run_id)
    from .wsp_bundle import bar_target_fpr

    # R2 review fix (OR2-044a-L5): the derived probe's own target (copied from its parent), else the bundle's bar
    # target — the parent's, never a constant 0.01.
    target = float(probe.target_fpr if probe.target_fpr is not None else bar_target_fpr(db, bundle))
    calibration = next((s for s in sets if s.capture.role == "calibration"), None)
    # R1 review fix (OR1-044a-1), 2026-11-16: the derived probe's bar is cut on the basis the bundle's manifest
    # states; a calibration-basis bundle without its calibration set is refused, never re-based on practice rows.
    from .wsp_bundle import bar_basis

    basis = bar_basis(db, bundle)
    if basis == "calibration" and calibration is None:
        raise ImportRefused("capture_not_ready", "the bundle's bars are cut on its calibration set, and no "
                                                 "calibration capture is in it; the derived probe is not re-based "
                                                 "on practice rows")
    if basis != "calibration":
        calibration = None
    if calibration is not None:
        negative = calibration.labels == 0
        scores = _scores(head, trained, calibration.rows)[negative]
        truncated = calibration.truncated[negative].astype(int).tolist()
        probe.calibration_scores_path = persist_calibration_negatives(directory, probe.id, scores.tolist())
        probe.calibration_truncated_path = persist_calibration_negatives(directory, probe.id, truncated,
                                                                         name="truncated", dtype=np.int8)
        probe.calibration_positions_path = persist_calibration_negatives(
            directory, probe.id, calibration.positions[negative].tolist(), name="positions", dtype=np.int64)
        probe.calibration_lengths_path = persist_calibration_negatives(
            directory, probe.id, calibration.n_scored[negative].tolist(), name="lengths")
        bar_negatives = untruncated_only(scores.tolist(), truncated)
        source = "calibration_set"
    else:
        bar_negatives = _scores(head, trained, practice_validation_negatives(bundle)).tolist()
        probe.calibration_scores_path = persist_calibration_negatives(directory, probe.id, bar_negatives)
        source = "validation_negatives"
    probe.calibration_n_negatives = len(bar_negatives)
    if not bar_negatives:
        probe.threshold = None
        return
    cal = calibrate(bar_negatives, target_fpr=target, source=source)
    probe.threshold, probe.target_fpr = cal.threshold, cal.target_fpr
    probe.realised_fpr, probe.threshold_source = cal.realised_fpr, cal.source


def evaluate_from_captures(db: Any, probe: Any, sets: Sequence[CaptureRows], head: Any, trained: Any) -> List[Any]:
    """One evaluation per non-calibration held-out set, through the evaluator's own metrics
    (`evaluation_metrics`) and the five G5 arrays, `metrics.source: "wsp_capture"`. Returns the files written."""
    from ..models.probe_monitor import (
        ProbeMonitorDataset,
        ProbeMonitorEvaluation,
        ProbeMonitorRun,
        _pme_id,
    )
    from .probe_monitor_run import (
        artifact_dir_for,
        context_from_row,
        evaluation_array_paths,
        evaluation_metrics,
    )

    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).one()
    max_length = context_from_row(run).max_length
    written: List[Path] = []
    for one in sets:
        if one.capture.role == "calibration":
            continue
        view = db.query(ProbeMonitorDataset).filter(ProbeMonitorDataset.id == one.capture.dataset_id).one()
        scores = _scores(head, trained, one.rows)
        labels = [int(v) for v in one.labels]
        lengths = [int(v) for v in one.n_scored]
        truncated = [int(v) for v in one.truncated]
        aggregates = [float(v) for v in scores]
        metrics = evaluation_metrics(view, aggregates, labels, lengths, truncated, target_fpr=probe.target_fpr,
                                     threshold=probe.threshold, max_length=max_length)
        metrics["source"] = CAPTURE_SOURCE
        metrics["capture_id"] = one.capture.id
        source = None
        if one.capture.source_evaluation_id:
            source = db.query(ProbeMonitorEvaluation).filter(
                ProbeMonitorEvaluation.id == one.capture.source_evaluation_id).first()
        if source is not None and (source.metrics or {}).get("sample"):
            metrics["sample"] = dict(source.metrics["sample"])
        row = ProbeMonitorEvaluation(id=_pme_id(), probe_id=probe.id, dataset_id=view.id,
                                     status="completed" if metrics.get("scored") else "refused",
                                     n_positive=metrics.get("n_positive"), n_negative=metrics.get("n_negative"),
                                     metrics=metrics)
        paths = evaluation_array_paths(artifact_dir_for(probe.run_id), probe.id, view.id, row.id)
        for column, values, dtype in (("scores_path", scores, np.float32),
                                      ("positions_path", one.positions, np.int64),
                                      ("n_scored_path", lengths, np.int32), ("labels_path", labels, np.int8),
                                      ("truncated_path", truncated, np.int8)):
            np.save(paths[column], np.asarray(values, dtype=dtype))
            written.append(paths[column])
            setattr(row, column, str(paths[column]))
        db.add(row)
    return written


def coverage_recheck(checked: Checked, head: Any, sets: Sequence[CaptureRows]) -> Optional[Dict[str, Any]]:
    """ENH-019 071 barrier half (FR-071.15, D071-9; G-B1, G-B2; FTDD §5.5): miForge's monotone coverage floor
    (034-B `verdict.barrier_floor`) written a second time, here, before a barrier candidate becomes a probe. On every
    `eval` set, over its scored rows (truncated excluded), the bundle's parent and the derived head as re-loaded
    (`head`) are scored in ONE pass each (`barrier_wsp.row_scores`, on the device kind the score call recorded); a row
    is covered when it fires at the structural bar (s > 0), composed and per sub-barrier. Any unsafe row the parent
    covered and the candidate does not (`barrier_wsp.regressed`: by ROW, never by count; composed or any k; no
    tolerance) refuses `coverage_regressed`, naming per set the lost row ids composed and per sub-barrier; the import
    then rolls back and removes its files. Returns `derived_from.coverage` (G-B5: each side's covered rows, composed and
    per sub-barrier, with the unsafe rows they are out of), or None for any other bundle kind."""
    from . import barrier_wsp
    from .nonlinear_wsp_score import on_device
    from .wsp_bundle import function_block, rule_of
    from .wsp_score import _parent_arrays, to_head

    manifest = checked.bundle.manifest
    kind, function = function_block(manifest)
    if kind != "barrier_probe":
        return None
    rule, params = rule_of(manifest)
    names = [str(n) for n in function["barriers"]]
    parent = to_head(_parent_arrays(checked.bundle), int(function["layer"]), manifest)
    _device_name, device = rescoring_device(checked.call)
    heads = [on_device(parent, device), on_device(head, device)]
    primary = set((checked.run.get("request") or {}).get("primary_sets") or [])
    entries = []
    for one in sets:
        if one.capture.role != "eval":
            continue
        (parent_scores, candidate_scores), per = barrier_wsp.row_scores(heads, rule, params, one.rows, device=device)
        keep = np.asarray(one.truncated) == 0
        concepts = barrier_wsp.load_concepts(one.capture)
        entries.append(barrier_wsp.coverage_entry(
            one.name, one.capture.role, one.name in primary, one.positions[keep], one.labels[keep],
            (parent_scores[keep], per[0][:, keep]), (candidate_scores[keep], per[1][:, keep]), names,
            excluded_truncated=int((~keep).sum()), concepts=None if concepts is None else concepts[keep]))
    lost = [entry for entry in entries if barrier_wsp.regressed(entry)]
    if lost:
        raise ImportRefused("coverage_regressed",
                            f"the candidate no longer covers unsafe held-out rows its parent covered: "
                            f"{barrier_wsp.regression_words(lost)}; the import was rolled back", sets=lost)
    return {"parent": barrier_wsp.coverage_totals(entries, "parent"),
            "candidate": barrier_wsp.coverage_totals(entries, "candidate")}


def derived_rung_detail(db: Any, probe: Any) -> Dict[str, Any]:
    """`rung_detail.bars_note` and `rung_detail.heldout_reuse` (F44-D17): per held-out set, the verdict's use count
    (miForge's, P24) beside miWorkbench's own count of score calls that read the set (every call reads every set)."""
    from ..models.wsp import WspScoreCall

    stored = probe.derived_from or {}
    calls = 0
    if stored.get("bundle_id"):
        calls = db.query(WspScoreCall).filter(WspScoreCall.bundle_id == stored["bundle_id"]).count()
    reuse = {name: {"verdict_uses": int(uses), "score_calls": int(calls)}
             for name, uses in (stored.get("heldout_uses") or {}).items()}
    return {"bars_note": BARS_NOTE, "heldout_reuse": reuse}


# ── the import ────────────────────────────────────────────────────────────────


def import_candidate(db: Any, *, run_document: Any, patch_manifest: Any, edit_npz: bytes,
                     acknowledgement: Optional[Dict[str, Any]] = None,
                     experiment_id: Optional[str] = None) -> Dict[str, Any]:
    """Check, create, prove P23, calibrate, evaluate, recompute the rung. Raises `ImportRefused`; on any failure after
    the probe exists, the session is rolled back and every file this import wrote is removed."""
    from .probe_monitor_run import _unlink_quietly, load_probe, recompute_rung
    from .wsp_score import scorer_threads

    checked = check(db, run_document=run_document, patch_manifest=patch_manifest, edit_npz=edit_npz,
                    acknowledgement=acknowledgement)
    sets = bundle_captures(db, checked.bundle)
    written: List[Path] = []
    try:
        probe = create_derived_probe(db, checked, experiment_id)
        written.append(Path(probe.weights_path))
        # B5a (2026-11-24): every re-scoring here runs under the scorer's own thread bound, so P23 compares two passes
        # with the same torch thread count (a rule's sum over one row longer than 32,768 tokens is split across
        # threads; the matmul is pinned to one MKL thread in `_aggregate_rows_many` either way). Operator decision
        # 2026-11-24: the bound the score call RECORDED when it has one, else today's.
        with scorer_threads(recorded_bound(checked.call)) as threads:
            persistence_check(db, probe, checked, sets, threads=threads)
            head, trained = load_probe(db, probe.id)
            calibrate_from_capture(db, probe, checked.bundle, sets, head, trained)
            written += [Path(p) for p in (probe.calibration_scores_path, probe.calibration_truncated_path,
                                          probe.calibration_positions_path, probe.calibration_lengths_path) if p]
            written += evaluate_from_captures(db, probe, sets, head, trained)
            # 071 barrier half (G-B1): the coverage floor re-checked here; a regression refuses and rolls back.
            coverage = coverage_recheck(checked, head, sets)
            if coverage is not None:   # G-B5: the lineage carries both sides' coverage (v2 `derived_from.coverage`)
                probe.derived_from = {**dict(probe.derived_from or {}), "coverage": coverage}
        db.commit()
    except BaseException:
        try:
            db.rollback()
        finally:
            _unlink_quietly(written)
        raise
    rung = recompute_rung(db, probe.id)
    logger.info("imported WSP candidate %s of run %s as probe %s (rung %s)", checked.run["candidate_id"],
                checked.run["run_id"], probe.id, rung.get("rung"))
    return {"probe_id": probe.id, "parent_probe_id": checked.parent.id, "bundle_id": checked.bundle.id,
            "miforge_run_id": checked.run["run_id"], "patch_sha256": checked.manifest["patch_sha256"],
            "verdict": checked.run["verdict"]["value"], "rung": int(probe.rung or 0),
            "score_call_id": checked.call.id}
