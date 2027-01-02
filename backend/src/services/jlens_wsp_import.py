"""Import a miForge-repaired J-Lens as a NEW lens, with a partial re-gate when it is safe (056 FR-3; FTDD §5).

miForge repairs a lens exported as a `jlens_layers` bundle and returns a `miforge.wsp-patch/v1` patch whose tensors
are `lens_layer.<n>`: the parent's J at model layer n AS STORED (same dtype, same bytes), so every base hash is
reproducible from the parent's `.pt` here. Nothing miForge sends is trusted: the run and patch documents go through
044's checks (`wsp_import.check_documents`, `check_verdict`), the patch is applied here, every hash is reproduced.

**The new lens.** Staged and committed under a DERIVED lens id (I56-D3): `<parent lens id>--wsp-<first 8 hex of the
patch digest>`, as a variant of the parent's model (a model's default slot is its bare slug, so a default parent's
child is `<model>@wsp-<8hex>`). An id already taken (live, staged, archived or swapping) is refused; the parent is
never touched (its `.pt` sha256 is asserted unchanged after the commit). `wsp_derived_from.json` beside it records
`derived_from`.

**The gate path** (D17, D50): PARTIAL when the parent records a weights identity, the repair names that identity (or
none), the parent has a bound gate and a band report, and the bundle's hash list for every UNEDITED layer equals the
parent's tensor as stored (and miForge's `regate.edited_layers`, when present, names exactly the patch's layers).
Otherwise FULL, with each reason named.

* Partial: STRUCTURAL and ENVELOPE on the edited layers only (`jlens_validation.check_layers`, PD-056-8); NAMING,
  SEMANTIC, CROSS_IMPLEMENTATION and ROUND_TRIP on the whole lens (`validation.scope` says which); the edited layers'
  band rows re-measured, the others carried with the parent report's digest; the parent's gate decision and
  replication report carried; `save_gate(decided_in="wsp_partial_regate", carried=...)`.
* Full: every class on the whole lens and a whole band report; NO gate is recorded — a gate needs a replication on
  this lens file, which the operator runs (`record_jlens_gate`).

What needs a loaded model (SEMANTIC, band rows) comes from a `measurer` (the worker's, `workers/jlens_wsp_import_tasks`).
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)

PARTIAL = "partial"
FULL = "full"
DECIDED_IN = "wsp_partial_regate"
DERIVED_FROM_FILE = "wsp_derived_from.json"
BUNDLE_KIND = "jlens_layers"
LENS_PREFIX = "lens_layer."

def lens_refused(code: str, message: str, **extra: Any) -> Exception:
    """A `wsp_import.ImportRefused`: one refusal type for both imports, so the route and the task answer them alike.
    This import's own codes (`jlens_wsp_*`) are in `wsp_import.REFUSALS` beside 044's."""
    from .wsp_import import ImportRefused

    return ImportRefused(code, message, **extra)


class Measurer(Protocol):
    """What needs a loaded model. `semantic` → a SEMANTIC `CheckResult` over `layers` of the STAGED lens; `profiles`
    → a `BandReport` (`compute_band_report`) over `layers` through `jacobians`."""

    d_model: int
    n_vocab: int

    def semantic(self, service: Any, ref: Any, layers: Sequence[int]) -> Any: ...

    def profiles(self, ref: Any, jacobians: Dict[int, Any], layers: Sequence[int], control_seed: int) -> Any: ...


# ── tensors as stored ─────────────────────────────────────────────────────────


def tensor_name(layer: int) -> str:
    return f"{LENS_PREFIX}{int(layer)}"


def layer_of(name: str) -> Optional[int]:
    if not name.startswith(LENS_PREFIX):
        return None
    try:
        return int(name[len(LENS_PREFIX):])
    except ValueError:
        return None


def as_wsp_tensor(matrix: Any) -> Any:
    """A stored J (torch) as a WSP tensor over its exact bits: the dtype it is stored in, never dequantised."""
    import torch

    from .wsp_patch import WspTensor

    t = matrix.detach().to("cpu").contiguous()
    if t.dtype == torch.bfloat16:
        return WspTensor("bfloat16", t.view(torch.int16).numpy().view(np.uint16).copy())
    names = {torch.float16: "float16", torch.float32: "float32", torch.float64: "float64"}
    if t.dtype not in names:
        raise lens_refused("patch_base_mismatch", f"a lens layer stored as {t.dtype} is not a WSP tensor dtype")
    from .wsp_patch import BITS

    name = names[t.dtype]
    return WspTensor(name, t.numpy().view(BITS[name]).copy())


def as_torch(tensor: Any) -> Any:
    """The inverse of `as_wsp_tensor`: the edited bits as a torch tensor of the same dtype."""
    import torch

    if tensor.dtype == "bfloat16":
        return torch.from_numpy(tensor.bits.view(np.int16).copy()).view(torch.bfloat16)
    view = {"float16": np.float16, "float32": np.float32, "float64": np.float64}[tensor.dtype]
    return torch.from_numpy(tensor.bits.view(view).copy())


def lens_tensors(payload: Dict[int, Any]) -> Dict[str, Any]:
    return {tensor_name(layer): as_wsp_tensor(matrix) for layer, matrix in payload.items()}


def candidate_arrays(candidate_id: str, run_document: Any) -> bytes:
    """The candidate's `edit.npz`, fetched from miForge's patch-file route (the path 044's experiment import uses).

    A J-Lens patch can be a dense layer (d_model² values: 256 MiB at d_model 8192 in float32), far past the app's
    1 MiB request body and no thing to carry in a Celery message, so the route and the worker each fetch it by the
    candidate id. Its digest is not trusted here: `apply_patch` checks it against the manifest's `arrays_sha256`
    before anything is rebuilt. Raises `miforge_wsp_client.Unavailable` / `Refused` as miForge answers."""
    from .miforge_wsp_client import MiForgeWsp

    if not isinstance(run_document, dict) or run_document.get("candidate_id") != candidate_id:
        raise lens_refused("run_document_invalid", f"the run document is candidate "
                                              f"{(run_document or {}).get('candidate_id')!r}'s, not {candidate_id!r}")
    forge = MiForgeWsp()
    try:
        return forge.get_patch(candidate_id, "edit.npz")
    finally:
        forge.close()


def file_sha256(path: Path) -> str:
    """Uncached: the parent's bytes are asserted unchanged with a fresh read, never a cache hit."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ── the checks (no writes) ────────────────────────────────────────────────────


@dataclass
class LensChecked:
    run: dict
    manifest: dict
    bundle: Any
    parent: Any
    parent_sha256: str
    parent_payload: Dict[int, Any]
    edited: Dict[int, Any]                 # layer -> edited WSP tensor
    derived_key: str
    derived_slug: str
    path: str                              # PARTIAL or FULL
    full_reasons: List[Dict[str, Any]] = field(default_factory=list)
    target_identity: Optional[Dict[str, Any]] = None

    @property
    def edited_layers(self) -> List[int]:
        return sorted(self.edited)

    @property
    def carried_layers(self) -> List[int]:
        return sorted(set(self.parent_payload) - set(self.edited))

    def candidate_facts(self) -> Dict[str, Any]:
        """FR-016.58/.61/.65: what the operator is shown about the candidate (absent fields read null)."""
        verdict = self.run["verdict"]
        figures = (verdict.get("control_figures") or {}).get("candidate") or {}
        return {"verdict": verdict["value"], "acquisition": bool(verdict.get("acquisition", False)),
                "out_of_scope": verdict["value"] == "out_of_scope",
                "relative_l2": figures.get("relative_l2"), "tensor_class": figures.get("class")}


def lens_bundle(db: Any, ref: Dict[str, Any]) -> Any:
    """The run's bundle: a ready `jlens_layers` bundle of this miWorkbench, or None."""
    from ..models.wsp import WspBundle

    if ref.get("owner") != "miworkbench":
        return None
    row = db.query(WspBundle).filter(WspBundle.id == ref["bundle_id"],
                                     WspBundle.bundle_sha256 == ref["bundle_sha256"]).first()
    if row is None or row.status != "ready" or not row.manifest or row.bundle_kind != BUNDLE_KIND:
        return None
    return row


def derived_variant(parent_ref: Any, patch_sha256: str) -> str:
    from .jlens_artifact_service import check_variant

    suffix = f"wsp-{patch_sha256[:8]}"
    return check_variant(f"{parent_ref.variant}--{suffix}" if parent_ref.variant else suffix)


def derived_taken(service: Any, key: str) -> bool:
    from .jlens_artifact_service import (
        STAGING_SUFFIX,
        SUPERSEDED_SUFFIX,
        SWAP_SUFFIX,
        lens_dir_name,
    )

    name = lens_dir_name(key)
    return any((Path(service.root) / f"{name}{suffix}").exists()
               for suffix in ("", STAGING_SUFFIX, SUPERSEDED_SUFFIX, SWAP_SUFFIX))


def _identity_reasons(parent_ref: Any, target: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from . import jlens_identity

    lens = jlens_identity.lens_identity(parent_ref)
    if lens is None or jlens_identity._unidentified(lens):   # noqa: SLF001 - the one rule for "not recorded"
        return [{"reason": "parent_identity_unrecorded"}]
    if target is None:
        return []
    try:
        repaired_for = jlens_identity.WeightsIdentity.model_validate(target)
    except ValueError:
        return [{"reason": "new_weights", "detail": "the repair's target identity is unreadable"}]
    check = jlens_identity.compare(lens, repaired_for)
    if check.result != "match":
        return [{"reason": "new_weights", "changed": list(check.changed)}]
    return []


def check_lens(db: Any, service: Any, *, run_document: Any, patch_manifest: Any, edit_npz: bytes,
               acknowledgement: Optional[Dict[str, Any]] = None) -> LensChecked:
    """Every check, in order; raises `ImportRefused`. Writes nothing."""
    from .jlens_artifact_service import lens_dir_name, with_variant
    from .jlens_band_service import load_band_report, load_gate
    from .wsp_import import check_documents, check_verdict
    from .wsp_patch import WspPatchRefused, apply_patch, check_limits

    # 1. the documents (044's checks)
    run, manifest = check_documents(run_document, patch_manifest)

    # 2. the bundle and the parent lens it was cut from
    bundle = lens_bundle(db, run["request"]["bundle"])
    if bundle is None:
        raise lens_refused("jlens_wsp_bundle_unknown", f"the run's bundle {run['request']['bundle']['bundle_id']} is not "
                                                  f"a ready {BUNDLE_KIND} bundle of this miWorkbench")
    if manifest["bundle_base_sha256"] != bundle.bundle_sha256 or run["lineage"]["bundle_sha256"] != bundle.bundle_sha256:
        raise lens_refused("patch_base_mismatch", f"the patch's bundle_base_sha256 (or the run's lineage) is not bundle "
                                             f"{bundle.id}'s")
    if manifest["parent_patch_sha256"] is not None or manifest["parent"]["kind"] != "bundle" \
            or manifest["parent"]["ref"] != bundle.bundle_sha256:
        raise lens_refused("patch_base_mismatch", "a J-Lens patch is imported only on the bundle it was cut from; a "
                                             "chained patch is not imported")
    identity = bundle.manifest.get("identity") or {}
    # The bundle row names its lens (`lens_slug`, migration e056a0b10001); the manifest's `identity.artifact_id` is
    # the same id as the export wrote it (`LensSource.slug`). Both must agree: a row and manifest that name different
    # lenses are not a bundle this import can trust.
    lens_slug = getattr(bundle, "lens_slug", None) or identity.get("artifact_id")
    if identity.get("artifact_id") != lens_slug:
        raise lens_refused("jlens_wsp_bundle_unknown", f"bundle {bundle.id} names lens {lens_slug!r} but its manifest "
                                                  f"names {identity.get('artifact_id')!r}")
    parent = next((a for a in service.list_artifacts() if a.slug == lens_slug), None)
    if parent is None:
        raise lens_refused("jlens_wsp_bundle_unknown", f"bundle {bundle.id}'s lens {identity.get('artifact_id')!r} is not "
                                                  "a lens of this miWorkbench any more")
    parent_sha256 = file_sha256(parent.lens_path)
    if identity.get("lens_sha256") != parent_sha256:
        raise lens_refused("jlens_wsp_parent_changed", f"the lens {parent.slug!r} changed since bundle {bundle.id} was cut "
                                                  "from it; the patch was made against other weights",
                      slug=parent.slug)

    # 3. the verdict (044's acknowledgement rule; `out_of_scope` needs the operator's acknowledgement by that name)
    verdict = run["verdict"]
    if run.get("outcome") != "candidate" or verdict["value"] == "no_change" or not run.get("candidate_id"):
        raise lens_refused("nothing_to_import", f"run {run['run_id']} has no candidate to import (outcome "
                                           f"{run.get('outcome')}, verdict {verdict['value']})")
    check_verdict(run, acknowledgement)

    # 4. the patch, applied to the parent's tensors as stored
    payload = service._load_payload(parent)   # noqa: SLF001 - the one weights-only deserialisation point
    if payload is None:
        raise lens_refused("jlens_wsp_parent_changed", f"the lens {parent.slug!r} does not load", slug=parent.slug)
    payload = {int(k): v for k, v in payload.items()}
    base = lens_tensors(payload)
    try:
        _, tensors = apply_patch(manifest, edit_npz, base)
    except WspPatchRefused as exc:
        raise lens_refused(exc.code, str(exc), **exc.details) from exc
    edited_names = [t["name"] for t in manifest["tensors"]]
    limits = run["request"]["change_limits"]
    editable = {t["name"] for t in bundle.manifest["tensors"] if t["editable"] and layer_of(t["name"]) is not None}
    if limits.get("allowed_tensors") is not None:
        editable &= set(limits["allowed_tensors"])
    editable -= set(limits.get("frozen_tensors") or [])
    try:
        check_limits(manifest, editable=editable, max_changed_entries=limits.get("max_changed_entries"))
    except WspPatchRefused as exc:
        raise lens_refused(exc.code, str(exc), **exc.details) from exc
    edited = {layer_of(name): tensors[name] for name in edited_names}

    # 5. the derived id (I56-D3); a collision is refused
    key = with_variant(parent.model_slug, derived_variant(parent, manifest["patch_sha256"]))
    if derived_taken(service, key):
        raise lens_refused("jlens_wsp_derived_id_taken", f"a lens {key!r} already exists (live, staged, archived or "
                                                    "swapping); this patch was imported before", lens_key=key)

    # 6. the gate path (D17, D50)
    target = run["request"].get("target_weights_identity") or (run.get("regate") or {}).get("target_weights_identity")
    reasons = _identity_reasons(parent, target)
    listed = {t["name"]: t["sha256"] for t in bundle.manifest["tensors"] if layer_of(t["name"]) is not None}
    disagree = sorted(layer for layer in payload if layer not in edited
                      and listed.get(tensor_name(layer)) != base[tensor_name(layer)].sha256)
    if disagree:
        reasons.append({"reason": "hash_list_disagrees", "layers": disagree})
    regate = run.get("regate")
    if regate is not None and sorted(regate.get("edited_layers") or []) != sorted(edited):
        reasons.append({"reason": "hash_list_disagrees", "detail": "the run's regate.edited_layers are not the "
                                                                   "patch's", "layers": sorted(regate["edited_layers"])})
    gate = load_gate(parent.directory)
    if gate is None or gate.get("legacy_unbound"):
        reasons.append({"reason": "parent_gate_missing"})
    if load_band_report(parent.directory) is None:
        reasons.append({"reason": "parent_band_report_missing"})
    return LensChecked(run=run, manifest=manifest, bundle=bundle, parent=parent, parent_sha256=parent_sha256,
                       parent_payload=payload, edited=edited, derived_key=key, derived_slug=lens_dir_name(key),
                       path=FULL if reasons else PARTIAL, full_reasons=reasons, target_identity=target)


# ── the import ────────────────────────────────────────────────────────────────


def derived_from_of(checked: LensChecked) -> Dict[str, Any]:
    run, created_by = checked.run, checked.manifest["created_by"]
    return {
        "parent_slug": checked.parent.slug,
        "parent_lens_sha256": checked.parent_sha256,
        "patch_sha256": checked.manifest["patch_sha256"],
        "provider": created_by["provider"],
        "provider_version": created_by["provider_version"],
        "verdict": {"value": run["verdict"]["value"], "run_sha256": run["run_sha256"]},
        "weights_identity": checked.target_identity,
        "bundle_id": checked.bundle.id,
        "miforge_run_id": run["run_id"],
        "candidate_id": run["candidate_id"],
        "edited_layers": checked.edited_layers,
        **{k: v for k, v in checked.candidate_facts().items() if k != "verdict"},
    }


def _config_for(checked: LensChecked, derived_from: Dict[str, Any]) -> str:
    """The parent's `config.yaml`, plus `derived_from`; on new weights, the identity the lens was repaired for."""
    from .jlens_identity import ATTESTATION_KEY, CONFIG_KEY

    path = checked.parent.config_path
    lines = (Path(path).read_text().splitlines() if path and Path(path).is_file() else [])
    new_weights = any(r["reason"] == "new_weights" for r in checked.full_reasons) or (
        checked.target_identity is not None
        and any(r["reason"] == "parent_identity_unrecorded" for r in checked.full_reasons))
    drop = {"derived_from"} | ({CONFIG_KEY, ATTESTATION_KEY} if new_weights else set())
    kept = [line for line in lines if line.partition(":")[0].strip() not in drop]
    if new_weights:
        kept += [f"{CONFIG_KEY}: {json.dumps(checked.target_identity, sort_keys=True)}",
                 f"{ATTESTATION_KEY}: " + json.dumps({"basis": "wsp_repair_target",
                                                      "miforge_run_id": checked.run["run_id"]}, sort_keys=True)]
    kept.append(f"derived_from: {json.dumps(derived_from, sort_keys=True)}")
    return "\n".join(kept) + "\n"


def _n_prompts(path: Path) -> int:
    import torch

    raw = torch.load(path, map_location="cpu", weights_only=True)
    return int(raw.get("n_prompts", 0)) if isinstance(raw, dict) and "J" in raw else 0


def validate_staged(service: Any, ref: Any, checked: LensChecked, jacobians: Dict[int, Any],
                    measurer: Measurer) -> tuple:
    """`(report, scope)`. Partial: STRUCTURAL and ENVELOPE on the edited layers; the others whole."""
    from .jlens_validation import (
        LAYER_RESTRICTED,
        WHOLE_LENS,
        ValidationReport,
        check_layers,
        check_naming,
        defer_consumer_checks,
    )

    every = sorted(jacobians)
    semantic = measurer.semantic(service, ref, every)
    if checked.path == PARTIAL:
        results = [check_naming(ref.directory),
                   *check_layers(jacobians, d_model=measurer.d_model, n_vocab=measurer.n_vocab,
                                 layers=checked.edited_layers),
                   semantic]
        scope = {"restricted": {c.value: checked.edited_layers for c in LAYER_RESTRICTED},
                 "whole": [c.value for c in WHOLE_LENS]}
        return defer_consumer_checks(ValidationReport(results)), scope
    report = service.validate(ref, d_model=measurer.d_model, expected_layers=every, n_vocab=measurer.n_vocab,
                              semantic_result=semantic)
    return defer_consumer_checks(report), {"restricted": {}, "whole": [r.check.value for r in report.results]}


def band_for(ref: Any, checked: LensChecked, jacobians: Dict[int, Any], measurer: Measurer,
             control_seed: int) -> tuple:
    """`(BandReport, carried)`. Partial: the edited layers re-measured, every other row carried from the parent's
    report (`carried_from` its digest); the cross-layer CKA is carried too (it is measured on residuals, which the
    lens does not change)."""
    from .jlens_band_report import build_band_report
    from .jlens_band_service import BAND_REPORT_FILENAME, load_band_report, profile_from_dict

    if checked.path == FULL:
        return measurer.profiles(ref, jacobians, sorted(jacobians), control_seed), None
    parent_report = load_band_report(checked.parent.directory)
    measured = measurer.profiles(ref, jacobians, checked.edited_layers, control_seed)
    fresh = {p.layer: p for p in measured.profiles}
    carried_rows = [profile_from_dict(p) for p in parent_report["profiles"]
                    if int(p["layer"]) not in fresh]
    profiles = sorted([*carried_rows, *fresh.values()], key=lambda p: p.layer)
    cka = {int(i): {int(j): v for j, v in row.items()}
           for i, row in (parent_report.get("cross_layer_cka") or {}).items()}
    report = build_band_report(model_id=parent_report.get("model_id") or measured.model_id, profiles=profiles,
                               control_seed=control_seed, cross_layer_cka=cka)
    carried = {"layers": sorted(p.layer for p in carried_rows), "from_slug": checked.parent.slug,
               "from_band_report_sha256": file_sha256(Path(checked.parent.directory) / BAND_REPORT_FILENAME),
               "cross_layer_cka": "carried: measured on residuals, which the lens does not change"}
    return report, carried


def import_lens_candidate(db: Any, service: Any, *, run_document: Any, patch_manifest: Any, edit_npz: bytes,
                          measurer: Measurer, acknowledgement: Optional[Dict[str, Any]] = None,
                          control_seed: Optional[int] = None, decided_by: str = "operator",
                          approval_id: Optional[str] = None) -> Dict[str, Any]:
    """Check, stage, validate, band, commit, gate. Raises `ImportRefused`; nothing is left staged on a refusal, and
    the parent's bytes are never changed."""
    from . import jlens_identity
    from .jlens_band_report import GateDecision, GateRecord
    from .jlens_band_service import (
        BAND_REPORT_FILENAME,
        load_band_report,
        load_gate,
        save_band_report,
        save_gate,
    )

    checked = check_lens(db, service, run_document=run_document, patch_manifest=patch_manifest, edit_npz=edit_npz,
                         acknowledgement=acknowledgement)
    parent_report = load_band_report(checked.parent.directory)
    parent_gate = load_gate(checked.parent.directory)   # read before anything is written
    seed = control_seed if control_seed is not None else (parent_report or {}).get("control_seed")
    if seed is None:
        raise lens_refused("jlens_band_report_seed_missing", "the parent's band report records no control seed and none "
                                                        "was given; the re-measured rows need one")
    derived_from = derived_from_of(checked)
    jacobians = dict(checked.parent_payload)
    for layer, tensor in checked.edited.items():
        jacobians[layer] = as_torch(tensor)

    staged = service.write_staged(checked.derived_key, jacobians, _config_for(checked, derived_from),
                                  replace_staged=False, n_prompts=_n_prompts(checked.parent.lens_path))
    try:
        (Path(staged.directory) / DERIVED_FROM_FILE).write_text(json.dumps(derived_from, indent=2, sort_keys=True))
        report, scope = validate_staged(service, staged, checked, jacobians, measurer)
        if not report.serviceable:
            raise lens_refused("jlens_wsp_validation_failed", f"the repaired lens fails validation: {report.summary()}",
                          validation=report.summary(), scope=scope)
        band, carried = band_for(staged, checked, jacobians, measurer, int(seed))
        save_band_report(staged.directory, band,
                         identity=measurer_identity(measurer),
                         provenance={k: (parent_report or {}).get(k)
                                     for k in ("prompts_source", "disjoint_from_fit_corpus")},
                         carried=carried)
        final = service.commit(checked.derived_key, report)
    except BaseException:
        shutil.rmtree(service.staging_dir(checked.derived_key), ignore_errors=True)
        raise

    gate_answer: Optional[Dict[str, Any]] = None
    if checked.path == PARTIAL:
        decision = GateDecision(parent_gate["decision"])
        replication = (parent_gate.get("bound") or {}).get("replication_report_id")
        # The parent's decision is CARRIED, not re-derived from findings: build the record with it directly (as
        # services/jlens_gate.py rebuilds a stored one), so no GateDecision comparison lives outside is_blocking().
        record = GateRecord(
            model_id=band.model_id, band_report=band, decision=decision,
            rationale=(f"Partial re-gate after a WSP repair of layers {checked.edited_layers}: layers "
                       f"{carried['layers']} are bit-identical to {checked.parent.slug!r} and their band rows are "
                       f"carried; the parent's decision ({decision.value}) and replication report carried."),
            replication_report_id=replication)
        lens = jlens_identity.lens_identity(final)
        bound = {"lens_sha256": file_sha256(final.lens_path),
                 "band_report_sha256": file_sha256(Path(final.directory) / BAND_REPORT_FILENAME),
                 "replication_report_id": replication,
                 "identity": None if lens is None else lens.model_dump(mode="json")}
        gate_carried = {**carried, "parent_gate_decided_at": parent_gate.get("decided_at"),
                        "parent_lens_sha256": checked.parent_sha256, "edited_layers": checked.edited_layers}
        save_gate(final.directory, record, bound=bound, decided_by=decided_by, approval_id=approval_id,
                  decided_in=DECIDED_IN, carried=gate_carried)
        gate_answer = {"decision": record.decision.value, "decided_in": DECIDED_IN, "carried": gate_carried}

    after = file_sha256(checked.parent.lens_path) if Path(checked.parent.lens_path).is_file() else None
    if after != checked.parent_sha256:   # never expected: the parent is only ever read
        raise RuntimeError(f"the parent lens {checked.parent.slug!r} changed during the import")
    logger.info("imported WSP lens candidate %s of run %s as %s (%s gate)", checked.run["candidate_id"],
                checked.run["run_id"], final.slug, checked.path)
    return {
        "slug": final.slug, "parent_slug": checked.parent.slug, "parent_lens_sha256": checked.parent_sha256,
        "lens_sha256": file_sha256(final.lens_path), "derived_from": derived_from, "gate_path": checked.path,
        "full_gate_reasons": checked.full_reasons, "edited_layers": checked.edited_layers,
        "carried_layers": checked.carried_layers if checked.path == PARTIAL else [],
        "validation": {"summary": report.summary(), "scope": scope}, "gate": gate_answer,
        **checked.candidate_facts(),
    }


def measurer_identity(measurer: Any) -> Optional[Dict[str, Any]]:
    """The band report's identity fields, when the measurer knows them (the worker's does)."""
    fields = getattr(measurer, "identity_fields", None)
    return fields() if callable(fields) else None


def read_derived_from(ref: Any) -> Optional[Dict[str, Any]]:
    """A lens's `wsp_derived_from.json`, or None: no such file (not a WSP import), or one that does not read as an
    object (logged; never shown as a parent it cannot name)."""
    path = Path(ref.directory) / DERIVED_FROM_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        logger.warning("lens %s has an unreadable %s: %s", getattr(ref, "slug", "?"), DERIVED_FROM_FILE, exc)
        return None
    return data if isinstance(data, dict) else None
