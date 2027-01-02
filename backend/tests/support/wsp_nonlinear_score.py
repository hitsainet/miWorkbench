"""Nonlinear scoring requests for the 071 tests (FTASKS 4.x, and the import's P23 in 5.x): miForge-shaped patches over
a REAL `mlp_probe` bundle's head (`tests.support.wsp_candidate.sparse_patch`, validated against the vendored patch
schema), and `miworkbench.nonlinear-wsp-score-request/v1` bodies in miForge's own order (`wsp.evaluate.
build_nonlinear_request`: parent, candidate, the bare control, every baseline the bundle fitted, then numbered
controls)."""
from __future__ import annotations

import base64
import copy
import json
from typing import Any, Dict, List, Optional, Tuple

from src.services.wsp_patch import content_sha256, patch_sha256, validate_manifest
from tests.support.wsp_candidate import bundle_heads, sparse_patch

#: The tensor the 071 scoring tests edit: the MLP's first layer (editable; `mean`/`std` never are).
EDITED = "layers.0.weight"


def mlp_patch(bundle: Any, *, entries: List[int], delta: float = 0.25, tensor: str = EDITED,
              run_id: str = "wsp_000000000000") -> Tuple[Dict[str, Any], bytes, Dict[str, Any]]:
    """`(manifest, edit.npz bytes, edited WSP tensors)`: one sparse patch against the bundle's own tensors."""
    return sparse_patch(bundle, bundle_heads(bundle), entries=entries, delta=delta, tensor=tensor, run_id=run_id)


def redated(manifest: Dict[str, Any], created_at: str) -> Dict[str, Any]:
    """The same edit under another `created_at`: what miForge's rebuild of a stored patch can send (its digest is not
    the stored patch's, its tensors are)."""
    out = copy.deepcopy(manifest)
    out["created_at"] = created_at
    out["content_sha256"] = content_sha256(out)
    out["patch_sha256"] = patch_sha256(out)
    return validate_manifest(out)


def patch_body(manifest: Dict[str, Any], npz: bytes) -> Dict[str, Any]:
    return {"manifest": copy.deepcopy(manifest), "edit_npz_b64": base64.b64encode(npz).decode()}


def baselines_of(bundle: Any) -> List[Dict[str, Any]]:
    return [{"label": f"baseline:{k}"} for k in bundle.manifest["baselines_available"]]


def body(bundle: Any, heads: List[Dict[str, Any]], *, run_id: str = "wsr_test", patch_sha256_: Optional[str] = None,
         max_changed_entries: Optional[int] = None, **extra: Any) -> Dict[str, Any]:
    out = {"kind": "miworkbench.nonlinear-wsp-score-request/v1", "bundle_kind": bundle.bundle_kind,
           "bundle_id": bundle.id, "bundle_sha256": bundle.bundle_sha256,
           "run_ref": {"miforge_run_id": run_id, "patch_sha256": patch_sha256_,
                       "max_changed_entries": max_changed_entries},
           "heldout_ref": json.loads(json.dumps(bundle.manifest["heldout_ref"])), "heads": heads, "primary_sets": []}
    out.update(extra)
    return out


def request(bundle: Any, heads: List[Dict[str, Any]], **kwargs: Any) -> Any:
    from src.schemas.wsp_scoring import NonlinearScoreRequest

    return NonlinearScoreRequest.model_validate(body(bundle, heads, **kwargs))


def candidate_call(bundle: Any, *, entries: Tuple[int, ...] = (0,), control_entries: Tuple[int, ...] = (1,),
                   delta: float = 0.25, **kwargs: Any) -> Tuple[Any, Dict[str, Any], Dict[str, Any]]:
    """`(request, candidate manifest, candidate's edited tensors)`: a full first call (parent, candidate, control,
    every fitted baseline), the candidate bound locally (`run_ref.patch_sha256` is its patch's)."""
    manifest, npz, edited = mlp_patch(bundle, entries=list(entries), delta=delta)
    control, control_npz, _ = mlp_patch(bundle, entries=list(control_entries), delta=-delta)
    heads = [{"label": "parent"}, {"label": "candidate", "patch": patch_body(manifest, npz)},
             {"label": "control", "patch": patch_body(control, control_npz)}, *baselines_of(bundle)]
    kwargs.setdefault("patch_sha256_", manifest["patch_sha256"])
    return request(bundle, heads, **kwargs), manifest, edited
