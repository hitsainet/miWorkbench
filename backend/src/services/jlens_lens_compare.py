"""Compare two lenses' J matrices, layer by layer (Part C gap 5, 2026-12-13).

Part C asked how close the reference (Neuronpedia) lens is to ours per layer and no tool could say. For every layer
both lenses cover this measures, on the TRUE matrices (each stored matrix times its recorded `layer_scales` factor, so
a lens stored with a rescale compares as what the readout uses):

* `cosine`: cosine of the two flattened matrices (1 = same direction in matrix space; scale-free);
* `relative_frobenius`: ``||J_a - J_b||_F / ||J_b||_F`` (0 = identical; ``b`` is the reference);
* `norm_ratio`: ``||J_a||_F / ||J_b||_F``;
* `subspace_overlap`: the mean squared cosine of the principal angles between the two top-``k`` left singular
  subspaces, ``||U_a^T U_b||_F^2 / k`` (1 = the same k-dimensional output subspace, about k/d for random ones). The
  singular vectors come from a randomised SVD (`torch.svd_lowrank`, a fixed seed, so a re-run reproduces them).

Layers only one lens covers are listed, not compared. Nothing here is a verdict: it describes the matrices.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional

import torch

#: Oversampling for the randomised SVD; a few extra directions make the top-k reliable.
OVERSAMPLE = 8
SVD_SEED = 0


def _true(matrix: torch.Tensor, scale: Optional[float], device: str) -> torch.Tensor:
    m = matrix.to(device=device, dtype=torch.float32)
    return m * float(scale) if scale not in (None, 1, 1.0) else m


def _top_left_singular(m: torch.Tensor, k: int) -> torch.Tensor:
    k = max(1, min(k, min(m.shape)))
    if min(m.shape) <= k + OVERSAMPLE:
        u, _, _ = torch.linalg.svd(m, full_matrices=False)
        return u[:, :k]
    gen_state = torch.random.get_rng_state()
    torch.manual_seed(SVD_SEED)
    try:
        u, _, _ = torch.svd_lowrank(m, q=k + OVERSAMPLE, niter=4)
    finally:
        torch.random.set_rng_state(gen_state)
    return u[:, :k]


def compare_layer(a: torch.Tensor, b: torch.Tensor, top_k: int) -> Dict[str, Any]:
    if a.shape != b.shape:
        return {"comparable": False, "reason": f"shapes differ: {tuple(a.shape)} vs {tuple(b.shape)}"}
    # float64 for the reductions: a float32 dot over 16.7M entries (4096x4096) drifts by ~1e-3 relative while
    # vector_norm stays accurate, so identical-direction layers read cosine > 1 (1.0032 live, 2026-12-15).
    fa, fb = a.reshape(-1).double(), b.reshape(-1).double()
    na, nb = torch.linalg.vector_norm(fa), torch.linalg.vector_norm(fb)
    cosine = float(fa @ fb / (na * nb)) if na > 0 and nb > 0 else None
    rel = float(torch.linalg.vector_norm(fa - fb) / nb) if nb > 0 else None
    ua, ub = _top_left_singular(a, top_k), _top_left_singular(b, top_k)
    k = min(ua.shape[1], ub.shape[1])
    overlap = float((ua[:, :k].T @ ub[:, :k]).pow(2).sum() / k)
    return {"comparable": True, "cosine": cosine, "relative_frobenius": rel,
            "norm_ratio": float(na / nb) if nb > 0 else None, "subspace_overlap": overlap, "subspace_k": k}


def compare(a: Dict[int, torch.Tensor], b: Dict[int, torch.Tensor], *, scales_a: Optional[Dict[int, float]] = None,
            scales_b: Optional[Dict[int, float]] = None, layers: Optional[Iterable[int]] = None, top_k: int = 16,
            device: str = "cpu", on_layer: Optional[Callable[[int, int], None]] = None) -> Dict[str, Any]:
    """Per shared layer figures, the layers only one lens covers, and the means over compared layers."""
    shared = sorted(set(a) & set(b))
    if layers is not None:
        wanted = set(int(l) for l in layers)
        shared = [l for l in shared if l in wanted]
    rows: List[Dict[str, Any]] = []
    for i, layer in enumerate(shared):
        if on_layer is not None:
            on_layer(i, len(shared))
        figures = compare_layer(_true(a[layer], (scales_a or {}).get(layer), device),
                                _true(b[layer], (scales_b or {}).get(layer), device), top_k)
        rows.append({"layer": layer, **figures})
    compared = [r for r in rows if r.get("comparable")]

    def mean(key: str) -> Optional[float]:
        values = [r[key] for r in compared if r.get(key) is not None]
        return sum(values) / len(values) if values else None

    return {
        "layers": rows,
        "only_in_a": sorted(set(a) - set(b)),
        "only_in_b": sorted(set(b) - set(a)),
        "top_k": top_k,
        "device": device,
        "mean": {k: mean(k) for k in ("cosine", "relative_frobenius", "norm_ratio", "subspace_overlap")},
        "note": ("Descriptive, not a verdict. relative_frobenius is ||J_a - J_b|| / ||J_b|| (lens_b the reference); "
                 "subspace_overlap is the mean squared cosine of the principal angles between the top-k left "
                 "singular subspaces (about k/d_model for unrelated matrices). Matrices are compared as the readout "
                 "uses them (stored matrix times its recorded layer scale)."),
    }
