"""Seeded random controls of the same norm (feature 057, FTID sections 5 and 7; FR-057.29, Q12).

Control kinds (058's list): `random_direction_same_norm`, `reversed_direction`, `random_subspace_same_norm`.

* `random_direction_same_norm(v, seed, layer)`: one Gaussian direction scaled to ‖v‖; the generator is seeded with
  `seed * 1_000_003 + layer`, so each layer of one run gets its own direction and a run is reproducible.
* `random_subspace_same_norm(rows, seed)`: k ORTHONORMAL random directions (QR of a Gaussian d×k matrix), each scaled
  to the norm of the matching input row. Independent Gaussian rows are only nearly orthogonal; at k comparable to d
  their cosines are not small (finding T5 measured −0.165 between two control rows), so a k-direction control was
  not the subspace it claimed to be. Construction name `qr_gaussian/1` (after arXiv 2612.08118).
"""
from __future__ import annotations

import torch

#: The construction recorded beside a subspace control.
SUBSPACE_CONSTRUCTION = "qr_gaussian/1"
#: The two seeds every control is run under (057 FTDD section 9).
CONTROL_SEEDS = (0, 1)


def random_direction_same_norm(v: torch.Tensor, seed: int, layer: int) -> torch.Tensor:
    """`g ~ N(0, I)` from `torch.Generator().manual_seed(seed * 1_000_003 + layer)`, returned as `g · ‖v‖ / ‖g‖`."""
    flat = v.detach().to(torch.float32).reshape(-1)
    generator = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(layer))
    g = torch.randn(flat.shape[0], generator=generator, dtype=torch.float32)
    return (g * (torch.linalg.norm(flat) / torch.linalg.norm(g))).reshape(v.shape)


def random_subspace_same_norm(rows: torch.Tensor, seed: int) -> torch.Tensor:
    """rows [k, d], k <= d. G ~ N(0,1)^{d×k} (torch.Generator seeded); Q, _ = torch.linalg.qr(G) (reduced);
    returns ‖rows_w‖ · Q[:, w]^T for each row w. Construction name: qr_gaussian/1 (after arXiv 2612.08118)."""
    if rows.dim() != 2:
        raise ValueError(f"rows must be [k, d], got shape {tuple(rows.shape)}")
    k, d = int(rows.shape[0]), int(rows.shape[1])
    if k < 1 or k > d:
        raise ValueError(f"a random subspace needs 1 <= k <= d, got k={k}, d={d}")
    generator = torch.Generator().manual_seed(int(seed))
    g = torch.randn(d, k, generator=generator, dtype=torch.float64)
    q, _ = torch.linalg.qr(g, mode="reduced")
    norms = torch.linalg.norm(rows.detach().to(torch.float64), dim=-1, keepdim=True)
    return (q.T * norms).to(torch.float32)
