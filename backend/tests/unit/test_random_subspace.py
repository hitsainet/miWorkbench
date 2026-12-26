"""057 FR-057.29 (T5): `random_subspace_same_norm` keeps each row's norm and returns orthogonal rows; the J-Lens
intervention control (`build_control`) is built from it (FTID section 7).

Mutation control (FR NC): skip the QR step and the orthogonality test fails.
"""
from __future__ import annotations

import pytest
import torch

from src.ml.random_controls import (
    CONTROL_SEEDS, SUBSPACE_CONSTRUCTION, random_direction_same_norm, random_subspace_same_norm)
from src.services import jlens_intervention


def _rows(k=6, d=8, seed=5):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(k, d, generator=g) * torch.arange(1, k + 1).unsqueeze(1)


def test_keeps_each_rows_norm():
    rows = _rows()
    out = random_subspace_same_norm(rows, seed=0)
    assert torch.allclose(out.norm(dim=-1), rows.norm(dim=-1), atol=1e-5)


def test_rows_are_orthogonal_within_1e_5():
    """k close to d is where independent Gaussian rows are far from orthogonal (T5: cos −0.165)."""
    out = random_subspace_same_norm(_rows(k=8, d=8), seed=0)
    unit = out / out.norm(dim=-1, keepdim=True)
    gram = unit @ unit.T
    assert torch.allclose(gram, torch.eye(8), atol=1e-5)


def test_same_seed_same_output_and_seeds_differ():
    rows = _rows()
    assert torch.equal(random_subspace_same_norm(rows, 0), random_subspace_same_norm(rows, 0))
    assert not torch.equal(random_subspace_same_norm(rows, 0), random_subspace_same_norm(rows, 1))


def test_refuses_k_above_d():
    with pytest.raises(ValueError):
        random_subspace_same_norm(torch.ones(5, 4), 0)


def test_random_direction_same_norm_matches_the_ftid_generator():
    v = torch.tensor([3.0, 4.0, 0.0])
    out = random_direction_same_norm(v, seed=1, layer=7)
    g = torch.randn(3, generator=torch.Generator().manual_seed(1 * 1_000_003 + 7))
    assert torch.allclose(out, g * (5.0 / g.norm()), atol=1e-6)
    assert out.norm().item() == pytest.approx(5.0, abs=1e-5)


def test_constants():
    assert CONTROL_SEEDS == (0, 1) and SUBSPACE_CONSTRUCTION == "qr_gaussian/1"
    from src.workers.jlens_intervention_tasks import CONTROL_CONSTRUCTION

    assert SUBSPACE_CONSTRUCTION in CONTROL_CONSTRUCTION
    assert jlens_intervention.ControlSpec(k=1, seed=0).construction == SUBSPACE_CONSTRUCTION


def test_build_control_is_the_unit_norm_subspace():
    """`build_control` calls `random_subspace_same_norm` with unit-norm rows: unit, orthogonal, reproducible."""
    out = jlens_intervention.build_control(k=4, seed=3, d_model=6)
    assert torch.allclose(out.norm(dim=-1), torch.ones(4), atol=1e-5)
    assert torch.allclose(out @ out.T, torch.eye(4), atol=1e-5)
    assert torch.equal(out, random_subspace_same_norm(torch.ones(4, 6) / 6 ** 0.5, 3))
