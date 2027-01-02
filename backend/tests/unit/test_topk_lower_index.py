"""057 FR-057.7: ``topk_lower_index`` keeps topk's choice except on a row with a nonzero tie at the k-th value, which
goes through the dense lower-index rule; both paths give the dense rule's answer (CI 2026-12-18 memory fix)."""
from __future__ import annotations

import torch

from src.ml.sparse_autoencoder import _topk_lower_index_dense, topk_lower_index


def test_it_equals_the_dense_rule_with_ties_zeros_and_plain_rows():
    torch.manual_seed(0)
    z = torch.relu(torch.randn(64, 50))
    z[3] = 0.0                         # every code zero: ties at value 0
    z[5, :10] = 2.0                    # a nonzero tie wider than k
    z[7] = torch.tensor([1.0] * 50)    # the whole row tied
    z[9, [4, 30, 40]] = 9.0            # a tie entirely inside the kept set
    for k in (1, 3, 8):
        assert torch.equal(topk_lower_index(z, k), _topk_lower_index_dense(z, k)), k


def test_a_nonzero_tie_goes_to_the_lower_indices():
    z = torch.tensor([[0.5, 2.0, 2.0, 2.0, 2.0, 0.1]])
    assert topk_lower_index(z, 2).tolist() == [[0.0, 2.0, 2.0, 0.0, 0.0, 0.0]]
