"""057 FR-057.1 (review of 057-B, M21): an evaluation of a row that stored no λ builds the SAE with the advice table's
λ, 5/D for standard_anthropic, not the old 5e-4 fallback."""
from __future__ import annotations

import pytest


@pytest.mark.parametrize("d_model", [64, 128])
def test_an_anthropic_row_with_no_l1_gets_five_over_d(d_model):
    from src.services.training_evaluation import build_sae_for_training

    sae = build_sae_for_training({"architecture_type": "standard_anthropic"}, d_model, 4 * d_model)
    assert sae.l1_alpha == pytest.approx(5.0 / d_model)


def test_a_stated_l1_is_kept():
    from src.services.training_evaluation import build_sae_for_training

    sae = build_sae_for_training({"architecture_type": "standard_anthropic", "l1_alpha": 0.25}, 64, 256)
    assert sae.l1_alpha == pytest.approx(0.25)
