"""057 FR-057.44: the extraction worker records `residual_norm_reference` (mean |h| over the encoded, non-pad
positions, raw residual, float64), and the feature answer carries `steering_scale`; an extraction before 057 answers
null with `residual_norm_source: "not_recorded"`.

NC: skip the statistic in the extraction worker (the `residual_norm.add` line); the wiring test fails.
"""
import ast
import inspect
import textwrap

import pytest
import torch

from src.services import steering_scale
from src.services.steering_scale import ResidualNormAccumulator


def test_mean_norm_of_the_captured_vectors_within_1e_4():
    g = torch.Generator().manual_seed(0)
    samples = [torch.randn(n, 16, generator=g) * 3 for n in (5, 9, 1)]
    acc = ResidualNormAccumulator()
    for s in samples:
        acc.add(s)
    allv = torch.cat(samples)
    assert acc.count == 15
    assert acc.mean == pytest.approx(float(allv.double().norm(dim=-1).mean()), abs=1e-4)
    assert acc.statistics(7) == {"residual_norm_reference": acc.mean, "residual_norm_positions": 15,
                                 "residual_norm_layer": 7}


def test_steering_scale_before_and_after_057():
    old = steering_scale.steering_scale(1.2, {"total_features": 3})
    assert old == {"decoder_norm": 1.2, "residual_norm_reference": None, "residual_norm_layer": None,
                   "residual_norm_source": "not_recorded", "n_positions": 0}
    new = steering_scale.steering_scale(1.2, {"residual_norm_reference": 40.5, "residual_norm_positions": 900,
                                              "residual_norm_layer": 6})
    assert new == {"decoder_norm": 1.2, "residual_norm_reference": 40.5, "residual_norm_layer": 6,
                   "residual_norm_source": "extraction_encoded_positions", "n_positions": 900}


def test_the_extraction_worker_adds_each_samples_valid_positions():
    """Wiring, by AST: in `extract_features_for_sae`, `residual_norm.add(sample_activations)` is called right after the
    sample is cut to its actual length, and the statistics dict spreads `residual_norm.statistics(...)`."""
    from src.services import extraction_service

    tree = ast.parse(textwrap.dedent(inspect.getsource(extraction_service.ExtractionService.extract_features_for_sae)))
    adds = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == "add" and isinstance(n.func.value, ast.Name) and n.func.value.id == "residual_norm"]
    assert len(adds) == 1 and isinstance(adds[0].args[0], ast.Name) and adds[0].args[0].id == "sample_activations"
    spreads = [n for n in ast.walk(tree) if isinstance(n, ast.Dict) and any(
        k is None and isinstance(v, ast.Call) and getattr(v.func, "attr", "") == "statistics"
        for k, v in zip(n.keys, n.values))]
    assert len(spreads) == 1, "the final statistics carry the reference"
