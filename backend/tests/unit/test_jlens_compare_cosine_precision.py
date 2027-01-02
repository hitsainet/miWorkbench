"""The lens comparison's cosine must stay a cosine on full-size layers (live 2026-12-15 read 1.0032)."""
import torch

from src.services.jlens_lens_compare import compare_layer


def _pair():
    g = torch.Generator().manual_seed(0)
    b = torch.randn(4096, 4096, generator=g) * 0.01 + 0.02
    a = b + torch.randn(4096, 4096, generator=g) * 1e-4
    return a, b


def test_cosine_of_near_identical_full_size_layers_never_exceeds_one():
    a, b = _pair()
    row = compare_layer(a, b, top_k=4)
    assert row["cosine"] <= 1.0
    # and it agrees with the relative difference it sits beside: cos = (na^2 + nb^2 - d^2) / (2 na nb)
    na, nb = a.double().norm(), b.double().norm()
    d = (a.double() - b.double()).norm()
    expected = float((na**2 + nb**2 - d**2) / (2 * na * nb))
    assert abs(row["cosine"] - expected) < 1e-9


def test_cosine_of_a_layer_with_itself_is_one():
    _, b = _pair()
    assert abs(compare_layer(b, b, top_k=4)["cosine"] - 1.0) < 1e-12
