"""A.6's geometric gate: low kappa is OUTSIDE, high kappa goes on to the depth rule (2026-12-25).

Live, before this: an L19 SAE's 64 features all counted J-aligned with kappa from 0.10 to 39.1, because
alignment only asked that a kurtosis EXIST. The fixture mixes noise rows (kappa near 0) with spiky rows (kappa
in the tens), so a classifier that ignores kappa gives one class and this one gives two.
"""
import torch

from src.services import jlens_annotation_store as store
from src.services.jlens_annotation import WorkspaceClass, kappa_null_threshold

D = 48


class Identity:
    lens_type = "jacobian"

    def apply(self, v, layer):
        return v


class Bands:
    boundaries = {"workspace_start": 0, "motor_start": 10}


class Tok:
    def decode(self, ids):
        return "".join(f" t{i}" for i in ids)


def _dictionary():
    g = torch.Generator().manual_seed(7)
    noise = torch.randn(200, D, generator=g)
    spiky = torch.randn(2, D, generator=g) * 0.05
    spiky[0, 3] = 5.0
    spiky[1, 11] = -5.0
    spiky[1, 12] = 5.0
    return torch.cat([spiky, noise])


def _sweep(threshold):
    return store.annotate_rows(
        directions=_dictionary(), indices=[0, 1, 2, 3, 4], labels={}, unembedding=torch.eye(D), tokenizer=Tok(),
        transport=Identity(), layer=3, sae_id="s", surface="decoder", band_report=Bands(), kappa_threshold=threshold,
    )


def test_null_threshold_sits_between_noise_and_spikes():
    null = kappa_null_threshold(_dictionary(), Identity(), torch.eye(D), 3)
    assert null["threshold"] == 1.5 * null["null_max"]
    rows = _sweep(None)
    kappas = [r["lens_kurtosis"] for r in rows]
    assert min(kappas[:2]) > null["threshold"] > max(kappas[2:])


def test_low_kappa_features_are_outside_high_kappa_are_classified():
    threshold = kappa_null_threshold(_dictionary(), Identity(), torch.eye(D), 3)["threshold"]
    classes = [r["workspace_class"] for r in _sweep(threshold)]
    assert classes == ["workspace", "workspace", "outside", "outside", "outside"]


def test_null_is_reproducible_from_its_seed():
    a = kappa_null_threshold(_dictionary(), Identity(), torch.eye(D), 3, seed=1)
    b = kappa_null_threshold(_dictionary(), Identity(), torch.eye(D), 3, seed=1)
    assert a == b


def test_placeholder_labels_are_not_labels():
    assert store.label_words("feature_00013") == []
    assert store.label_words("empty_feature") == []
    assert store.label_words("time of day") == ["time", "of", "day"]
    rows = store.annotate_rows(
        directions=_dictionary(), indices=[0], labels={0: "feature_00000"}, unembedding=torch.eye(D), tokenizer=Tok(),
        transport=Identity(), layer=3, sae_id="s", surface="decoder",
    )
    assert rows[0]["has_disagreement"] is False and rows[0]["disagreement_score"] is None


def test_null_matches_covariance_not_the_mean():
    """A dictionary-wide offset (a shared bias direction) is not covariance; the null must ignore it, or a
    common component inflates every null kappa and the gate passes nothing."""
    rows = _dictionary()
    offset = torch.zeros(D)
    offset[0] = 50.0
    plain = kappa_null_threshold(rows, Identity(), torch.eye(D), 3)
    shifted = kappa_null_threshold(rows + offset, Identity(), torch.eye(D), 3)
    assert abs(plain["threshold"] - shifted["threshold"]) < 1e-3
