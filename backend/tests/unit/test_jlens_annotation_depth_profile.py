"""A sweep's behavioural class must vary by FEATURE, not be a constant of the SAE (2026-12-25).

Live: an L19 Llama SAE swept through a lens with bands workspace 16..30 / motor 31 came back 64/64 `workspace`,
all j_aligned, `distribution_plausible: false`. Nothing produced a depth profile, so every feature was classified by
the SAE's own layer. These fixtures do NOT agree by construction: the two features peak at different layers, and the
baselines rise with depth so a raw (un-baselined) argmax gives a different answer than the baselined one.
"""
import json

import torch

from src.services import jlens_annotation_store as store
from src.services import jlens_sweep_lens
from src.services.jlens_annotation import (
    WorkspaceClass,
    measure_depth_profile,
    summarise_distribution,
)

D = 64
LAYERS = list(range(7))
BOUNDS = {"workspace_start": 2, "motor_start": 5}
# Rising with depth, as on the live lens (0.2 -> 2.1); layer 6 is high.
BASELINES = {0: 0.2, 1: 0.2, 2: 0.3, 3: 0.3, 4: 0.5, 5: 1.0, 6: 6.0}


class LayeredTransport:
    """apply(v, l) = diag(gain_l) @ v; coord 0 is amplified at layer 6 (motor), coord 1 at layer 3 (workspace)
    and, less sharply in excess-of-baseline terms, at layer 6 too."""

    lens_type = "jacobian"

    def __init__(self):
        self.gains = {l: torch.ones(D) for l in LAYERS}
        self.gains[6][0] = 20.0
        self.gains[3][1] = 8.0
        self.gains[6][1] = 9.0

    def apply(self, v, layer):
        return self.gains[layer] * v

    def covers(self, layers):
        return [l for l in layers if l in self.gains]


class Bands:
    boundaries = BOUNDS
    baselines = BASELINES


class Tok:
    def decode(self, ids):
        return "".join(f" t{i}" for i in ids)

    def convert_ids_to_tokens(self, ids):
        return [f"t{i}" for i in ids]


def _directions():
    spread = torch.sin(torch.arange(D, dtype=torch.float32))  # a non-degenerate readout at every layer
    base = torch.stack([spread.clone(), spread.clone()])
    base[0, 0] = 1.0  # feature 0: reads sharply at layer 6
    base[1, 1] = 1.0  # feature 1: raw peak at layer 6, but EXCESS over baseline peaks at layer 3
    return base


def test_sweep_classes_vary_by_feature_not_by_sae_layer():
    rows = store.annotate_rows(
        directions=_directions(), indices=[0, 1], labels={}, unembedding=torch.eye(D), tokenizer=Tok(),
        transport=LayeredTransport(), layer=3, sae_id="s", surface="decoder", band_report=Bands(),
    )
    classes = [r["workspace_class"] for r in rows]
    assert classes == [WorkspaceClass.MOTOR.value, WorkspaceClass.WORKSPACE.value]


def test_depth_profile_is_excess_over_baseline_from_the_sae_layer_up():
    profile = measure_depth_profile(_directions()[1], LayeredTransport(), torch.eye(D), layer=3, band_report=Bands())
    assert sorted(profile) == [3, 4, 5, 6]  # never below the layer the direction is written at
    raw6 = profile[6] + BASELINES[6]
    raw3 = profile[3] + BASELINES[3]
    assert raw6 > raw3  # raw argmax would say motor ...
    assert max(profile, key=profile.get) == 3  # ... the baselined one says workspace


def test_no_baselines_keeps_the_layer_fallback():
    class Bare:
        boundaries = BOUNDS

    assert measure_depth_profile(_directions()[0], LayeredTransport(), torch.eye(D), layer=3, band_report=Bare()) is None


def test_band_report_for_loads_per_layer_baselines(tmp_path):
    (tmp_path / "band-report.json").write_text(json.dumps({
        "boundaries": BOUNDS,
        "profiles": [{"layer": l, "kurtosis": k} for l, k in BASELINES.items()] + [{"layer": 9, "kurtosis": None}],
    }))
    ref = type("Ref", (), {"directory": tmp_path})()
    bands = jlens_sweep_lens.band_report_for(jlens_sweep_lens.SweepLens(ref=ref, lens_id="x", layers=LAYERS))
    assert bands.boundaries == BOUNDS
    assert bands.baselines == BASELINES


def test_summary_is_no_longer_all_aligned():
    rows = store.annotate_rows(
        directions=_directions(), indices=[0, 1], labels={}, unembedding=torch.eye(D), tokenizer=Tok(),
        transport=LayeredTransport(), layer=3, sae_id="s", surface="decoder", band_report=Bands(),
    )
    from src.services.jlens_annotation import FeatureAnnotation

    summary = summarise_distribution([
        FeatureAnnotation(feature_id=str(r["feature_index"]), layer=r["layer"], lens_kurtosis=r["lens_kurtosis"],
                          workspace_class=WorkspaceClass(r["workspace_class"])) for r in rows])
    assert summary["motor"] == 1.0 and summary["j_aligned"] == 1.0
