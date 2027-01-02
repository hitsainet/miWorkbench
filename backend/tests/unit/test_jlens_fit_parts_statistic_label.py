"""list_jlens_fit_parts labels which per-prompt statistic a part's deltas hold (2026-12-16 review).

A part saved before the mean-over-source-layers fix has no `delta_statistic` in its sidecar: it reads null (legacy,
max over layers). A continued legacy part names the prompt count where the statistic switched."""
from __future__ import annotations

import torch

from src.services import jlens_fit_state as fs
from src.services.jlens_merge import _state_fields


def test_the_part_fields_carry_the_statistic_and_its_switch_point(tmp_path):
    from tests.unit.test_jlens_convergence_statistic import _legacy_state
    from tests.unit.test_jlens_resumable_fit import PROMPTS, _fitter

    legacy = tmp_path / "legacy"
    legacy.mkdir()
    state = _legacy_state(legacy)
    fs.save_state(legacy / fs.STATE_FILE, state, {})
    info = _state_fields(legacy)
    assert info["delta_statistic"] is None and info["delta_statistic_since_prompt"] is None

    cont = tmp_path / "cont"
    cont.mkdir()
    res = _fitter(stop_rule="window_mean", stop_window=3, convergence_delta=10.0).fit(
        PROMPTS[8:10], layers=[0, 1], state=state)
    fs.save_state(cont / fs.STATE_FILE, res.state, {})
    info = _state_fields(cont)
    assert info["delta_statistic"] == "mean_source_layers_rel_new_mean"
    assert info["delta_statistic_since_prompt"] == 8
    assert info["last_delta"] == res.state.last_running_mean_change


def test_the_api_model_declares_the_fields():
    from src.api.v1.endpoints.jlens import FitPart

    assert {"delta_statistic", "delta_statistic_since_prompt"} <= set(FitPart.model_fields)
