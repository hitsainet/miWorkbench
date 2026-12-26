"""The stop rule's per-prompt statistic is the reference's `mean_rel_change` (fix 2026-12-16).

The reference library (jlens/fitting.py) logs, per prompt,

    delta_n = MEAN over the fitted SOURCE layers of ||J_l(n) - J_l(n-1)||_F / ||J_l(n)||_F

(the denominator is the NEW mean; a layer whose new mean has zero norm is left out), and its `fit_lens.py` stops once
`min_prompts` are counted and the mean of the last `window` deltas is under `stop_at_delta`. This fitter took the MAX
over layers, normalised by the PREVIOUS mean, and included the target layer, so on Llama-3.1-8B it stopped about 3.5x
later than the reference. These tests compute the reference's quantity independently, with the reference's own Welford
arithmetic, on per-prompt matrices whose layers have very different spread (so max != mean).

NEGATIVE CONTROLS (2026-12-16, recorded in the commit): mean -> max, target layer included, old-mean denominator.
Each turned a test here red.
"""
from __future__ import annotations

import math

import pytest
import torch

D = 3
SPREADS = {0: 0.02, 1: 0.5, 2: 3.0}  # source layers 0..2; very different spread, so the max is not the mean
TARGET = 3  # the tiny model has 4 blocks; target_layer="final" -> block 3, where J = I


def _prompts_mats(n: int, seed: int = 7):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        mats = {l: torch.eye(D, dtype=torch.float64) + s * torch.randn(D, D, generator=g, dtype=torch.float64)
                for l, s in SPREADS.items()}
        mats[TARGET] = torch.eye(D, dtype=torch.float64)
        out.append(mats)
    return out


def _reference_deltas(per_prompt):
    """The reference's fitting.py loop, transcribed: Welford step over the source layers only."""
    jsum = {l: torch.zeros(D, D, dtype=torch.float64) for l in SPREADS}
    deltas, n_done = [], 0
    for mats in per_prompt:
        m = n_done + 1
        rel = []
        for l in SPREADS:
            X = mats[l]
            if n_done >= 1:
                prev_mean = jsum[l] / n_done
                step = (X - prev_mean).norm().item() / m
                new_norm = ((jsum[l] + X) / m).norm().item()
                if new_norm > 0.0:
                    rel.append(step / new_norm)
            jsum[l] += X
        n_done += 1
        deltas.append(sum(rel) / len(rel) if rel else float("nan"))
    return deltas


def _running_means(per_prompt):
    means, acc = [], None
    for i, mats in enumerate(per_prompt, start=1):
        acc = {l: m.clone() for l, m in mats.items()} if acc is None else \
            {l: acc[l] + (mats[l] - acc[l]) / i for l in acc}
        means.append({l: t.clone() for l, t in acc.items()})
    return means


def test_per_prompt_change_equals_the_reference_mean_rel_change():
    from src.ml.jlens_fitter import per_prompt_change, per_prompt_max_change

    per_prompt = _prompts_mats(30)
    ref = _reference_deltas(per_prompt)
    means = _running_means(per_prompt)
    for n in range(1, len(per_prompt)):
        ours = per_prompt_change(means[n - 1], means[n], target_index=TARGET)
        assert math.isclose(ours, ref[n], rel_tol=1e-9, abs_tol=0.0), (n, ours, ref[n])
        # the layers really do differ: the max diagnostic is well above the mean
        assert per_prompt_max_change(means[n - 1], means[n], target_index=TARGET) > 1.5 * ours


def test_the_target_layer_and_any_layer_above_it_are_excluded():
    from src.ml.jlens_fitter import per_prompt_change

    prev = {0: torch.ones(2, 2, dtype=torch.float64), 1: torch.ones(2, 2, dtype=torch.float64),
            2: torch.ones(2, 2, dtype=torch.float64)}
    cur = {0: prev[0] * 1.5, 1: prev[1] * 9.0, 2: prev[2] * 9.0}  # layers 1 (target) and 2 (above) move a lot
    # only layer 0 counts: ||1.5 - 1|| / ||1.5|| = 1/3
    assert per_prompt_change(prev, cur, target_index=1) == pytest.approx(1 / 3, rel=1e-12)


def test_the_window_mean_rule_stops_where_the_reference_rule_stops(monkeypatch):
    from src.ml import jlens_fitter
    from tests.unit.test_jlens_resumable_fit import MODEL, PROMPTS, _Structure, _Tok

    n_prompts, window, min_prompts = 24, 3, 6
    per_prompt = _prompts_mats(n_prompts, seed=11)
    ref = _reference_deltas(per_prompt)

    def stop_at(deltas, thr):
        for n in range(min_prompts, n_prompts + 1):  # n prompts counted -> deltas[1:n] exist
            tail = deltas[1:n][-window:]
            if len(tail) == window and sum(tail) / window < thr:
                return n
        return None

    # a threshold half-way between two consecutive window means, so float noise cannot move the stop
    windows = [sum(ref[1:n][-window:]) / window for n in range(min_prompts, n_prompts + 1)]
    lo = min(windows[4:])
    later = sorted(w for w in windows if w > lo)
    thr = (lo + later[0]) / 2
    expected = stop_at(ref, thr)
    assert expected is not None and expected > min_prompts

    fitter = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="final",
                                         skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=min_prompts,
                                         stop_window=window, convergence_delta=thr)
    it = iter(per_prompt)
    monkeypatch.setattr(fitter, "_fit_one", lambda prompt, selected: {l: m.clone() for l, m in next(it).items()})
    seen = []
    result = fitter.fit(PROMPTS[:n_prompts], on_progress=seen.append)
    # what progress_detail reads: the stop rule's value, and the max only as its diagnostic
    assert len(seen) == expected and seen[-1].last_delta == result.final_running_mean_change
    assert seen[-1].max_layer_change == result.final_max_layer_change
    assert result.converged and result.prompts_seen == expected
    assert result.deltas == pytest.approx(ref[1:expected], rel=1e-9)
    assert result.final_max_layer_change is not None and result.final_max_layer_change > result.final_running_mean_change


def test_a_state_saved_under_the_old_statistic_restarts_the_window_and_never_mixes(tmp_path):
    """RESUME DECISION: a state saved before 2026-12-16 holds deltas of the OLD statistic (max over layers, previous-
    mean denominator), which cannot be recomputed. They are kept and labelled, and the stop window starts afresh."""
    from src.ml.jlens_fitter import DELTA_STATISTIC
    from src.services import jlens_fit_state as fs
    from tests.unit.test_jlens_resumable_fit import PROMPTS, _fitter

    kw = dict(stop_rule="window_mean", stop_window=3)
    first = _fitter(convergence_delta=1e-12, **kw).fit(PROMPTS[:8], layers=[0, 1])
    old = list(first.deltas)
    assert len(old) == 7 and not first.converged
    data = fs.state_to_dict(first.state, {})
    for key in ("delta_statistic", "delta_statistic_since", "last_max_layer_change"):
        data.pop(key)  # what a pre-fix state file holds
    data["recipe"]["convergence_delta"] = 10.0  # the continuation's threshold (the recipe must match)
    torch.save(data, tmp_path / "legacy.pt")
    state, _ = fs.load_state(tmp_path / "legacy.pt")
    assert state.delta_statistic is None
    # any threshold is met by the first full window: with mixing it would stop after ONE new prompt
    resumed = _fitter(convergence_delta=10.0, **kw).fit(PROMPTS[8:], layers=[0, 1], state=state)
    assert resumed.converged and resumed.prompts_seen == 8 + 3
    assert resumed.delta_statistic == DELTA_STATISTIC and resumed.delta_statistic_since == 7
    assert resumed.deltas[:7] == old
    assert resumed.final_running_mean_change == pytest.approx(sum(resumed.deltas[7:]) / 3)
    # the label survives the next save
    assert fs.state_to_dict(resumed.state, {})["delta_statistic_since"] == 7


# ── review round 2026-12-16 (M9, M11, M13, M16, M17, empty-terms) ────────────────────────────────────────────────


def _legacy_state(tmp_path, n=8, **overrides):
    """A state as a pre-fix file holds it: fitted on PROMPTS[:n], no statistic fields, recipe/flags overridden."""
    from src.services import jlens_fit_state as fs
    from tests.unit.test_jlens_resumable_fit import PROMPTS, _fitter

    first = _fitter(convergence_delta=1e-12, stop_rule="window_mean", stop_window=3).fit(PROMPTS[:n], layers=[0, 1])
    data = fs.state_to_dict(first.state, {})
    for key in ("delta_statistic", "delta_statistic_since", "delta_statistic_since_prompt", "last_max_layer_change"):
        data.pop(key, None)
    data["recipe"]["convergence_delta"] = overrides.pop("convergence_delta", 10.0)
    data.update(overrides)
    torch.save(data, tmp_path / "legacy.pt")
    return fs.load_state(tmp_path / "legacy.pt")[0]


def test_the_switch_point_survives_a_save_and_load_and_the_next_window_respects_it(tmp_path):
    from src.services import jlens_fit_state as fs
    from tests.unit.test_jlens_resumable_fit import PROMPTS, _fitter

    kw = dict(stop_rule="window_mean", stop_window=3, convergence_delta=10.0)
    state = _legacy_state(tmp_path)
    one = _fitter(**kw).fit(PROMPTS[8:9], layers=[0, 1], state=state)  # one new delta: the window is not full
    assert not one.converged and one.delta_statistic_since == 7
    fs.save_state(tmp_path / "s.pt", one.state, {})
    loaded, _ = fs.load_state(tmp_path / "s.pt")
    assert loaded.delta_statistic_since == 7 and loaded.delta_statistic_since_prompt == 8
    assert fs.read_summary(tmp_path / "s.pt")["delta_statistic_since_prompt"] == 8
    # a window reading old deltas (index < 7) would fire at 10 prompts; the corrected one needs 3 new: 11
    more = _fitter(**kw).fit(PROMPTS[9:], layers=[0, 1], state=loaded)
    assert more.converged and more.prompts_seen == 11


def test_a_legacy_state_saved_converged_does_not_stay_converged(tmp_path):
    from tests.unit.test_jlens_resumable_fit import PROMPTS, _fitter

    state = _legacy_state(tmp_path, convergence_delta=1e-12, converged=True)
    res = _fitter(stop_rule="window_mean", stop_window=3, convergence_delta=1e-12).fit(
        PROMPTS[8:14], layers=[0, 1], state=state)
    assert res.prompts_seen == 14 and not res.converged


def test_a_zero_norm_layer_is_left_out_of_the_mean():
    from src.ml.jlens_fitter import per_prompt_change

    prev = {0: torch.ones(2, 2, dtype=torch.float64), 1: torch.ones(2, 2, dtype=torch.float64)}
    cur = {0: prev[0] * 1.5, 1: torch.zeros(2, 2, dtype=torch.float64)}
    assert per_prompt_change(prev, cur) == pytest.approx(1 / 3, rel=1e-12)


def test_no_source_layer_means_no_statistic_and_never_converged():
    from src.ml import jlens_fitter
    from tests.unit.test_jlens_resumable_fit import MODEL, PROMPTS, _Structure, _Tok

    zero = {0: torch.zeros(2, 2)}
    assert jlens_fitter.per_prompt_change(zero, zero) is None
    assert jlens_fitter.per_prompt_change({3: torch.eye(2)}, {3: torch.eye(2)}, target_index=3) is None
    fitter = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="final",
                                         skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=2,
                                         stop_window=3, convergence_delta=10.0)
    res = fitter.fit(PROMPTS[:8], layers=[TARGET])
    assert not res.converged and res.deltas == [] and res.final_running_mean_change is None
    assert res.prompts_seen == 8


def test_the_running_mean_rule_excludes_the_target_layer(monkeypatch):
    from src.ml import jlens_fitter
    from tests.unit.test_jlens_resumable_fit import MODEL, PROMPTS, _Structure, _Tok

    per_prompt = _prompts_mats(6, seed=3)
    means = _running_means(per_prompt)
    fitter = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="final",
                                         skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=2,
                                         stop_rule="running_mean", stop_window=2, convergence_delta=1e-12)
    it = iter(per_prompt)
    monkeypatch.setattr(fitter, "_fit_one", lambda prompt, selected: {l: m.clone() for l, m in next(it).items()})
    res = fitter.fit(PROMPTS[:6])

    def hand(a, b):  # mean over source layers 0..2 of ||b - a|| / ||b||; the target (3) does not count
        return sum(float((b[l] - a[l]).norm() / b[l].norm()) for l in SPREADS) / len(SPREADS)

    # checks at 4 and 6 prompts (the snapshot at 2 has no predecessor)
    assert res.deltas == pytest.approx([hand(means[1], means[3]), hand(means[3], means[5])], rel=1e-9)


def test_progress_detail_carries_the_max_layer_diagnostic():
    from types import SimpleNamespace

    from src.services.fit_convergence import ConvergenceTracker

    tracker = ConvergenceTracker(convergence_delta=0.002, stop_rule="window_mean", stop_window=10, total_prompts=500)
    detail = tracker.detail(SimpleNamespace(prompts_seen=120, last_delta=0.003, converged=False,
                                            split_half_delta=0.01, prompts_skipped=0, max_layer_change=0.0123))
    assert detail["max_layer_change"] == 0.0123
    assert detail["last_delta"] == 0.003  # the ratio is the stop rule's value, not the max
    assert detail["delta_ratio"] == pytest.approx(1.5)


def test_a_window_mean_exactly_at_the_threshold_is_not_converged(monkeypatch):
    from src.ml import jlens_fitter
    from tests.unit.test_jlens_resumable_fit import MODEL, PROMPTS, _Structure, _Tok

    per_prompt = _prompts_mats(12, seed=5)

    def run(thr):
        f = jlens_fitter.JacobianFitter(MODEL, _Tok(), _Structure(MODEL), target_layer="final",
                                        skip_first_positions=2, max_seq_len=20, chunk=2, min_prompts=2,
                                        stop_window=3, convergence_delta=thr)
        it = iter(per_prompt)
        monkeypatch.setattr(f, "_fit_one", lambda prompt, selected: {l: m.clone() for l, m in next(it).items()})
        return f.fit(PROMPTS[:12])

    d = run(1e-12).deltas
    windows = [sum(d[k - 3:k]) / len(d[k - 3:k]) for k in range(3, len(d) + 1)]  # the fitter's own arithmetic
    lowest = min(windows)
    assert windows.count(lowest) == 1
    res = run(lowest)  # no window is strictly below: `<` never fires
    assert not res.converged and res.prompts_seen == 12
