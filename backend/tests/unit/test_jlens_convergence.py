"""ENH-016 B4 (A3): the stop rule is the reference's RUNNING-MEAN relative change; split-half is a diagnostic.

History. MIS-E2E-080 replaced a running-mean-increment stop with split-half agreement (two interleaved halves'
disagreement), arguing the increment shrinks because n grows. The recipe scripts then passed 0.002, the Neuronpedia
recipe's `stop_at_delta`, which belongs to the RUNNING-MEAN quantity, to the split-half rule; split-half shrinks as
sigma/sqrt(n), so no 053 part could ever converge (delta ~0.078 against 0.002).

The reference fitter (anthropics/jacobian-lens) and its recipe stop on the running mean. B4 matches that:

  * `converged` means: the stop rule's running-mean change (the MEAN over source layers of ||mean_n - mean_{n-k}|| /
    ||mean_n||, the reference's mean_rel_change; corrected 2026-12-16 from a max) < convergence_delta (default 0.002),
    after `min_prompts`;
  * split-half agreement is still COMPUTED and RECORDED (`split_half_delta`) and never stops the fit.

The MIS-E2E-080 caveat is kept as a demonstration test below: the running-mean stop point scales with per-prompt
noise. That is exactly why the split-half figure travels with every artifact.

These tests run the REAL fitter on a stack whose per-prompt Jacobian is controlled, not a source scrape.
"""

import pytest
import torch

from src.ml.jlens_fitter import (
    CONVERGENCE_CRITERION,
    DEFAULT_CONVERGENCE_DELTA,
    JacobianFitter,
    relative_change,
    running_mean_change,
)


def test_the_default_is_the_reference_recipes_running_mean_threshold():
    assert DEFAULT_CONVERGENCE_DELTA == 0.002
    assert CONVERGENCE_CRITERION == "running_mean_relative_change"


def test_running_mean_change_is_the_mean_over_layers_of_the_relative_step():
    prev = {0: torch.ones(3, 3), 1: torch.ones(3, 3)}
    cur = {0: torch.ones(3, 3), 1: torch.ones(3, 3) * 2}
    # layer 0 did not move, layer 1 moved by ||1||/||2|| = 0.5: the reference's mean_rel_change is the MEAN over
    # source layers, 0.25 (corrected 2026-12-16; it was the max, 0.5, which held fits open ~3.5x longer).
    assert running_mean_change(prev, cur) == pytest.approx(0.25)
    assert running_mean_change({}, cur) == float("inf")


def test_the_running_mean_stop_point_still_scales_with_noise():
    """The MIS-E2E-080 caveat, demonstrated, so nobody reads `converged` as more than it is."""

    def stop(noise):
        g = torch.Generator().manual_seed(0)
        truth = torch.randn(16, 16, generator=g)
        mean = None
        for n in range(1, 20000):
            x = truth + torch.randn(16, 16, generator=g) * noise
            prev = mean
            mean = x.clone() if mean is None else mean + (x - mean) / n
            if prev is not None and n >= 10 and running_mean_change({0: prev}, {0: mean}) < 1e-3:
                return n
        return None

    stops = [stop(s) for s in (0.5, 1.0, 2.0)]
    assert all(s is not None for s in stops)
    assert stops[0] < stops[1] < stops[2], stops


# ── The real fitter, on a stack whose per-prompt Jacobian is controlled ─────


class _Scaled(torch.nn.Module):
    """h -> h * s, where s is set per prompt: J at layer 0 to the target is diag(s) for the next block."""

    def __init__(self):
        super().__init__()
        self.s = 1.0

    def forward(self, hidden):
        return (hidden * self.s,)


class _Stack(torch.nn.Module):
    def __init__(self, scales):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Scaled() for _ in range(3)])
        self.embed = torch.nn.Embedding(64, 4)
        self.scales = list(scales)
        self.calls = 0

    def forward(self, input_ids=None, **_):
        self.blocks[1].s = float(self.scales[self.calls % len(self.scales)])
        self.calls += 1
        h = self.embed(input_ids)
        for b in self.blocks:
            h = b(h)[0]
        return h


class _Structure:
    def __init__(self, stack):
        self.layers_module = stack.blocks
        self.num_layers = 3
        self.attention_module = None


class _Tok:
    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.arange(1, 1 + min(len(text), 40)).unsqueeze(0) % 63}


def _fit(scales, n_prompts, **kw):
    stack = _Stack(scales)
    kw.setdefault("min_prompts", 4)
    # These tests pin the running_mean alternative (the standard default is window_mean, test_jlens_fit_corpus_chunks).
    kw.setdefault("stop_rule", "running_mean")
    kw.setdefault("stop_window", 1)
    max_prompts = kw.pop("max_prompts", None)
    fitter = JacobianFitter(stack, _Tok(), _Structure(stack), chunk=4, skip_first_positions=0, **kw)
    return fitter.fit([f"prompt number {i:04d} xx" for i in range(n_prompts)], layers=[0], max_prompts=max_prompts)


def test_the_fit_stops_when_the_running_mean_settles():
    # Constant per-prompt J: the running mean does not move after prompt 2, so the fit stops at min_prompts.
    result = _fit([2.0], 50, convergence_delta=1e-3)
    assert result.converged is True
    assert result.prompts_seen == 4
    assert result.final_running_mean_change == pytest.approx(0.0)
    assert result.stop_rule == "running_mean"


def test_split_half_is_recorded_but_does_not_stop_the_fit():
    """Alternating 1, 3: the two halves disagree forever (split-half 1.0), yet the running mean settles.

    Under the old rule this fit could never converge; under the running-mean rule it does, and the
    split-half figure is still reported. Mutation control: stopping on split-half makes this red."""
    result = _fit([1.0, 3.0], 400, convergence_delta=0.02, min_prompts=10)
    assert result.converged is True
    assert result.prompts_seen < 400
    assert result.split_half_delta == pytest.approx(relative_change({0: torch.eye(4)}, {0: 3 * torch.eye(4)}), rel=1e-6)
    assert result.split_half_delta > 0.5


def test_a_noisy_mean_that_never_settles_is_not_converged():
    result = _fit([1.0, 3.0], 40, convergence_delta=1e-6, min_prompts=10)
    assert result.converged is False
    assert result.prompts_seen == 40
    assert result.final_running_mean_change is not None and result.final_running_mean_change > 1e-6


def test_fixed_count_fits_max_prompts_and_still_reports_the_rule():
    result = _fit([2.0], 50, convergence_delta=1e-3, stop_rule="fixed_count", max_prompts=12)
    assert result.prompts_seen == 12
    assert result.converged is True  # the running-mean rule WAS met, though it did not stop the fit
    assert result.stop_rule == "fixed_count"


def test_the_window_measures_change_over_W_prompts():
    """W=4 on alternating 1,3: the mean at multiples of 4 is exactly 2 every time, so the change is 0 at the
    second boundary and the fit stops at the first boundary at or after min_prompts that has a previous snapshot."""
    result = _fit([1.0, 3.0], 100, convergence_delta=1e-6, stop_window=4, min_prompts=8)
    assert result.converged is True
    assert result.prompts_seen == 8
    assert result.stop_window == 4


def test_no_stop_before_min_prompts():
    result = _fit([2.0], 30, convergence_delta=1e-3, min_prompts=20)
    assert result.prompts_seen == 20


def test_the_published_lens_is_the_whole_corpus_not_one_half():
    result = _fit([1.0, 3.0], 20, convergence_delta=1e-9, min_prompts=10)
    # mean of 10 x 1 and 10 x 3 = 2 (J at layer 0 is diag(s) of block 1; block 2 is identity at penultimate=1)
    assert torch.allclose(result.jacobians[0].float() * result.scales[0], 2 * torch.eye(4), atol=1e-2)
