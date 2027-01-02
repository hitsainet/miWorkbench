"""ENH-016 B4 Part A: the fitter matches the reference implementation (anthropics/jacobian-lens, jlens/fitting.py).

A1 positions: `mask[skip_first : seq_len - 1] = True` with skip_first 16, for SOURCE and TARGET positions; a prompt
   keeping no position is skipped and not counted.
A2 corpus: prompts truncated to `max_seq_len` (128) tokens; the default corpus is the reference's WikiText-103 draw.
A4 bf16: the per-prompt rows are fp32 before averaging.

Each test runs the real `_fit_one`/`fit` on a stack whose position structure is controlled, so a mask applied to the
wrong axis, or not at all, gives a different number.
"""

from __future__ import annotations

import pytest
import torch

from src.ml.jlens_fitter import (
    DEFAULT_MAX_SEQ_LEN,
    SKIP_FIRST_N_POSITIONS,
    JacobianFitter,
    PromptTooShort,
    valid_position_mask,
)


def _reference_mask(seq_len: int, skip_first: int) -> torch.Tensor:
    """Verbatim from jlens/fitting.py::valid_position_mask (Apache-2.0)."""
    mask = torch.zeros(seq_len, dtype=torch.bool)
    mask[skip_first: seq_len - 1] = True
    return mask


@pytest.mark.parametrize("seq_len, skip", [(20, 16), (128, 16), (18, 16), (5, 0), (2, 0), (40, 3)])
def test_the_mask_is_the_references(seq_len, skip):
    assert torch.equal(valid_position_mask(seq_len, skip_first=skip), _reference_mask(seq_len, skip))


@pytest.mark.parametrize("seq_len, skip", [(17, 16), (16, 16), (1, 0)])
def test_a_sequence_with_no_valid_position_is_too_short(seq_len, skip):
    with pytest.raises(PromptTooShort):
        valid_position_mask(seq_len, skip_first=skip)


def test_the_defaults_are_the_references():
    assert SKIP_FIRST_N_POSITIONS == 16
    assert DEFAULT_MAX_SEQ_LEN == 128


# ── A causal position-mixing stack whose exact J is computable by hand ──────


class _CumSum(torch.nn.Module):
    """h_t -> sum_{s<=t} w_s h_s: causal, and each source position's effect on each target differs."""

    def __init__(self, seq: int):
        super().__init__()
        self.w = torch.nn.Parameter(torch.linspace(0.5, 2.0, seq))

    def forward(self, hidden):
        weighted = hidden * self.w[: hidden.shape[1]].view(1, -1, 1)
        return (torch.cumsum(weighted, dim=1),)


class _Id(torch.nn.Module):
    def forward(self, hidden):
        return (hidden,)


class _Stack(torch.nn.Module):
    def __init__(self, seq: int, d: int = 3):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Id(), _CumSum(seq), _Id()])
        self.embed = torch.nn.Embedding(512, d)

    def forward(self, input_ids=None, **_):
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
    """One token per character, so a prompt's length in tokens is its length in characters."""

    def __init__(self):
        self.calls = []

    def __call__(self, text, return_tensors=None):
        self.calls.append(text)
        return {"input_ids": torch.tensor([[1 + (ord(c) % 500) for c in text]])}


def _expected_scalar(w: torch.Tensor, seq: int, valid: torch.Tensor) -> float:
    """J at layer 0 to the penultimate block (index 1) is c * I with
    c = mean over valid sources t of sum over valid targets t' >= t of w_t."""
    total = 0.0
    for t in valid.tolist():
        n_targets = sum(1 for tp in valid.tolist() if tp >= t)
        total += float(w[t]) * n_targets
    return total / len(valid)


def _fit_scalar(seq: int, skip: int, *, max_seq_len: int = 128) -> float:
    stack = _Stack(seq)
    fitter = JacobianFitter(stack, _Tok(), _Structure(stack), min_prompts=1, chunk=3,
                            skip_first_positions=skip, max_seq_len=max_seq_len)
    j = fitter._fit_one("x" * seq, [0])[0]
    assert torch.allclose(j, j[0, 0] * torch.eye(3), atol=1e-5)
    return float(j[0, 0])


@pytest.mark.parametrize("seq, skip", [(24, 16), (30, 16), (8, 0), (10, 3)])
def test_J_uses_the_references_mask_for_source_AND_target(seq, skip):
    w = torch.linspace(0.5, 2.0, seq)
    valid = valid_position_mask(seq, skip_first=skip).nonzero(as_tuple=True)[0]
    got = _fit_scalar(seq, skip)
    assert got == pytest.approx(_expected_scalar(w, seq, valid), rel=1e-5)


def test_the_target_mask_bites_separately_from_the_source_mask():
    """If only the SOURCE mask were applied (targets summed over every t' >= t), the number differs."""
    seq, skip = 24, 16
    w = torch.linspace(0.5, 2.0, seq)
    valid = valid_position_mask(seq, skip_first=skip).nonzero(as_tuple=True)[0]
    source_only = sum(float(w[t]) * (seq - t) for t in valid.tolist()) / len(valid)
    assert _fit_scalar(seq, skip) != pytest.approx(source_only, rel=1e-3)


def test_prompts_are_truncated_by_tokens_to_max_seq_len():
    seq = 40
    w = torch.linspace(0.5, 2.0, seq)
    capped = _fit_scalar(seq, 0, max_seq_len=12)
    valid = valid_position_mask(12, skip_first=0).nonzero(as_tuple=True)[0]
    assert capped == pytest.approx(_expected_scalar(w, 12, valid), rel=1e-5)


def test_short_prompts_are_skipped_and_not_counted():
    stack = _Stack(64)
    fitter = JacobianFitter(stack, _Tok(), _Structure(stack), min_prompts=2, chunk=3,
                            skip_first_positions=16, stop_rule="fixed_count")
    prompts = ["y" * 30, "short", "z" * 17, "w" * 40]   # 5 and 17 tokens keep no position after 16 + last
    result = fitter.fit(prompts, layers=[0])
    assert result.prompts_seen == 2
    assert result.prompts_skipped == 2
    assert result.mean_seq_len == pytest.approx((30 + 40) / 2)


def test_a_corpus_of_only_short_prompts_fits_nothing_and_says_so():
    stack = _Stack(64)
    fitter = JacobianFitter(stack, _Tok(), _Structure(stack), min_prompts=1, chunk=3, skip_first_positions=16)
    with pytest.raises(ValueError, match="no prompt kept a position"):
        fitter.fit(["a" * 10, "b" * 12], layers=[0])


def test_bf16_rows_are_accumulated_in_fp32():
    stack = _Stack(24).to(torch.bfloat16)
    fitter = JacobianFitter(stack, _Tok(), _Structure(stack), min_prompts=1, chunk=3, skip_first_positions=16)
    j = fitter._fit_one("x" * 24, [0])[0]
    assert j.dtype == torch.float32


# ── The recipe records both values ──────────────────────────────────────────


def test_the_config_records_positions_cap_and_stop_rule():
    from src.workers.jlens_fit_tasks import _config_yaml
    from tests.support.jlens_gate_fixtures import hub_identity

    stack = _Stack(64)
    fitter = JacobianFitter(stack, _Tok(), _Structure(stack), min_prompts=1, chunk=3, skip_first_positions=16,
                            max_seq_len=48, stop_rule="fixed_count")
    result = fitter.fit(["y" * 30, "q" * 3, "w" * 40], layers=[0])

    class _Loaded:
        name = "org/m"
        d_model = 3
        n_layers = 3
        n_vocab = 512
        model = None
        structure = type("S", (), {"num_layers": 3, "attention_module": None})()

    text = _config_yaml(_Loaded(), result, False, "c", identity=hub_identity())
    for line in ("skip_first_positions: 16", "skip_last_position: true", "max_seq_len: 48", "prompts_skipped: 1",
                 "stop_rule: fixed_count", "stop_window: 1", "convergence_criterion: running_mean_relative_change",
                 "convergence_delta: 0.002"):
        assert line in text, line
    assert "split_half_delta: " in text and "final_running_mean_change: " in text


# ── A2: the default corpus is the reference's draw ──────────────────────────


def test_the_default_corpus_selects_as_the_reference_loader_does():
    from src.services.jlens_fit_corpus import draw_hf_corpus

    records = [{"text": ""}, {"text": " = Heading = \n"}, {"text": "a" * 700}, {"text": "  " + "b" * 599 + "  "},
               {"text": "c" * 600}, {"text": "d" * 1000}]
    seen = {}

    def load(repo, config, split):
        seen.update(repo=repo, config=config, split=split)
        return iter(records)

    prompts, name = draw_hf_corpus({"n_prompts": 2, "construction": "records"}, load=load)
    assert seen == {"repo": "Salesforce/wikitext", "config": "wikitext-103-raw-v1", "split": "train"}
    assert prompts == ["a" * 700, "c" * 600]          # stripped length >= 600, unstripped text
    assert name == "hf:Salesforce/wikitext:wikitext-103-raw-v1:train:records>=600chars:offset0:n2"

    more, _ = draw_hf_corpus({"n_prompts": 1, "offset": 2, "construction": "records"}, load=lambda *a: iter(records))
    assert more == ["d" * 1000]                        # a continuation draws NEW records

    with pytest.raises(ValueError, match="yielded only"):
        draw_hf_corpus({"n_prompts": 5, "construction": "records"}, load=lambda *a: iter(records))


def test_the_fit_route_sends_the_default_corpus_and_the_recipe_to_the_task(monkeypatch):
    """Wiring: neither prompts nor dataset_id -> the task gets the WikiText source and the B4 recipe fields."""
    import asyncio
    from types import SimpleNamespace

    from src.api.v1.endpoints import jlens as ep

    calls = []

    class _Task:
        id = "t-1"

    def fake_delay(task):
        def send(**kwargs):
            calls.append(kwargs)
            return _Task()
        return send

    class _DB:
        async def execute(self, *_a, **_k):
            return SimpleNamespace(scalar_one_or_none=lambda: SimpleNamespace(id="m1", repo_id="org/m"))

    monkeypatch.setattr(ep, "gpu_delay", fake_delay)
    monkeypatch.setattr(ep, "resolve_gpu_request", lambda gpu, can_split=False: "auto")
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: None)

    req = ep.FitRequest(model_id="m1", n_prompts=1000, skip_first_positions=16, max_seq_len=128,
                        stop_rule="running_mean", stop_window=1, max_prompts=200)
    fit = getattr(ep.fit, "__wrapped__", ep.fit)
    asyncio.run(fit(req, db=_DB()))
    assert len(calls) == 1
    sent = calls[0]
    assert sent["prompts"] == []
    assert sent["corpus_source"]["repo"] == "Salesforce/wikitext" and sent["corpus_source"]["n_prompts"] == 1000
    assert (sent["skip_first_positions"], sent["max_seq_len"], sent["stop_rule"], sent["stop_window"],
            sent["max_prompts"]) == (16, 128, "running_mean", 1, 200)
