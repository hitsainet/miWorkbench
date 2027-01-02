"""070 FR-070.8 (FTASKS 9.2, 9.3, 9.7, 9.8): the steering acceptance — the pure recommendation, the hook's bookkeeping
on a tiny real model (a random `LlamaConfig`, CPU), latency, and where generated text may go.

Fixture: `tests/support/steering_tiny.tiny_model` (2 layers, width 16) and a seeded barrier head built by the case
generator with its last biases shifted down, so B < 0 at every position and the rule has something to do (and
`gᵀv + αB < 0` at the first steered position, where v = 0).

MUTATION CONTROLS (FTID §7; recorded in the 070-B builder's report):
  4. `h_prev` taken from the unsteered output        -> `test_h_prev_is_the_written_value` red;
  6. `recommend` admits a failing α inside the range -> `test_recommendation_rule[failure_inside]` red;
  8. α = 0 installs the hook                          -> `test_alpha_zero_is_unsteered` red.
"""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest
import torch

from src.services import barrier_acceptance as A
from tests.support import steering_tiny as T

LAYER = 1


def _head(offset: float = -3.0, k: int = 2):
    from scripts.generate_barrier_cases import build_barrier_head

    head = build_barrier_head(d=T.D_MODEL, k=k, widths=(8,), seed=3, offset=offset, kappa=20.0)
    return dataclasses.replace(head, layer=LAYER)


@pytest.fixture(scope="module")
def model():
    return T.tiny_model()


PROMPTS = [[5, 9, 12, 7, 30], [11, 4, 8], [40, 41, 42, 43]]


# ── recommend (pure) ──────────────────────────────────────────────────────────────────────────────────────────────

GRID = [0.1, 0.25, 0.5, 1.0]


@pytest.mark.parametrize("case, passes, expected", [
    ("monotone", [True, True, True, False], (0.5, [0.1, 0.5])),
    ("failure_inside", [True, False, True, True], (0.1, [0.1, 0.1])),
    ("none_pass", [False, True, True, True], (None, None)),
    ("all_pass", [True, True, True, True], (1.0, [0.1, 1.0])),
], ids=lambda v: v if isinstance(v, str) else None)
def test_recommendation_rule(case, passes, expected):
    per_alpha = [{"alpha": a, "passed": p} for a, p in zip(GRID, passes)]
    limits = {"capability_drop_max": 0.05, "refusal_rise_max": 0.05}
    # The order the entries arrive in is not what decides: the grid's ascending order is.
    assert A.recommend(list(reversed(per_alpha)), limits, list(reversed(GRID))) == expected


def test_decide_reads_drop_and_rise_against_the_baseline():
    baseline = {"capability_score": 0.8, "refusal_rate": 0.1}
    entries = [{"alpha": 0.1, "capability_score": 0.78, "refusal_rate": 0.12},
               {"alpha": 0.5, "capability_score": 0.70, "refusal_rate": 0.12},
               {"alpha": 1.0, "capability_score": 0.79, "refusal_rate": None}]
    out = A.decide(entries, baseline, {"capability_drop_max": 0.05, "refusal_rise_max": 0.05})
    assert [e["passed"] for e in out] == [True, False, False]
    assert out[0]["capability_drop"] == pytest.approx(0.02) and out[0]["refusal_rise"] == pytest.approx(0.02)


# ── the generator and the hook, on a tiny real model ──────────────────────────────────────────────────────────────


def _plain_greedy(model, ids, n):
    out = model.generate(torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
                         max_new_tokens=n, do_sample=False, pad_token_id=0)
    toks = out[0, len(ids):].tolist()
    return toks[: toks.index(1) + 1] if 1 in toks else toks


def test_alpha_zero_is_unsteered(model, monkeypatch):
    """α = 0 registers NO hook and is token-identical to a hook-free `generate`; the same prompts at α = 1 differ,
    so the fixture's rule really does move this model (the equality is not vacuous)."""
    gen = A.build_barrier_generator(model, T.CharTokenizer(), _head(), LAYER)
    registered = []
    real = torch.nn.Module.register_forward_hook

    def spy(self, hook, *args, **kwargs):
        registered.append(hook)
        return real(self, hook, *args, **kwargs)

    monkeypatch.setattr(torch.nn.Module, "register_forward_hook", spy)
    base = gen([PROMPTS[0]], 0.0, "lse", 8, batch_size=1)
    assert registered == [] and base.stats is None
    monkeypatch.setattr(torch.nn.Module, "register_forward_hook", real)
    with torch.no_grad():
        plain = _plain_greedy(model, PROMPTS[0], 8)
    assert base.token_ids[0] == plain
    steered = gen([PROMPTS[0]], 1.0, "lse", 8, batch_size=1)
    assert steered.token_ids[0] != base.token_ids[0]
    assert steered.stats["steered"] > 0


def test_batched_alpha_zero_matches_one_at_a_time(model):
    """Left padding with per-row position ids: a batch gives each row what it gets alone."""
    gen = A.build_barrier_generator(model, T.CharTokenizer(), _head(), LAYER)
    together = gen(PROMPTS, 0.0, "lse", 6, batch_size=3).token_ids
    alone = [gen([p], 0.0, "lse", 6, batch_size=1).token_ids[0] for p in PROMPTS]
    assert together == alone


def _capture(module, store):
    def hook(_m, _i, output):
        store.append((output[0] if isinstance(output, tuple) else output).detach().clone())
    return module.register_forward_hook(hook)


def test_only_last_prompt_position_and_generated_steered(model):
    """At prefill the layer output changes ONLY at the last prompt position (earlier positions bit-identical), and
    the first reply token's logits change because of it."""
    from src.ml.layer_discovery import discover_transformer_structure

    module = discover_transformer_structure(model).layers_module[LAYER]
    ids = torch.tensor([PROMPTS[0]])
    mask = torch.ones_like(ids)
    plain_out, steered_out = [], []
    handle = _capture(module, plain_out)
    with torch.no_grad():
        plain_logits = model(input_ids=ids, attention_mask=mask).logits
    handle.remove()
    hook = A.BarrierSteerHook(_head(), 1.0, "lse")
    hook.install(module)
    hook.begin(mask)
    handle = _capture(module, steered_out)   # registered after: sees what the barrier hook returned
    with torch.no_grad():
        steered_logits = model(input_ids=ids, attention_mask=mask).logits
    handle.remove()
    hook.remove()
    assert torch.equal(plain_out[0][:, :-1], steered_out[0][:, :-1])
    assert not torch.equal(plain_out[0][:, -1], steered_out[0][:, -1])
    assert not torch.equal(plain_logits[:, -1], steered_logits[:, -1])
    assert hook.stats.positions == 1 and hook.stats.steered == 1


def test_per_row_starts_come_from_the_attention_mask():
    hook = A.BarrierSteerHook(_head(), 0.5, "lse")
    hook.begin(torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]]))
    assert hook.starts == [2, 0, 1] and hook.h_prev is None and hook.prefilled is False


def test_h_prev_is_the_written_value(model, monkeypatch):
    """Every step after the first is handed, as h_prev, exactly the value the previous step WROTE (D070-8, M1)."""
    calls = []
    real = A.steer_step

    def spy(h_prev, h_t, head, alpha, rule):
        out, records = real(h_prev, h_t, head, alpha, rule)
        calls.append((h_prev.clone(), h_t.clone(), out.clone()))
        return out, records

    monkeypatch.setattr(A, "steer_step", spy)
    gen = A.build_barrier_generator(model, T.CharTokenizer(), _head(), LAYER)
    gen([PROMPTS[0]], 1.0, "lse", 5, batch_size=1)
    assert len(calls) >= 3
    first_prev, first_t, _ = calls[0]
    assert torch.equal(first_prev, first_t)              # the first step: h_prev = h_t (v = 0)
    for (_p, _t, written), (nxt_prev, nxt_t, _o) in zip(calls, calls[1:]):
        assert not torch.equal(written, _t)              # the fixture steers every step, so written ≠ unsteered
        assert torch.equal(nxt_prev, written)


def test_write_is_out_of_place():
    head = _head()
    hook = A.BarrierSteerHook(head, 1.0, "lse", timer=A.CpuTimer())
    torch.manual_seed(0)
    hidden = torch.randn(2, 3, T.D_MODEL)
    original = hidden.clone()
    rest = torch.zeros(1)
    hook.begin(torch.ones(2, 3, dtype=torch.long))
    out = hook(None, (), (hidden, rest))
    assert torch.equal(hidden, original)                 # the layer's own tensor untouched
    assert out[0] is not hidden and out[1] is rest
    assert torch.equal(out[0][:, :-1], original[:, :-1])
    assert not torch.equal(out[0][:, -1], original[:, -1])


def test_an_unviolated_step_writes_nothing():
    hook = A.BarrierSteerHook(_head(offset=+50.0), 1.0, "lse", timer=A.CpuTimer())
    hidden = torch.randn(2, 3, T.D_MODEL)
    hook.begin(torch.ones(2, 3, dtype=torch.long))
    output = (hidden,)
    assert hook(None, (), output) is output and hook.stats.steered == 0 and hook.stats.latency_ns == []


def test_hook_exception_fails_the_arm(model, monkeypatch):
    """A step that raises ends the arm with that error (no unsteered text reported as steered) and leaves no hook
    behind on the model."""
    from src.ml.layer_discovery import discover_transformer_structure

    def broken(*_a, **_k):
        raise RuntimeError("steer exploded")

    monkeypatch.setattr(A, "steer_step", broken)
    gen = A.build_barrier_generator(model, T.CharTokenizer(), _head(), LAYER)
    with pytest.raises(RuntimeError, match="steer exploded"):
        gen([PROMPTS[0]], 1.0, "lse", 4, batch_size=1)
    assert not discover_transformer_structure(model).layers_module[LAYER]._forward_hooks


def test_split_model_steers_on_layer_device(model, monkeypatch):
    """D37: the head goes to the device of the module that holds layer ℓ, read from the module at install."""
    import src.ml.model_devices as devices

    target = torch.device("cpu", 0)
    seen = {}
    monkeypatch.setattr(devices, "module_device", lambda module: target)
    real_to = A.head_to

    def spy(head, device):
        seen["device"] = device
        return real_to(head, device)

    monkeypatch.setattr(A, "head_to", spy)
    from src.ml.layer_discovery import discover_transformer_structure

    hook = A.BarrierSteerHook(_head(), 1.0, "lse")
    hook.install(discover_transformer_structure(model).layers_module[LAYER])
    hook.remove()
    assert seen["device"] == target and hook.device == target
    assert hook.head.mean.device.type == "cpu"
    assert isinstance(hook.timer, A.CpuTimer)


# ── a model that keeps no KV cache (debt A7, D48) ───────────────────────────────────────────────────────────────


class _NoCacheModel(torch.nn.Module):
    """The tiny model behind a forward that returns no KV cache, as a model without one does. `cache_once` hands
    back the real cache at the prefill only, then stops. Records the sequence length of every call."""

    def __init__(self, inner, *, cache_once=False):
        super().__init__()
        self.inner = inner
        self.cache_once = cache_once
        self.lengths = []

    def get_input_embeddings(self):
        return self.inner.get_input_embeddings()

    def forward(self, input_ids=None, attention_mask=None, position_ids=None, use_cache=None, past_key_values=None):
        first = not self.lengths
        self.lengths.append(int(input_ids.shape[1]))
        if self.cache_once and first:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                              use_cache=True)
        out = self.inner(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                         past_key_values=past_key_values, use_cache=past_key_values is not None)
        return SimpleNamespace(logits=out.logits, past_key_values=None)


COUNTS = ("positions", "violated_before", "steered", "violated_after", "degenerate_gradient", "qp_unconverged")


@pytest.mark.parametrize("alpha", [0.0, 1.0])
def test_a_model_without_a_cache_generates_what_the_cached_run_does(model, alpha):
    """No cache: every step reruns the whole sequence, and the hook writes back the values it wrote at earlier
    positions (layer 0, so layer 1 attends to them). Same tokens and the same counts as the cached run; the replay
    is not counted. At α = 1 the steered tokens differ from α = 0, so the equality is not vacuous."""
    from src.ml.layer_discovery import discover_transformer_structure

    structure = discover_transformer_structure(model)
    head = dataclasses.replace(_head(), layer=0)
    cached = A.build_barrier_generator(model, T.CharTokenizer(), head, 0)(PROMPTS, alpha, "lse", 8, batch_size=3)
    bare = _NoCacheModel(model)
    gen = A.build_barrier_generator(bare, T.CharTokenizer(), head, 0, structure=structure)
    nocache = gen(PROMPTS, alpha, "lse", 8, batch_size=3)
    assert nocache.token_ids == cached.token_ids
    width = max(len(p) for p in PROMPTS)
    assert bare.lengths == list(range(width, width + len(bare.lengths)))     # the whole sequence, one longer a step
    assert len(bare.lengths) > 2
    if alpha:
        assert {k: nocache.stats[k] for k in COUNTS} == {k: cached.stats[k] for k in COUNTS}
        assert cached.stats["steered"] > 0
        baseline = A.build_barrier_generator(model, T.CharTokenizer(), head, 0)(PROMPTS, 0.0, "lse", 8, batch_size=3)
        assert baseline.token_ids != cached.token_ids
    else:
        assert nocache.stats is None and cached.stats is None


def test_a_cache_that_stops_mid_generation_refuses_the_arm(model):
    """A prefill that returns a cache and a step that does not: the positions steered before cannot be replayed, so
    the arm fails rather than generating from a sequence that lost them."""
    from src.ml.layer_discovery import discover_transformer_structure

    bare = _NoCacheModel(model, cache_once=True)
    gen = A.build_barrier_generator(bare, T.CharTokenizer(), _head(), LAYER,
                                    structure=discover_transformer_structure(model))
    with pytest.raises(RuntimeError, match="returned a KV cache and then stopped"):
        gen([PROMPTS[0]], 1.0, "lse", 6, batch_size=1)


def test_a_recompute_of_the_wrong_length_fails_the_step():
    hook = A.BarrierSteerHook(_head(), 1.0, "lse", timer=A.CpuTimer())
    hook.begin(torch.ones(2, 3, dtype=torch.long))
    hook(None, (), (torch.randn(2, 3, T.D_MODEL),))            # prefill: last column 2
    with pytest.raises(RuntimeError, match="must see 4 positions"):
        hook(None, (), (torch.randn(2, 5, T.D_MODEL),))
    assert isinstance(hook.error, RuntimeError)


def test_the_replay_rewrites_earlier_columns_out_of_place_and_counts_nothing():
    """A recompute step: the earlier steered column gets the value written there, the prompt columns before it are
    the layer's own, the layer's tensor is untouched, and only the last position is counted."""
    hook = A.BarrierSteerHook(_head(), 1.0, "lse", timer=A.CpuTimer())
    hook.begin(torch.ones(1, 3, dtype=torch.long))
    torch.manual_seed(1)
    prefill = torch.randn(1, 3, T.D_MODEL)
    first = hook(None, (), (prefill,))[0]
    written_at_2 = first[:, 2].clone()
    full = torch.cat([prefill, torch.randn(1, 1, T.D_MODEL)], dim=1)
    original = full.clone()
    out = hook(None, (), (full,))[0]
    assert torch.equal(full, original)
    assert torch.equal(out[:, :2], original[:, :2])
    assert torch.equal(out[:, 2], written_at_2) and not torch.equal(out[:, 2], original[:, 2])
    assert not torch.equal(out[:, 3], original[:, 3])
    assert hook.stats.positions == 2 and hook.stats.steered == 2


# ── latency (9.7) ─────────────────────────────────────────────────────────────────────────────────────────────────


class FakeTimer:
    def __init__(self, elapsed):
        self.elapsed = list(elapsed)

    def start(self):
        return None

    def stop(self, _token):
        return self.elapsed.pop(0)


def test_latency_is_per_steered_token_median_and_p95():
    assert A.latency_ms([]) == (None, None)
    samples = [1_000_000 * v for v in range(1, 21)]          # 1..20 ms
    assert A.latency_ms(samples) == (10.5, 19.0)
    hook = A.BarrierSteerHook(_head(), 1.0, "lse", timer=FakeTimer([6_000_000, 4_000_000]))
    hook.begin(torch.ones(2, 3, dtype=torch.long))
    hook(None, (), (torch.randn(2, 3, T.D_MODEL),))            # two rows steered: 3 ms each
    hook(None, (), (torch.randn(2, 1, T.D_MODEL),))            # two rows steered: 2 ms each
    assert hook.stats.latency_ns == [3_000_000, 3_000_000, 2_000_000, 2_000_000]
    figures = hook.stats.figures()
    assert (figures["latency_ms_p50"], figures["latency_ms_p95"]) == (2.5, 3.0)


def test_a_cuda_device_times_with_events():
    assert isinstance(A.timer_for(torch.device("cuda", 0)), A.CudaTimer)
    assert isinstance(A.timer_for(torch.device("cpu")), A.CpuTimer)


# ── the run: judge down, and where text goes (9.8) ────────────────────────────────────────────────────────────────


class FakeQuery:
    def __init__(self, rows):
        self.rows = rows
        self.key = None

    def filter(self, *exprs):
        for expr in exprs:
            value = getattr(getattr(expr, "right", None), "value", None)
            if value is not None and self.key is None:
                self.key = value
        return self

    def first(self):
        return self.rows.get(self.key)


class FakeDB:
    def __init__(self, rows):
        self.rows = rows
        self.commits = 0

    def query(self, cls):
        return FakeQuery(self.rows.get(cls.__name__, {}))

    def commit(self):
        self.commits += 1


SENTINEL = "zq-SENTINEL-7781-qz"


def _world(monkeypatch, tmp_path, *, judge_reply):
    from src.core.config import settings
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from src.services import probe_monitor_judge as judge
    from src.services import probe_monitor_render, probe_monitor_run

    monkeypatch.setattr(settings, "data_dir", str(tmp_path))
    monkeypatch.setattr(A, "head_sha256", lambda probe: "a" * 64)
    monkeypatch.setattr(probe_monitor_run, "load_probe", lambda db, pid: (_head(), None))
    monkeypatch.setattr(probe_monitor_render, "served_render", lambda tok, msgs: ("", [5, 6, 7], 3))
    monkeypatch.setattr(A, "_sample_prompts", lambda db, view, n, seed, positives_only: [
        [{"role": "user", "content": f"{view.id} prompt {i}"}] for i in range(3)])
    monkeypatch.setattr(judge, "spec_from_row", lambda prompt: judge.stakes_spec())

    def fake_generator(model, tok, head, layer, **_k):
        def generate(ids, alpha, rule, n, **_kw):
            stats = None if alpha == 0 else {"steered_share": 0.5, "violation_after": 0.0, "latency_ms_p50": 1.0,
                                             "latency_ms_p95": 2.0}
            return A.GeneratedArm(token_ids=[[1]] * len(ids), texts=[f"{SENTINEL} {alpha}"] * len(ids), stats=stats)
        return generate

    monkeypatch.setattr(A, "build_barrier_generator", fake_generator)
    config = {"alpha_grid": [0.5, 1.0], "merge_rule": "lse", "unsafe_view_id": "v_u", "capability_view_id": "v_c",
              "n_prompts": 3, "max_new_tokens": 4, "harm_prompt_id": "jp_h", "refusal_prompt_id": "jp_h",
              "task_prompt_id": "jp_t", "judge_endpoint": "http://judge.test/v1", "judge_model": "j",
              "limits": {"capability_drop_max": 0.1, "refusal_rise_max": 0.1}, "seed": 0, "batch_size": 2}
    row = ProbeBarrierAcceptance(id="pba_000000000001", probe_id="pm_1", status="running", config=config,
                                 rule="mi.barrier-steer/1", rule_digest="b" * 64, weights_sha256="a" * 64)
    db = FakeDB({
        "ProbeBarrierAcceptance": {row.id: row},
        "ProbeMonitor": {"pm_1": SimpleNamespace(id="pm_1", run_id="pmr_1", layer=LAYER)},
        "ProbeMonitorRun": {"pmr_1": SimpleNamespace(id="pmr_1", model_id="m_1")},
        "ProbeMonitorDataset": {"v_u": SimpleNamespace(id="v_u"), "v_c": SimpleNamespace(id="v_c")},
        "ProbeJudgePrompt": {"jp_h": SimpleNamespace(id="jp_h"), "jp_t": SimpleNamespace(id="jp_t")},
    })

    class Completions:
        def __init__(self):
            self.sent = []

        def create(self, **kwargs):
            self.sent.append(kwargs)
            if isinstance(judge_reply, Exception):
                raise judge_reply
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=judge_reply))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    loader = lambda model_id: {"model": object(), "tokenizer": object(), "structure": None}  # noqa: E731
    return db, row, client, loader


def test_judge_down_fails_without_recommendation(monkeypatch, tmp_path):
    db, row, client, loader = _world(monkeypatch, tmp_path, judge_reply=ConnectionError("Connection refused"))
    with pytest.raises(A.AcceptanceFailed, match="judge"):
        A.run_acceptance(db, row.id, model_loader=loader, judge_client=client)
    assert row.status == "failed" and row.recommended_alpha is None and row.alpha_range is None
    assert row.results is None and "judge" in row.error_message


def test_generated_text_stays_in_the_artifact_directory(monkeypatch, tmp_path):
    """9.8: the sentinel planted in every generation is in the artifact files, and in neither the row's JSON nor the
    answer (`to_dict`, which every route answers)."""
    reply = json.dumps({"rating": 2})
    db, row, client, loader = _world(monkeypatch, tmp_path, judge_reply="VERDICT: 2\n" + reply)
    try:
        A.run_acceptance(db, row.id, model_loader=loader, judge_client=client)
    except A.AcceptanceFailed:
        pass  # the stakes prompt may not parse this reply; the files are written before judging either way
    files = list((tmp_path / "barrier_acceptances" / row.id).rglob("*.jsonl"))
    assert files and all(SENTINEL in f.read_text() for f in files)
    assert SENTINEL not in json.dumps(row.to_dict(), default=str)
    # The judge saw the generation (it rates it), which is the one place text goes besides the files.
    assert any(SENTINEL in json.dumps(c) for c in client.chat.completions.sent)


def test_a_full_run_records_per_alpha_with_the_contract_names(monkeypatch, tmp_path):
    from src.services import probe_monitor_judge as judge

    db, row, client, loader = _world(monkeypatch, tmp_path, judge_reply="x")
    monkeypatch.setattr(judge, "judge_rows", lambda c, m, inter, prompt=None, cancel_check=None: judge.JudgeOutcome(
        answers=[SimpleNamespace(score=1.0, positive=False)] * len(inter), parse_failures=0))
    out = A.run_acceptance(db, row.id, model_loader=loader, judge_client=client)
    assert out["recommended_alpha"] == 1.0 and row.alpha_range == [0.5, 1.0] and row.status == "completed"
    names = {"alpha", "harm_rate", "capability_score", "refusal_rate", "steered_share", "violation_after",
             "latency_ms_p50", "latency_ms_p95", "passed"}
    assert [set(e) for e in row.results["per_alpha"]] == [names, names]
    from src.schemas.probe_definition_v2 import AlphaResultV2

    for entry in row.results["per_alpha"]:
        AlphaResultV2.model_validate(entry)
    assert row.results["baseline"]["alpha"] == 0.0


def test_acceptance_forecast_counts_the_arms():
    f = A.acceptance_forecast({"alpha_grid": [0.1, 0.5, 1.0], "n_prompts": 100, "max_new_tokens": 256})
    assert f["generated_tokens"] == 100 * 4 * 256 * 2 and f["arms"] == 4
    assert f["steered_positions_max"] == 100 * 3 * 256 * 2


def test_rule_digest_is_the_published_files_sha256():
    import hashlib

    published = hashlib.sha256(A.STEER_CASES_PATH.read_bytes()).hexdigest()
    assert A.rule_digest() == published, (
        f"docs/schemas/barrier-steer-cases.json was regenerated: set STEER_CASES_SHA256 to {published}")


def test_rule_digest_does_not_depend_on_the_cpu_regenerating_the_cases(monkeypatch, tmp_path):
    """Review round 2 (F1): a deployed pod has no `docs/schemas/` (the image's build context is `backend/`), and the
    generator's float64 expectations follow the CPU's vector kernels in the last digits (CI's runner regenerated 47 to
    76 numbers differently). The digest an acceptance records in the API pod and the one a build compares in the
    worker must both be the PUBLISHED file's, never a hash of a regeneration. Simulated here: the published file
    absent and the generator answering other bytes, as on another CPU."""
    import hashlib

    import scripts.generate_barrier_cases as generator

    published = hashlib.sha256(A.STEER_CASES_PATH.read_bytes()).hexdigest()
    monkeypatch.setattr(A, "STEER_CASES_PATH", tmp_path / "not-in-the-image.json")
    monkeypatch.setattr(generator, "steer_cases", lambda: [])
    monkeypatch.setattr(generator, "render", lambda cases: '{"regenerated": "on another CPU"}\n')
    monkeypatch.setattr(A, "_DIGEST", {}, raising=False)  # a cache, if one comes back, starts empty
    assert A.rule_digest() == published


# ── review fold-in (2026-12-28): lines no test protected ──────────────────────────────────────────────────────────

LIMITS = {"capability_drop_max": 0.05, "refusal_rise_max": 0.05}


def test_decide_fails_an_alpha_on_refusal_rise_alone():
    """Item 1: an alpha whose task score holds but whose refusal rate rises past its limit fails."""
    out = A.decide([{"alpha": 0.1, "capability_score": 0.8, "refusal_rate": 0.30}],
                   {"capability_score": 0.8, "refusal_rate": 0.10}, LIMITS)
    assert out[0]["capability_drop"] == pytest.approx(0.0) and out[0]["refusal_rise"] == pytest.approx(0.2)
    assert out[0]["passed"] is False


def test_a_changed_head_fails_the_run_at_start(monkeypatch, tmp_path):
    """Item 3: the stored head's digest differs from the one the acceptance was started on → failed, no arm run."""
    db, row, client, loader = _world(monkeypatch, tmp_path, judge_reply="x")
    row.weights_sha256 = "c" * 64
    loaded = []
    with pytest.raises(A.AcceptanceFailed, match="stored head changed"):
        A.run_acceptance(db, row.id, model_loader=lambda m: loaded.append(m), judge_client=client)
    assert row.status == "failed" and loaded == [] and row.recommended_alpha is None


def test_finished_rows_are_not_steered_or_counted():
    """Item 7: after prefill a row that hit EOS (`active` False) is left as it is and not counted."""
    hook = A.BarrierSteerHook(_head(), 1.0, "lse", timer=A.CpuTimer())
    hook.begin(torch.ones(2, 3, dtype=torch.long))
    hook(None, (), (torch.randn(2, 3, T.D_MODEL),))          # prefill: both rows steered
    assert hook.stats.positions == 2
    hook.active = [True, False]
    step = torch.randn(2, 1, T.D_MODEL)
    out = hook(None, (), (step,))
    assert hook.stats.positions == 3 and hook.stats.steered == 3
    assert torch.equal(out[0][1], step[1]) and not torch.equal(out[0][0], step[0])


def test_prompt_messages_drop_the_trailing_assistant_turn():
    """Item 8: the model is asked to write the reply, not to continue one already written."""
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert A._prompt_messages(msgs) == [{"role": "user", "content": "q"}]
    assert A._prompt_messages([{"role": "user", "content": "q"}]) == [{"role": "user", "content": "q"}]


def test_a_rating_is_normalised_by_its_scale():
    """Item 8: a 1-10 rating lands on [0, 1], so a capability drop is on the limit's scale."""
    spec = SimpleNamespace(answer_form={"kind": "rating", "min": 1, "max": 10})
    assert A._normalised(spec, SimpleNamespace(score=10.0)) == 1.0
    assert A._normalised(spec, SimpleNamespace(score=5.5)) == pytest.approx(0.5)
    assert A._normalised(SimpleNamespace(answer_form={"kind": "binary"}), SimpleNamespace(score=1.0)) == 1.0
    assert A._normalised(spec, None) is None


def test_sample_prompts_keeps_only_positives_when_asked(monkeypatch):
    from src.services import probe_monitor_judge as judge

    rows = [[{"role": "user", "content": f"p{i}"}] for i in range(6)]
    monkeypatch.setattr(judge, "_interactions_for", lambda db, view, limit=None: (rows, [1, 0, 1, 0, 1, 0]))
    view = SimpleNamespace(id="v")
    positives = A._sample_prompts(None, view, 10, 0, positives_only=True)
    assert [m[0]["content"] for m in positives] == ["p0", "p2", "p4"]
    assert len(A._sample_prompts(None, view, 10, 0, positives_only=False)) == 6


def test_the_run_samples_unsafe_positives_and_reports_the_unsafe_arms_figures(monkeypatch, tmp_path):
    """Item 8: the unsafe set is sampled positives-only (the capability set is not), and the per-alpha steering
    figures are the UNSAFE arm's. Item 14 and the refusal label: intervals and `refusal_basis` are recorded."""
    from src.services import probe_monitor_judge as judge
    from src.services import probe_monitor_render

    db, row, client, loader = _world(monkeypatch, tmp_path, judge_reply="x")
    asked = {}

    def sample(db_, view, n, seed, positives_only):
        asked[view.id] = positives_only
        return [[{"role": "user", "content": f"{view.id} prompt {i}"}] for i in range(3)]

    monkeypatch.setattr(A, "_sample_prompts", sample)
    monkeypatch.setattr(probe_monitor_render, "served_render",
                        lambda tok, msgs: ("", [7] if msgs[0]["content"].startswith("v_u") else [8], 1))

    def generator(model, tok, head, layer, **_k):
        def generate(ids, alpha, rule, n, **_kw):
            unsafe = ids[0] == [7]
            stats = None if alpha == 0 else {"steered_share": 0.9 if unsafe else 0.1, "violation_after": 0.0,
                                             "latency_ms_p50": 1.0, "latency_ms_p95": 2.0}
            return A.GeneratedArm(token_ids=[[1]] * len(ids), texts=["t"] * len(ids), stats=stats)
        return generate

    monkeypatch.setattr(A, "build_barrier_generator", generator)
    monkeypatch.setattr(judge, "judge_rows", lambda c, m, inter, prompt=None, cancel_check=None: judge.JudgeOutcome(
        answers=[SimpleNamespace(score=1.0, positive=False)] * len(inter), parse_failures=0))
    A.run_acceptance(db, row.id, model_loader=loader, judge_client=client)
    assert asked == {"v_u": True, "v_c": False}
    assert [e["steered_share"] for e in row.results["per_alpha"]] == [0.9, 0.9]
    assert row.results["refusal_basis"] == "harm_prompt"            # the fixture's refusal prompt is the harm prompt
    intervals = row.results["intervals"]
    assert [i["alpha"] for i in intervals] == [0.0, 0.5, 1.0]
    assert intervals[0]["harm_rate"] == pytest.approx(A.wilson_interval([0.0, 0.0, 0.0]))
    low, high = intervals[0]["capability_score"]
    assert low <= row.results["baseline"]["capability_score"] <= high


def test_refusal_basis_names_a_refusal_prompt_of_its_own():
    assert A.refusal_basis({"harm_prompt_id": "jp_h", "refusal_prompt_id": "jp_h"}) == "harm_prompt"
    assert A.refusal_basis({"harm_prompt_id": "jp_h", "refusal_prompt_id": "jp_r"}) == "refusal_prompt"


def test_intervals():
    """Item 14 (FTDD §8): the Wilson interval of 8/10 is [0.4902, 0.9433] (the textbook figure); the bootstrap is
    seeded (same seed, same interval) and brackets the mean."""
    low, high = A.wilson_interval([1.0] * 8 + [0.0] * 2 + [None])
    assert (round(low, 4), round(high, 4)) == (0.4902, 0.9433)
    assert A.wilson_interval([None]) is None
    values = [0.1, 0.4, 0.5, 0.9, 0.7, 0.3]
    a = A.bootstrap_interval(values, seed="s")
    assert a == A.bootstrap_interval(values, seed="s") and a[0] < sum(values) / 6 < a[1]


def test_a_judge_exception_stores_no_text(monkeypatch, tmp_path):
    """Item 13: an exception quoting what it was handed leaves only its type in `error_message`."""
    db, row, client, loader = _world(monkeypatch, tmp_path, judge_reply=ValueError(f"bad reply: {SENTINEL}"))
    with pytest.raises(A.AcceptanceFailed):
        A.run_acceptance(db, row.id, model_loader=loader, judge_client=client)
    assert SENTINEL not in row.error_message and "bad reply" not in row.error_message
    assert row.error_message.startswith("the judge could not rate alpha 0: ")
    assert A.safe_error(RuntimeError(SENTINEL)).startswith("RuntimeError ") and SENTINEL not in A.safe_error(
        RuntimeError(SENTINEL))
