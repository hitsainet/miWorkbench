"""ENH-016 B4 Part B: a fit continued from its saved state is the same computation as one uninterrupted run.

PLAN_resumable_fit.md proofs 1-3: equivalence (2N in one run == N, saved, loaded, then N more), checkpoint recovery
after a kill, and refusals by field name plus a reused prompt. A tiny random model on CPU; comparisons are bitwise.
"""

from __future__ import annotations

import pytest
import torch

from src.ml.jlens_fitter import FitStateMismatch, JacobianFitter, ReusedPrompt
from src.services import jlens_fit_state as fs


class _Block(torch.nn.Module):
    """A nonlinear, position-mixing block, so every prompt's J differs."""

    def __init__(self, d, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.w = torch.nn.Parameter(torch.randn(d, d, generator=g) * 0.4)

    def forward(self, h):
        mixed = torch.cumsum(h, dim=1) / torch.arange(1, h.shape[1] + 1).view(1, -1, 1)
        return (torch.tanh(mixed @ self.w.T) + h,)


class _Model(torch.nn.Module):
    def __init__(self, d=5):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(d, s) for s in range(4)])
        g = torch.Generator().manual_seed(9)
        self.embed = torch.nn.Embedding(200, d)
        with torch.no_grad():
            self.embed.weight.copy_(torch.randn(200, d, generator=g))

    def forward(self, input_ids=None, **_):
        h = self.embed(input_ids)
        for b in self.blocks:
            h = b(h)[0]
        return h


class _Structure:
    def __init__(self, m):
        self.layers_module = m.blocks
        self.num_layers = 4
        self.attention_module = None


class _Tok:
    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([[1 + (ord(c) * 7 + i) % 199 for i, c in enumerate(text)]])}


MODEL = _Model()
PROMPTS = [f"prompt {i:03d} " + "abcdefghij"[i % 10] * (6 + i % 9) for i in range(24)]


def _fitter(**kw):
    kw.setdefault("stop_rule", "fixed_count")
    return JacobianFitter(MODEL, _Tok(), _Structure(MODEL), min_prompts=2, chunk=2, skip_first_positions=2,
                          max_seq_len=20, **kw)


def _assert_same(a, b):
    assert sorted(a.jacobians) == sorted(b.jacobians)
    for layer in a.jacobians:
        assert torch.equal(a.jacobians[layer], b.jacobians[layer]), layer
        assert torch.equal(a.state.half_a[layer], b.state.half_a[layer])
        assert torch.equal(a.state.half_b[layer], b.state.half_b[layer])
    assert (a.state.count_a, a.state.count_b) == (b.state.count_a, b.state.count_b)
    assert a.deltas == b.deltas
    assert a.prompts_seen == b.prompts_seen
    assert a.position_spread_mean == b.position_spread_mean
    assert a.split_half_delta == b.split_half_delta


def test_2N_in_one_run_equals_N_then_N_resumed_through_a_saved_state(tmp_path):
    whole = _fitter().fit(PROMPTS, layers=[0, 1])
    first = _fitter().fit(PROMPTS[:11], layers=[0, 1], corpus_name="seg1")
    fs.save_state(tmp_path / "fit_state.pt", first.state, {"weights_identity": "w"})
    state, prov = fs.load_state(tmp_path / "fit_state.pt")
    assert prov == {"weights_identity": "w"}
    resumed = _fitter().fit(PROMPTS[11:], layers=[0, 1], state=state, corpus_name="seg2")
    _assert_same(whole, resumed)
    assert [s["corpus_name"] for s in resumed.state.segments] == ["seg1", "seg2"]
    assert [s["n_prompts"] for s in resumed.state.segments] == [11, 13]


def test_the_running_mean_rule_continues_identically_with_a_window(tmp_path):
    kw = dict(stop_rule="running_mean", stop_window=3, convergence_delta=1e-9)
    whole = _fitter(**kw).fit(PROMPTS, layers=[1])
    first = _fitter(**kw).fit(PROMPTS[:10], layers=[1])
    fs.save_state(tmp_path / "s.pt", first.state, {})
    state, _ = fs.load_state(tmp_path / "s.pt")
    _assert_same(whole, _fitter(**kw).fit(PROMPTS[10:], layers=[1], state=state))


def test_a_killed_fit_recovers_from_its_checkpoint(tmp_path):
    ckpt = tmp_path / ".checkpoint-g0.pt"
    whole = _fitter().fit(PROMPTS, layers=[0, 1], corpus_name="c")

    class Killed(Exception):
        pass

    def kill_after_9(progress):
        if progress.prompts_seen == 9:
            raise Killed()

    with pytest.raises(Killed):
        _fitter().fit(PROMPTS, layers=[0, 1], corpus_name="c", on_progress=kill_after_9, checkpoint_every=4,
                      on_checkpoint=lambda st: fs.save_state(ckpt, st, {}))
    state, _ = fs.load_state(ckpt)
    assert state.counted == 8  # the last checkpoint before the kill
    recovered = _fitter().fit(PROMPTS, layers=[0, 1], corpus_name="c", state=state, recover=True)
    _assert_same(whole, recovered)
    assert [s["n_prompts"] for s in recovered.state.segments] == [24]  # one run, one segment
    assert fs.read_summary(ckpt)["prompts_total"] == 8


def test_a_reused_prompt_is_refused():
    first = _fitter().fit(PROMPTS[:6], layers=[0])
    with pytest.raises(ReusedPrompt):
        _fitter().fit(PROMPTS[5:9], layers=[0], state=first.state)


@pytest.mark.parametrize("field, kw", [
    ("layers", {}),
    ("target_layer", {"target_layer": "penultimate"}),
    ("freeze_qk", {"freeze_qk": True}),
    ("freeze_norms", {"freeze_norms": True}),
    ("skip_first_positions", {"skip_first_positions": 3}),
    ("max_seq_len", {"max_seq_len": 19}),
    ("stop_rule", {"stop_rule": "running_mean"}),
    ("stop_window", {"stop_window": 2}),
    ("convergence_delta", {"convergence_delta": 0.5}),
])
def test_a_recipe_mismatch_is_refused_naming_the_field(field, kw):
    first = _fitter().fit(PROMPTS[:6], layers=[0])
    base = dict(stop_rule="fixed_count")
    base.update(kw)
    skip = base.pop("skip_first_positions", 2)
    seq = base.pop("max_seq_len", 20)
    fitter = JacobianFitter(MODEL, _Tok(), _Structure(MODEL), min_prompts=2, chunk=2, skip_first_positions=skip,
                            max_seq_len=seq, **base)
    layers = [0, 1] if field == "layers" else [0]
    with pytest.raises(FitStateMismatch) as err:
        fitter.fit(PROMPTS[6:10], layers=layers, state=first.state)
    assert err.value.field == field


@pytest.mark.parametrize("field", fs.PROVENANCE_FIELDS)
def test_a_provenance_mismatch_is_refused_naming_the_field(field):
    saved = {"weights_identity": "w", "dtype": "bfloat16", "library_versions": "{}"}
    fs.check_provenance(saved, dict(saved))
    with pytest.raises(FitStateMismatch) as err:
        fs.check_provenance(saved, {**saved, field: "other"})
    assert err.value.field == field


def test_the_state_write_is_atomic_and_leaves_no_temp(tmp_path):
    first = _fitter().fit(PROMPTS[:4], layers=[0])
    info = fs.save_state(tmp_path / "fit_state.pt", first.state, {})
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fit_state.json", "fit_state.pt"]
    assert info["state_bytes"] == (tmp_path / "fit_state.pt").stat().st_size and info["prompts_total"] == 4


def _libs(**over):
    import json
    base = {fs.BUILD_KEY: "0.5.0+aaaa1111", "torch": "2.14.1", "transformers": "5.20.2", "numpy": "2.5.4"}
    return json.dumps({**base, **over}, sort_keys=True)


def _prov(**over):
    return {"weights_identity": "w", "dtype": "bfloat16", "library_versions": _libs(),
            "fitter_code": fs.fitter_code_digest(), **over}


def test_a_new_build_with_the_same_fitter_code_and_libraries_still_resumes():
    # 2026-12-14: every deploy changed the build tag and refused every saved part although no fitter line changed.
    fs.check_provenance(_prov(), _prov(library_versions=_libs(**{fs.BUILD_KEY: "0.5.0+bbbb2222"})))


def test_a_different_torch_is_still_refused():
    with pytest.raises(FitStateMismatch) as exc:
        fs.check_provenance(_prov(), _prov(library_versions=_libs(torch="2.15.0")))
    assert exc.value.args and "library_versions" in str(exc.value)


def test_different_fitter_code_is_refused_naming_the_field():
    with pytest.raises(FitStateMismatch) as exc:
        fs.check_provenance(_prov(), _prov(fitter_code="0" * 64))
    assert "fitter_code" in str(exc.value)


def test_a_state_saved_before_the_digest_existed_resumes_on_its_libraries():
    legacy = _prov()
    legacy.pop("fitter_code")
    fs.check_provenance(legacy, _prov(library_versions=_libs(**{fs.BUILD_KEY: "0.5.0+cccc3333"})))


def test_the_digest_covers_the_fitter_source():
    import hashlib
    from pathlib import Path
    root = Path(fs.__file__).resolve().parent.parent
    h = hashlib.sha256()
    for rel in fs.FITTER_SOURCES:
        h.update(rel.encode()); h.update((root / rel).read_bytes())
    assert fs.fitter_code_digest() == h.hexdigest()
    assert "ml/jlens_fitter.py" in fs.FITTER_SOURCES


def test_the_fit_task_saves_the_fitter_digest_and_resumes_across_a_new_build(tmp_path, monkeypatch):
    """Through the real `_resume_setup`: the provenance a part fit saves carries `fitter_code`, and a state saved
    under another build tag (same libraries and fitter code) is continued, not refused."""
    import json
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_merge import parts_dir
    from src.workers import jlens_fit_tasks as t

    first = t._resume_setup(service_root=tmp_path, repo_id="org/m", part_label="p", resume_from_part=None,
                            replace_part=False, identity=None, checkpoint_every=None, corpus_construction="chunks")
    assert first.provenance["fitter_code"] == fs.fitter_code_digest()

    from src.ml.jlens_fitter import FitState
    state = FitState(recipe={}, layers=[0])
    old = dict(first.provenance)
    libs = json.loads(old["library_versions"]); libs[fs.BUILD_KEY] = "0.5.0+0ldbu1ld"
    old["library_versions"] = json.dumps(libs, sort_keys=True)
    part = parts_dir(JLensArtifactService(tmp_path), "org/m") / "p"
    part.mkdir(parents=True)
    fs.save_state(part / fs.STATE_FILE, state, old)
    resumed = t._resume_setup(service_root=tmp_path, repo_id="org/m", part_label="p", resume_from_part="p",
                              replace_part=False, identity=None, checkpoint_every=None, corpus_construction="chunks")
    assert resumed.state is not None


def test_fixed_count_measures_the_standard_rules_quantity_and_never_stops_on_it():
    """fixed_count records the SAME convergence figure as window_mean (the reference's per-prompt change, averaged
    over the window), judged against the same threshold, but fits every prompt. It used to record the change over a
    whole window (~W x larger): a 462-prompt part read 0.0231 where the reference quantity reads ~0.0020."""
    fixed = _fitter(stop_rule="fixed_count", convergence_delta=1e9).fit(PROMPTS, layers=[0, 1])
    windowed = _fitter(stop_rule="window_mean", convergence_delta=0.0).fit(PROMPTS, layers=[0, 1])
    assert fixed.prompts_seen == windowed.prompts_seen == len(PROMPTS)
    assert fixed.final_running_mean_change == pytest.approx(windowed.final_running_mean_change, rel=1e-9)
    assert fixed.converged is True  # judged by the standard rule: a huge threshold is met ...
    assert fixed.prompts_seen == len(PROMPTS)  # ... and fixed_count still fits every prompt
