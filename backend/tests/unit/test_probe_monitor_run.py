"""069 FR-069.3: a linear run is what it was before architectures existed, to cross-CPU tolerance (`LOSS_REL` below).

⚠ THE GOLDEN WAS CAPTURED BEFORE THE RUN CODE CHANGED (FTASKS 5.1, committed first). Written afterwards it would
assert that the new code agrees with itself. `tests/fixtures/probe_linear_run_golden.json` holds, per rule, the
SHA-256 of the stored safetensors file (a record), its tensors and bias (added 2026-12-28 from a re-run whose digest
matched the original capture byte for byte) and the row's columns, from the S5 training call and `_persist_probe` on a
deterministic CPU fixture. Regenerate ONLY by deliberate decision: `GOLDEN_WRITE=1 pytest this file`.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "probe_linear_run_golden.json"
D_MODEL = 16
RULES = ("mean", "attention", "rolling_mean_max")


def make_rows(n: int = 48, seed: int = 0):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=D_MODEL).astype(np.float32)
    rows, labels = [], []
    for i in range(n):
        y = i % 2
        block = rng.normal(0.0, 1.0, size=(int(rng.integers(4, 30)), D_MODEL)).astype(np.float32)
        if y:
            block += 0.12 * direction
        rows.append(block)
        labels.append(y)
    split = int(n * 0.75)
    return rows[:split], labels[:split], rows[split:], labels[split:]


class FakeDb:
    """`add`/`flush`/`commit` as `_persist_probe` uses them; `flush` assigns the id the ORM default would."""

    def __init__(self) -> None:
        self.added: List[Any] = []

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    def flush(self) -> None:
        for i, obj in enumerate(self.added):
            if getattr(obj, "id", None) is None:
                obj.id = f"pm_golden_{i}"

    def commit(self) -> None:
        pass


def _context(tmp_path: Path, **extra: Any):
    from src.services.probe_monitor_run import RunContext

    return RunContext(
        run_id="pmr_golden", config={}, artifact_dir=tmp_path, seed=1337, scope="all", max_length=64,
        target_fpr=0.01, rules=list(RULES), rolling_windows=[4], top_n_layers=1, val_fraction=0.25, **extra,
    )


def _run(context) -> Any:
    return SimpleNamespace(id="pmr_golden", environment={}, behaviour=None, behaviour_label=None,
                           sub_question=None, behaviour_version=None)


def linear_outputs(tmp_path: Path) -> Dict[str, Any]:
    """What S5 + `_persist_probe` write for a linear run, per rule: the file digest and the row columns."""
    from src.services.probe_monitor_run import _persist_probe, train_probe

    train_rows, train_labels, val_rows, val_labels = make_rows()
    context = _context(tmp_path)
    db = FakeDb()
    out: Dict[str, Any] = {}
    for rule in RULES:
        for window in context.rule_windows(rule):
            trained, head = train_probe(
                context, rule, window, 3, train_rows, train_labels, val_rows, val_labels, epochs=30,
            )
            probe = _persist_probe(db, _run(context), trained, head, 3, context, None, None)
            data = Path(probe.weights_path).read_bytes()
            from safetensors import safe_open

            with safe_open(str(probe.weights_path), framework="pt") as stored:
                tensors = {name: stored.get_tensor(name).tolist() for name in sorted(stored.keys())}
                bias = stored.metadata()["bias"]
            out[rule] = {
                "sha256": hashlib.sha256(data).hexdigest(),
                "rule_params": probe.rule_params,
                "streamable": probe.streamable,
                "val_metrics": json.loads(json.dumps(probe.val_metrics)),
                "bias": float(bias),
                "tensors": tensors,
            }
    return out


#: ⚠ CROSS-CPU TOLERANCES, NOT BYTE IDENTITY (fixed 2026-12-28). The golden was captured on one CPU; GitHub's runners
#: are a mix of CPU models, and torch/MKL pick their reduction kernels by CPU, so the same seeded fit differs in the
#: last float32 bit (the mean and rolling rules: losses 3e-8 to 1.2e-7 apart) and the attention rule's softmax carries
#: that to ~1e-4 by epoch 20. Main run 52197681513 (shard 4) failed on exactly that while the PR run of the same
#: commit passed; the replayed worker order passed here, so it was never a leak between tests. `ATEN_CPU_CAPABILITY=
#: default` reproduces the class locally (attention weights up to 7.4e-4 apart). What a real change moves (the
#: learning rate, the standardisation, the rule, the epoch kept) is orders of magnitude past these tolerances:
#: `test_the_golden_still_catches_a_real_change` pins that. The file digest is kept as a record, not compared.
LOSS_REL = 1e-3
AUROC_ABS = 1 / 30      # one validation pair (1 of 36 here) may swap on a near-tie; a real change moves more
TENSOR_ABS = 5e-3


def assert_matches_golden(got: Dict[str, Any], expected: Dict[str, Any]) -> None:
    assert sorted(got) == sorted(expected)
    for rule, want in expected.items():
        have = got[rule]
        assert have["rule_params"] == want["rule_params"], rule
        assert have["streamable"] == want["streamable"], rule
        hv, wv = have["val_metrics"], want["val_metrics"]
        assert sorted(hv) == sorted(wv), rule
        for key in wv:
            if key == "history":
                assert [e["epoch"] for e in hv[key]] == [e["epoch"] for e in wv[key]], rule
                for h, w in zip(hv[key], wv[key], strict=True):
                    assert h["loss"] == pytest.approx(w["loss"], rel=LOSS_REL), (rule, h["epoch"])
                    assert h["val_auroc"] == pytest.approx(w["val_auroc"], abs=AUROC_ABS), (rule, h["epoch"])
            elif key == "val_auroc":
                assert hv[key] == pytest.approx(wv[key], abs=AUROC_ABS), rule
            else:   # best_epoch, epochs_run, the selection note: structural, exact
                assert hv[key] == wv[key], (rule, key)
        assert have["bias"] == pytest.approx(want["bias"], abs=TENSOR_ABS), rule
        assert sorted(have["tensors"]) == sorted(want["tensors"]), rule
        for name, values in want["tensors"].items():
            assert np.allclose(have["tensors"][name], values, rtol=0, atol=TENSOR_ABS), (rule, name)


def test_linear_run_is_unchanged(tmp_path):
    got = linear_outputs(tmp_path)
    if os.environ.get("GOLDEN_WRITE") == "1":
        GOLDEN.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n")
    expected = json.loads(GOLDEN.read_text())
    assert_matches_golden(got, expected)


def test_the_golden_still_catches_a_real_change(tmp_path, monkeypatch):
    """The tolerances absorb CPU noise only: a 5% learning-rate change, the smallest real change tried, is refused."""
    from src.services import probe_monitor_trainer as trainer

    real = trainer.train_rule
    monkeypatch.setattr(trainer, "train_rule", lambda *a, **k: real(*a, **{**k, "lr": trainer.DEFAULT_LR * 1.05}))
    with pytest.raises(AssertionError):
        assert_matches_golden(linear_outputs(tmp_path), json.loads(GOLDEN.read_text()))


def test_training_stage_dispatches_on_architecture(tmp_path, monkeypatch):
    """S5's one call (`train_probe`) picks the trainer by the run's architecture: call counts and arguments."""
    import torch

    from src.ml import probe_architectures as arch
    from src.ml.mlp_head import MlpHead
    from src.ml.probe_monitor_model import ProbeHead
    from src.services import probe_monitor_trainer as trainer
    from src.services.probe_monitor_run import train_probe

    calls: Dict[str, List[Any]] = {"train_rule": [], "train_mlp": []}
    real_rule, real_mlp = trainer.train_rule, trainer.train_mlp
    monkeypatch.setattr(trainer, "train_rule", lambda *a, **k: calls["train_rule"].append(k) or real_rule(*a, **k))
    monkeypatch.setattr(trainer, "train_mlp", lambda *a, **k: calls["train_mlp"].append(k) or real_mlp(*a, **k))
    train_rows, train_labels, val_rows, val_labels = make_rows()

    linear = _context(tmp_path)
    _trained, head = train_probe(linear, "mean", None, 2, train_rows, train_labels, val_rows, val_labels, epochs=3)
    assert isinstance(head, ProbeHead) and head.layer == 2
    assert [len(calls["train_rule"]), len(calls["train_mlp"])] == [1, 0]

    params = arch.resolve({"type": "mlp", "params": {"hidden_widths": [5], "dropout": 0.0}})[1].model_dump()
    mlp = _context(tmp_path, architecture="mlp", architecture_params=params)
    trained, head = train_probe(mlp, "max", None, 4, train_rows, train_labels, val_rows, val_labels, epochs=3)
    assert isinstance(head, MlpHead) and head.layer == 4 and head.hidden_widths == (5,)
    assert [len(calls["train_rule"]), len(calls["train_mlp"])] == [1, 1]
    assert calls["train_mlp"][0]["params"] == {**params, "epochs": 3}
    assert calls["train_mlp"][0]["seed"] == mlp.seed
    # The head scores what the trainer stored.
    x = torch.as_tensor(val_rows[0])
    assert torch.equal(head.token_scores(x), MlpHead.from_tensors(trained.params, trained.tensors).token_scores(x))


def test_architecture_defaults_are_written_out():
    from src.ml.probe_architectures import MlpParams
    from src.schemas.probe_monitor import ProbeRunConfig

    config = ProbeRunConfig(architecture={"type": "mlp", "params": {"hidden_widths": [64]}})
    stored = config.model_dump()["architecture"]
    assert stored == {"type": "mlp", "params": MlpParams(hidden_widths=[64]).model_dump()}
    assert ProbeRunConfig().model_dump()["architecture"] == {"type": "linear", "params": {}}
    # A run row's config feeds the run context.
    from src.services.probe_monitor_run import context_from_row

    context = context_from_row(SimpleNamespace(id="r", config=config.model_dump()))
    assert (context.architecture, context.architecture_params) == ("mlp", stored["params"])
    assert context_from_row(SimpleNamespace(id="r", config={})).architecture == "linear"


def test_mlp_default_rules_drop_attention():
    from src.schemas.probe_monitor import ProbeRunConfig

    assert ProbeRunConfig(architecture={"type": "mlp"}).rules == ["mean", "max"]
    assert ProbeRunConfig().rules == ["mean", "max", "attention"]
    # Explicit rules are kept as given: a refused one gets its coded refusal from forecast/submit.
    assert ProbeRunConfig(architecture={"type": "mlp"}, rules=["attention"]).rules == ["attention"]
    with pytest.raises(ValueError):
        ProbeRunConfig(architecture={"type": "mlp", "params": {"activation": "tanh"}})


def test_mlp_probe_row_and_file(tmp_path):
    """`_persist_probe` writes the MLP keys, the metadata and the architecture columns (FTASKS 3.5)."""
    from safetensors import safe_open

    from src.ml import probe_architectures as arch
    from src.services.probe_monitor_run import _persist_probe, train_probe

    params = arch.resolve({"type": "mlp", "params": {"hidden_widths": [5, 3], "norm": "layernorm"}})[1].model_dump()
    context = _context(tmp_path, architecture="mlp", architecture_params=params)
    train_rows, train_labels, val_rows, val_labels = make_rows()
    trained, head = train_probe(context, "last", None, 1, train_rows, train_labels, val_rows, val_labels, epochs=2)
    probe = _persist_probe(FakeDb(), _run(context), trained, head, 1, context, None, None)
    assert probe.architecture == "mlp" and probe.architecture_params == {**params, "epochs": 2}
    assert probe.streamable is False          # `last` is not streamable whatever the head
    with safe_open(probe.weights_path, framework="pt") as handle:
        assert list(handle.keys()) == sorted(t.name for t in arch.tensor_manifest("mlp", params, D_MODEL))
        assert handle.metadata() == {"architecture": "mlp", "activation": "relu", "norm": "layernorm",
                                     "norm_eps": "1e-05", "format_version": "1"}
    mean_probe = _persist_probe(FakeDb(), _run(context), *train_probe(
        context, "mean", None, 1, train_rows, train_labels, val_rows, val_labels, epochs=2), 1, context, None, None)
    assert mean_probe.streamable is True


def test_training_stage_dispatches_on_architecture_barrier_mlp(tmp_path, monkeypatch):
    """070 FR-070.5 wiring (`test_training_stage_dispatches_on_architecture[barrier_mlp]`): a barrier run's S5 call
    reaches `train_barrier` once, with the run's params (passes capped by `epochs`), seed and concept codes, and no
    other trainer; the head is the `BarrierHead` `head_from_tensors` builds from what was stored."""
    import torch

    from src.ml import probe_architectures as arch
    from src.ml.barrier import BarrierHead
    from src.services import probe_monitor_trainer as trainer
    from src.services.probe_monitor_run import train_probe

    calls: Dict[str, List[Any]] = {"train_rule": [], "train_mlp": [], "train_barrier": []}
    for name in calls:
        real = getattr(trainer, name)
        monkeypatch.setattr(trainer, name, lambda *a, _n=name, _r=real, **k: calls[_n].append(k) or _r(*a, **k))
    train_rows, train_labels, val_rows, val_labels = make_rows()
    params = arch.resolve({"type": "barrier_mlp", "params": {
        "k": 2, "concepts": ["x", "y"], "training_mode": "independent", "eps_grid": [0.1], "lambda_grid": [1.0],
        "per_barrier": {"hidden_widths": [4], "activation": "gelu", "norm": "layernorm", "dropout": 0.0}}})[1]
    params = params.model_dump()
    barrier = _context(tmp_path, architecture="barrier_mlp", architecture_params=params)
    train_concepts = [(i // 2) % 2 for i in range(len(train_labels))]
    val_concepts = [(i // 2) % 2 for i in range(len(val_labels))]
    monkeypatch.setattr(trainer, "BARRIER_MIN_CONCEPT_TOKENS", 1)
    trained, head = train_probe(barrier, "max", None, 5, train_rows, train_labels, val_rows, val_labels, epochs=2,
                                concepts=(train_concepts, val_concepts))
    assert [len(calls[n]) for n in ("train_rule", "train_mlp", "train_barrier")] == [0, 0, 1]
    call = calls["train_barrier"][0]
    assert call["params"] == {**params, "max_passes": 2} and call["seed"] == barrier.seed
    assert call["train_concepts"] == train_concepts and call["val_concepts"] == val_concepts
    assert isinstance(head, BarrierHead) and head.layer == 5 and head.k == 2 and head.concepts == ("x", "y")
    x = torch.as_tensor(val_rows[0])
    assert torch.equal(head.token_scores(x), BarrierHead.from_tensors(trained.params, trained.tensors).token_scores(x))
    # Without a concept column the trainer is told so (None), never handed invented codes.
    joint = _context(tmp_path, architecture="barrier_mlp", architecture_params={**params, "training_mode": "joint"})
    train_probe(joint, "max", None, 5, train_rows, train_labels, val_rows, val_labels, epochs=1)
    assert (calls["train_barrier"][1]["train_concepts"], calls["train_barrier"][1]["val_concepts"]) == (None, None)


def test_run_concepts_reads_the_training_views_snapshot_by_split_position(tmp_path):
    """I70-D4: each row's concept is the snapshot code at its SPLIT POSITION (`Example.index`), in the run's order."""
    import numpy as np

    from src.services import view_columns
    from src.services.probe_monitor_run import _run_concepts

    codes, values = view_columns.encode(["b", "a", "b", "z", "a"], 10, "kind")
    entry = view_columns._write_column(tmp_path / "view", "kind", codes, values)
    view = SimpleNamespace(id="pmd_x", column_snapshots={"kind": entry})
    examples = [SimpleNamespace(index=i) for i in (4, 0, 2, 1, 3)]
    params = {"concept_column": "kind", "concepts": ["a", "b"]}
    context = _context(tmp_path, architecture="barrier_mlp", architecture_params=params)
    assert _run_concepts(context, view, examples, [0, 1, 2], [3, 4]) == ([0, 1, 1], [0, -1])
    assert _run_concepts(_context(tmp_path, architecture="barrier_mlp", architecture_params={}), view, examples,
                         [0], [1]) is None
    assert _run_concepts(_context(tmp_path), view, examples, [0], [1]) is None
    assert np.asarray(codes).tolist() == [0, 1, 0, 2, 1]


def test_s5_passes_the_runs_concept_codes_to_train_probe():
    """070 FR-070.5 wiring at the CALLER (memory: mutation survivors cluster on callers): S5's one `train_probe` call
    in `execute_probe_run` hands it `concepts=run_concepts`, and `run_concepts` is `_run_concepts(...)` over the
    training view, the examples and the split. Read from the AST of the live function, not a source regex."""
    import ast
    import inspect
    import textwrap

    from src.services import probe_monitor_run as run_module

    tree = ast.parse(textwrap.dedent(inspect.getsource(run_module.execute_probe_run)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "train_probe"]
    assert len(calls) == 1
    keywords = {k.arg: k.value for k in calls[0].keywords}
    assert isinstance(keywords.get("concepts"), ast.Name) and keywords["concepts"].id == "run_concepts"
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "run_concepts" for t in n.targets)]
    assert len(assigns) == 1 and getattr(assigns[0].value.func, "id", None) == "_run_concepts"
    assert [getattr(a, "id", None) for a in assigns[0].value.args] == [
        "context", "train_view", "examples", "train_index", "val_index"]
