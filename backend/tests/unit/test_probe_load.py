"""`load_probe` builds every head through `head_from_tensors` (069 FR-069.7, FTASKS 3.5)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.unit.test_probe_monitor_run import FakeDb, _context, _run, make_rows


class QueryDb(FakeDb):
    """`db.query(ProbeMonitor).filter(...).first()` answers the probe written through this db."""

    def query(self, _model):
        probe = self.added[-1]
        return SimpleNamespace(filter=lambda *_a: SimpleNamespace(first=lambda: probe))


def _write(tmp_path, **context_extra):
    from src.services.probe_monitor_run import _persist_probe, train_probe

    context = _context(tmp_path, **context_extra)
    db = QueryDb()
    train_rows, train_labels, val_rows, val_labels = make_rows()
    rule = "mean"
    trained, head = train_probe(context, rule, None, 6, train_rows, train_labels, val_rows, val_labels, epochs=3)
    probe = _persist_probe(db, _run(context), trained, head, 6, context, None, None)
    return db, probe, head, torch.as_tensor(val_rows[0])


def test_round_trip_linear(tmp_path):
    from src.ml.probe_monitor_model import ProbeHead
    from src.services.probe_monitor_run import load_probe

    db, probe, head, x = _write(tmp_path)
    loaded, trained = load_probe(db, probe.id)
    assert type(loaded) is ProbeHead and loaded.layer == 6
    assert torch.equal(loaded.token_scores(x), head.token_scores(x)) and loaded.bias == head.bias
    assert trained.rule == "mean"


def test_round_trip_mlp(tmp_path):
    from src.ml import probe_architectures as arch
    from src.ml.mlp_head import MlpHead
    from src.services.probe_monitor_run import load_probe

    params = arch.resolve({"type": "mlp", "params": {"hidden_widths": [6], "activation": "silu"}})[1].model_dump()
    db, probe, head, x = _write(tmp_path, architecture="mlp", architecture_params=params)
    loaded, trained = load_probe(db, probe.id)
    assert type(loaded) is MlpHead and loaded.layer == 6 and loaded.activation == "silu"
    assert torch.equal(loaded.token_scores(x), head.token_scores(x))
    assert trained.architecture == "mlp" and trained.params == {**params, "epochs": 3}


def test_pre_069_row_reads_as_linear(tmp_path):
    """A row with no architecture (the server default reads `linear`; an ORM object built before 069 has None)."""
    from src.ml.probe_monitor_model import ProbeHead
    from src.services.probe_monitor_run import load_probe

    db, probe, head, x = _write(tmp_path)
    probe.architecture = None
    probe.architecture_params = None
    loaded, _trained = load_probe(db, probe.id)
    assert type(loaded) is ProbeHead
    assert torch.equal(loaded.token_scores(x), head.token_scores(x))


def test_load_goes_through_head_from_tensors(tmp_path, monkeypatch):
    """The wiring: one constructor. Each load calls it exactly once with the row's architecture."""
    from src.ml import probe_architectures as arch
    from src.services.probe_monitor_run import load_probe

    db, probe, _head, _x = _write(tmp_path)
    seen = []
    real = arch.head_from_tensors
    monkeypatch.setattr(arch, "head_from_tensors", lambda t, p, tensors, layer, **k: seen.append((t, layer)) or real(
        t, p, tensors, layer, **k))
    load_probe(db, probe.id)
    assert seen == [("linear", 6)]


def test_summary_states_the_architecture_and_its_derived_fields(tmp_path):
    """FTASKS 8.3: the list and the report (one `probe_summary`) carry architecture, params, capabilities and the
    parameter count read from the stored file's header."""
    from src.api.v1.endpoints.probe_monitors import stored_parameter_count
    from src.ml import probe_architectures as arch
    from src.schemas.probe_monitor import ProbeMonitorSummary

    params = arch.resolve({"type": "mlp", "params": {"hidden_widths": [6], "activation": "silu"}})[1].model_dump()
    _db, probe, head, _x = _write(tmp_path, architecture="mlp", architecture_params=params)
    assert stored_parameter_count(probe) == head.parameter_count == arch.parameter_count("mlp", params, 16)
    _db, linear, _head, _x = _write(tmp_path)
    assert stored_parameter_count(linear) == 16 + 1
    assert stored_parameter_count(SimpleNamespace(weights_path=None)) is None
    summary = ProbeMonitorSummary.model_construct(architecture="mlp", architecture_params=params)
    assert summary.capabilities == arch.capabilities_of("mlp", params).as_dict()
    assert ProbeMonitorSummary.model_construct(architecture="kernel", architecture_params=None).capabilities == {
        "streamable": False, "differentiable": False, "steerable": False}
    assert "capabilities" in ProbeMonitorSummary.model_json_schema(mode="serialization")["properties"]


def test_round_trip_barrier(tmp_path):
    """070 FTASKS 6.4: S5 → `_persist_probe` → `load_probe` gives back the same `BarrierHead` (through
    `head_from_tensors`), the stored file carries the barrier metadata, and the sweep table is on the row."""
    from safetensors import safe_open

    from src.ml import probe_architectures as arch
    from src.ml.barrier import BarrierHead
    from src.services.probe_monitor_run import _persist_probe, load_probe, train_probe

    params = arch.resolve({"type": "barrier_mlp", "params": {
        "k": 2, "eps_grid": [0.1, 0.5], "lambda_grid": [1.0],
        "per_barrier": {"hidden_widths": [5], "activation": "gelu", "norm": "layernorm", "dropout": 0.0}}})[1]
    context = _context(tmp_path, architecture="barrier_mlp", architecture_params=params.model_dump())
    db = QueryDb()
    train_rows, train_labels, val_rows, val_labels = make_rows()
    trained, head = train_probe(context, "max", None, 6, train_rows, train_labels, val_rows, val_labels, epochs=3)
    probe = _persist_probe(db, _run(context), trained, head, 6, context, None, None)
    loaded, again = load_probe(db, probe.id)
    x = torch.as_tensor(val_rows[0])
    assert type(loaded) is BarrierHead and loaded.layer == 6 and loaded.k == 2
    assert loaded.concepts == ("0", "1") and loaded.eps_margin == trained.params["eps_margin"]
    assert torch.equal(loaded.token_scores(x), head.token_scores(x))
    assert again.architecture == "barrier_mlp" and again.params == trained.params
    sweep = probe.val_metrics["barrier_sweep"]
    assert sweep == trained.sweep and [r["eps"] for r in sweep["table"]] == [0.1, 0.5]
    assert sweep["table"][sweep["chosen"]]["chosen"] is True and isinstance(sweep["cap_unmet"], bool)
    assert probe.architecture == "barrier_mlp" and probe.architecture_params == trained.params
    with safe_open(probe.weights_path, framework="pt") as handle:
        meta = handle.metadata()
        names = list(handle.keys())
    assert meta["architecture"] == "barrier_mlp" and meta["kappa"] == "100.0" and meta["delta"] == "0.0"
    assert set(names) == {t.name for t in arch.tensor_manifest("barrier_mlp", trained.params, 16)}


# ── 070 debt (FTASKS 6.4): one `safe_open`, the names checked first, one tensor at a time ──────────────────────────


class _CountingOpen:
    """`safetensors.safe_open`, counting the tensors read through it."""

    def __init__(self, real):
        self.real = real
        self.reads: list[str] = []

    def __call__(self, *args, **kwargs):
        outer = self

        class _Handle:
            def __init__(self):
                self.cm = outer.real(*args, **kwargs)

            def __enter__(self):
                self.h = self.cm.__enter__()
                return self

            def __exit__(self, *exc):
                return self.cm.__exit__(*exc)

            def get_tensor(self, name):
                outer.reads.append(name)
                return self.h.get_tensor(name)

            def __getattr__(self, name):
                return getattr(self.h, name)

        return _Handle()


def _mlp_written(tmp_path):
    from src.ml import probe_architectures as arch

    params = arch.resolve({"type": "mlp", "params": {"hidden_widths": [6], "activation": "silu"}})[1].model_dump()
    return _write(tmp_path, architecture="mlp", architecture_params=params)


def test_load_reads_each_declared_tensor_once_and_never_the_whole_file(tmp_path, monkeypatch):
    import safetensors
    import safetensors.torch

    from src.ml import probe_architectures as arch
    from src.services.probe_monitor_run import load_probe

    db, probe, head, x = _mlp_written(tmp_path)
    counting = _CountingOpen(safetensors.safe_open)
    monkeypatch.setattr(safetensors, "safe_open", counting)
    monkeypatch.setattr(safetensors.torch, "load_file", lambda *a, **k: pytest.fail("load_file read the whole file"))
    loaded, _trained = load_probe(db, probe.id)
    expected = [t.name for t in arch.tensor_manifest("mlp", probe.architecture_params, 16)]
    assert counting.reads == expected                      # manifest order, each once
    assert torch.equal(loaded.token_scores(x), head.token_scores(x))


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_a_file_that_is_not_the_declared_head_is_refused_before_a_tensor_is_read(tmp_path, monkeypatch, change):
    import safetensors
    from safetensors.torch import save_file

    from src.services.probe_monitor_run import StoredHeadMismatch, load_probe

    db, probe, _head, _x = _mlp_written(tmp_path)
    with safetensors.safe_open(probe.weights_path, framework="pt") as handle:
        stored = {name: handle.get_tensor(name) for name in handle.keys()}
        meta = handle.metadata()
    if change == "extra":
        stored["attention_query"] = torch.zeros(16)
    else:
        stored.pop(sorted(n for n in stored if n not in ("mean", "std"))[-1])
    save_file(stored, probe.weights_path, metadata=meta)
    counting = _CountingOpen(safetensors.safe_open)
    monkeypatch.setattr(safetensors, "safe_open", counting)
    with pytest.raises(StoredHeadMismatch, match="not the mlp head its row declares"):
        load_probe(db, probe.id)
    assert counting.reads == []
