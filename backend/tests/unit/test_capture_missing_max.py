"""057 FR-057.49 (M4b): a missing or non-positive probe maximum no longer falls back to the 0.01 floor.

Red on the baseline: a feature with probe maximum 0 stored every activation above 0.01; a layer with no maximum
captured at the floor. Now the feature stores nothing and the layer refuses `sensing_threshold_missing`, during
the probe's counting sweep and in the writer, before any event is written. `threshold_mode: "floor"` is unchanged.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.services import circuit_capture_service as ccs
from src.services.circuit_capture_service import SensingThresholdMissing, _event_threshold, missing_max_features


def test_non_positive_maximum_stores_no_event():
    z = torch.tensor([[0.5, 0.3, 0.02, 0.4]])
    pm = torch.tensor([1.0, 0.0, 0.05, -1.0])
    thr = _event_threshold(z, pm, 0.1, 0.01, layer=0)
    hits = (z > thr.unsqueeze(0)).nonzero()[:, 1].tolist()
    assert hits == [0, 2]
    assert torch.isinf(thr[1]) and torch.isinf(thr[3])
    assert thr[0].item() == pytest.approx(0.1) and thr[2].item() == pytest.approx(0.01)


def test_missing_layer_maximum_refuses_with_the_code():
    with pytest.raises(SensingThresholdMissing) as e:
        _event_threshold(torch.zeros(1, 3), None, 0.1, 0.01, layer=4)
    assert e.value.code == "sensing_threshold_missing" and e.value.layer == 4
    assert str(e.value).startswith("sensing_threshold_missing")
    assert isinstance(e.value, ccs.CaptureConfigError)


def test_floor_mode_is_unchanged():
    thr = _event_threshold(torch.zeros(1, 3), None, 0.0, 0.01)
    assert thr.tolist() == pytest.approx([0.01] * 3)


def test_manifest_counts_missing_features_per_layer():
    pm = {3: torch.tensor([1.0, 0.0, 0.0]), 5: torch.tensor([0.2, 0.3]), 9: torch.tensor([0.0])}
    assert missing_max_features(pm, {3: 0.1, 5: 0.1, 9: 0.0}) == {"3": 2, "5": 0}


class _HM:
    """HookManager stand-in: hands back one activation tensor per layer."""

    def __init__(self, acts):
        self.activations = {f"layer_{L}_residual": [a] for L, a in acts.items()}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def register_hooks(self, *a, **k):
        pass

    def clear_activations(self):
        pass


def test_the_probes_counting_sweep_refuses_before_the_capture(monkeypatch):
    """T15: the first sweep builds the maximum; the second (counting) sweep calls `_event_threshold`. A layer whose
    maximum the first sweep never set refuses there, before the operator confirms."""
    from src.ml import forward_hooks

    calls = []
    real = ccs._event_threshold

    def spy(z, pm, eps, floor, *, layer=-1):
        calls.append(layer)
        return real(z, pm, eps, floor, layer=layer)
    monkeypatch.setattr(ccs, "_event_threshold", spy)
    acts = {0: torch.rand(1, 2, 4)}
    monkeypatch.setattr(forward_hooks, "HookManager", lambda model: _HM(acts))
    monkeypatch.setattr(ccs, "_pad_batch", lambda b, t: (torch.zeros(1, 2, dtype=torch.long),
                                                        torch.ones(1, 2, dtype=torch.long), [2]))
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids=None, attention_mask=None):
            return None
    model = M()
    model.config = type("C", (), {"model_type": "x"})()
    sae = type("S", (), {})()
    monkeypatch.setattr(ccs, "_holds_tensors", lambda m: False)
    monkeypatch.setattr(ccs, "_encode_layer", lambda s, x: torch.relu(x))
    ds = [{"input_ids": [1, 2]}]

    class DS(list):
        def __getitem__(self, k):
            return {"input_ids": [[1, 2]]}
    pm, events, tokens = ccs._probe(model, None, DS(ds), {0: sae}, [0], "cpu",
                                    epsilon_by_layer={0: 0.1}, floor_by_layer={0: 0.01})
    assert calls == [0] and 0 in pm  # one counting call, after the maximum exists


def test_completed_capture_records_positions_and_missing_features():
    from src.services.circuit_capture_service import record_057_counts

    m = {"layers": [{"layer": 3, "epsilon": 0.1}, {"layer": 5, "epsilon": 0.0}]}
    record_057_counts(m, {0: 4, 1: 6}, {3: torch.tensor([1.0, 0.0]), 5: torch.tensor([0.0])})
    assert m["n_positions"] == 10 and m["missing_max_features"] == {"3": 1}


def test_run_capture_calls_the_recorder_once():
    """Wiring by AST: `run_capture` writes the fields on every completed capture (call present, its arguments)."""
    import ast
    import inspect
    import textwrap

    src = textwrap.dedent(inspect.getsource(ccs.CircuitCaptureService.run_capture))
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "record_057_counts"]
    assert len(calls) == 1
    assert [ast.unparse(a) for a in calls[0].args] == ["manifest", "doc_lengths", "probe_max"]
