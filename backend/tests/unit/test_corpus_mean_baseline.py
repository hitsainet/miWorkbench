"""057 FR-057.14 (N6): `corpus_mean` is the mean over EVERY capture position, and the null uses the same rule.

The findings' case: activations 4, 6 and eight silent positions. The old code took the mean over firing events (5.0)
and switched the feature on at every silent position; the right baseline is 1.0. The null hooks were built with 0.
"""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.services import circuit_intervention_service as cis
from src.services.circuit_intervention_service import (CircuitInterventionService, capture_n_positions,
                                                       corpus_mean_baseline)
from tests.support import faithfulness_toy as toy

EV = [("doc_id", "u4"), ("token_pos", "u2"), ("act", "f4")]


def test_four_six_and_eight_zeros_give_one():
    assert corpus_mean_baseline(np.array([4.0, 6.0]), 10) == pytest.approx(1.0)


def test_no_position_count_refuses():
    with pytest.raises(cis.InterventionConfigError):
        corpus_mean_baseline([4.0, 6.0], None)


class TestPositionCount:
    def test_new_manifest_field(self):
        assert capture_n_positions({"n_positions": 10, "doc_lengths": {"0": 3}}) == 10

    def test_older_capture_from_doc_lengths(self):
        assert capture_n_positions({"doc_lengths": {"0": 4, "1": 6}}) == 10

    def test_older_capture_recomputed_from_stored_doc_ids(self):
        ds = [{"input_ids": [1] * 7}, {"input_ids": [1] * 3}, {"input_ids": [1] * 99}]
        assert capture_n_positions({"counts": {"documents": 2}}, ds) == 10
        assert capture_n_positions({"corpus": {"sample_cap": 2}}, ds) == 10
        assert capture_n_positions({}, None) is None


class _Reader:
    def __init__(self, events):
        self.ev = events

    @property
    def feature_ids(self):
        return sorted(self.ev)

    def feature_events(self, f):
        return self.ev.get(int(f), np.zeros(0, dtype=EV))


def _events(acts, doc=0):
    return np.array([(doc, i, a) for i, a in enumerate(acts)], dtype=EV)


def test_edge_and_null_hooks_receive_the_all_positions_baseline(monkeypatch):
    """Spy on the hook factory: the edge and every null feature get sum/N_positions (1.0 here), not 5.0 or 0."""
    seen = []
    real = cis.make_suppression_hook

    def spy(W, idx, a_base=0.0, **kw):
        seen.append((int(idx), a_base))
        return real(W, idx, a_base=a_base, **kw)
    monkeypatch.setattr(cis, "make_suppression_hook", spy)

    bk = toy.behavior_kwargs(n_docs=2)
    up = {f: _events([4.0, 6.0], doc=0) for f in [toy.UPSTREAM] + list(range(10, 40))}
    readers = {0: _Reader(up), 2: _Reader({toy.OUTPUT: _events([0.5, 0.5, 0.5])})}
    scope = CircuitInterventionService.create_scope({"baseline": "corpus_mean", "null_samples": 5,
                                                     "prompts_per_edge": 1, "k": 1})
    CircuitInterventionService._validate_edge(
        bk["model"], bk["structure"], bk["get_hookable_module"], bk["saes"], readers, bk["dataset"],
        SimpleNamespace(pad_token_id=0, eos_token_id=0), {"layer": 0, "feature_idx": toy.UPSTREAM},
        {"layer": 2, "feature_idx": toy.OUTPUT}, scope, {}, "cpu", bk["resolve_decoder_weight"], n_positions=10)
    edge = [a for f, a in seen if f == toy.UPSTREAM]
    nulls = [a for f, a in seen if f != toy.UPSTREAM]
    assert edge and all(a == pytest.approx(1.0) for a in edge), edge
    assert len(nulls) >= 5 and all(a == pytest.approx(1.0) for a in nulls), nulls


def test_zero_baseline_stays_zero(monkeypatch):
    seen = []
    real = cis.make_suppression_hook

    def spy(W, idx, a_base=0.0, **kw):
        seen.append(a_base)
        return real(W, idx, a_base=a_base, **kw)
    monkeypatch.setattr(cis, "make_suppression_hook", spy)
    bk = toy.behavior_kwargs(n_docs=2)
    up = {f: _events([4.0, 6.0]) for f in [toy.UPSTREAM] + list(range(10, 20))}
    readers = {0: _Reader(up), 2: _Reader({toy.OUTPUT: _events([0.5])})}
    scope = CircuitInterventionService.create_scope({"null_samples": 3, "k": 1})
    CircuitInterventionService._validate_edge(
        bk["model"], bk["structure"], bk["get_hookable_module"], bk["saes"], readers, bk["dataset"],
        SimpleNamespace(pad_token_id=0, eos_token_id=0), {"layer": 0, "feature_idx": toy.UPSTREAM},
        {"layer": 2, "feature_idx": toy.OUTPUT}, scope, {}, "cpu", bk["resolve_decoder_weight"])
    assert seen and all(a == 0.0 for a in seen)


def test_faithfulness_corpus_mean_vector_uses_all_positions():
    from src.services.circuit_faithfulness_service import corpus_mean_vector

    r = SimpleNamespace(feature_activation_mass=lambda: {2: 10.0, 7: 3.0})
    v = corpus_mean_vector(r, 8, 10)
    assert v[2].item() == pytest.approx(1.0) and v[7].item() == pytest.approx(0.3) and v[0].item() == 0.0
