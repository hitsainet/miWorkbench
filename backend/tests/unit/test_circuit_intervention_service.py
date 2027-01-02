"""GPU-free pins for the intervention service: edge selection, σ_d from store,
write-back annotation (017 Phase 3)."""

import numpy as np
import pytest

from src.services.circuit_capture_store import open_writers, EventReader
from src.services.circuit_intervention_service import (
    CircuitInterventionService,
    InterventionConfigError,
    sigma_d_from_store,
)


class TestScope:
    def test_valid(self):
        s = CircuitInterventionService.create_scope({"ordering": "attr", "k": 5})
        assert s["ordering"] == "attr" and s["k"] == 5

    def test_bad_ordering(self):
        with pytest.raises(InterventionConfigError):
            CircuitInterventionService.create_scope({"ordering": "bogus"})

    def test_bad_k(self):
        with pytest.raises(InterventionConfigError):
            CircuitInterventionService.create_scope({"k": 0})


class TestTopKSelection:
    def _cands(self):
        return [
            {"up": {"layer": 13, "feature_idx": 1}, "down": {}, "orderings": {"coact_rank": 2, "attr_rank": 0}},
            {"up": {"layer": 13, "feature_idx": 2}, "down": {}, "orderings": {"coact_rank": 0, "attr_rank": 2}},
            {"up": {"layer": 13, "feature_idx": 3}, "down": {}, "orderings": {"coact_rank": 1, "attr_rank": 1}},
        ]

    def test_coact_ordering(self):
        top = CircuitInterventionService.top_k_edges(self._cands(), "coact", 2)
        assert [c["up"]["feature_idx"] for c in top] == [2, 3]  # coact_rank 0,1

    def test_attr_ordering(self):
        top = CircuitInterventionService.top_k_edges(self._cands(), "attr", 2)
        assert [c["up"]["feature_idx"] for c in top] == [1, 3]  # attr_rank 0,1

    def test_missing_rank_sorts_last(self):
        cands = [{"up": {"feature_idx": 9}, "down": {}, "orderings": {}}]
        top = CircuitInterventionService.top_k_edges(cands, "attr", 5)
        assert len(top) == 1


class TestSigmaD:
    def test_sd_from_store(self, tmp_path):
        ev, en, _ = open_writers(tmp_path, 14)
        ev.append(np.zeros(4, dtype=np.uint32), np.arange(4),
                  np.full(4, 2), np.array([1.0, 2.0, 3.0, 4.0]))
        ev.finalize()
        r = EventReader(tmp_path, 14)
        sd = sigma_d_from_store(r, 2)
        assert sd == pytest.approx(np.std([1.0, 2.0, 3.0, 4.0]))

    def test_lone_firing_returns_one(self, tmp_path):
        ev, en, _ = open_writers(tmp_path, 14)
        ev.append(np.zeros(1, dtype=np.uint32), np.array([0]),
                  np.array([2]), np.array([1.0]))
        ev.finalize()
        assert sigma_d_from_store(EventReader(tmp_path, 14), 2) == 1.0


class TestWriteBack:
    def test_annotates_candidates_with_validation(self):
        class _Run:
            candidates = [
                {"up": {"layer": 13, "feature_idx": 1},
                 "down": {"layer": 14, "feature_idx": 2}},
                {"up": {"layer": 13, "feature_idx": 9},
                 "down": {"layer": 14, "feature_idx": 8}},
            ]
        run = _Run()
        results = [{
            "up": {"layer": 13, "feature_idx": 1},
            "down": {"layer": 14, "feature_idx": 2},
            "effect_size": 2.5, "rung": 2, "tested_and_failed": False,
            "verdict": {"passed": True, "reason": "ok"}}]
        CircuitInterventionService._write_back(run, results, "attr", "vman_x")
        c0 = run.candidates[0]
        assert c0["validation"]["passed"] is True
        assert c0["validation"]["manifest_id"] == "vman_x"
        assert c0["validated_rung"] == 2
        # untouched candidate has no validation
        assert "validation" not in run.candidates[1]

    def test_failed_records_history_not_demotion(self):
        class _Run:
            candidates = [{"up": {"layer": 13, "feature_idx": 1},
                           "down": {"layer": 14, "feature_idx": 2}}]
        run = _Run()
        results = [{
            "up": {"layer": 13, "feature_idx": 1},
            "down": {"layer": 14, "feature_idx": 2},
            "effect_size": 0.1, "rung": None, "tested_and_failed": True,
            "verdict": {"passed": False, "reason": "below null"}}]
        CircuitInterventionService._write_back(run, results, "coact", "vman_y")
        c = run.candidates[0]
        assert c["validation"]["passed"] is False
        assert "validated_rung" not in c  # never demotes
        assert c["tested_and_failed_history"][0]["reason"] == "below null"


# ── feature 057 FR-057.15 (T1, N7): rung-2 prompt minimum, matched null prompts, Holm, stamp ─────────────────────
# Controls (057 controls review, parent 7.0): restore `max(2, min(prompts, 4))` -> TestMatchedNullPrompts red;
# drop the family step in `run` -> TestRunAppliesTheFamily red; drop the stamp call -> test_stamps_the_run red.

from types import SimpleNamespace

from src.services import circuit_validation_math as vmath


class TestRung2Scope:
    def test_defaults_record_the_method(self):
        s = CircuitInterventionService.create_scope({})
        assert s["method"] == vmath.METHOD_HOLM
        assert s["min_prompts"] == 8 and s["alpha"] == 0.05 and s["correction"] == "holm"
        # K = 20 at alpha 0.05 needs ceil(log2(800)) = 10 prompts per edge.
        assert s["prompts_per_edge"] == 10

    def test_prompts_raised_never_lowered(self):
        assert CircuitInterventionService.create_scope({"k": 1, "prompts_per_edge": 2})["prompts_per_edge"] == 8
        assert CircuitInterventionService.create_scope({"prompts_per_edge": 16})["prompts_per_edge"] == 16

    def test_old_manifest_config_replays_under_its_recorded_method(self):
        # A manifest written before 057 holds a config without `method`: reproduce_validation copies it verbatim.
        old = {"ordering": "coact", "k": 20, "prompts_per_edge": 8, "null_samples": 20, "percentile": 95.0,
               "sign_frac": 0.8, "baseline": "zero", "seed": 0}
        assert CircuitInterventionService.rung2_method(old) == vmath.METHOD_LEGACY
        assert CircuitInterventionService.null_prompts(old) == 4
        new = CircuitInterventionService.create_scope({})
        assert CircuitInterventionService.rung2_method(new) == vmath.METHOD_HOLM
        assert CircuitInterventionService.null_prompts(new) == 10


class _Reader:
    """Every feature fires once in each of 30 documents."""

    def __init__(self, feats=range(40)):
        self.feature_ids = list(feats)

    def feature_events(self, f):
        n = 30
        ev = np.zeros(n, dtype=[("doc_id", "u4"), ("token_pos", "u2"), ("act", "f4")])
        ev["doc_id"] = np.arange(n)
        ev["act"] = np.linspace(2.0, 1.0, n)
        return ev


class TestMatchedNullPrompts:
    def _null(self, monkeypatch, scope):
        import torch

        import src.services.circuit_intervention_service as svc

        calls = []

        def acts(model, down_module, sae, i, input_ids, mask):
            calls.append(1)
            return torch.zeros(1, 4)

        monkeypatch.setattr(svc.CircuitInterventionService, "_downstream_acts", staticmethod(acts))
        monkeypatch.setattr(svc.CircuitInterventionService, "_encoder_for", staticmethod(lambda s, i: None))
        monkeypatch.setattr(svc, "make_suppression_hook", lambda *a, **k: None)
        monkeypatch.setattr(svc, "_pad_batch_local",
                            lambda b, t: (torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4), [4]))
        import src.ml.model_devices as md
        monkeypatch.setattr(md, "input_device", lambda m: "cpu")
        module = SimpleNamespace(register_forward_hook=lambda h: SimpleNamespace(remove=lambda: None))
        structure = SimpleNamespace(layers_module={0: None, 1: None})
        null = svc.CircuitInterventionService._null_effect_sizes(
            None, structure, lambda *a: module, {0: None, 1: None}, _Reader(), _Reader(), list(range(30)), None,
            0, 1, 3, [], 1.0, scope, lambda s: None, exclude=0)
        return null, calls

    def test_null_features_use_the_edge_prompt_count(self, monkeypatch):
        scope = CircuitInterventionService.create_scope({"null_samples": 3})
        null, calls = self._null(monkeypatch, scope)
        assert len(null) == 3
        # two forward passes (clean, intervened) per prompt, the edge's 10 prompts per null feature
        assert len(calls) == 3 * 2 * scope["prompts_per_edge"] == 60

    def test_legacy_scope_keeps_four(self, monkeypatch):
        scope = {"null_samples": 3, "prompts_per_edge": 8, "seed": 0}
        null, calls = self._null(monkeypatch, scope)
        assert len(calls) == 3 * 2 * 4


class _Q:
    def __init__(self, obj):
        self.obj = obj

    def filter(self, *a):
        return self

    def first(self):
        return self.obj


class _Db:
    def __init__(self, by_model):
        self.by_model = by_model

    def query(self, m):
        return _Q(self.by_model.get(m))

    def commit(self):
        pass

    def refresh(self, o):
        pass

    def rollback(self):
        pass


def _edge(i):
    return {"up": {"layer": 0, "feature_idx": i}, "down": {"layer": 1, "feature_idx": i},
            "orderings": {"coact_rank": i}}


class TestRunAppliesTheFamily:
    """`run` through a CPU fake: the family step and the stamp are wired (payload and call count)."""

    def _run(self, monkeypatch, tmp_path, scope, deltas_by_edge):
        import datasets

        import src.ml.layer_discovery as ld
        import src.ml.model_loader as ml
        import src.services.circuit_capture_service as ccs
        import src.services.circuit_devices as cd
        import src.services.circuit_intervention_service as svc
        import src.services.extraction_service as es
        import src.services.math_fix_stamps as stamps
        import src.services.served_quantization as sq
        from src.models.circuit_runs import CircuitCaptureRun, CircuitDiscoveryRun
        from src.models.dataset_tokenization import DatasetTokenization
        from src.models.external_sae import ExternalSAE
        from src.models.model import Model

        run = SimpleNamespace(id="cdr_1", capture_run_id="ccr_1", candidates=[_edge(i) for i in range(len(deltas_by_edge))],
                              report=None, validation_status=None, validation_progress=None)
        capture = SimpleNamespace(store_path=str(tmp_path), manifest={
            "layers": [{"layer": 0, "sae_id": "s0"}, {"layer": 1, "sae_id": "s1"}],
            "corpus": {"tokenization_id": "tok"}, "model_id": "m", "n_positions": 10})
        db = _Db({CircuitDiscoveryRun: run, CircuitCaptureRun: capture,
                  DatasetTokenization: SimpleNamespace(tokenized_path=str(tmp_path)),
                  Model: SimpleNamespace(file_path=None, repo_id="t/m", quantization="FP16", id="m"),
                  ExternalSAE: SimpleNamespace()})
        monkeypatch.setattr(datasets, "load_from_disk", lambda p: [])
        monkeypatch.setattr(ml, "load_model_from_hf",
                            lambda **k: (SimpleNamespace(eval=lambda: None), None, None, {"model_dtype": "float32"}))
        monkeypatch.setattr(ld, "discover_transformer_structure", lambda m: None)
        monkeypatch.setattr(sq, "refuse_unserved_quantization", lambda q, i: q)
        monkeypatch.setattr(ccs, "_load_sae_sync", lambda r, d: None)
        monkeypatch.setattr(cd, "model_load_kwargs", lambda *a, **k: {})
        monkeypatch.setattr(cd, "layer_device", lambda *a: "cpu")
        monkeypatch.setattr(cd, "release_model", lambda m: None)
        monkeypatch.setattr(es, "cleanup_gpu_memory", lambda *a, **k: None)
        monkeypatch.setattr(svc, "EventReader", lambda d, layer: None)

        def validate(model, structure, ghm, saes, readers, dataset, tok, up, down, sc, sbl, dev, rdw, **kw):
            self.validate_kw = kw
            d = deltas_by_edge[up["feature_idx"]]
            return CircuitInterventionService._edge_result(
                up, down, d, 1.0, [0.01] * 20, sc, n_down_firings=5)

        monkeypatch.setattr(svc.CircuitInterventionService, "_validate_edge", staticmethod(validate))
        payloads, stamped = [], []
        monkeypatch.setattr(svc.CircuitInterventionService, "_persist_manifest",
                            staticmethod(lambda db, rid, p: payloads.append(p) or "vman_1"))
        monkeypatch.setattr(svc.CircuitInterventionService, "_persist_reproduction",
                            staticmethod(lambda db, rid, o, p: payloads.append(p) or "vman_2"))
        monkeypatch.setattr(svc.CircuitInterventionService, "_write_promoted_circuit_edges",
                            staticmethod(lambda *a: None))
        monkeypatch.setattr(stamps, "stamp_sync", lambda db, kind, aid, fixes: stamped.append((kind, aid, fixes)))
        out = CircuitInterventionService.run(db, "cdr_1", scope, device="cpu")
        return out, payloads, stamped, run

    def test_holm_decides_the_pass(self, monkeypatch, tmp_path):
        # Edge 0: 10 of 10 agree (p 0.002, passes Holm); edge 1: 9 of 10 (p 0.021, passes alone, not after Holm
        # over 4 entered edges); edge 2: one prompt (insufficient, not counted); edges 3, 4: split signs (p 1).
        scope = CircuitInterventionService.create_scope({"k": 5})
        mixed = [3.0] * 5 + [-3.0] * 5 + [0.1]
        deltas = [[3.0] * 10, [3.0] * 9 + [-0.1], [3.0], mixed, mixed]
        out, payloads, stamped, run = self._run(monkeypatch, tmp_path, scope, deltas)
        assert out["passed"] == 1
        edges = payloads[0]["edges"]
        assert [e["verdict"]["passed"] for e in edges] == [True, False, False, False, False]
        assert [e["rung"] for e in edges] == [2, None, None, None, None]
        assert edges[1]["sign_p"] == pytest.approx(2 * 11 / 1024, abs=1e-6)
        assert edges[2]["verdict"]["status"] == "insufficient_prompts"
        r2 = payloads[0]["rung2"]
        assert r2["method"] == vmath.METHOD_HOLM and r2["correction"] == "holm"
        assert r2["min_prompts"] == 8 and r2["alpha"] == 0.05 and r2["n_tests"] == 4
        assert set(r2["sources"]) >= {"min_prompts", "alpha", "correction", "null_percentile"}
        assert run.candidates[0]["validated_rung"] == 2 and "validated_rung" not in run.candidates[1]
        assert all("_v" not in e for e in edges)

    def test_stamps_the_run(self, monkeypatch, tmp_path):
        scope = CircuitInterventionService.create_scope({"k": 1})
        _, _, stamped, _ = self._run(monkeypatch, tmp_path, scope, [[3.0] * 10])
        assert stamped == [("circuit_run", "cdr_1", ["057.rung2"])]

    def test_corpus_mean_passes_the_position_count_and_stamps_the_scale(self, monkeypatch, tmp_path):
        """057 FR-057.14 wiring: the run hands `_validate_edge` the capture's N_positions, and labels the run
        `057.suppression_scale` (FTDD section 3: baseline corpus_mean)."""
        scope = CircuitInterventionService.create_scope({"k": 1, "baseline": "corpus_mean"})
        _, _, stamped, _ = self._run(monkeypatch, tmp_path, scope, [[3.0] * 10])
        assert self.validate_kw == {"n_positions": 10}
        assert stamped == [("circuit_run", "cdr_1", ["057.rung2"]),
                           ("circuit_run", "cdr_1", ["057.suppression_scale"])]

    def test_reproduction_of_an_old_manifest_keeps_the_old_rule(self, monkeypatch, tmp_path):
        old = {"ordering": "coact", "k": 1, "prompts_per_edge": 8, "null_samples": 20, "percentile": 95.0,
               "sign_frac": 0.8, "baseline": "zero", "seed": 0, "reproduce_of": "vman_old"}
        out, payloads, stamped, _ = self._run(monkeypatch, tmp_path, old, [[3.0]])
        # One prompt passed the legacy rule; the reproduction replays it so, and stamps nothing.
        assert payloads[0]["edges"][0]["verdict"]["passed"] is True
        assert stamped == []
