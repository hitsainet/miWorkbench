"""ENH-016 B4: the fit TASK carries the reference recipe to the fitter, draws the default corpus, and sizes the
card for the token cap. Each test drives the real task body with the load and the database faked, and asserts the
payload and the call count (a reachability test that only checks "was called" passes a call with wrong arguments).
"""

from __future__ import annotations

import types
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import pytest

from tests.support.jlens_gate_fixtures import hub_identity


@pytest.fixture(autouse=True)
def _identity(monkeypatch):
    monkeypatch.setattr("src.services.jlens_identity.current_identity", lambda record: hub_identity())
    monkeypatch.setattr("src.workers.jlens_fit_tasks._check_identity_dtype", lambda *a, **k: None)


from src.services.gpu_placement import Placement  # noqa: E402
from src.workers.jlens_fit_tasks import fit_jlens_artifact  # noqa: E402


@contextmanager
def _worker():
    seen = {"publish": [], "draw": [], "size": []}
    record = MagicMock()
    record.id, record.repo_id = "m_1", "org/model"
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = record

    @contextmanager
    def fake_db():
        yield db

    def fake_publish(task, **kw):
        seen["publish"].append(kw)
        return {"ok": True}

    def fake_draw(source):
        seen["draw"].append(source)
        return ["drawn %d" % i for i in range(3)], "hf:drawn"

    def fake_size(record, prompts, layers=None, target_layer="penultimate", max_seq_len=None):
        seen["size"].append(max_seq_len)
        return 1.0

    fit_jlens_artifact.push_request(id="t-b4")
    try:
        with patch("src.core.database.get_sync_db", fake_db), patch(
            "src.services.gpu_placement.place_job",
            lambda requested, required_mb=None, allow_shard=False: Placement(card=MagicMock(uuid="u", index=0),
                                                                             device="cuda:0"),
        ), patch("src.workers.jlens_progress.record_gpu", lambda *a, **k: True), patch(
            "src.services.jlens_model_registry.load_for_readout", lambda *a, **k: types.SimpleNamespace()
        ), patch("src.services.jlens_model_registry.clear_cache", lambda: None), patch(
            "src.services.jlens_model_registry.estimate_fit_working_mb", fake_size
        ), patch("src.services.jlens_fit_corpus.draw_hf_corpus", fake_draw), patch(
            "src.workers.jlens_progress.update_row", MagicMock()
        ), patch("src.workers.jlens_fit_tasks._fit_and_publish", fake_publish), patch.object(
            fit_jlens_artifact, "update_state", MagicMock()
        ):
            yield seen
    finally:
        fit_jlens_artifact.pop_request()


def test_the_task_draws_the_default_corpus_when_no_prompts_are_given():
    source = {"kind": "hf", "repo": "Salesforce/wikitext", "n_prompts": 3}
    with _worker() as seen:
        fit_jlens_artifact.run(model_id="m_1", prompts=[], corpus_source=source, gpu_request="auto")
    assert seen["draw"] == [source]
    assert len(seen["publish"]) == 1
    sent = seen["publish"][0]
    assert sent["prompts"] == ["drawn 0", "drawn 1", "drawn 2"] and sent["corpus_name"] == "hf:drawn"


def test_inline_prompts_are_not_replaced_by_a_draw():
    with _worker() as seen:
        fit_jlens_artifact.run(model_id="m_1", prompts=["mine"] * 3, corpus_source={"kind": "hf"}, gpu_request="auto")
    assert seen["draw"] == []
    assert seen["publish"][0]["prompts"] == ["mine"] * 3


def test_the_task_forwards_the_recipe_and_sizes_for_the_token_cap():
    with _worker() as seen:
        fit_jlens_artifact.run(model_id="m_1", prompts=["p"] * 3, gpu_request="auto", skip_first_positions=8,
                               max_seq_len=64, stop_rule="fixed_count", stop_window=3, max_prompts=50)
    sent = seen["publish"][0]
    assert (sent["skip_first_positions"], sent["max_seq_len"], sent["stop_rule"], sent["stop_window"],
            sent["max_prompts"]) == (8, 64, "fixed_count", 3, 50)
    assert seen["size"] == [64]
    with _worker() as seen:
        fit_jlens_artifact.run(model_id="m_1", prompts=["p"] * 3, gpu_request="auto")
    assert seen["size"] == [128]  # the fitter's default cap, not the longest document


def test_fit_and_publish_builds_the_fitter_with_the_recipe(monkeypatch, tmp_path):
    from src.ml import jlens_fitter
    from src.workers import jlens_fit_tasks

    made, fits = [], []

    class Fitter:
        convergence_delta = 0.002
        stop_rule = "running_mean"

        def __init__(self, *a, **k):
            made.append(k)

        def fit(self, prompts, layers=None, on_progress=None, **kw):
            fits.append(kw)
            raise jlens_fit_tasks.jlens_progress.TaskCancelled("jlens_task", "t", detail="stop here")

    monkeypatch.setattr(jlens_fitter, "JacobianFitter", Fitter)
    for name in ("mark_running", "update_row"):
        monkeypatch.setattr(jlens_fit_tasks.jlens_progress, name, lambda *a, **k: True)
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "cancel_checker", lambda *a, **k: (lambda: False))
    task = types.SimpleNamespace(request=types.SimpleNamespace(id="t1"), update_state=lambda **k: None)
    loaded = types.SimpleNamespace(model=None, tokenizer=None, structure=None)
    jlens_fit_tasks._fit_and_publish(
        task, loaded=loaded, model_id="m", repo_id="r", prompts=["p"] * 3, layers=None, freeze_qk=False,
        corpus_name="wiki", semantic_probe=None, allow_coverage_loss=False, allow_quality_regression=False,
        freeze_norms=False, target_layer="penultimate", convergence_delta=None, identity=None,
        skip_first_positions=4, max_seq_len=32, stop_rule="fixed_count", stop_window=2, max_prompts=7)
    assert len(made) == 1 and len(fits) == 1
    k = made[0]
    assert (k["skip_first_positions"], k["max_seq_len"], k["stop_rule"], k["stop_window"],
            k["convergence_delta"]) == (4, 32, "fixed_count", 2, 0.002)
    assert fits[0]["max_prompts"] == 7 and fits[0]["corpus_name"] == "wiki"
