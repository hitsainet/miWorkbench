"""050 P2 task 2.4: a fit records the weights identity it was fitted on (FR-050.20).

* The fit task reads the identity from the row it loads, BEFORE the load, and hands it to the publish step: on a cache
  holding a snapshot, the recorded revision is that snapshot's commit.
* `config.yaml` carries `weights_identity: {...}` (read back by `lens_identity`) and `dtype:` is the resolved dtype,
  not the literal `fp16` (M11: restoring the literal turns the bfloat16 test red).
* The identity's dtype must equal the dtype the load used; a disagreement fails the fit with both values.
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.services.jlens_identity import CONFIG_KEY, lens_identity
from tests.support.jlens_gate_fixtures import hub_identity

REPO = "org/model"


def _config(identity):
    from src.workers.jlens_fit_tasks import _config_yaml
    from tests.unit.test_jlens_fitter import _RecipeLoaded, _RecipeResult

    return _config_yaml(_RecipeLoaded(), _RecipeResult(), False, "corpus", identity=identity)


def test_the_recipe_records_the_resolved_dtype_and_the_identity(tmp_path: Path):
    identity = hub_identity(dtype="bfloat16")
    text = _config(identity)
    assert "dtype: bfloat16" in text.splitlines()
    assert "dtype: fp16" not in text.splitlines()
    path = tmp_path / "config.yaml"
    path.write_text(text)
    assert lens_identity(SimpleNamespace(config_path=path, slug="s")) == identity
    line = next(l for l in text.splitlines() if l.startswith(f"{CONFIG_KEY}:"))
    assert json.loads(line.partition(":")[2])["revision"] == "a" * 40


def test_the_identity_argument_has_no_default():
    import inspect

    from src.workers.jlens_fit_tasks import _config_yaml, _fit_and_publish

    for fn in (_config_yaml, _fit_and_publish):
        param = inspect.signature(fn).parameters["identity"]
        assert param.default is inspect.Parameter.empty and param.kind is inspect.Parameter.KEYWORD_ONLY


def _cache(tmp_path: Path, commit: str) -> Path:
    snap = tmp_path / f"models--{REPO.replace('/', '--')}" / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": "llama", "torch_dtype": "bfloat16"}))
    refs = tmp_path / f"models--{REPO.replace('/', '--')}" / "refs"
    refs.mkdir()
    (refs / "main").write_text(commit)
    return tmp_path


def _run_fit(tmp_path: Path, loaded) -> dict:
    from src.core.config import settings
    from src.workers import jlens_fit_tasks as task_mod

    cache = _cache(tmp_path, "c" * 40)
    record = SimpleNamespace(id="m_1", repo_id=REPO, file_path=str(cache), quantization="FP16",
                             params_count=1, architecture_config={})
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = record

    @contextmanager
    def fake_db():
        yield db

    captured: dict = {}

    def fake_publish(self, **kwargs):
        captured.update(kwargs)
        return {"status": "ok"}

    with patch("src.core.database.get_sync_db", fake_db), \
            patch.object(type(settings), "resolve_data_path", lambda self, p: Path(p)), \
            patch("src.services.jlens_model_registry.load_for_readout", return_value=loaded), \
            patch("src.services.jlens_model_registry.estimate_weights_mb", return_value=1.0), \
            patch("src.services.jlens_model_registry.estimate_fit_working_mb", return_value=1.0), \
            patch.object(task_mod.jlens_progress, "place_on_card", return_value=None), \
            patch.object(task_mod.jlens_progress, "release_card", MagicMock()), \
            patch.object(task_mod, "_fit_and_publish", fake_publish), \
            patch.object(task_mod.fit_jlens_artifact, "update_state", MagicMock()):
        task_mod.fit_jlens_artifact.run(model_id="m_1", prompts=["a"])
    return captured


def test_a_fit_records_the_snapshot_it_loads(tmp_path: Path):
    captured = _run_fit(tmp_path, SimpleNamespace(model=SimpleNamespace()))
    identity = captured["identity"]
    assert identity.revision == "c" * 40
    assert identity.dtype == "bfloat16" and identity.origin == "hub" and identity.quantization == "FP16"


def test_a_load_at_another_dtype_fails_the_fit_with_both_values(tmp_path: Path):
    from src.ml.native_dtype import LOAD_DTYPE_ATTR

    model = SimpleNamespace()
    setattr(model, LOAD_DTYPE_ATTR, {"model_dtype": "float16"})
    with pytest.raises(ValueError, match="'bfloat16'.*'float16'"):
        _run_fit(tmp_path, SimpleNamespace(model=model))
