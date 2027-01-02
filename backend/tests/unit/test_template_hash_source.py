"""057 FR-057.36 (BR-108, X47, T12): the template hash reads the template the model APPLIES, and the probe-run stamps
(FTASKS 11.6: `057.probe_groups`, `057.template_hash`).

Red first (X47): before 057 `template_hash(tokenizer)` read the tokenizer only, so a model whose processor carries a
different template file hashed the tokenizer's — the identity a probe definition publishes named a template the model
does not apply.
"""
from __future__ import annotations

import ast
import hashlib
import inspect
import json
import textwrap
from types import SimpleNamespace

import pytest

from src.services import math_fix_stamps as stamps
from src.services.probe_monitor_render import template_hash, template_identity, tokenizer_dir

TOKENIZER_TEMPLATE = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
PROCESSOR_TEMPLATE = "<image>{% for m in messages %}[{{ m['role'] }}] {{ m['content'] }}{% endfor %}"


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _tok(path=None, template=TOKENIZER_TEMPLATE):
    return SimpleNamespace(chat_template=template, name_or_path=str(path) if path else "")


@pytest.mark.parametrize("name,body", [
    ("chat_template.jinja", PROCESSOR_TEMPLATE),
    ("chat_template.json", json.dumps({"chat_template": PROCESSOR_TEMPLATE})),
    ("processor_config.json", json.dumps({"processor_class": "X", "chat_template": PROCESSOR_TEMPLATE})),
])
def test_a_differing_processor_template_is_the_one_hashed(tmp_path, name, body):
    (tmp_path / name).write_text(body)
    identity = template_identity(_tok(tmp_path), tmp_path)
    assert identity == {"digest": _sha(PROCESSOR_TEMPLATE), "source": "processor", "file": name}
    assert template_hash(_tok(tmp_path), tmp_path) == _sha(PROCESSOR_TEMPLATE) != _sha(TOKENIZER_TEMPLATE)


def test_a_text_model_without_a_processor_template_keeps_its_digest(tmp_path):
    """The recorded baseline: sha256 of the tokenizer's template, exactly what every run before 057 recorded."""
    (tmp_path / "processor_config.json").write_text(json.dumps({"processor_class": "X"}))
    assert template_identity(_tok(tmp_path), tmp_path) == {
        "digest": _sha(TOKENIZER_TEMPLATE), "source": "tokenizer", "file": None}
    assert template_hash(_tok()) == _sha(TOKENIZER_TEMPLATE)
    assert template_hash(_tok(template=None)) == _sha("")


def test_an_unreadable_processor_template_falls_back_to_the_tokenizer_and_says_so(tmp_path):
    (tmp_path / "chat_template.json").write_text("{not json")
    assert template_identity(_tok(tmp_path), tmp_path) == {
        "digest": _sha(TOKENIZER_TEMPLATE), "source": "tokenizer_fallback", "file": None}


def test_the_tokenizer_directory_is_where_it_was_loaded_from(tmp_path):
    assert tokenizer_dir(_tok(tmp_path)) == str(tmp_path)
    assert tokenizer_dir(_tok()) is None and tokenizer_dir(_tok(tmp_path / "absent")) is None


def test_the_render_cache_key_uses_the_applied_template(tmp_path):
    """Caller 1 (FTID section 9, `:579`): two tokenizers with one tokenizer template and different processor
    templates must not share cached prefix ids."""
    from src.services import probe_monitor_render as render

    (tmp_path / "chat_template.jinja").write_text(PROCESSOR_TEMPLATE)
    seen = []
    render._cached(_tok(tmp_path), "probe", lambda: seen.append(1) or 1)
    tree = ast.parse(textwrap.dedent(inspect.getsource(render._cached)))
    [call] = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "template_hash"]
    assert ast.unparse(call) == "template_hash(tokenizer, tokenizer_dir(tokenizer))"


def test_the_run_records_the_digest_and_its_source():
    """Caller 2 (`probe_monitor_run.py:537`): the run reads the identity from the tokenizer's directory and records
    the digest, the source and the file."""
    from src.services.probe_monitor_run import execute_probe_run

    source = textwrap.dedent(inspect.getsource(execute_probe_run))
    tree = ast.parse(source)
    [call] = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and getattr(n.func, "id", None) == "template_identity"]
    assert ast.unparse(call) == "template_identity(tokenizer, tokenizer_dir(tokenizer))"
    for key, field in (("template_hash", "digest"), ("template_source", "source"), ("template_file", "file")):
        assert f'"{key}": template.get("{field}")' in source


# ── Stamps (FTASKS 11.6) ──────────────────────────────────────────────────────

def test_probe_run_fixes():
    assert stamps.probe_run_fixes(SimpleNamespace(split_audit={"passed": True}), {"template_source": "tokenizer"}) == [
        "057.probe_groups", "057.template_hash"]
    assert stamps.probe_run_fixes(SimpleNamespace(split_audit=None), {}) == []


def test_the_probe_run_stamps_once_before_it_commits():
    from src.services.probe_monitor_run import execute_probe_run

    tree = ast.parse(textwrap.dedent(inspect.getsource(execute_probe_run)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "stamp_sync"]
    assert len(calls) == 1
    [call] = calls
    assert ast.unparse(call) == "stamp_sync(db, 'probe_run', row.id, fixes)"
    [fixes] = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "fixes"]
    assert ast.unparse(fixes.value) == "probe_run_fixes(row, environment)"
    commits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "commit"]
    assert any(line > call.lineno for line in commits)


def test_the_predicates_are_registered():
    assert stamps.PREDICATES[("057.probe_groups", "probe_run")] is stamps._probe_groups
    assert stamps.PREDICATES[("057.template_hash", "probe_run")] is stamps._template_hash


def test_the_template_predicate_reads_the_model_files(tmp_path):
    (tmp_path / "chat_template.jinja").write_text(PROCESSOR_TEMPLATE)
    assert stamps.model_processor_template_differs(tmp_path, _sha(TOKENIZER_TEMPLATE)) is True
    assert stamps.model_processor_template_differs(tmp_path, _sha(PROCESSOR_TEMPLATE)) is False
    assert stamps.model_processor_template_differs(tmp_path / "none", _sha(TOKENIZER_TEMPLATE)) is False


@pytest.mark.asyncio
async def test_rerun_list_lists_unstamped_probe_runs(async_session, tmp_path, monkeypatch):
    import uuid

    from src.models.dataset import Dataset, DatasetStatus
    from src.models.model import Model, ModelStatus
    from src.models.probe_monitor import ProbeMonitorDataset, ProbeMonitorRun
    from src.services import probe_monitor_run

    (tmp_path / "chat_template.jinja").write_text(PROCESSOR_TEMPLATE)
    monkeypatch.setattr(probe_monitor_run, "resolve_weights_dir", lambda *a: str(tmp_path))
    model = Model(id=f"m_{uuid.uuid4().hex[:12]}", name="t", status=ModelStatus.READY, file_path=str(tmp_path),
                  architecture="LlamaForCausalLM", params_count=1)
    ds = Dataset(id=uuid.uuid4(), name="d", source="local", status=DatasetStatus.READY, raw_path="/x",
                 extra_metadata={})
    async_session.add_all([model, ds])
    await async_session.flush()
    view = ProbeMonitorDataset(name="v", dataset_id=ds.id, input_column="i", label_column="l", label_mapping={},
                               role="train", counts={})
    async_session.add(view)
    await async_session.flush()
    old = ProbeMonitorRun(model_id=model.id, train_dataset_id=view.id, eval_dataset_ids=[], config={},
                          status="completed", environment={"template_hash": _sha(TOKENIZER_TEMPLATE)})
    new = ProbeMonitorRun(model_id=model.id, train_dataset_id=view.id, eval_dataset_ids=[], config={},
                          status="completed", split_audit={"passed": True},
                          environment={"template_hash": _sha(PROCESSOR_TEMPLATE), "template_source": "processor"})
    async_session.add_all([old, new])
    await async_session.flush()
    await stamps.stamp(async_session, "probe_run", new.id, ["057.probe_groups", "057.template_hash"])
    await async_session.commit()
    listed = {f["id"]: f for f in (await stamps.rerun_list(async_session))["fixes"]}
    for fix in ("057.probe_groups", "057.template_hash"):
        assert [i["id"] for i in listed[fix]["items"]] == [old.id], fix
        assert listed[fix]["unchecked_kinds"] == []
        assert listed[fix]["items"][0]["rerun"]["tool"] == "start_probe_training_run"
