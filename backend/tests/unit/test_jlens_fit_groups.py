"""ENH-016 053 FR-6 / BR-110 (5.1, 5.2): a merge of layer-group parts equals a one-pass fit BIT FOR BIT, and the
chunk pin (`chunk_n_inputs`, I53-D5) reaches the backward's width.

The fitter is the REAL one (B4's: positions skipped, token cap, stop rule) on the tiny real stack of
`test_jlens_fitter.py`, with prompts of different lengths and a backward cap small enough that `narrowed_chunk`
binds and the width differs between a one-pass and a group fit (I53-D3). On CPU the batched kernels happen to return
the same bits at every width (recorded in the controls file), so the pin's wiring is asserted directly, by the widths
`narrowed_chunk` is asked for: payload and call count.
"""
from __future__ import annotations

import asyncio
import types

import pytest
import torch

import src.ml.jlens_fitter as F
from src.services import jlens_merge
from src.services.jlens_artifact_service import JLensArtifactService
from tests.unit.test_jlens_fitter import Structure, make_stack


class Tok:
    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([[(ord(c) % 15) + 1 for c in text] or [1]])}


PROMPTS = ["ab", "a much longer prompt here ok", "cd e", "another long prompt of text"]
#: per output dimension: seq x d_model(6) x 4 bytes x n_inputs. 28 tokens x 24 = 672 per input; a cap of 2,000 gives
#: width 2 with one captured layer and 1 with two (and 3 vs 1 on the 4-token prompt), so the fixture NARROWS.
CAP = 2000


def _fit(layers, chunk_n_inputs=None):
    stack, _w, _s = make_stack(3)
    fitter = F.JacobianFitter(stack, Tok(), Structure(stack), min_prompts=2, chunk=6, skip_first_positions=0,
                              stop_rule="fixed_count", max_seq_len=64, chunk_n_inputs=chunk_n_inputs)
    return fitter.fit(PROMPTS, layers=layers)


@pytest.fixture(autouse=True)
def _small_cap(monkeypatch):
    monkeypatch.setattr(F, "MAX_BACKWARD_BYTES", CAP)


def test_the_fixture_narrows():
    """Void otherwise: the widths a one-pass and a group fit ask for must differ on the same prompt."""
    assert F.narrowed_chunk(6, 28, 6, 1) != F.narrowed_chunk(6, 28, 6, 2)


def test_grouped_equals_one_pass_bit_for_bit():
    one = _fit([0, 1])
    a = _fit([0], chunk_n_inputs=2)
    b = _fit([1], chunk_n_inputs=2)
    whole = one.state.mean()
    assert torch.equal(whole[0], a.state.mean()[0]) and torch.equal(whole[1], b.state.mean()[1])
    for layer, part in ((0, a), (1, b)):
        assert torch.equal(one.jacobians[layer], part.jacobians[layer]), f"stored layer {layer} differs"


def test_merged_parts_equal_the_one_pass_artifact(tmp_path, monkeypatch):
    """Through the REAL artifact merge (`merge_jlens_parts`'s `merge_parts`): group parts of [0] and [1], each fitted
    with the pin, merge to the one-pass fit's stored tensors byte for byte. Validation is stubbed to pass (the tiny
    stack is not a conformant model); the merge's write and read are real."""
    from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus, ValidationReport
    from tests.unit.test_jlens_merge_parts import REPO, _part

    passing = ValidationReport([CheckResult(c, CheckStatus.PASS, "ok") for c in CheckClass])
    monkeypatch.setattr(JLensArtifactService, "validate", lambda self, *a, **k: passing)
    service = JLensArtifactService(tmp_path)
    one = _fit([0, 1])
    a = _fit([0], chunk_n_inputs=2)
    b = _fit([1], chunk_n_inputs=2)
    _part(service, "g0", [0], mats={0: a.jacobians[0]})
    _part(service, "g1", [1], mats={1: b.jacobians[1]})
    outcome = jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    merged = jlens_merge._payload(service, outcome.ref)  # noqa: SLF001 - the merge's own reader
    assert sorted(merged) == [0, 1]
    for layer in (0, 1):
        assert merged[layer].dtype == one.jacobians[layer].dtype
        assert torch.equal(merged[layer], one.jacobians[layer]), f"merged layer {layer} differs from the one pass"


def test_the_pin_sets_the_width_narrowed_chunk_is_asked_for(monkeypatch):
    """Payload and count: with the pin every backward is sized for 2 inputs; without it, for the group's 1."""
    seen = []
    real = F.narrowed_chunk
    monkeypatch.setattr(F, "narrowed_chunk", lambda c, s, d, n: seen.append(n) or real(c, s, d, n))
    _fit([0], chunk_n_inputs=2)
    assert seen and set(seen) == {2} and len(seen) == len(PROMPTS)
    seen.clear()
    _fit([0])
    assert set(seen) == {1} and len(seen) == len(PROMPTS)


def test_the_pin_refuses_a_non_positive_count():
    stack, _w, _s = make_stack(3)
    with pytest.raises(ValueError):
        F.JacobianFitter(stack, Tok(), Structure(stack), chunk_n_inputs=0)


# ── D-053-A: the AUTOMATIC path (one fit call dispatches every group; the last finisher merges) ─────────────────


def _spec(labels, index, parent="jlfit-0123456789abcdef"):
    from src.services import jlens_fit_groups as G
    from tests.unit.test_jlens_merge_parts import REPO

    return G.group_spec(parent, REPO, labels, index, variant=None)


@pytest.fixture
def parent_writes(monkeypatch):
    """The parent row's writes, captured (the bookkeeping DB is not under test here; the merge and claim are)."""
    from src.services import task_results
    from src.workers import jlens_progress

    seen = {"terminal": [], "results": [], "finished": []}
    monkeypatch.setattr(jlens_progress, "write_unless_terminal",
                        lambda task_id, **k: seen["terminal"].append((task_id, k)) or True)
    monkeypatch.setattr(jlens_progress, "finish_row", lambda task_id: seen["finished"].append(task_id) or True)
    monkeypatch.setattr(task_results, "write", lambda task_id, result, root=None: seen["results"].append(
        (task_id, result)) or True)
    monkeypatch.setattr("src.services.jlens_fit_groups.aggregate_progress", lambda parent_id: 50.0)
    return seen


def test_automatic_grouped_fit_equals_one_pass_bit_for_bit(tmp_path, monkeypatch, parent_writes):
    """The automatic path end to end on the CPU: two groups fitted with the pin the route sends
    (`chunk_n_inputs` = the one-pass layer count), kept under the labels the route derives; the FIRST group to finish
    merges nothing, the LAST merges, and the staged artifact equals the one-pass fit byte for byte."""
    from src.services import jlens_fit_groups as G
    from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus, ValidationReport
    from tests.unit.test_jlens_merge_parts import REPO, _part

    passing = ValidationReport([CheckResult(c, CheckStatus.PASS, "ok") for c in CheckClass])
    monkeypatch.setattr(JLensArtifactService, "validate", lambda self, *a, **k: passing)
    service = JLensArtifactService(tmp_path)
    one = _fit([0, 1])
    parent = G.new_parent_id()
    labels = [G.group_label(parent, i) for i in range(2)]
    fits = [_fit([0], chunk_n_inputs=2), _fit([1], chunk_n_inputs=2)]

    _part(service, labels[1], [1], mats={1: fits[1].jacobians[1]})
    first = G.group_finished(_spec(labels, 1, parent), "t1", {"part_label": labels[1], "model_id": "m"},
                             service=service)
    assert first is None and parent_writes["finished"] == []

    _part(service, labels[0], [0], mats={0: fits[0].jacobians[0]})
    last = G.group_finished(_spec(labels, 0, parent), "t0", {"part_label": labels[0], "model_id": "m"},
                            service=service)
    assert last is not None and last["layers"] == [0, 1] and last["parts"] == labels
    assert parent_writes["finished"] == [parent] and parent_writes["results"][0][0] == parent
    merged = jlens_merge._payload(service, service._ref_for(service.staging_dir(REPO)))  # noqa: SLF001
    for layer in (0, 1):
        assert torch.equal(merged[layer], one.jacobians[layer]), f"merged layer {layer} differs from the one pass"


def test_the_claim_lets_exactly_one_finisher_merge(tmp_path, monkeypatch):
    """Two groups that both see every part: the O_EXCL claim lets ONE merge (call count 1)."""
    from src.services import jlens_fit_groups as G
    from tests.unit.test_jlens_merge_parts import _part

    service = JLensArtifactService(tmp_path)
    labels = ["auto-x-g00", "auto-x-g01"]
    _part(service, labels[0], [0])
    _part(service, labels[1], [1])
    calls = []
    monkeypatch.setattr(jlens_merge, "merge_parts", lambda svc, repo, names, **k: calls.append((repo, list(names), k))
                        or "outcome")
    assert G.merge_if_last(service, _spec(labels, 0)) == "outcome"
    assert G.merge_if_last(service, _spec(labels, 1)) is None
    assert len(calls) == 1 and calls[0][1] == labels and calls[0][2] == {"variant": None}


def test_a_missing_part_merges_nothing(tmp_path, monkeypatch):
    from src.services import jlens_fit_groups as G
    from tests.unit.test_jlens_merge_parts import _part

    service = JLensArtifactService(tmp_path)
    _part(service, "auto-x-g00", [0])
    monkeypatch.setattr(jlens_merge, "merge_parts", lambda *a, **k: pytest.fail("merged with a part missing"))
    assert G.merge_if_last(service, _spec(["auto-x-g00", "auto-x-g01"], 0)) is None
    assert not G.claim_path(service, "org/Tiny-LM", "jlfit-0123456789abcdef").exists()


def test_a_failed_group_fails_the_parent_naming_it(parent_writes):
    from src.services import jlens_fit_groups as G

    labels = ["auto-x-g00", "auto-x-g01"]
    assert G.group_finished(_spec(labels, 1), "t1", {"status": "cancelled", "detail": "stopped"}) is None
    (parent, write), = parent_writes["terminal"]
    assert parent == "jlfit-0123456789abcdef" and write["status"] == "failed"
    assert "auto-x-g01" in write["error_message"] and "t1" in write["error_message"]
    assert "part_label='auto-x-g01'" in write["error_message"]


def _run_task(monkeypatch, fit, **kwargs):
    """Run the REAL `fit_jlens_artifact` body with the database, placement and load faked and `_fit_and_publish`
    replaced by ``fit`` (the harness of test_jlens_fit_oom_releases_the_card)."""
    from contextlib import contextmanager
    from unittest.mock import MagicMock

    from src.services.gpu_placement import Placement
    from src.workers import jlens_fit_tasks
    from tests.support.jlens_gate_fixtures import hub_identity

    record = MagicMock()
    record.id, record.repo_id, record.params_count, record.quantization = "m", "org/model", 7_000_000, "Q8"
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = record

    @contextmanager
    def fake_db():
        yield db

    monkeypatch.setattr("src.core.database.get_sync_db", fake_db)
    monkeypatch.setattr("src.services.jlens_identity.current_identity", lambda record: hub_identity())
    monkeypatch.setattr("src.services.gpu_placement.place_job", lambda requested, required_mb=None, allow_shard=False:
                        Placement(card=MagicMock(uuid="GPU-x", index=0), device="cuda:0"))
    monkeypatch.setattr("src.workers.jlens_progress.record_gpu", lambda *a, **k: True)
    monkeypatch.setattr("src.services.jlens_model_registry.load_for_readout",
                        lambda rec, capture_device="cpu", placement=None: types.SimpleNamespace(model=None))
    monkeypatch.setattr("src.services.jlens_model_registry.clear_cache", lambda: None)
    monkeypatch.setattr(jlens_fit_tasks, "_check_identity_dtype", lambda identity, loaded: None)
    monkeypatch.setattr(jlens_fit_tasks, "_fit_and_publish", fit)
    jlens_fit_tasks.fit_jlens_artifact.push_request(id="t9")
    try:
        return jlens_fit_tasks.fit_jlens_artifact.run(model_id="m", prompts=["p"], gpu_request="GPU-x", **kwargs)
    finally:
        jlens_fit_tasks.fit_jlens_artifact.pop_request()


def test_the_task_hands_its_kept_part_to_the_last_finisher_check(monkeypatch):
    """The wiring in `fit_jlens_artifact`: a group's result goes to `group_finished` once, with its spec and id, and
    the spec reaches `_fit_and_publish` (the parent's progress)."""
    from src.services import jlens_fit_groups as G

    spec = _spec(["auto-x-g00"], 0)
    out = {"part_label": "auto-x-g00"}
    sent = []
    calls = []
    monkeypatch.setattr(G, "group_finished", lambda *a, **k: calls.append(a) or {"slug": "s"})
    result = _run_task(monkeypatch, lambda task, **k: sent.append(k.get("auto_group")) or out, auto_group=spec)
    assert calls == [(spec, "t9", out)] and result["merged"] == {"slug": "s"} and sent == [spec]
    calls.clear()
    _run_task(monkeypatch, lambda task, **k: out)
    assert calls == []


def test_the_task_fails_the_parent_when_the_group_raises(monkeypatch):
    from src.services import jlens_fit_groups as G

    def boom(task, **k):
        raise RuntimeError("CUDA out of memory")

    failed = []
    monkeypatch.setattr(G, "group_failed", lambda *a: failed.append(a))
    spec = _spec(["auto-x-g00"], 0)
    with pytest.raises(RuntimeError):
        _run_task(monkeypatch, boom, auto_group=spec)
    assert failed == [(spec, "t9", "RuntimeError: CUDA out of memory")]


def test_the_route_dispatches_every_group_with_the_pin(monkeypatch):
    """ONE fit call, a grouped plan: one `fit_jlens_artifact` per group (payload and count), each kept under its own
    label with `chunk_n_inputs` = the one-pass layer count and its parent's spec; the answer names every task id."""
    from src.services import jlens_fit_groups as G
    from tests.unit.test_jlens_fit_plan import ROW, _DB, _cap, _route

    monkeypatch.setattr("src.services.jlens_watchlist.host_baseline_bytes", lambda points=None: 0)  # host by layers only
    jlens, queued = _route(monkeypatch, _cap(64.0, host_gib=0.00015), weights_mb=1.0)
    ids = iter(f"task-{i}" for i in range(100))
    monkeypatch.setattr(jlens, "gpu_delay", lambda task: (lambda **k: queued.append(k) or types.SimpleNamespace(
        id=next(ids))))
    opened, recorded = [], []
    monkeypatch.setattr("src.workers.jlens_progress.open_row", lambda *a, **k: opened.append((a, k)))
    monkeypatch.setattr(G, "record_groups", lambda parent, groups: recorded.append((parent, groups)))
    answer = asyncio.run(jlens.fit(jlens.FitRequest(model_id="m_1", prompts=["p"] * 100), db=_DB(ROW)))
    assert answer.grouped and answer.task_id.startswith(G.PARENT_PREFIX)
    n_groups = len(answer.groups)
    assert n_groups > 1 and len(queued) == n_groups
    all_layers = [l for g in answer.groups for l in g["layers"]]
    labels = [g["label"] for g in answer.groups]
    for i, sent in enumerate(queued):
        assert sent["layers"] == answer.groups[i]["layers"] and sent["part_label"] == labels[i]
        assert sent["chunk_n_inputs"] == len(all_layers)
        assert sent["auto_group"] == G.group_spec(answer.task_id, "org/M", labels, i, variant=None)
    assert [g["task_id"] for g in answer.groups] == [f"task-{i}" for i in range(n_groups)]
    assert opened[0][0][2] == answer.task_id and len(opened) == n_groups + 1
    assert recorded == [(answer.task_id, answer.groups)]


def test_cancelling_the_parent_cancels_every_group(monkeypatch):
    from src.api.v1.endpoints import jlens
    from src.core import celery_app as ca
    from src.workers import jlens_progress

    row = types.SimpleNamespace(status="running", retry_params={"fit_groups": [
        {"index": 0, "task_id": "g-a"}, {"index": 1, "task_id": "g-b"}]})

    class _Q:
        def filter(self, *a):
            return self

        def first(self):
            return row

    class _S:
        def __enter__(self):
            return types.SimpleNamespace(query=lambda *a: _Q())

        def __exit__(self, *a):
            return False

    monkeypatch.setattr("src.core.database.get_sync_db", lambda: _S())
    monkeypatch.setattr(ca.celery_app.control, "revoke", lambda *a, **k: None)
    asked = []
    monkeypatch.setattr(jlens_progress, "request_cancel", lambda task_id, reason="": asked.append(task_id) or True)
    request = types.SimpleNamespace(headers={}, state=types.SimpleNamespace())
    monkeypatch.setattr("src.services.probe_dataset_lifecycle.cancel_reason_of", lambda r: "operator")
    asyncio.run(jlens.cancel_task("jlfit-p", request))
    assert asked == ["jlfit-p", "g-a", "g-b"]


def test_the_groups_tool_is_live_and_sends_one_request():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server
    from src.mcp_server.tools import jlens as jlens_tools
    from tests.support.mcp_drive import recorded_workbench

    built, _ = build_server(MCPSettings(tool_categories="jlens", allow_anonymous=True), stdio=True)
    assert "get_jlens_fit_groups" in {t.name for t in asyncio.run(built.list_tools())}
    mcp = MCPServer("test")
    client, _ = recorded_workbench()
    jlens_tools.register(mcp, client, MCPSettings(allow_anonymous=True))
    asyncio.run(mcp.call_tool("get_jlens_fit_groups", {"task_id": "jlfit-abc"}))
    assert client.get.await_count == 1 and client.get.await_args.args[0] == "/jlens/fit-groups/jlfit-abc"


def test_the_groups_route_reads_the_parent_and_each_group(monkeypatch):
    from src.api.v1.endpoints import jlens
    from src.services import jlens_fit_groups as G

    found = {"task_id": "jlfit-p", "status": "running", "progress": 40.0, "error_message": None, "grouped": True,
             "groups": [{"index": 0, "label": "auto-p-g00", "layers": [0], "task_id": "a", "status": "completed",
                         "progress": 100.0, "error_message": None}], "result": None}
    asked = []
    monkeypatch.setattr(G, "read_grouped", lambda task_id: asked.append(task_id) or found)
    answer = asyncio.run(jlens.get_fit_groups("jlfit-p"))
    assert asked == ["jlfit-p"] and answer.groups[0].label == "auto-p-g00" and answer.progress == 40.0
    monkeypatch.setattr(G, "read_grouped", lambda task_id: None)
    with pytest.raises(jlens.HTTPException) as exc:
        asyncio.run(jlens.get_fit_groups("nope"))
    assert exc.value.status_code == 404


def test_a_failed_result_write_after_the_merge_fails_the_parent_and_never_raises(tmp_path, monkeypatch,
                                                                               parent_writes):
    """Debt 2026-12-15 (`group_finished` unguarded path): the merging group holds the claim, so if recording the
    merge answer raised, the exception escaped into the group task (a kept part reported as a failed group) and the
    parent stayed `running` forever. It must fail the parent naming the staged merge, and return None."""
    from src.services import jlens_fit_groups as G
    from src.services import task_results
    from tests.unit.test_jlens_merge_parts import _part

    service = JLensArtifactService(tmp_path)
    labels = ["auto-x-g00", "auto-x-g01"]
    _part(service, labels[0], [0])
    _part(service, labels[1], [1])
    outcome = types.SimpleNamespace(ref=types.SimpleNamespace(slug="org--Tiny-LM"), layers=[0, 1], lens_sha256="ab")
    monkeypatch.setattr(jlens_merge, "merge_parts", lambda *a, **k: outcome)

    def broken(task_id, result, root=None):
        raise RuntimeError("results store down")

    monkeypatch.setattr(task_results, "write", broken)
    assert G.group_finished(_spec(labels, 0), "t0", {"part_label": labels[0], "model_id": "m"},
                            service=service) is None
    failed = [w for _, w in parent_writes["terminal"] if w.get("status") == "failed"]
    assert len(failed) == 1 and "results store down" in failed[0]["error_message"]
    assert "org--Tiny-LM" in failed[0]["error_message"] and parent_writes["finished"] == []


def test_failing_the_parent_never_raises(monkeypatch):
    """`fail_parent` runs from the worker's exception path (`group_failed`); a bookkeeping error must not mask the
    group's own exception."""
    from src.services import jlens_fit_groups as G
    from src.workers import jlens_progress

    def broken(task_id, **k):
        raise RuntimeError("db down")

    monkeypatch.setattr(jlens_progress, "write_unless_terminal", broken)
    G.group_failed(_spec(["auto-x-g00", "auto-x-g01"], 1), "t1", "boom")  # must not raise
