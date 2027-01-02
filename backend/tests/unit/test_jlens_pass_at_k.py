"""ENH-016 B3: pass@k over the reference's six evaluation sets, the acceptance gate built on it, and their wiring.

* pass@k = the mean over items of the fraction of `intermediates` whose MIN-OVER-LAYERS rank is <= k (toy readout).
* Each set is read at its own position (poetry: the last newline; every other set: the final prompt token).
* THE GATE: the lens passes iff its multihop pass@10 is STRICTLY greater than the logit lens's; the spider case is an
  informational row that never decides it.
* The gate is what `_validate_and_commit` (fit and revalidate), the acquire task and the committed-artifact validation
  run; it ALWAYS runs at publish (no fixture needed).
* The route and the two tools sit on the live app / deployed server and send their payloads once.
* The replication run uses the vendored sets at their pinned commit when no dataset is named.

Mutation controls: `0xcc/reviews/enh016_b3_controls_2026-12-12.md`.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
import torch

from src.services import jlens_eval_sets
from src.services import jlens_pass_at_k as pk
from src.services.jlens_readout_service import IdentityTransport, JacobianTransport
from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus
from src.workers import jlens_replication_tasks as W
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)

COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"


# ── a toy readout whose per-layer ranks are given by a table ────────────────────────────────────────────────────


class ToyTokenizer:
    """One token per whitespace word; `\\n` is its own token."""

    def __init__(self):
        self.ids = {"<pad>": 0}

    def _id(self, word):
        return self.ids.setdefault(word, len(self.ids))

    def _words(self, text):
        return [w for w in text.replace("\n", " \n ").split(" ") if w]

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.tensor([[self._id(w) for w in self._words(text)]])}

    def encode(self, text, add_special_tokens=False):
        return [self._id(w) for w in self._words(text)]

    def decode(self, ids):
        inverse = {v: k for k, v in self.ids.items()}
        return "".join(inverse[int(i)] for i in ids)


class ToyReadout:
    """`token_ranks` from `table(lens_type, layer, word) -> rank`; records each call's position."""

    def __init__(self, table, n_vocab=1000):
        self.tokenizer = ToyTokenizer()
        self.n_vocab = n_vocab
        self.table = table
        self.positions = []
        self.layers_read = []

    def token_ranks(self, input_ids, position, transports, layers, token_ids):
        self.positions.append(position)
        self.layers_read.append({t.lens_type: t.covers(layers) for t in transports})
        inverse = {v: k for k, v in self.tokenizer.ids.items()}
        return {t.lens_type: {layer: [self.table(t.lens_type, layer, inverse[i]) for i in token_ids]
                              for layer in t.covers(layers)} for t in transports}


def _jlens(layers=(0, 1)):
    return JacobianTransport({layer: torch.eye(2) for layer in layers})


TOY_RANKS = {
    # (lens, word): {layer: rank}
    ("LOGIT_LENS", "a"): {0: 50, 1: 3}, ("LOGIT_LENS", "b"): {0: 20, 1: 30}, ("LOGIT_LENS", "c"): {0: 11, 1: 12},
    ("JACOBIAN_LENS", "a"): {0: 1, 1: 9}, ("JACOBIAN_LENS", "b"): {0: 7, 1: 12},
    ("JACOBIAN_LENS", "c"): {0: 4, 1: 100},
}
TOY_ITEMS = [{"prompt": "p one", "intermediates": ["a", "b"]}, {"prompt": "p two", "intermediates": ["c"]}]


def _toy_table(lens, layer, word):
    return TOY_RANKS[(lens, word)][layer]


def test_pass_at_k_is_the_mean_per_item_fraction_of_min_over_layers_ranks_at_most_k():
    """logit: a=min(50,3)=3, b=20, c=11; jlens: a=1, b=7, c=4. pass@1 jlens = mean(1/2, 0) = 0.25; pass@5 logit =
    mean(1/2, 0) = 0.25, jlens = mean(1/2, 1) = 0.75; pass@10 jlens = 1.0, logit = 0.25.

    MUTATION CONTROLS: max for min over layers; `<` for `<=`; a per-intermediate (not per-item) mean."""
    ranks = W.measure_set(ToyReadout(_toy_table), [IdentityTransport(), _jlens()], [0, 1], "multihop", TOY_ITEMS)
    assert ranks == {"logit": [[3, 20], [11]], "jlens": [[1, 7], [4]]}
    logit, jlens = pk.figures(ranks["logit"]), pk.figures(ranks["jlens"])
    assert (jlens["pass_at_1"], jlens["pass_at_5"], jlens["pass_at_10"]) == (0.25, 0.75, 1.0)
    assert (logit["pass_at_1"], logit["pass_at_5"], logit["pass_at_10"]) == (0.0, 0.25, 0.25)
    assert jlens["items"] == 2 and 0.0 <= logit["auc"] < jlens["auc"] <= 1.0


@pytest.mark.parametrize("set_name,expected", [
    ("multihop", 4), ("multilingual", 4), ("order_ops", 4), ("association", 4), ("typo", 4), ("poetry", 2)])
def test_each_set_is_read_at_its_own_position(set_name, expected):
    """README: the token before `target` (= the final prompt token: the prompt ends where the target begins) for
    multihop, multilingual, order-ops; the last newline for poetry; the final prompt token for association and typo."""
    tok = ToyTokenizer()
    ids = tok.encode("x y \n z w")
    assert W.readout_position(set_name, tok, ids) == expected


def test_the_measure_reads_the_vendored_sets_at_their_positions():
    """Every vendored set's prompts are read where the README says (poetry's last newline, else the last token)."""
    for name in jlens_eval_sets.set_names():
        readout = ToyReadout(lambda lens, layer, word: 1)
        items = jlens_eval_sets.load_items(name)
        W.measure_set(readout, [IdentityTransport()], [0], name, items)
        want = []
        for item in items:
            ids = readout.tokenizer.encode(item["prompt"])
            want.append(max(i for i, t in enumerate(ids) if readout.tokenizer.decode([t]) == "\n")
                        if name == "poetry" else len(ids) - 1)
        assert readout.positions == want, name


# ── the gate, both ways ─────────────────────────────────────────────────────────────────────────────────────────


def _gate(jlens_rank, logit_rank, probe=None, readout=None):
    def table(lens, layer, word):
        return jlens_rank if lens == "JACOBIAN_LENS" else logit_rank
    return pk.gate_check(readout or ToyReadout(table), _jlens(), [0, 1], informational_probe=probe)


def test_the_gate_reads_both_lenses_over_the_same_fitted_layers():
    """A logit lens read over layers the J-lens was never fitted at compares two different layer sets.

    MUTATION CONTROL (M22): pass the gate's measure a layer list wider than the fitted one and this fails."""
    readout = ToyReadout(lambda lens, layer, word: 1)
    _gate(1, 1, readout=readout)
    assert len(readout.layers_read) == 93
    assert all(read == {"LOGIT_LENS": [0, 1], "JACOBIAN_LENS": [0, 1]} for read in readout.layers_read)


def test_the_gate_passes_a_lens_that_beats_the_logit_lens_on_multihop_pass_at_10():
    result = _gate(1, 50)
    assert result.check is CheckClass.SEMANTIC and result.status is CheckStatus.PASS, result.detail
    ev = result.evidence
    assert ev["rule"] == pk.GATE_RULE and (ev["set"], ev["k"]) == ("multihop", 10)
    assert ev["logit_pass_at_10"] == 0.0 and ev["jlens_pass_at_10"] > 0.9  # a multi-word intermediate is a miss
    assert ev["eval_set"]["commit"] == COMMIT and ev["eval_set"]["rows"] == 93 and ev["layers"] == [0, 1]
    assert ev["jlens"]["items"] == 93 and set(ev["logit"]) >= {"pass_at_1", "pass_at_5", "pass_at_10", "auc"}


@pytest.mark.parametrize("jlens_rank,logit_rank", [(1, 1), (50, 1)], ids=["tie", "worse"])
def test_the_gate_fails_a_lens_that_ties_or_trails_the_logit_lens(jlens_rank, logit_rank):
    """A tie and a worse lens fail: the paired interval (057 FR-057.27) does not exclude zero, or excludes it below."""
    result = _gate(jlens_rank, logit_rank)
    assert result.status is CheckStatus.FAIL
    assert result.evidence["passed"] is False
    assert "does not beat" in result.detail


def test_the_spider_case_is_recorded_and_never_decides_the_verdict():
    """The informational row runs (here it cannot pass: the toy readout cannot stream) and the verdict is the gate's."""
    spider = {"prompt": "The number of legs on the animal that spins webs is", "expected_intermediate": "spider"}
    result = _gate(1, 50, probe=spider)
    assert result.status is CheckStatus.PASS
    info = result.evidence["informational_case"]
    assert info["informational"] is True and info["expected_intermediate"] == "spider"
    assert info["status"] in ("fail", "error")  # not a pass, and the verdict above is still PASS


def test_a_gate_that_cannot_run_fails_closed(monkeypatch):
    monkeypatch.setattr(jlens_eval_sets, "load_items", MagicMock(side_effect=OSError("gone")))
    result = _gate(1, 50)
    assert result.status is CheckStatus.FAIL and "could not run" in result.detail


# ── the gate is what publish, revalidate, acquire and committed validation run ─────────────────────────────────


def test_validate_and_commit_ALWAYS_runs_the_gate_with_the_spider_case_as_information():
    """No `semantic_probe` no longer means 'not run, not published': the gate needs no fixture.

    MUTATION CONTROL: restore `if semantic_probe:` and the call count is 0."""
    from src.services.jlens_readout_cases import semantic_case
    from src.workers import jlens_fit_tasks as F

    stub = CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS, "stub", {"rule": "r"})
    service = MagicMock()
    service.validate.return_value = SimpleNamespace(serviceable=False, summary=lambda: "x")
    with patch.object(F, "_run_semantic_check", return_value=stub) as check:
        F._validate_and_commit(service=service, ref="REF", loaded=SimpleNamespace(d_model=2, n_vocab=4),
                               repo_id="org/m", fitted_layers=[1, 0], semantic_probe=None, allow_coverage_loss=False,
                               allow_quality_regression=False)
    assert check.call_count == 1
    assert check.call_args.kwargs["probe"] == semantic_case("org/m").probe()
    assert check.call_args.kwargs["fitted_layers"] == [0, 1]
    assert service.validate.call_args.kwargs["semantic_result"] is stub


class _Svc:
    def _load_payload(self, ref):
        return {0: torch.eye(2), 1: torch.eye(2)}

    def layer_scales(self, ref):
        return {}


def _loaded():
    return SimpleNamespace(model=object(), tokenizer=object(), structure=object(), unembedding=None, name="org/m")


def test_the_fit_tasks_semantic_check_is_the_gate(monkeypatch):
    """MUTATION CONTROL: `_run_semantic_check` returning the old single-case check leaves `gate_check` uncalled."""
    from src.services import jlens_readout_service
    from src.workers import jlens_fit_tasks as F

    monkeypatch.setattr(jlens_readout_service, "ReadoutService", lambda **kw: "READOUT")
    probe = {"prompt": "p", "expected_intermediate": "spider"}
    with patch.object(pk, "gate_check", return_value="VERDICT") as gate:
        out = F._run_semantic_check(service=_Svc(), ref="REF", loaded=_loaded(), probe=probe, fitted_layers=[1, 0])
    assert out == "VERDICT" and gate.call_count == 1
    readout, transport, layers = gate.call_args.args
    assert readout == "READOUT" and isinstance(transport, JacobianTransport) and layers == [0, 1]
    assert gate.call_args.kwargs["informational_probe"] == probe


def test_the_committed_artifact_validation_runs_the_gate(monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services import jlens_readout_service

    monkeypatch.setattr(jlens_readout_service, "ReadoutService", lambda **kw: "READOUT")
    monkeypatch.setattr(endpoint, "_service", lambda: _Svc())
    with patch.object(pk, "gate_check", return_value="VERDICT") as gate:
        assert endpoint._semantic_check(_loaded(), "REF", [1]) == "VERDICT"
    assert gate.call_count == 1 and gate.call_args.args[0] == "READOUT" and gate.call_args.args[2] == [1]
    assert gate.call_args.kwargs["informational_probe"]["expected_intermediate"] == "spider"


def test_report_gate_value_reads_the_live_reports_semantic_evidence():
    from src.services.jlens_validation import ValidationReport

    report = ValidationReport([CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS, "ok", {"jlens_pass_at_10": 0.4})])
    assert pk.report_gate_value(report) == 0.4
    assert pk.gate_numbers({"acceptance": {"jlens_pass_at_10": 0.3}}) == 0.3
    assert pk.gate_numbers({}) is None and pk.report_gate_value(ValidationReport([])) is None


# ── the run: one stored report bound to the lens file ───────────────────────────────────────────────────────────


def test_the_run_stores_both_lenses_figures_per_set_and_the_gate(registry, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_identity import file_digest
    from src.workers import jlens_progress
    from tests.unit.test_jlens_replication_runs import MULTIHOP, POETRY, V
    from tests.unit.test_jlens_replication_runs import _jlens as tiny_jlens
    from tests.unit.test_jlens_replication_runs import _loaded as tiny_loaded

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: tiny_jlens())
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(jlens_eval_sets, "load_items", lambda name: {"multihop": MULTIHOP, "poetry": POETRY}[name])
    task = SimpleNamespace(request=SimpleNamespace(id="t-pk"), update_state=MagicMock())
    result = W.pass_at_k_run(task, loaded=tiny_loaded(), slug=ref.slug, sets=["multihop", "poetry"], gpu=None)

    stored = pk.load_report(ref.directory, lens_sha256=file_digest(ref.lens_path))
    assert stored is not None and stored["eval_sets_commit"] == COMMIT and stored["task_id"] == "t-pk"
    multihop = stored["sets"]["multihop"]
    assert multihop["status"] == "measured" and multihop["record"]["sha256"] == jlens_eval_sets.record(
        "multihop")["sha256"]
    assert multihop["lenses"]["logit"] == pk.figures([[1, 2, V + 1]])
    assert multihop["lenses"]["jlens"] == pk.figures([[2, 1, V + 1]])
    assert stored["sets"]["poetry"]["lenses"]["logit"]["pass_at_1"] == 1.0
    assert stored["gate"]["passed"] is False and result["gate"] == stored["gate"]  # pass@10 tie: 2/3 each
    assert pk.load_report(ref.directory, lens_sha256="other") is None  # another lens file's report is not shown


def test_the_task_is_registered_and_routed_to_the_gpu_queue():
    import fnmatch

    from src.core.celery_app import celery_app

    assert celery_app.tasks["src.workers.jlens_replication_tasks.run_pass_at_k"].name == W.run_pass_at_k_task.name
    queues = [config.get("queue") for pattern, config in (celery_app.conf.task_routes or {}).items()
              if fnmatch.fnmatch(W.run_pass_at_k_task.name, pattern)]
    assert queues == ["extraction"]


# ── the routes ─────────────────────────────────────────────────────────────────────────────────────────────────


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


@pytest.mark.asyncio
async def test_the_operators_run_queues_once_with_the_sets(async_session, registry):
    from src.workers import jlens_progress

    ref = make_artifact(registry, "org/pk")
    model_id = await _model(async_session, "org/pk")
    with patch.object(W.run_pass_at_k_task, "delay", return_value=MagicMock(id="t-pk")) as delay, \
            patch.object(jlens_progress, "open_row") as open_row:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post("/api/v1/jlens/pass-at-k", json={"slug": ref.slug})
            bad = await client.post("/api/v1/jlens/pass-at-k", json={"slug": ref.slug, "sets": ["nope"]})
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    assert delay.call_args.kwargs == {"slug": ref.slug, "model_id": model_id, "sets": jlens_eval_sets.set_names(),
                                      "gpu_request": "auto"}
    assert open_row.call_count == 1 and open_row.call_args.args[:3] == ("jlens_pass_at_k", model_id, "t-pk")
    assert response.json()["eval_sets_commit"] == COMMIT
    assert bad.status_code == 422


@pytest.mark.asyncio
async def test_the_read_answers_the_report_and_the_recorded_acceptance(registry):
    import json

    from src.services.jlens_identity import file_digest

    ref = make_artifact(registry, "org/read")
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        empty = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/pass-at-k")
        pk.save_report(ref.directory, {"lens_sha256": file_digest(ref.lens_path), "sets": {}, "gate": None})
        (ref.directory / "validation.json").write_text(json.dumps(
            {"sha256": file_digest(ref.lens_path), "acceptance": {"jlens_pass_at_10": 0.7, "logit_pass_at_10": 0.2}}))
        full = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/pass-at-k")
    assert empty.status_code == 200 and empty.json() == {"slug": ref.slug, "report": None, "acceptance": None}
    assert full.json()["report"]["lens_sha256"] == file_digest(ref.lens_path)
    assert full.json()["acceptance"] == {"jlens_pass_at_10": 0.7, "logit_pass_at_10": 0.2}


def test_the_live_run_route_spends_its_approval_and_the_read_is_served():
    from src.api.v1.endpoints.mcp_approvals import REST_GATED_ACTIONS
    from src.core.approval_gate import _flat_dependencies, iter_routes
    from src.main import app

    found = [dep.call for path, route in iter_routes(app)
             if path == "/api/v1/jlens/pass-at-k" and "POST" in route.methods
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    assert [f.approval_action for f in found] == ["start_jlens_pass_at_k"]
    assert "start_jlens_pass_at_k" in REST_GATED_ACTIONS
    assert any(path == "/api/v1/jlens/artifacts/{slug}/pass-at-k" and "GET" in route.methods
               for path, route in iter_routes(app))


# ── the tools ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert {"start_jlens_pass_at_k", "get_jlens_pass_at_k"} <= deployed_tools(monkeypatch)


def test_the_live_tools_send_the_routes_payloads(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/pass-at-k$", status=202,
                  body={"task_id": "t1", "slug": "org--pk", "model_id": "m1", "sets": ["multihop"],
                        "eval_sets_commit": COMMIT, "queue": "extraction"})
        router.on("GET", r"/api/v1/jlens/artifacts/org--pk/pass-at-k$", status=200,
                  body={"slug": "org--pk", "report": None, "acceptance": None})
        mcp = drive.build("read,jlens")
        results = [drive.call(mcp, "start_jlens_pass_at_k", {"slug": "org--pk", "sets": ["multihop"]}),
                   drive.call(mcp, "get_jlens_pass_at_k", {"slug": "org--pk"})]
    assert not any(r.is_error for r in results), [r.content for r in results]
    [run] = router.calls("POST", r"/jlens/")
    assert run.url.path == "/api/v1/jlens/pass-at-k"
    assert router.body(run) == {"slug": "org--pk", "sets": ["multihop"], "gpu": "auto"}
    [read] = router.calls("GET", r"/jlens/")
    assert read.url.path == "/api/v1/jlens/artifacts/org--pk/pass-at-k"


def test_the_replication_tool_runs_with_just_a_slug(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/replication-runs$", status=202,
                  body={"task_id": "t1", "slug": "org--run", "model_id": "m1", "sets": [], "queue": "extraction"})
        mcp = drive.build("read,jlens")
        result = drive.call(mcp, "start_jlens_replication_run", {"slug": "org--run"})
    assert not result.is_error, result.content
    [run] = router.calls("POST", r"/jlens/")
    assert router.body(run) == {"slug": "org--run", "k_max": 100, "gpu": "auto"}


# ── replication over the vendored sets ──────────────────────────────────────────────────────────────────────────


def test_a_set_with_no_dataset_is_the_vendored_copy_at_its_commit():
    from src.services.jlens_replication import pin_sets

    [record] = pin_sets(None, [{"name": "multihop"}])
    assert (record.source, record.commit, record.rows) == ("vendored", COMMIT, 93)
    assert record.sha256 == jlens_eval_sets.record("multihop")["sha256"]


def test_replicate_reads_a_vendored_set_from_the_vendored_copy(registry, monkeypatch):
    """MUTATION CONTROL: `set_items` ignoring `source` sends the record to `load_set_items`, which fails it here."""
    from src.api.v1.endpoints import jlens as endpoint
    from src.services import jlens_replication as R
    from src.workers import jlens_progress
    from tests.unit.test_jlens_replication_runs import MULTIHOP
    from tests.unit.test_jlens_replication_runs import _jlens as tiny_jlens
    from tests.unit.test_jlens_replication_runs import _loaded as tiny_loaded

    ref = make_artifact(registry, "org/tiny")
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded, slug, use: tiny_jlens())
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    monkeypatch.setattr(W, "load_set_items", MagicMock(side_effect=ValueError("not a dataset")))
    monkeypatch.setattr(jlens_eval_sets, "load_items", lambda name: MULTIHOP)
    sets = [r.to_dict() for r in R.pin_sets(None, [{"name": "multihop"}])]
    task = SimpleNamespace(request=SimpleNamespace(id="t"), update_state=MagicMock())
    result = W.replicate(task, loaded=tiny_loaded(), slug=ref.slug, sets=sets, reference_commit=COMMIT, k_max=4)
    [entry] = result["sets"]
    assert (entry["status"], entry["source"], entry["commit"], entry["rows"]) == ("measured", "vendored", COMMIT, 1)
    assert entry["sha256"] == jlens_eval_sets.record("multihop")["sha256"]


@pytest.mark.asyncio
async def test_the_replication_route_runs_all_six_vendored_with_only_a_slug(async_session, registry):
    from src.workers import jlens_progress

    ref = make_artifact(registry, "org/vend")
    await _model(async_session, "org/vend")
    with patch.object(W.run_replication_task, "delay", return_value=MagicMock(id="t-rep")) as delay, \
            patch.object(jlens_progress, "open_row"):
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post("/api/v1/jlens/replication-runs", json={"slug": ref.slug})
    assert response.status_code == 202, response.text
    kwargs = delay.call_args.kwargs
    assert delay.call_count == 1 and kwargs["reference_commit"] == COMMIT
    assert [(s["name"], s["source"], s["commit"]) for s in kwargs["sets"]] == [
        (n, "vendored", COMMIT) for n in jlens_eval_sets.set_names()]
