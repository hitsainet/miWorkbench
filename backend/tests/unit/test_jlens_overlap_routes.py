"""052 FR-052.6, .9 to .11 and .15 (FTASKS 2.5, 3.1, 3.3, 3.4): the overlap check, its routes, its tools, and the
fitting-row hashes every fit writes.

* `jlens_overlap.check`: rows match after NFKC, casefold and whitespace collapse; an overlap, or a fitting corpus that
  cannot be checked, raises `JLensEvalOverlap` unless acknowledged with a reason, which the report records (M8, M9).
* The hash file holds hashes only, never text; a continued part's earlier rows are kept (M15).
* `POST /jlens/replication-runs` refuses `jlens_eval_overlap` BEFORE queuing; acknowledged, it queues once and the
  stored report records who and why (M10).
* `POST /jlens/overlap-checks` reports a block (it gates nothing) and stores the report; the list route serves it.
* `GET /jlens/midataworks/sets` without miDataworks: 503 `midataworks_not_connected` (standalone, FR-052.12).
* The four tools are on the deployed server and send the routes' payloads, once each.
* The fit worker calls `_write_fit_hashes` with the fitted prompts on both publish paths (AST, call and arguments).
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.services import jlens_overlap as O
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)

RUNS = "/api/v1/jlens/replication-runs"
CHECKS = "/api/v1/jlens/overlap-checks"


def _first_prompt(name="multihop") -> str:
    from src.services import jlens_eval_sets

    return jlens_eval_sets.load_items(name)[0]["prompt"]


# ── the pure check ──────────────────────────────────────────────────────────────────────────────────────────────


def test_rows_match_after_normalisation_and_hashes_carry_no_text(tmp_path):
    assert O.normalise("  Ｆａｃｔ:\tThe  CAPITAL\nof France ") == "fact: the capital of france"
    path = O.write_fit_hashes(tmp_path, ["The capital of France", "secret prompt text"])
    body = json.loads(path.read_text())
    assert "secret" not in path.read_text() and body["rows"] == 2
    fit = O.fit_hashes(tmp_path)
    assert fit.state == "stored"
    report = O.check(slug="s", lens_sha256=None, fit=fit, acknowledge={"reason": "known", "by": "op"},
                     sets=[O.EvalRows("multihop", "vendored", ["x", "the  capital of FRANCE", "y"])])
    assert report["sets"][0]["overlap"] == 1 and report["sets"][0]["sample_row_ids"] == [1]


def test_an_overlap_refuses_unless_acknowledged_with_a_reason(tmp_path):
    O.write_fit_hashes(tmp_path, ["row a"])
    fit = O.fit_hashes(tmp_path)
    sets = [O.EvalRows("typo", "vendored", ["row a", "row b"])]
    with pytest.raises(O.JLensEvalOverlap) as raised:
        O.check(slug="s", lens_sha256=None, fit=fit, sets=sets)
    assert raised.value.to_refusal().code == "jlens_eval_overlap"
    with pytest.raises(O.JLensEvalOverlap):
        O.check(slug="s", lens_sha256=None, fit=fit, sets=sets, acknowledge={"reason": "  ", "by": "op"})
    report = O.check(slug="s", lens_sha256=None, fit=fit, sets=sets, acknowledge={"reason": "why", "by": "op"})
    assert report["blocked"] is True and report["acknowledged"]["reason"] == "why"
    clean = O.check(slug="s", lens_sha256=None, fit=fit, sets=[O.EvalRows("typo", "vendored", ["row b"])])
    assert clean["blocked"] is False and clean["acknowledged"] is None


def test_a_lens_with_no_hashes_is_not_checked_and_refuses(tmp_path):
    fit = O.fit_hashes(tmp_path, corpus_name="inline")
    assert fit.state == "not_checked"
    with pytest.raises(O.JLensEvalOverlap):
        O.check(slug="s", lens_sha256=None, fit=fit, sets=[O.EvalRows("typo", "vendored", ["anything"])])


def test_a_continued_part_keeps_its_earlier_rows(tmp_path):
    O.write_fit_hashes(tmp_path, ["new row"], previous=O.row_hashes(["old row"]))
    assert set(O.read_hash_file(tmp_path)) == set(O.row_hashes(["old row", "new row"]))


def test_the_fit_worker_writes_the_hashes_of_the_fitted_prompts_on_both_paths():
    """M15's wiring: `_fit_and_publish` calls `_write_fit_hashes(ref.directory, prompts, ...)` on the part path and
    the publish path. Deleting either call leaves a lens whose overlap check reads `not_checked` forever."""
    source = Path(__file__).resolve().parents[2] / "src" / "workers" / "jlens_fit_tasks.py"
    tree = ast.parse(source.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_fit_and_publish")
    calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "_write_fit_hashes"]
    assert len(calls) == 2
    for call in calls:
        assert ast.unparse(call.args[0]) == "ref.directory" and ast.unparse(call.args[1]) == "prompts"
    # and the helper reaches the writer
    helper = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_write_fit_hashes")
    assert any(isinstance(n, ast.Call) and ast.unparse(n.func) == "jlens_overlap.write_fit_hashes"
               for n in ast.walk(helper))


# ── the routes ─────────────────────────────────────────────────────────────────────────────────────────────────


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _run(body):
    from src.workers import jlens_progress
    from src.workers import jlens_replication_tasks as W

    with patch.object(W.run_replication_task, "delay", return_value=MagicMock(id="t-rep")) as delay, \
            patch.object(jlens_progress, "open_row"):
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post(RUNS, json=body)
    return response, delay


@pytest.mark.asyncio
async def test_a_replication_run_on_overlapping_rows_is_refused_before_queuing(async_session, registry):
    ref = make_artifact(registry, "org/ovl", fit_rows=[_first_prompt()])
    await _model(async_session, "org/ovl")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop"}]})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_eval_overlap"
    assert detail["sets"][0]["overlap"] == 1 and detail["sets"][0]["sample_row_ids"] == [0]
    assert delay.call_count == 0
    assert O.list_reports(ref.directory) == []  # a refusal stores nothing


@pytest.mark.asyncio
async def test_a_lens_fitted_before_052_is_refused_not_checked(async_session, registry):
    ref = make_artifact(registry, "org/old", fit_rows=None)
    await _model(async_session, "org/old")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "typo"}]})
    assert response.status_code == 409 and response.json()["detail"]["fit_hashes"] == "not_checked"
    assert delay.call_count == 0


@pytest.mark.asyncio
async def test_an_acknowledged_overlap_queues_once_and_the_report_records_it(async_session, registry):
    ref = make_artifact(registry, "org/ack", fit_rows=[_first_prompt()])
    await _model(async_session, "org/ack")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop"}], "acknowledge_overlap": True,
                                  "overlap_reason": "measuring memorisation on purpose"})
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    (report,) = O.list_reports(ref.directory)
    assert report["acknowledged"]["reason"] == "measuring memorisation on purpose"
    assert delay.call_args.kwargs["overlap_check_id"] == report["id"]


@pytest.mark.asyncio
async def test_acknowledging_without_a_reason_is_a_422(async_session, registry):
    ref = make_artifact(registry, "org/noreason")
    await _model(async_session, "org/noreason")
    response, delay = await _run({"slug": ref.slug, "acknowledge_overlap": True})
    assert response.status_code == 422 and delay.call_count == 0


@pytest.mark.asyncio
async def test_the_check_alone_reports_a_block_stores_it_and_lists_it(registry):
    ref = make_artifact(registry, "org/check", fit_rows=[_first_prompt("typo")])
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        checked = await client.post(CHECKS, json={"slug": ref.slug, "sets": [{"name": "typo"}, {"name": "poetry"}]})
        listed = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/overlap-checks")
    assert checked.status_code == 200, checked.text
    body = checked.json()
    assert body["blocked"] is True and body["fit_hashes"] == "stored"
    assert {s["name"]: s["overlap"] for s in body["sets"]} == {"typo": 1, "poetry": 0}
    assert [r["id"] for r in listed.json()["reports"]] == [body["id"]]


@pytest.mark.asyncio
async def test_without_midataworks_the_set_reads_are_refused_not_connected(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "midataworks_api_url", None)
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        listed = await client.get("/api/v1/jlens/midataworks/sets", params={"set_kind": "fit_corpus"})
        one = await client.get("/api/v1/jlens/midataworks/sets/dv_1")
    for response in (listed, one):
        assert response.status_code == 503, response.text
        assert response.json()["detail"]["code"] == "midataworks_not_connected"


# ── the tools ──────────────────────────────────────────────────────────────────────────────────────────────────

TOOLS = {"run_jlens_overlap_check", "list_jlens_overlap_checks", "list_midataworks_jlens_sets",
         "get_midataworks_jlens_set"}


def test_the_four_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert TOOLS <= deployed_tools(monkeypatch)


def test_the_live_tools_send_the_routes_payloads(monkeypatch):
    from tests.support import result_language_drive as drive

    report = {"id": "ov_20261212T000000Z_deadbeef", "slug": "org--l", "lens_sha256": None, "fit_hashes": "stored",
              "fit_hashes_reason": None, "fit_rows": 1, "normalisation": O.NORMALISATION, "sets": [],
              "midataworks_report": None, "acknowledged": None, "created_at": "2026-12-12T00:00:00+00:00",
              "blocked": False}
    sets = [{"name": "typo", "version_id": "dv_e"}]
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/overlap-checks$", status=200, body=report)
        router.on("GET", r"/api/v1/jlens/artifacts/org--l/overlap-checks$", status=200, body={"reports": [report]})
        router.on("GET", r"/api/v1/jlens/midataworks/sets$", status=200, body={"items": [], "total": 0})
        router.on("GET", r"/api/v1/jlens/midataworks/sets/dv_1$", status=200, body={"version_id": "dv_1"})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "run_jlens_overlap_check", {"slug": "org--l", "sets": sets}),
            drive.call(mcp, "list_jlens_overlap_checks", {"slug": "org--l"}),
            drive.call(mcp, "list_midataworks_jlens_sets", {"model_id": "org/m", "set_kind": "fit_corpus"}),
            drive.call(mcp, "get_midataworks_jlens_set", {"version_id": "dv_1"}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    [posted] = router.calls("POST", r"/jlens/")
    assert posted.url.path == "/api/v1/jlens/overlap-checks"
    assert router.body(posted) == {"slug": "org--l", "sets": sets}
    reads = router.calls("GET", r"/jlens/")
    assert [(r.url.path, dict(r.url.params)) for r in reads] == [
        ("/api/v1/jlens/artifacts/org--l/overlap-checks", {}),
        ("/api/v1/jlens/midataworks/sets", {"model_id": "org/m", "set_kind": "fit_corpus", "page": "1",
                                            "limit": "50"}),
        ("/api/v1/jlens/midataworks/sets/dv_1", {}),
    ]


# ── 052 debt: the overlap refusal runs BEFORE the approval gate ────────────────────────────────────────────────


async def _agent_post(body, headers):
    from src.workers import jlens_progress
    from src.workers import jlens_replication_tasks as W

    with patch.object(W.run_replication_task, "delay", return_value=MagicMock(id="t-rep")) as delay, \
            patch.object(jlens_progress, "open_row"):
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            response = await client.post(RUNS, json=body, headers=headers)
    return response, delay


async def _approval_rows():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest))).scalars().all()


@pytest.mark.asyncio
async def test_an_overlap_refusal_neither_files_nor_spends_an_approval(async_session, registry):
    """An agent's first call on overlapping rows is refused without filing an approval; an approved re-call whose lens
    has since come to overlap is refused and its approval stays `approved`, usable once acknowledged."""
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    agent = {"X-MiStudio-Agent": "claude-desktop"}
    ref = make_artifact(registry, "org/ovl-agent", fit_rows=[_first_prompt()])
    await _model(async_session, "org/ovl-agent")
    body = {"slug": ref.slug, "sets": [{"name": "multihop"}]}
    response, delay = await _agent_post(body, agent)
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_eval_overlap", response.text
    assert await _approval_rows() == [] and delay.call_count == 0

    clean = make_artifact(registry, "org/ovl-later", fit_rows=["a row no set holds"])
    await _model(async_session, "org/ovl-later")
    body = {"slug": clean.slug, "sets": [{"name": "multihop"}]}
    filed, _ = await _agent_post(body, agent)
    rid = filed.json()["approval_request_id"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
    O.write_fit_hashes(clean.directory, [_first_prompt()])  # the lens now overlaps
    response, delay = await _agent_post(body, {**agent, APPROVAL_REQUEST_HEADER: rid})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_eval_overlap", response.text
    assert delay.call_count == 0
    (row,) = await _approval_rows()
    assert row.status == "approved"


@pytest.mark.asyncio
async def test_an_unreadable_set_is_named_in_the_answer_not_only_logged(registry, monkeypatch):
    """Debt 2026-12-15: a set whose rows cannot be read is left out of the check (d9b4328bd: no 500), and the answer
    NAMES it in `omitted_sets` with the reason, stored and listed with the report. It is never counted as clean."""
    from src.services import jlens_overlap_run

    real = jlens_overlap_run.eval_rows

    def eval_rows(record):
        name = record.get("name") if isinstance(record, dict) else getattr(record, "name", None)
        if name == "poetry":
            raise ValueError("the set's rows could not be read: download incomplete")
        return real(record)

    monkeypatch.setattr(jlens_overlap_run, "eval_rows", eval_rows)
    ref = make_artifact(registry, "org/omitted", fit_rows=[_first_prompt("typo")])
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        checked = await client.post(CHECKS, json={"slug": ref.slug, "sets": [{"name": "typo"}, {"name": "poetry"}]})
        listed = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/overlap-checks")
    assert checked.status_code == 200, checked.text
    body = checked.json()
    assert [s["name"] for s in body["sets"]] == ["typo"]
    assert body["blocked"] is True  # debt 8: incomplete is blocked, never clean
    (omitted,) = body["omitted_sets"]
    assert omitted["name"] == "poetry" and "download incomplete" in omitted["reason"]
    assert listed.json()["reports"][0]["omitted_sets"] == body["omitted_sets"]


def test_an_unreadable_set_blocks_the_check_until_acknowledged(tmp_path):
    """Debt 8 (2026-12-19): fail closed. A set that could not be read was not checked, so the check is INCOMPLETE and
    refuses exactly as an unchecked fitting corpus does; an acknowledgement with a reason lets it run, recorded.
    Control: drop `or bool(report["omitted_sets"])` from `jlens_overlap.check` -> red."""
    O.write_fit_hashes(tmp_path, ["row a"])
    fit = O.fit_hashes(tmp_path)
    clean_sets = [O.EvalRows("typo", "vendored", ["row b"])]
    omitted = [{"name": "poetry", "source": "midataworks", "reason": "download incomplete"}]
    with pytest.raises(O.JLensEvalOverlap) as raised:
        O.check(slug="s", lens_sha256=None, fit=fit, sets=clean_sets, omitted=omitted)
    refusal = raised.value.to_refusal()
    assert refusal.code == "jlens_eval_overlap" and "poetry" in str(raised.value) and "NOT checked" in str(raised.value)
    report = O.check(slug="s", lens_sha256=None, fit=fit, sets=clean_sets, omitted=omitted,
                     acknowledge={"reason": "poetry re-downloads tomorrow", "by": "op"})
    assert report["blocked"] is True and report["acknowledged"]["reason"] == "poetry re-downloads tomorrow"
    assert O.check(slug="s", lens_sha256=None, fit=fit, sets=clean_sets)["blocked"] is False


@pytest.mark.asyncio
async def test_a_replication_run_with_an_unreadable_set_is_refused_before_queuing(async_session, registry,
                                                                                   monkeypatch):
    """Debt 8: the run route refuses (409, nothing queued) when a set cannot be read, instead of running on the rest."""
    from src.services import jlens_overlap_run

    real = jlens_overlap_run.eval_rows

    def eval_rows(record):
        name = record.get("name") if isinstance(record, dict) else getattr(record, "name", None)
        if name == "poetry":
            raise ValueError("the set's rows could not be read: download incomplete")
        return real(record)

    monkeypatch.setattr(jlens_overlap_run, "eval_rows", eval_rows)
    ref = make_artifact(registry, "org/unread", fit_rows=[_first_prompt("typo")])
    await _model(async_session, "org/unread")
    response, delay = await _run({"slug": ref.slug, "sets": [{"name": "multihop"}, {"name": "poetry"}]})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "jlens_eval_overlap" and [o["name"] for o in detail["omitted_sets"]] == ["poetry"]
    assert delay.call_count == 0


def test_a_report_stored_before_the_field_reads_no_omitted_sets():
    from src.schemas.jlens_answers import OverlapReport

    old = {"id": "ov_x", "slug": "s", "lens_sha256": None, "fit_hashes": "stored", "fit_hashes_reason": None,
           "fit_rows": 1, "normalisation": "n", "sets": [], "midataworks_report": None, "acknowledged": None,
           "blocked": False, "created_at": "t"}
    assert OverlapReport(**old).omitted_sets == []
