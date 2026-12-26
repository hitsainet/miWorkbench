"""050 P3 (3.6, FR-050.11): a new path cannot skip the gate.

Derived from the LIVE router: every route whose handler dispatches one of the BR-104 tasks (or runs an annotation, or,
from 051, builds the miServer handoff) must carry `require_jlens_gate`. The handler is read by AST from its own
function object (`route.endpoint`), so a comment naming a task is not a call, and a route the walk cannot read fails
rather than passing. The guard is proven on a fixture app whose route dispatches `run_intervention_task` without the
dependency (the negative control FR-050.11 names) and must find it.
"""
from __future__ import annotations

import ast
import inspect
import textwrap

import pytest

#: The names whose use makes a handler a BR-104 path. A task is named by its object; the handoff builder (051) joins
#: this set when it exists.
BR104_CALLS = frozenset({
    "run_intervention_task",        # intervention
    "compute_decomposition",        # decomposition
    "sweep_annotations",            # annotation sweep
    "annotate_direction",           # annotation, synchronous
    "publish_jlens_artifact_task",  # export_hf
})


def _names_used(endpoint) -> set[str]:
    source = textwrap.dedent(inspect.getsource(inspect.unwrap(endpoint)))
    tree = ast.parse(source)
    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            used.add(node.attr)
        elif isinstance(node, ast.alias):
            used.add(node.asname or node.name.split(".")[-1])
    return used


def ungated_br104_routes(app) -> tuple[dict, list]:
    """`({(method, path): names}, unreadable)`: BR-104 routes without the gate, and routes whose handler could not be
    read (each is a failure: a walk that reads nothing asserts nothing)."""
    from src.core.approval_gate import _flat_dependencies, iter_routes

    missing, unreadable, found = {}, [], 0
    for path, route in iter_routes(app):
        try:
            names = _names_used(route.endpoint) & BR104_CALLS
        except (OSError, TypeError, SyntaxError) as exc:
            unreadable.append((path, repr(exc)))
            continue
        if not names:
            continue
        found += 1
        gated = any(getattr(d.call, "is_require_jlens_gate", False) for d in _flat_dependencies(route.dependant))
        if not gated:
            for method in sorted(route.methods or ()):
                missing[(method, path)] = sorted(names)
    return missing, unreadable, found


def test_every_live_br104_route_is_gated():
    from src.main import app

    missing, unreadable, found = ungated_br104_routes(app)
    assert missing == {}
    assert [u for u in unreadable if "/jlens" in u[0]] == []
    # The five BR-104 routes exist and were all read: a walk that found none would pass any app.
    assert found >= 5


def test_the_guard_finds_a_route_that_dispatches_without_the_gate():
    """The negative control of FR-050.11, permanent: a fixture route dispatching `run_intervention_task`."""
    from fastapi import FastAPI

    fixture = FastAPI()

    @fixture.post("/jlens/sneaky")
    async def sneaky():
        from src.workers.jlens_intervention_tasks import run_intervention_task

        run_intervention_task.delay(model_id="m1")
        return {}

    missing, _, found = ungated_br104_routes(fixture)
    assert found == 1
    assert missing == {("POST", "/jlens/sneaky"): ["run_intervention_task"]}


def test_a_gated_fixture_route_passes():
    from fastapi import FastAPI

    from src.api.v1.endpoints.jlens_gate_deps import require_jlens_gate
    from src.services.jlens_gate import PathClass

    fixture = FastAPI()

    @fixture.post("/jlens/fine", dependencies=[require_jlens_gate(PathClass.INTERVENTION)])
    async def fine():
        from src.workers.jlens_intervention_tasks import run_intervention_task

        run_intervention_task.delay(model_id="m1")
        return {}

    missing, _, found = ungated_br104_routes(fixture)
    assert found == 1 and missing == {}


# ── the second guard (3.6b): every live J-lens answer model carries `gate`, or is named here with its reason ─────────

_P = "/api/v1/jlens"
#: `(method, full path) -> reason`. FR-050.11 names the gate's own inputs; every other entry says where the gate the
#: answer would carry is stamped instead, or why the answer reads no lens. An entry must name a live route
#: (`test_every_exemption_names_a_live_route`), so a removed route cannot leave a stale pass behind.
GATE_FIELD_EXEMPT = {
    # The gate's own inputs (FR-050.11's list).
    ("POST", f"{_P}/fit"): "gate input: fit makes the lens the gate is about",
    ("POST", f"{_P}/acquire"): "gate input: acquire brings a lens in",
    ("POST", f"{_P}/acquire/preview"): "gate input: a preview of an acquire",
    ("POST", f"{_P}/artifacts/{{slug}}/validate"): "gate input: validate",
    ("POST", f"{_P}/artifacts/revalidate"): "gate input: revalidate",
    ("POST", f"{_P}/band-report"): "gate input: the band report the gate cites",
    ("GET", f"{_P}/artifacts/{{slug}}/band-report"): "gate input: the band report the gate cites",
    ("POST", f"{_P}/gate"): "gate input: records the gate itself",
    ("POST", f"{_P}/artifacts/{{lens_id}}/make-default"): "slot change: renames lens directories; each lens keeps "
                                                           "its own gate.json, which list_jlens_artifacts reports",
    # 052: the overlap check is a gate input (it decides whether a replication or pass@k run may count an evaluation
    # set), and the miDataworks set relays describe a dataset, not a lens.
    ("POST", f"{_P}/overlap-checks"): "gate input: the overlap check a replication run acknowledges (052)",
    ("GET", f"{_P}/artifacts/{{slug}}/overlap-checks"): "gate input: a lens's stored overlap checks (052)",
    ("GET", f"{_P}/midataworks/sets"): "no lens: miDataworks J-Lens sets, relayed (052)",
    ("GET", f"{_P}/midataworks/sets/{{version_id}}"): "no lens: one miDataworks J-Lens set, relayed (052)",
    ("POST", f"{_P}/gate-requests"): "gate input: an agent's gate record, waiting for the operator (050 4.5)",
    ("POST", f"{_P}/identity-records"): "gate input: records an acquired lens's weights identity, which a gate "
                                        "record needs (gap G-M, 2026-12-19)",
    ("GET", f"{_P}/reports/replication"): "gate input: replication",
    ("POST", f"{_P}/replication-runs"): "gate input: measures the replication a GO record cites (050 P5)",
    ("GET", f"{_P}/artifacts/{{slug}}/replication-reports"): "gate input: the replication reports a GO record cites",
    ("POST", f"{_P}/pass-at-k"): "gate input: measures the pass@k the SEMANTIC acceptance gate reads (ENH-016 B3)",
    ("GET", f"{_P}/artifacts/{{slug}}/pass-at-k"): "gate input: the pass@k report and acceptance the gate reads (ENH-016 B3)",
    ("GET", f"{_P}/cost-estimate"): "gate input: cost estimate",
    ("GET", f"{_P}/fit-measurements"): "fit records: measured time and peaks of finished fits, reads no lens (053)",
    ("GET", f"{_P}/fit-groups/{{task_id}}"): "fit task state: a grouped fit's parent and groups' progress, reads no lens (053 D-053-A)",
    ("POST", f"{_P}/artifacts/{{slug}}/consumer-checks"): "gate input: writes two validation classes the verdict reads (053)",
    ("POST", f"{_P}/documents/validate"): "gate input: validates a document, reads no lens",
    ("POST", f"{_P}/documents/validate-v2"): "gate input: validates a v2 artifact document, reads no lens (train 3)",
    # The override of a blocked gate (050 P4): the grant answer carries `gate`; these two manage the records.
    ("POST", f"{_P}/overrides/{{approval_id}}/revoke"): "override record: ends a grant, runs nothing",
    ("GET", f"{_P}/overrides"): "override records: each carries its lens and use, runs nothing",
    # Reads no lens.
    ("POST", f"{_P}/tasks/{{task_id}}/cancel"): "a control: cancels a task, reads no lens",
    ("POST", f"{_P}/artifacts/{{slug}}/restore-superseded"): "file management: moves a superseded lens back, runs none",
    # ENH-016 055.
    ("POST", f"{_P}/price-check"): "gate input: prices a decomposition or template-lens build, starts nothing",
    ("POST", f"{_P}/corpus-bands"): "tokenizers only (055 FR-1): measures a character band, reads no lens",
    ("GET", f"{_P}/corpus-bands"): "stored character bands (055 FR-1), reads no lens",
    ("GET", f"{_P}/steering-comparisons"): "records: each comparison record carries its own gate (055 FR-4)",
    ("GET", f"{_P}/steering-comparisons/proposals"): "a listing of stored annotations; each annotate answer carried "
                                                      "its gate (055 FR-4)",
    ("GET", f"{_P}/parts"): "file management (053): lists a model's layer-group parts, reads no lens",
    ("POST", f"{_P}/parts/merge"): "file management (053): merges parts into STAGING (never served); the merged "
                                   "lens's gate starts at none and must be recorded",
    ("POST", f"{_P}/watchlists"): "a token list: reads no lens",
    # 054: stored records. Each watchlist version carries its lens digest and staleness; a demo carries its lens.
    ("GET", f"{_P}/watchlists"): "054 records: saved watchlists with lens digest and staleness, runs no lens",
    ("GET", f"{_P}/watchlists/{{watchlist_id}}"): "054 records: one watchlist's versions and calibrations, runs no lens",
    ("POST", f"{_P}/watchlists/{{watchlist_id}}/versions"): "054 records: an immutable new version, runs no lens",
    ("POST", f"{_P}/swap-demos"): "054 records: a saved swap recipe, runs no lens",
    ("GET", f"{_P}/swap-demos"): "054 records: each run carries the gate it ran under",
    ("POST", f"{_P}/annotations/import-labels"): "054 records: attaches judge verdicts, runs no lens",
    ("DELETE", f"{_P}/annotations/verdicts"): "054 records (debt B): removes imported verdicts, runs no lens",
    # 054 queue tickets: the accepted answer carries `gate` (asserted by test_jlens_054_wiring / swap-demo tests).
    ("POST", f"{_P}/watchlists/{{watchlist_id}}/calibrate"): "ticket: the calibration's accepted answer carries the gate",
    ("POST", f"{_P}/swap-demos/{{demo_id}}/runs"): "ticket: the run's accepted answer and record carry the gate",
    ("GET", f"{_P}/artifacts/{{slug}}/publications"): "publication records (051 2.3): stored Hub pushes, reads no lens",
    # Queue tickets: the gate dependency refused or admitted the request; the result carries the stamp.
    ("POST", f"{_P}/interventions"): "ticket: the intervention record carries the gate (FR-050.10)",
    ("POST", f"{_P}/publish"): "ticket: the publish result carries the gate (FR-050.10)",
    ("POST", f"{_P}/handoffs"): "ticket (051-B): the handoff document carries the gate (top-level gate, lens_gate)",
    ("GET", f"{_P}/artifacts/{{slug}}/handoffs"): "records (051-B): each stored handoff document carries its gate",
    ("POST", f"{_P}/handoffs/{{handoff_id}}/send-to-miserver"): "relay (acceptance 2026-12-18): the sent document carries the gate; the report names miServer's per-item results",
    ("PATCH", f"{_P}/miserver-profiles/{{profile_id}}"): "relay (demo gap G1): renames a miServer profile; reads and runs no lens",
    ("GET", f"{_P}/interventions/{{record_key}}/prompts"): "record (demo gap G2): a run's kept prompts; the run's record carries its gate",
    ("DELETE", f"{_P}/interventions/{{record_key}}/prompts"): "record (demo gap G3): deletes a run's kept prompts; reads and runs no lens",
    ("POST", f"{_P}/miserver-profiles/{{profile_id}}/scope"): "relay (miServer v1.51): sets where miServer serves an imported profile; reads and runs no lens",
    ("POST", f"{_P}/handoffs/{{handoff_id}}/hub-documents"): "record (Hub profiles 2026-12-18): the published documents carry the gate; the answer names files and digests",
    ("GET", f"{_P}/handoffs/{{handoff_id}}/hub-documents"): "records (Hub profiles 2026-12-18): each publication names files and digests of documents that carry the gate",
    ("GET", f"{_P}/handoffs/{{handoff_id}}/document"): "raw bytes (miForge 027): the stored handoff document itself, which carries the gate",
    ("GET", f"{_P}/handoffs/{{handoff_id}}/lens"): "raw bytes (miForge 027): the lens file the gated handoff document names",
    ("POST", f"{_P}/decompose"): "ticket: the decomposition poll carries the gate (DecomposeResult.gate)",
    ("POST", f"{_P}/annotation-sweeps"): "ticket: the sweep result carries the gate (FR-050.10)",
    ("GET", f"{_P}/artifacts/{{slug}}/interventions"): "records: each filed record carries its own gate",
    ("GET", f"{_P}/interventions/{{record_key}}"): "record (gap G-J): one filed record whole; it carries its own gate",
    # Rung-0 polls: the stamp is on the accepted answer (FR-050.12, task 3.7).
    ("GET", f"{_P}/readout/{{task_id}}"): "rung-0 poll: the readout's accepted answer carries the gate",
    ("GET", f"{_P}/probe/{{task_id}}"): "rung-0 poll: the probe's accepted answer carries the gate",
    ("GET", f"{_P}/template-lens/{{task_id}}"): "rung-0 poll: the template lens's accepted answer carries the gate",
    # Untyped or contract-bound answers.
    ("POST", f"{_P}/attention-readout"): "untyped answer (Dict); its stamp is asserted by test_jlens_rung0_stamps",
    ("GET", f"{_P}/annotations"): "a listing of stored labels; the gate each ran under is on the annotate answer",
    ("POST", f"{_P}/token-check"): "debt D-050-3: answers a JSON list; a stamp needs a contract change",
    ("GET", f"{_P}/artifacts/{{slug}}/document"): "debt D-050-3: answers the J-space document itself",
    # Review of the Part C MCP gaps (2026-12-13): the branch added three routes this guard refused.
    ("GET", f"{_P}/artifacts/{{slug}}/document-v2"): "debt D-050-3: answers the J-space document itself (v1 or v2)",
    ("POST", f"{_P}/lens-comparisons"): "file comparison (Part C gap 5): reads two lens files on the CPU, serves no "
                                         "reading; each lens keeps its own gate",
    ("GET", f"{_P}/lens-comparisons/{{task_id}}"): "file comparison (Part C gap 5): matrix figures of two lens files, "
                                                   "no reading through either lens",
    # 056 (J-Lens WSP): training material for miForge and its return, none of which serves a reading through a lens.
    ("POST", f"{_P}/artifacts/{{slug}}/wsp-bundles"): "056 ticket: packs a lens's tensors for miForge; serves no reading",
    ("GET", f"{_P}/artifacts/{{slug}}/wsp-bundles"): "056 records: a lens's bundle rows; reads and runs no lens",
    ("POST", f"{_P}/wsp-bundles/{{bundle_id}}/heldout-capture"): "056 ticket: captures held-out residuals into a "
                                                                    "bundle; serves no reading",
    ("POST", f"{_P}/wsp-bundles/{{bundle_id}}/refit-baseline"): "056 ticket: 053's fit into the bundle directory, a "
                                                                   "baseline for miForge's scoring; serves no reading",
    ("POST", f"{_P}/wsp/candidates/import"): "056 ticket: imports a repaired lens; the partial path records its gate "
                                             "(gate.json, decided_in wsp_partial_regate), the full path records none",
}


def _answer_models(annotation) -> list:
    """The pydantic models an answer annotation resolves to, through Optional, Union and List. `[]` when untyped."""
    import typing

    from pydantic import BaseModel

    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    found = []
    for arg in typing.get_args(annotation):
        if arg is type(None):
            continue
        if typing.get_origin(annotation) in (dict, typing.Dict):
            return []  # a mapping answer is untyped for this guard, whatever its values are
        found.extend(_answer_models(arg))
    return found


def answers_without_gate(app, exempt) -> tuple[dict, int]:
    """`({(method, path): why}, read)`: live J-lens routes whose answer model lacks `gate` and are not exempt."""
    from src.core.approval_gate import iter_routes

    missing, read = {}, 0
    for path, route in iter_routes(app):
        if "/jlens" not in path:
            continue
        for method in sorted(route.methods or ()):
            read += 1
            if (method, path) in exempt:
                continue
            models = _answer_models(route.response_model)
            if not models:
                missing[(method, path)] = "untyped answer"
            elif not all("gate" in m.model_fields for m in models):
                missing[(method, path)] = "answer model lacks gate: " + ", ".join(m.__name__ for m in models)
    return missing, read


def test_every_live_jlens_answer_carries_gate_or_is_named():
    from src.main import app

    missing, read = answers_without_gate(app, GATE_FIELD_EXEMPT)
    assert missing == {}
    assert read >= 30  # the walk read the J-lens router; one that read nothing would pass any app


def test_every_exemption_names_a_live_route():
    from src.core.approval_gate import iter_routes
    from src.main import app

    live = {(m, p) for p, r in iter_routes(app) if "/jlens" in p for m in (r.methods or ())}
    assert set(GATE_FIELD_EXEMPT) - live == set()


def test_the_field_guard_finds_an_answer_without_gate():
    from fastapi import FastAPI
    from pydantic import BaseModel

    class Bare(BaseModel):
        task_id: str

    class Stamped(BaseModel):
        task_id: str
        gate: dict | None = None

    fixture = FastAPI()

    @fixture.get("/jlens/bare", response_model=Bare)
    async def bare():
        return Bare(task_id="t")

    @fixture.get("/jlens/stamped", response_model=list[Stamped])
    async def stamped():
        return []

    missing, read = answers_without_gate(fixture, {})
    assert read == 2
    assert missing == {("GET", "/jlens/bare"): "answer model lacks gate: Bare"}


def test_the_decomposition_poll_carries_the_workers_gate(monkeypatch):
    """The worker stamps `gate` on its result (FR-050.10); the poll answers it. Before 3.6b the poll's response model
    had no `gate` field, so every stamp was filtered out of the answer."""
    import asyncio

    import httpx
    from celery.result import AsyncResult

    block = {"applies": True, "state": "open", "decision": "go", "lens_sha256": "ab" * 32}
    payload = {"decompositions": [{"layer": 3}], "mode": "pursuit", "lens_type": "JACOBIAN", "gate": block}
    for name, value in (("state", "SUCCESS"), ("info", payload), ("result", payload)):
        monkeypatch.setattr(AsyncResult, name, property(lambda self, v=value: v))

    from src.main import app

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            return await client.get("/api/v1/jlens/decompose/t1")

    response = asyncio.run(go())
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert body["status"] == "SUCCESS" and body["gate"] == block, body
