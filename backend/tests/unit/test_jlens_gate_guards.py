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
    ("POST", f"{_P}/gate-requests"): "gate input: an agent's gate record, waiting for the operator (050 4.5)",
    ("GET", f"{_P}/reports/replication"): "gate input: replication",
    ("POST", f"{_P}/replication-runs"): "gate input: measures the replication a GO record cites (050 P5)",
    ("GET", f"{_P}/artifacts/{{slug}}/replication-reports"): "gate input: the replication reports a GO record cites",
    ("GET", f"{_P}/cost-estimate"): "gate input: cost estimate",
    ("POST", f"{_P}/documents/validate"): "gate input: validates a document, reads no lens",
    # The override of a blocked gate (050 P4): the grant answer carries `gate`; these two manage the records.
    ("POST", f"{_P}/overrides/{{approval_id}}/revoke"): "override record: ends a grant, runs nothing",
    ("GET", f"{_P}/overrides"): "override records: each carries its lens and use, runs nothing",
    # Reads no lens.
    ("POST", f"{_P}/tasks/{{task_id}}/cancel"): "a control: cancels a task, reads no lens",
    ("POST", f"{_P}/artifacts/{{slug}}/restore-superseded"): "file management: moves a superseded lens back, runs none",
    ("GET", f"{_P}/parts"): "file management (053): lists a model's layer-group parts, reads no lens",
    ("POST", f"{_P}/parts/merge"): "file management (053): merges parts into STAGING (never served); the merged "
                                   "lens's gate starts at none and must be recorded",
    ("POST", f"{_P}/watchlists"): "a token list: reads no lens",
    ("GET", f"{_P}/artifacts/{{slug}}/publications"): "publication records (051 2.3): stored Hub pushes, reads no lens",
    # Queue tickets: the gate dependency refused or admitted the request; the result carries the stamp.
    ("POST", f"{_P}/interventions"): "ticket: the intervention record carries the gate (FR-050.10)",
    ("POST", f"{_P}/publish"): "ticket: the publish result carries the gate (FR-050.10)",
    ("POST", f"{_P}/decompose"): "ticket: the decomposition poll carries the gate (DecomposeResult.gate)",
    ("POST", f"{_P}/annotation-sweeps"): "ticket: the sweep result carries the gate (FR-050.10)",
    ("GET", f"{_P}/artifacts/{{slug}}/interventions"): "records: each filed record carries its own gate",
    # Rung-0 polls: the stamp is on the accepted answer (FR-050.12, task 3.7).
    ("GET", f"{_P}/readout/{{task_id}}"): "rung-0 poll: the readout's accepted answer carries the gate",
    ("GET", f"{_P}/probe/{{task_id}}"): "rung-0 poll: the probe's accepted answer carries the gate",
    ("GET", f"{_P}/template-lens/{{task_id}}"): "rung-0 poll: the template lens's accepted answer carries the gate",
    # Untyped or contract-bound answers.
    ("POST", f"{_P}/attention-readout"): "untyped answer (Dict); its stamp is asserted by test_jlens_rung0_stamps",
    ("GET", f"{_P}/annotations"): "a listing of stored labels; the gate each ran under is on the annotate answer",
    ("POST", f"{_P}/token-check"): "debt D-050-3: answers a JSON list; a stamp needs a contract change",
    ("GET", f"{_P}/artifacts/{{slug}}/document"): "debt D-050-3: answers the J-space document itself",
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
