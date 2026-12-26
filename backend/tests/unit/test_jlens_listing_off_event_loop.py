"""Backend restart 2026-12-25 19:44Z: `GET /api/v1/jlens/artifacts` hashed every lens file ON THE EVENT LOOP.

The listing's `intervention_records` count called `intervention_results`, which sha256'd the whole lens file (~1 GB
per 8B lens, ~8 GB for the registry) inline in an `async def` handler. The MCP `list_jlens_artifacts` call ran 55 s,
the liveness probe failed four times and the kubelet SIGTERMed the backend (exit 143), taking a running sweep with it.

Pinned here:
* a lens with no intervention records is never hashed (nothing to filter);
* the listing, the interventions route and the handoffs route digest lens files in a worker thread, never on the
  loop. A digest is recorded with whether an event loop runs in its thread; each route must record digests, all off it.
"""
from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import registry  # noqa: F401 (fixture)


def _on_loop() -> bool:
    try:
        asyncio.get_running_loop()
        return True
    except RuntimeError:
        return False


@pytest.fixture
def digests(monkeypatch):
    """Every lens digest, as (path name, ran on an event loop)."""
    from src.services import jlens_identity
    from src.services.jlens_artifact_service import JLensArtifactService

    seen = []
    real = JLensArtifactService._lens_digest

    def spy(path):
        seen.append((path.name, _on_loop()))
        return real(path)

    monkeypatch.setattr(JLensArtifactService, "_lens_digest", staticmethod(spy))
    real_file = jlens_identity.file_digest

    def spy_file(path, *a, **k):
        seen.append((path.name, _on_loop()))
        return real_file(path, *a, **k)

    monkeypatch.setattr(jlens_identity, "file_digest", spy_file)
    return seen


def _with_record(ref):
    from src.services.jlens_artifact_service import JLensArtifactService, INTERVENTION_FILE

    sha = JLensArtifactService._lens_digest(ref.lens_path)
    (ref.directory / INTERVENTION_FILE).write_text(json.dumps([{"lens_sha256": sha, "concept": "x"}]))


async def _get(path):
    from src.main import app

    transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as client:
        return await client.get(path)


def test_a_lens_without_records_is_not_hashed(registry, digests):
    from src.services.jlens_artifact_service import JLensArtifactService

    ref = make_artifact(registry, "org/none")
    assert JLensArtifactService(registry).intervention_results(ref) == []
    assert digests == []


@pytest.mark.asyncio
async def test_the_listing_hashes_off_the_event_loop(async_session, registry, digests):
    _with_record(make_artifact(registry, "org/a"))
    digests.clear()
    response = await _get("/api/v1/jlens/artifacts")
    assert response.status_code == 200, response.text
    [row] = response.json()
    assert row["intervention_records"] == 1
    assert digests, "the listing digested nothing: the record count was not checked against the lens"
    assert not [d for d in digests if d[1]], f"lens hashed on the event loop: {digests}"


@pytest.mark.asyncio
async def test_the_interventions_route_hashes_off_the_event_loop(async_session, registry, digests):
    ref = make_artifact(registry, "org/b")
    _with_record(ref)
    digests.clear()
    response = await _get(f"/api/v1/jlens/artifacts/{ref.slug}/interventions")
    assert response.status_code == 200, response.text
    assert response.json()["total"] == 1
    assert len(digests) == 2, digests
    assert not [d for d in digests if d[1]], f"lens hashed on the event loop: {digests}"


@pytest.mark.asyncio
async def test_the_handoffs_route_hashes_off_the_event_loop(async_session, registry, digests):
    ref = make_artifact(registry, "org/c")
    _with_record(ref)
    digests.clear()
    response = await _get(f"/api/v1/jlens/artifacts/{ref.slug}/handoffs")
    assert response.status_code == 200, response.text
    assert digests, "the handoffs route digested nothing"
    assert not [d for d in digests if d[1]], f"lens hashed on the event loop: {digests}"


@pytest.mark.asyncio
async def test_the_handoff_export_prechecks_hash_off_the_event_loop(async_session, registry, digests):
    """POST /handoffs refuses what is knowable before queuing: publication (a lens digest) and the profile records
    (another). Both ran inline in the async handler."""
    from tests.support.jlens_gate_fixtures import record_gate
    from tests.unit.test_jlens_gate_record import _model
    from tests.unit.test_jlens_handoff_builder import record
    from tests.unit.test_jlens_handoff_routes import _post, _publish, _records
    from src.services import jlens_handoff_builder as hb

    ref = make_artifact(registry, "org/d")
    model_id = await _model(async_session, "org/d")
    record_gate(ref, "go", model_id=model_id)
    _publish(ref)
    good = record()
    _records(ref, good)
    key = hb.record_key(good)
    digests.clear()
    response, delay, _ = await _post({"model_id": model_id, "profile_record_keys": [key],
                                      "positions_scope": {key: "prompt"}})
    assert response.status_code == 202, response.text
    assert delay.call_count == 1
    assert len(digests) >= 2, digests
    assert not [d for d in digests if d[1]], f"lens hashed on the event loop: {digests}"


# ── the audit of 2026-12-25: every async handler under src/api ─────────────────────────────────────────────────────

#: Calls that read a whole large file or tree. An `async def` handler must hand them to a worker thread.
_HEAVY = {"shutil.rmtree", "file_digest", "jlens_identity.file_digest", "service._lens_digest", "_lens_digest",
          "service.intervention_results", "service._load_payload", "service.validate", "torch.load",
          "_handoff_and_ref", "_current_handoff", "_handoff_readiness"}


def test_no_async_handler_runs_a_whole_file_read_on_the_loop():
    """Static, over the real tree: a direct call (not inside a nested def/lambda handed to a thread) of a heavy
    function in any `async def` under src/api is red. The scan must see the handlers it guards."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "src" / "api"
    offenders, scanned = [], 0
    for f in sorted(root.rglob("*.py")):
        for fn in ast.walk(ast.parse(f.read_text())):
            if not isinstance(fn, ast.AsyncFunctionDef):
                continue
            scanned += 1
            stack = list(fn.body)
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                if isinstance(n, ast.Call):
                    name = ast.unparse(n.func)
                    if name in ("asyncio.to_thread", "run_in_threadpool"):
                        continue
                    if name in _HEAVY:
                        offenders.append(f"{f.name}:{n.lineno} {fn.name} -> {name}")
                stack.extend(ast.iter_child_nodes(n))
    assert scanned > 500, f"scanned only {scanned} async functions: the walk is not reading src/api"
    assert offenders == [], offenders


def test_the_sync_digest_routes_are_registered_as_threaded():
    """These handlers hash a lens or load one; registered as plain `def`, FastAPI runs them in a worker thread.
    Read from the LIVE app's routes, not the module."""
    import inspect

    from src.main import app

    want = {"validate_artifact", "get_handoff_route", "get_handoff_document_route", "get_handoff_lens_route",
            "list_hub_documents_route", "pass_at_k_report", "send_handoff_route"}
    def routes(items):
        for r in items:
            inner = getattr(r, "original_router", None)
            if inner is not None:
                yield from routes(inner.routes)
            elif getattr(r, "endpoint", None) is not None:
                yield r

    found = {r.endpoint.__name__: r.endpoint for r in routes(app.routes) if r.endpoint.__name__ in want}
    assert set(found) == want, want - set(found)
    assert [n for n, f in found.items() if inspect.iscoroutinefunction(f)] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("suffix", ["", "/hub-documents"])  # get_handoff_route; _handoff_and_ref
async def test_a_handoff_read_hashes_only_the_lens_that_holds_it(async_session, registry, digests, suffix):
    from src.services import jlens_handoff_builder as hb

    holder = make_artifact(registry, "org/zz-holder")  # sorts LAST: a scan that hashes every lens meets the others first
    make_artifact(registry, "org/aa-other")
    handoff_id = "ho_" + "1" * 16
    assert hb.HANDOFF_ID_RE.match(handoff_id)
    (holder.directory / hb.HANDOFF_DIR).mkdir()
    (holder.directory / hb.HANDOFF_DIR / f"{handoff_id}.json").write_text("{}")
    digests.clear()
    await _get(f"/api/v1/jlens/handoffs/{handoff_id}{suffix}")
    assert [d[0] for d in digests] == [holder.lens_path.name], digests
    assert all(not on for _, on in digests)
    assert len(digests) == 1


@pytest.mark.asyncio
async def test_the_listing_hashes_an_unchanged_lens_once_and_a_replaced_one_again(async_session, registry, monkeypatch):
    """Operator decision 2026-12-25 (option b): the listing's record count uses `file_digest`'s cache keyed on
    (path, size, mtime_ns, inode). A second listing reads no lens bytes; a lens REPLACED (os.replace, as every
    writer here does) at the SAME size is hashed again, and its old record stops counting."""
    import hashlib
    import os

    from src.services import jlens_identity

    ref = make_artifact(registry, "org/cache")
    _with_record(ref)
    jlens_identity.clear_digest_cache()
    hashed = []

    class _Counting:
        @staticmethod
        def sha256(*a, **k):
            hashed.append(1)
            return hashlib.sha256(*a, **k)

    from src.services import jlens_artifact_service

    monkeypatch.setattr(jlens_identity, "hashlib", _Counting)
    monkeypatch.setattr(jlens_artifact_service, "hashlib", _Counting)  # the uncached digest counts too

    first = (await _get("/api/v1/jlens/artifacts")).json()
    second = (await _get("/api/v1/jlens/artifacts")).json()
    assert first[0]["intervention_records"] == second[0]["intervention_records"] == 1
    assert len(hashed) == 1, f"an unchanged lens was hashed {len(hashed)} times over two listings"

    data = ref.lens_path.read_bytes()
    tmp = ref.lens_path.with_name("replacement.tmp")
    tmp.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:])          # same size, other bytes
    os.replace(tmp, ref.lens_path)
    third = (await _get("/api/v1/jlens/artifacts")).json()
    assert len(hashed) == 2, "a replaced lens was not hashed again"
    assert third[0]["intervention_records"] == 0, "a record of the old bytes still counts"
