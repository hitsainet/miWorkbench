"""Finding a WSP experiment without downloading every one (MCP gap, 2026-12-18): 135 full experiments on one probe
were 795 KB, and the only way to find the experiment of a miForge run was to read them all.

`GET /wsp/experiments` (whole experiments) and `GET /wsp/experiments/rows` (compact rows) filter by miForge's run id,
its candidate id, status, kind and mode, page newest first (`limit` default 20, at most 200, `offset`,
`next_offset`), and refresh only the page they answer. Fixtures: several experiments on two probes whose run ids,
candidate ids, statuses, kinds, modes and creation times all DIFFER, so a filter that ignores its argument, or reads
another column, answers the wrong rows (never fixtures that agree by construction).

Controls (record in the commit): drop each `_filtered` clause → its test red; `LIST_DEFAULT_LIMIT` 20 → 10000 →
`test_a_default_list_is_bounded` red; refresh the whole query instead of the page → `test_only_the_page_is_refreshed`
red.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import httpx
import pytest

from tests.support.wsp_forge import FakeForge, ready_bundle
from tests.support.wsp_world import seed_probe, sync_db  # noqa: F401 (fixture)

BASE = datetime(2026, 12, 1, tzinfo=timezone.utc)


async def _get(path: str):
    from src.main import app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                 base_url="http://t") as client:
        return await client.get(path)


@pytest.fixture
def no_forge(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miforge_api_url", "")


def _seed(db, world, bundle_id, n: int, **fields):
    """`n` experiments on `world`'s probe, each with its own run id, candidate id and creation time."""
    from src.models.wsp import WspExperiment

    ids = []
    for i in range(n):
        tag = "a"
        row = WspExperiment(probe_id=world.probe_id, bundle_id=bundle_id, kind=fields.get("kind", "repair"),
                            mode=fields.get("mode", "session"), status=fields.get("status", "verdicted"),
                            origin="miforge", miforge_run_id=f"wsp_{tag}{i:011x}",
                            run={"status": "completed", "candidate_id": f"wspc_{tag}{i:010x}"},
                            created_at=BASE + timedelta(minutes=i))
        db.add(row)
        db.flush()
        ids.append(row.id)
    db.commit()
    return ids


@pytest.fixture
def world(sync_db):
    """Probe A: 25 verdicted repair/session experiments, minutes 0..24, plus three that differ in one field each.
    Probe B: 3 experiments of its own, whose run ids differ from A's."""
    from src.models.wsp import WspExperiment

    a = seed_probe(sync_db)
    bundle_a = ready_bundle(sync_db, a)
    plain = _seed(sync_db, a, bundle_a.id, 25)
    odd = {}
    for name, kind, mode, status, minute in (("running", "repair", "session", "running", 100),
                                             ("create", "create", "program", "verdicted", 101),
                                             ("failed", "inspect", "session", "failed", 102)):
        row = WspExperiment(probe_id=a.probe_id, bundle_id=bundle_a.id, kind=kind, mode=mode, status=status,
                            origin="miworkbench", miforge_run_id=f"wsp_{name[:4]}00000000",
                            run={"candidate_id": f"wspc_{name[:4]}0000000"},
                            verdict={"value": "regressed", "construction": {"value": "not_constructed"}}
                            if kind == "create" else None,
                            created_at=BASE + timedelta(minutes=minute))
        sync_db.add(row)
        sync_db.flush()
        odd[name] = row.id
    sync_db.commit()
    b = seed_probe(sync_db)
    bundle_b = ready_bundle(sync_db, b)
    other = []
    for i in range(3):
        row = WspExperiment(probe_id=b.probe_id, bundle_id=bundle_b.id, kind="repair", status="verdicted",
                            miforge_run_id=f"wsp_b{i:011x}", run={"candidate_id": f"wspc_b{i:010x}"},
                            created_at=BASE + timedelta(minutes=200 + i))
        sync_db.add(row)
        sync_db.flush()
        other.append(row.id)
    sync_db.commit()
    return {"a": a.probe_id, "b": b.probe_id, "plain": plain, "odd": odd, "other": other}


# ── filters ───────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_run_id_finds_exactly_its_experiment_on_both_routes(async_session, world, no_forge):
    for path in (f"/api/v1/wsp/experiments/rows?miforge_run_id=wsp_a{7:011x}",
                 f"/api/v1/wsp/experiments?probe_id={world['a']}&miforge_run_id=wsp_a{7:011x}"):
        body = (await _get(path)).json()
        items = body.get("rows", body.get("experiments"))
        assert [x["id"] for x in items] == [world["plain"][7]], path
        assert (body["total"], body["next_offset"]) == (1, None)


@pytest.mark.asyncio
async def test_the_candidate_id_finds_exactly_its_experiment(async_session, world, no_forge):
    body = (await _get(f"/api/v1/wsp/experiments/rows?candidate_id=wspc_b{1:010x}")).json()
    assert [r["id"] for r in body["rows"]] == [world["other"][1]]
    assert body["rows"][0]["candidate_id"] == f"wspc_b{1:010x}"
    assert body["rows"][0]["miforge_run_id"] == f"wsp_b{1:011x}"


@pytest.mark.asyncio
async def test_status_kind_and_mode_narrow(async_session, world, no_forge):
    a = world["a"]
    status = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&status=running")).json()
    assert [r["id"] for r in status["rows"]] == [world["odd"]["running"]]
    kind = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&kind=construct")).json()
    assert [r["id"] for r in kind["rows"]] == [world["odd"]["create"]]
    mode = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&mode=program")).json()
    assert [r["id"] for r in mode["rows"]] == [world["odd"]["create"]]
    inspect = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&kind=inspect")).json()
    assert [r["id"] for r in inspect["rows"]] == [world["odd"]["failed"]]


@pytest.mark.asyncio
async def test_the_probe_filter_keeps_other_probes_out(async_session, world, no_forge):
    body = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={world['b']}")).json()
    assert [r["id"] for r in body["rows"]] == world["other"][::-1] and body["total"] == 3


@pytest.mark.asyncio
async def test_a_compact_row_is_compact_and_carries_the_outcome(async_session, world, no_forge):
    body = (await _get(f"/api/v1/wsp/experiments/rows?miforge_run_id=wsp_crea00000000")).json()
    [row] = body["rows"]
    assert set(row) == {"id", "probe_id", "miforge_run_id", "candidate_id", "kind", "mode", "origin", "status",
                        "open", "verdict", "standing", "construction", "created_at"}
    assert (row["kind"], row["mode"], row["verdict"], row["construction"]) == (
        "create", "program", "regressed", "not_constructed")


@pytest.mark.asyncio
async def test_the_rows_route_needs_a_probe_run_or_candidate(async_session, world, no_forge):
    response = await _get("/api/v1/wsp/experiments/rows?status=verdicted")
    assert response.status_code == 422 and response.json()["detail"]["code"] == "experiment_filter_required"


# ── pages ─────────────────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_a_default_list_is_bounded(async_session, world, no_forge):
    """28 experiments on probe A: the default page is 20, newest first, and says where the next starts."""
    for path in (f"/api/v1/wsp/experiments/rows?probe_id={world['a']}",
                 f"/api/v1/wsp/experiments?probe_id={world['a']}"):
        body = (await _get(path)).json()
        items = body.get("rows", body.get("experiments"))
        assert len(items) == 20 and (body["total"], body["limit"], body["offset"], body["next_offset"]) == (
            28, 20, 0, 20), path
        newest = [world["odd"]["failed"], world["odd"]["create"], world["odd"]["running"],
                  *world["plain"][::-1]][:20]
        assert [x["id"] for x in items] == newest


@pytest.mark.asyncio
async def test_page_boundaries(async_session, world, no_forge):
    a = world["a"]
    newest = [world["odd"]["failed"], world["odd"]["create"], world["odd"]["running"], *world["plain"][::-1]]
    seen = []
    offset = 0
    while offset is not None:
        body = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&limit=9&offset={offset}")).json()
        seen += [r["id"] for r in body["rows"]]
        offset = body["next_offset"]
    assert seen == newest  # 9 + 9 + 9 + 1, no row twice, none missed
    last = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&limit=28")).json()
    assert len(last["rows"]) == 28 and last["next_offset"] is None
    past = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&offset=28")).json()
    assert past["rows"] == [] and past["next_offset"] is None and past["total"] == 28
    for bad in ("limit=0", "limit=201", "offset=-1"):
        assert (await _get(f"/api/v1/wsp/experiments/rows?probe_id={a}&{bad}")).status_code == 422, bad


@pytest.mark.asyncio
async def test_only_the_page_is_refreshed(async_session, world, monkeypatch):
    """A list asks miForge about the rows it answers, never about every row of the probe (135 verdicted rows were
    each refreshed on every list)."""
    from src.services import wsp_experiments as wx

    FakeForge().install(monkeypatch)
    monkeypatch.setattr(wx, "discover", lambda db, forge, **kw: [])
    refreshed = []
    monkeypatch.setattr(wx, "refresh", lambda db, forge, rows: refreshed.append([r.id for r in rows]))
    body = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={world['a']}&limit=5")).json()
    assert refreshed == [[r["id"] for r in body["rows"]]] and len(refreshed[0]) == 5


# ── review of f5799b9ea (2026-12-18) ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_rows_with_one_created_at_page_by_id_without_repeats(async_session, sync_db, no_forge):
    """Five experiments created in the same instant straddle a page of 2: the id tie-break keeps every page
    disjoint and the order fixed (control: drop `WspExperiment.id.desc()` → red)."""
    from src.models.wsp import WspExperiment

    w = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, w)
    ids = []
    for i in range(5):
        row = WspExperiment(probe_id=w.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                            miforge_run_id=f"wsp_t{i:011x}", created_at=BASE)
        sync_db.add(row)
        sync_db.flush()
        ids.append(row.id)
    sync_db.commit()
    seen = []
    for offset in (0, 2, 4):
        body = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={w.probe_id}&limit=2&offset={offset}")).json()
        seen += [r["id"] for r in body["rows"]]
    assert seen == sorted(ids, reverse=True)


@pytest.mark.asyncio
async def test_a_status_filter_reflects_a_miforge_side_evaluation_after_one_beat(async_session, sync_db,
                                                                                monkeypatch):
    """A list refreshes only its page, so the beat moves `awaiting_evaluation` rows: once miForge holds a verdict,
    one beat later `status=verdicted` finds the experiment and `status=awaiting_evaluation` no longer does
    (control: drop the beat's stale-status query → red)."""
    from src.core.config import settings
    from src.models.wsp import WspExperiment
    from src.workers import wsp_tasks
    from tests.support.wsp_forge import verdict_doc

    forge = FakeForge().install(monkeypatch)
    w = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, w)
    row = WspExperiment(probe_id=w.probe_id, bundle_id=bundle.id, kind="repair", status="awaiting_evaluation",
                        origin="miforge", miforge_run_id="wsr_stale", run={"candidate_id": "wspc_stale0000001"})
    sync_db.add(row)
    sync_db.commit()
    forge.add_run("wsr_stale", status="completed", outcome="candidate", candidate_id="wspc_stale0000001",
                  verdict=verdict_doc("wsv_stale"))
    wsp_tasks.advance_wsp_experiments.apply().get()
    monkeypatch.setattr(settings, "miforge_api_url", "")  # the list itself refreshes nothing now
    found = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={w.probe_id}&status=verdicted")).json()
    assert [r["id"] for r in found["rows"]] == [row.id]
    left = (await _get(f"/api/v1/wsp/experiments/rows?probe_id={w.probe_id}&status=awaiting_evaluation")).json()
    assert left["rows"] == [] and left["total"] == 0


def test_the_beat_bounds_its_stale_rows(sync_db, monkeypatch):
    """At most `BEAT_STALE_LIMIT` ended rows a beat, least recently read first."""
    from src.models.wsp import WspExperiment
    from src.services import wsp_experiments as wx
    from src.workers import wsp_tasks

    FakeForge().install(monkeypatch)
    monkeypatch.setattr(wx, "BEAT_STALE_LIMIT", 2)
    seen = []
    monkeypatch.setattr(wx, "refresh", lambda db, forge, rows: seen.append([r.id for r in rows]))
    w = seed_probe(sync_db)
    bundle = ready_bundle(sync_db, w)
    ids = []
    for i in range(4):
        row = WspExperiment(probe_id=w.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                            miforge_run_id=f"wsr_bound{i}", last_synced_at=BASE + timedelta(minutes=10 - i))
        sync_db.add(row)
        sync_db.flush()
        ids.append(row.id)
    sync_db.commit()
    wsp_tasks.advance_wsp_experiments.apply().get()
    assert seen == [[ids[3], ids[2]]]
