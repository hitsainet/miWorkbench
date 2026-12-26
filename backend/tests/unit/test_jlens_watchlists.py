"""054 FR-3: saved, versioned watchlists (REST and MCP round trips, immutability, staleness computed on read)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.services.jlens_artifact_service import ArtifactRef, JLensArtifactService


class FakeService:
    """One committed lens at `slug`, whose file the test can rewrite (a refit)."""

    def __init__(self, root: Path, slug: str = "org--tiny"):
        self.dir = root / slug
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ref = ArtifactRef(slug=slug, directory=self.dir, lens_path=self.dir / "lens.pt", config_path=None)
        self.ref.lens_path.write_bytes(b"lens-v1")

    def list_artifacts(self):
        return [self.ref]

    def find(self, repo_id):
        return self.ref if repo_id in (self.ref.slug, "org/tiny") else None

    _lens_digest = staticmethod(JLensArtifactService._lens_digest)


@pytest.fixture
def lens(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint

    svc = FakeService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: svc)
    return svc


BODY = {"name": "eval-aware", "artifact_ref": "org--tiny",
        "scoring_definition": "jlens.concept_minus_mean_control_logit/1",
        "concepts": [{"token": " test", "threshold": 1.5}], "control_set": [" apple", " chair"], "layers": [3, 4]}


@pytest.mark.asyncio
async def test_create_list_get_new_version(client, async_session, lens):
    created = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()
    wid = created["watchlist"]["id"]
    assert created["watchlist"]["latest"]["number"] == 1
    assert created["watchlist"]["latest"]["lens_sha256"] == JLensArtifactService._lens_digest(lens.ref.lens_path)

    listed = (await client.get("/api/v1/jlens/watchlists")).json()
    assert [w["id"] for w in listed["watchlists"]] == [wid]

    new = await client.post(f"/api/v1/jlens/watchlists/{wid}/versions",
                            json={"concepts": [{"token": " test", "threshold": 2.0}]})
    assert new.status_code == 201, new.text
    got = (await client.get(f"/api/v1/jlens/watchlists/{wid}")).json()
    assert [v["number"] for v in got["versions"]] == [1, 2]
    assert got["versions"][1]["concepts"][0]["threshold"] == 2.0
    assert got["versions"][1]["control_set"] == [" apple", " chair"]  # carried over
    assert got["versions"][0]["concepts"][0]["threshold"] == 1.5      # the old version is untouched


@pytest.mark.asyncio
async def test_validate_only_keeps_the_echo(client, async_session, lens):
    answer = (await client.post("/api/v1/jlens/watchlists", json={**BODY, "validate_only": True})).json()
    assert answer["watchlist"] is None
    assert (await client.get("/api/v1/jlens/watchlists")).json()["total"] == 0


@pytest.mark.asyncio
async def test_versions_are_immutable(client, async_session, lens):
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistVersion, JLensWatchlistVersionImmutable

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    with get_sync_db() as s:
        version = s.query(JLensWatchlistVersion).filter_by(watchlist_id=wid).one()
        version.concepts = [{"token": " test", "threshold": 99.0}]
        with pytest.raises(JLensWatchlistVersionImmutable):
            s.flush()
        s.rollback()


def test_migration_carries_the_models_trigger():
    import importlib.util

    from src.models.jlens_records import VERSION_APPEND_ONLY_DDL

    path = Path(__file__).parents[2] / "alembic" / "versions" / "e016c0540001_jlens_054_records.py"
    spec = importlib.util.spec_from_file_location("m054", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.VERSION_APPEND_ONLY_DDL == VERSION_APPEND_ONLY_DDL


def test_truncate_migration_carries_the_models_trigger():
    import importlib.util

    from src.models.jlens_records import VERSION_NO_TRUNCATE_DDL

    path = Path(__file__).parents[2] / "alembic" / "versions" / "e016c0540002_jlens_watchlist_versions_no_truncate.py"
    spec = importlib.util.spec_from_file_location("m054b", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.VERSION_NO_TRUNCATE_DDL == VERSION_NO_TRUNCATE_DDL


@pytest.mark.asyncio
async def test_postgres_trigger_refuses_truncate(client, async_session, lens):
    """054 debt: the row-level trigger never fires on TRUNCATE; the statement-level one refuses it and the version
    survives. (Control: drop `_install`'s TRUNCATE statement and this goes red.)"""
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    from src.core.database import get_sync_db

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    with get_sync_db() as s:
        with pytest.raises(DBAPIError, match="append-only .TRUNCATE refused"):
            s.execute(text("TRUNCATE jlens_watchlist_versions CASCADE"))
        s.rollback()
    with get_sync_db() as s:
        assert s.execute(text("SELECT number FROM jlens_watchlist_versions WHERE watchlist_id = :w"),
                         {"w": wid}).scalars().all() == [1]


@pytest.mark.asyncio
async def test_refit_makes_a_version_stale(client, async_session, lens):
    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    assert (await client.get(f"/api/v1/jlens/watchlists/{wid}")).json()["latest"]["stale"] is False
    lens.ref.lens_path.write_bytes(b"lens-v2-refitted")  # a refit: same slug, new weights
    latest = (await client.get(f"/api/v1/jlens/watchlists/{wid}")).json()["latest"]
    assert latest["stale"] is True and latest["stale_reason"] == "lens_refitted"
    # A new version rebinds to the current digest and clears it.
    await client.post(f"/api/v1/jlens/watchlists/{wid}/versions", json={})
    assert (await client.get(f"/api/v1/jlens/watchlists/{wid}")).json()["latest"]["stale"] is False


def test_watchlist_version_is_stale_hook(lens):
    from types import SimpleNamespace

    from src.services.jlens_watchlist_store import watchlist_version_is_stale

    digest = JLensArtifactService._lens_digest(lens.ref.lens_path)
    assert watchlist_version_is_stale(SimpleNamespace(lens_slug="org--tiny", lens_sha256=digest), lens) is False
    assert watchlist_version_is_stale(SimpleNamespace(lens_slug="org--tiny", lens_sha256="0" * 64), lens) is True
    assert watchlist_version_is_stale(SimpleNamespace(lens_slug="gone", lens_sha256=digest), lens) is True


@pytest.mark.asyncio
async def test_handoff_input_gives_051b_the_watchlist_input_fields(client, async_session, lens):
    """051-B's `load_watchlists` calls `handoff_input(watchlist_id, artifact_service)` and builds `WatchlistInput(**it)`.
    The exact key set, the latest version's values, the calibration's `scope`/`window_aggregation`/
    `independence_warnings`, and staleness computed now. (Control: drop `"stale"` or return the FIRST version.)"""
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistCalibration, JLensWatchlistVersion
    from src.services import jlens_watchlist_store as store
    from src.services.jlens_row_sources import SourceRefused

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    await client.post(f"/api/v1/jlens/watchlists/{wid}/versions",
                      json={"concepts": [{"token": " test", "threshold": 2.5}]})
    with get_sync_db() as s:
        latest = store.versions_of(s, wid)[-1]
        cal = JLensWatchlistCalibration(watchlist_id=wid, from_version_id=latest.id, lens_slug=latest.lens_slug,
                                        lens_sha256=latest.lens_sha256, status="completed", source={},
                                        target_fpr=0.05, scope="all", window_aggregation="max",
                                        warnings=[{"code": "judge_is_subject", "message": "m"}])
        s.add(cal)
        s.flush()
        watchlist = store.get_or_refuse(s, wid)
        store.add_version(s, watchlist, lens_slug=latest.lens_slug, lens_sha256=latest.lens_sha256,
                          scoring_definition=latest.scoring_definition, concepts=[{"token": " test", "threshold": 3.0}],
                          control_set=latest.control_set, layers=latest.layers, window_aggregation="max",
                          concept_selection={}, calibration_id=cal.id)
        s.commit()

    got = store.handoff_input(wid, lens)
    assert set(got) == {"watchlist_id", "document", "layers", "concepts", "control_tokens", "control_source",
                        "definition_id", "calibration", "stale"}
    assert got["watchlist_id"] == wid and got["layers"] == [3, 4]
    assert got["concepts"] == [{"token": " test", "threshold": 3.0}]          # the latest version
    assert got["control_tokens"] == [" apple", " chair"] and got["control_source"] == {"kind": "inline"}
    assert got["definition_id"] == "jlens.concept_minus_mean_control_logit/1"
    assert got["calibration"]["scope"] == "all" and got["calibration"]["window_aggregation"] == "max"
    assert got["calibration"]["independence_warnings"] == ["judge_is_subject"]
    assert got["stale"] is False
    lens.ref.lens_path.write_bytes(b"lens-v2-refitted")
    assert store.handoff_input(wid, lens)["stale"] is True
    with pytest.raises(SourceRefused):
        store.handoff_input("jwl_missing", lens)

    # 051-B's own dataclass accepts it when that module is on the build (the integration train).
    try:
        from src.services.jlens_handoff_builder import WatchlistInput
    except ImportError:
        return
    WatchlistInput(**got)


@pytest.mark.asyncio
async def test_the_control_source_is_inline_whatever_the_concept_selection_names(client, async_session, lens):
    """054 debt: the handoff's control set is the stored inline list; a concept selection naming a miDataworks version
    (a free dict a caller may send) describes the concepts and must not relabel the controls' source.
    (Control: restore the removed `midataworks_version` branch and this goes red.)"""
    from src.services import jlens_watchlist_store as store

    body = {**BODY, "concept_selection": {"kind": "midataworks_version", "version_id": "v-1", "manifest_sha256": "f"}}
    created = await client.post("/api/v1/jlens/watchlists", json=body)
    assert created.status_code in (200, 201), created.text
    wid = created.json()["watchlist"]["id"]
    got = store.handoff_input(wid, lens)
    assert got["control_source"] == {"kind": "inline"}
    assert got["control_tokens"] == [" apple", " chair"]


@pytest.mark.asyncio
async def test_postgres_trigger_refuses_raw_update_and_delete(client, async_session, lens):
    """Review 054: the ORM listener is bypassed by raw SQL; the PostgreSQL trigger is what holds then.
    (Control: drop `_install`'s registration, or the DDL's `UPDATE OR DELETE`, and this goes red.)"""
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    from src.core.database import get_sync_db

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    for statement in ("UPDATE jlens_watchlist_versions SET number = 99 WHERE watchlist_id = :w",
                      "DELETE FROM jlens_watchlist_versions WHERE watchlist_id = :w"):
        with get_sync_db() as s:
            with pytest.raises(DBAPIError, match="append-only"):
                s.execute(text(statement), {"w": wid})
            s.rollback()
    with get_sync_db() as s:
        assert s.execute(text("SELECT number FROM jlens_watchlist_versions WHERE watchlist_id = :w"),
                         {"w": wid}).scalars().all() == [1]


@pytest.mark.asyncio
async def test_calibrating_a_stale_version_is_refused_before_dispatch(client, async_session, lens, monkeypatch):
    """Review 054: a version bound to an older lens file would be scored through the current lens and recorded under
    the old digest; the result reads stale forever (051 refuses it, "recalibrate" could never clear it). The route
    refuses 409 `jlens_watchlist_stale` and nothing is recorded or dispatched; a new version clears it."""
    from types import SimpleNamespace

    from fastapi import HTTPException

    from src.api.v1.endpoints import jlens_records as records
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistCalibration

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    monkeypatch.setattr(records, "_service", lambda: lens)
    lens.ref.lens_path.write_bytes(b"lens-v2-refitted")
    rows = [{"row_id": f"r{i}", "text": "t", "split_role": "threshold_fit", "label": 0} for i in range(3)]
    request = records.CalibrationRequest(source={"kind": "inline", "rows": rows}, target_fpr=0.1)
    http = SimpleNamespace(state=SimpleNamespace(jlens_gate=None), url=SimpleNamespace(path="/x"))
    with pytest.raises(HTTPException) as caught:
        await records.calibrate_watchlist(wid, request, http, async_session)
    assert caught.value.status_code == 409 and caught.value.detail["code"] == "jlens_watchlist_stale"
    assert caught.value.detail["stale_reason"] == "lens_refitted"
    with get_sync_db() as s:
        assert s.query(JLensWatchlistCalibration).count() == 0


@pytest.mark.asyncio
async def test_orm_delete_of_a_version_is_refused(client, async_session, lens):
    """Review 054: the ORM's before_delete listener (the trigger is the second line). (Control: return early from
    `_refuse_version_delete`.)"""
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistVersion, JLensWatchlistVersionImmutable

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    with get_sync_db() as s:
        s.delete(s.query(JLensWatchlistVersion).filter_by(watchlist_id=wid).one())
        with pytest.raises(JLensWatchlistVersionImmutable):
            s.flush()
        s.rollback()


@pytest.mark.asyncio
async def test_calibration_record_holds_no_row_text(client, async_session, lens, monkeypatch):
    """Review 054 (privacy): the ROUTE writes the record's `source` without the inline rows (digest and count only);
    the text goes only to the task. (Control: keep `rows` in the stored source.)"""
    import json
    from types import SimpleNamespace

    from src.api.v1.endpoints import jlens as endpoint
    from src.api.v1.endpoints import jlens_records as records
    from src.core.database import get_sync_db
    from src.models.jlens_records import JLensWatchlistCalibration
    from src.services import gpu_dispatch
    from src.workers import jlens_progress

    secret = "ZZ-ROUTE-SECRET-9"
    sent = []

    async def model_for_lens(db, ref):  # noqa: ARG001
        return SimpleNamespace(id="m_1")

    monkeypatch.setattr(endpoint, "_model_for_lens", model_for_lens)
    monkeypatch.setattr(gpu_dispatch, "gpu_delay",
                        lambda task: lambda **kw: sent.append(kw) or SimpleNamespace(id="task_1"))
    monkeypatch.setattr(jlens_progress, "open_row", lambda *a, **k: None)
    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    rows = [{"row_id": f"r{i}", "text": f"{secret} {i}", "split_role": "threshold_fit", "label": 0} for i in range(3)]
    request = records.CalibrationRequest(source={"kind": "inline", "rows": rows}, target_fpr=0.1)
    http = SimpleNamespace(state=SimpleNamespace(jlens_gate=None), url=SimpleNamespace(path="/x"))
    monkeypatch.setattr(records, "gate_of", lambda _r: SimpleNamespace(to_dict=lambda: {"applies": False}))
    answer = await records.calibrate_watchlist(wid, request, http, async_session)
    assert answer["status"] == "queued" and len(sent) == 1 and len(sent[0]["rows"]) == 3
    with get_sync_db() as s:
        record = s.query(JLensWatchlistCalibration).one()
        assert record.source["n_rows"] == 3 and "rows" not in record.source
        assert secret not in json.dumps({"source": record.source, "leak": record.leakage_check,
                                         "splits": record.split_counts})


@pytest.mark.asyncio
async def test_a_split_overlap_is_refused_before_an_approval_is_filed(client, async_session, lens):
    """054 debt: `jlens_calibration_split_overlap` is refused BEFORE the approval gate, so an agent's call with a row id
    in two splits files no approval (and an approved re-call would spend none). (Control: drop the pre-gate dependency;
    the agent's call then files an approval and answers pending.)"""
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    wid = (await client.post("/api/v1/jlens/watchlists", json=BODY)).json()["watchlist"]["id"]
    rows = [{"row_id": "r1", "text": "t", "split_role": "threshold_fit", "label": 0},
            {"row_id": "r1", "text": "t", "split_role": "held_out", "label": 0}]
    r = await client.post(f"/api/v1/jlens/watchlists/{wid}/calibrate",
                          json={"source": {"kind": "inline", "rows": rows}, "target_fpr": 0.1},
                          headers={"X-MiStudio-Agent": "claude-desktop"})
    assert r.status_code == 400, r.text
    assert r.json()["detail"]["code"] == "jlens_calibration_split_overlap"
    async with AsyncSessionLocal() as fresh:
        assert (await fresh.execute(select(AgentApprovalRequest))).scalars().all() == []
