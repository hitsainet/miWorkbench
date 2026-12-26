"""057 FTDD section 3: the producers of 057.steering_sign and 057.steering_range stamp what they write.

One test per producer, asserting the call (kind, id, fixes) and its count, and for circuits the row the
real session holds. Deleting a stamp line turns its test red (FTASKS 8.8; controls in the review notes).
"""
from unittest.mock import AsyncMock, MagicMock

import pytest

from src.services import circuit_service as cs
from src.services import cluster_profile_service as cps
from src.services.circuit_service import CircuitService
from src.services.math_fix_stamps import stamps_for

from tests.unit.test_circuit_definition_roundtrip import _maximal_definition
from tests.unit.test_cluster_profile_service import _definition

FIXES = ("057.steering_sign", "057.steering_range")


async def _circuit(session):
    d = _maximal_definition()
    return await CircuitService.create(session, {
        "name": d["name"], "narrative": d.get("narrative"), "granularity": "feature",
        "saes": d["saes"], "members": d["members"], "edges": d["edges"], "budget": d["budget"],
    })


@pytest.mark.asyncio
async def test_circuit_create_stamps_both_fixes(async_session):
    circuit = await _circuit(async_session)
    assert sorted(await stamps_for(async_session, "circuit", circuit.id)) == sorted(FIXES)


@pytest.mark.asyncio
async def test_circuit_update_stamps_when_steering_fields_change(async_session, monkeypatch):
    circuit = await _circuit(async_session)
    spy = AsyncMock()
    monkeypatch.setattr(cs, "_stamp", spy)
    await CircuitService.update(async_session, circuit, {"steering_scope": "generated"})
    spy.assert_awaited_once_with(async_session, "circuit", circuit.id, FIXES)
    spy.reset_mock()
    await CircuitService.update(async_session, circuit, {"name": "renamed"})
    spy.assert_not_awaited()


def _fake_db():
    db = MagicMock()
    for name in ("commit", "refresh", "flush", "rollback"):
        setattr(db, name, AsyncMock())
    return db


@pytest.mark.asyncio
async def test_profile_update_stamps_when_steering_fields_change(monkeypatch):
    from src.schemas.cluster_profile import ClusterProfileUpdate

    profile = cps.ClusterProfileService.from_definition(_definition(), bind_sae_id=None)
    profile.id = "clp_stamp"
    spy = AsyncMock()
    monkeypatch.setattr(cps, "_stamp", spy)
    db = _fake_db()
    await cps.ClusterProfileService.update(db, profile, ClusterProfileUpdate(steering_scope="generated"))
    spy.assert_awaited_once_with(db, "cluster_profile", "clp_stamp", FIXES)
    spy.reset_mock()
    await cps.ClusterProfileService.update(db, profile, ClusterProfileUpdate(name="renamed"))
    spy.assert_not_awaited()


@pytest.mark.asyncio
async def test_profile_import_stamps_the_new_profile(monkeypatch):
    from src.api.v1.endpoints import cluster_profiles as route
    from src.schemas.cluster_profile import ImportRequest

    spy = AsyncMock()
    monkeypatch.setattr(route, "stamp_steering", spy)
    db = _fake_db()
    result = MagicMock()
    result.all.return_value = []
    db.execute = AsyncMock(return_value=result)
    resp = await route.import_profiles(ImportRequest(payload=_definition().model_dump(mode="json")), db=db)
    assert resp.imported == 1
    spy.assert_awaited_once()
    assert spy.await_args.args[1:] == ("cluster_profile", resp.results[0].profile_id)


def test_recorded_sample_set_stamps_the_sign_rule(monkeypatch):
    from src.services import manifest_service, math_fix_stamps
    from src.services.steering_recorder_service import SteeringRecorderService

    spy = MagicMock()
    monkeypatch.setattr(math_fix_stamps, "stamp_sync", spy)
    monkeypatch.setattr(manifest_service, "validate_payload", lambda *a: None)
    db = MagicMock()
    db.add.side_effect = lambda man: setattr(man, "id", "vm_1")
    man_id = SteeringRecorderService._persist(db, {"kind": "cluster"}, {"x": 1})
    assert man_id == "vm_1"
    spy.assert_called_once_with(db, "steering_sample_set", "vm_1", ["057.steering_sign"])
