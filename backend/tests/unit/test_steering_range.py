"""057 FR-057.17 (M4a, F-09): one range rule, checked once at each of the seven entry points, refused not clamped.

The rule (miServer 049's text): a document refuses when |strength| x intensity_range[1] > 300 for any member
(intensity_range[1] is 1.0 when absent); exactly 300 passes. Out of range refuses `steering_strength_out_of_range`
naming the members and their effective values.

A spy on `steering_scope.check_range` shows each entry point calls it exactly once: profile create and update,
cluster import, circuit create, update and import, staged setups, export (profile and circuit; v1 and v2), and apply
(the cluster and circuit resolvers every steering task uses). NC: delete the call in one entry point (cluster import)
and its spy test fails; change `>` to `>=` in `check_range` and the 150 @ [0, 2] case fails.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi import HTTPException

from src.services import steering_scope

IN_RANGE = (150.0, [0.0, 2.0])      # exactly 300: passes
OUT_OF_RANGE = (151.0, [0.0, 2.0])  # 302: refuses


def test_151_at_0_2_refuses_and_150_passes():
    with pytest.raises(steering_scope.SteeringRefusal) as e:
        steering_scope.check_range([151.0], [0.0, 2.0])
    assert e.value.code == "steering_strength_out_of_range"
    assert e.value.facts["members"] == [{"index": 0, "strength": 151.0, "effective": 302.0}]
    assert steering_scope.check_range([150.0], [0.0, 2.0]).hi == 2.0
    steering_scope.check_range([300.0], None)
    with pytest.raises(steering_scope.SteeringRefusal):
        steering_scope.check_range([-301.0], None)


def test_two_members_are_never_clamped():
    """{300, 100} @ [0, 1] is accepted unchanged: no clamp, so no turned direction."""
    r = steering_scope.check_range([300.0, 100.0], [0.0, 1.0])
    assert r.effective == [300.0, 100.0]


def test_members_range_reads_the_sign_rule_and_circuit_shapes():
    members = [{"layer": 1, "member_kind": "feature_ref", "feature": {"feature_idx": 0, "strength": -151.0, "sign": -1}}]
    with pytest.raises(steering_scope.SteeringRefusal) as e:
        steering_scope.check_members_range(members, {"intensity_range": [0.0, 2.0]})
    assert e.value.facts["members"][0]["strength"] == -151.0


@pytest.fixture
def spy(monkeypatch):
    calls = []
    real = steering_scope.check_range

    def _spy(strengths, intensity_range, **kw):
        calls.append((list(strengths), intensity_range))
        return real(strengths, intensity_range, **kw)

    monkeypatch.setattr(steering_scope, "check_range", _spy)
    return calls


def _db():
    db = MagicMock()
    result = MagicMock()
    result.all.return_value = []
    result.scalar_one_or_none.return_value = None
    db.execute = AsyncMock(return_value=result)
    db.scalar = AsyncMock(return_value=None)
    for name in ("commit", "refresh", "rollback", "flush", "delete"):
        setattr(db, name, AsyncMock())
    db.add = MagicMock()
    return db


def _profile_members(strength):
    return [{"feature_idx": 1, "strength": strength, "sign": 1}]


def _circuit_members(strength):
    return [{"layer": 13, "member_kind": "feature_ref", "feature": {"feature_idx": 1, "strength": strength}}]


SAES = [{"mistudio_sae_id": "sae_l13", "layer": 13, "n_features": 8192}]


async def _profile_create(strength, hi, monkeypatch):
    from src.schemas.cluster_profile import ClusterProfileCreate
    from src.services import cluster_profile_service as cps

    monkeypatch.setattr(cps.ClusterProfileService, "_enrich_members",
                        staticmethod(AsyncMock(side_effect=lambda db, m, *a: m)))
    monkeypatch.setattr(cps, "stamp_steering", AsyncMock())
    data = ClusterProfileCreate(name="c", members=_profile_members(strength),
                                budget={"intensity": 1.0, "intensity_range": hi})
    await cps.ClusterProfileService.create(_db(), data)


async def _profile_update(strength, hi, monkeypatch):
    from src.schemas.cluster_profile import ClusterProfileUpdate
    from src.services import cluster_profile_service as cps

    monkeypatch.setattr(cps.ClusterProfileService, "_enrich_members",
                        staticmethod(AsyncMock(side_effect=lambda db, m, *a: m)))
    monkeypatch.setattr(cps, "stamp_steering", AsyncMock())
    profile = SimpleNamespace(members=_profile_members(1.0), budget=None, sae_id=None, extraction_id=None,
                              name="c", narrative=None, steering_scope="all", id="clp")
    await cps.ClusterProfileService.update(_db(), profile, ClusterProfileUpdate(
        members=_profile_members(strength), budget={"intensity": 1.0, "intensity_range": hi}))


async def _cluster_import(strength, hi, monkeypatch):
    from src.api.v1.endpoints import cluster_profiles as route
    from src.schemas.cluster_profile import ImportRequest

    monkeypatch.setattr(route, "stamp_steering", AsyncMock())
    payload = {"kind": "mi" + "studio.cluster-definition", "schema_version": "1", "name": "c",
               "members": _profile_members(strength), "budget": {"intensity": 1.0, "intensity_range": hi}}
    await route.import_profiles(ImportRequest(payload=payload), db=_db())


async def _circuit_create(strength, hi, monkeypatch):
    from src.services import circuit_service as cs

    monkeypatch.setattr(cs, "_stamp", AsyncMock())
    await cs.CircuitService.create(_db(), {"name": "c", "saes": SAES, "members": _circuit_members(strength),
                                           "edges": [], "budget": {"intensity": 1.0, "intensity_range": hi}})


async def _circuit_update(strength, hi, monkeypatch):
    from src.services import circuit_service as cs

    monkeypatch.setattr(cs, "_stamp", AsyncMock())
    circuit = SimpleNamespace(id="crc", name="c", narrative=None, saes=SAES, members=_circuit_members(1.0), edges=[],
                              budget=None, faithfulness=None, calibration=None, version=1, granularity="feature",
                              rung=0, steering_scope="all")
    await cs.CircuitService.update(_db(), circuit, {"members": _circuit_members(strength),
                                                    "budget": {"intensity": 1.0, "intensity_range": hi}})


async def _circuit_import(strength, hi, monkeypatch):
    from src.api.v1.endpoints import circuits as route
    from src.services import circuit_service as cs

    monkeypatch.setattr(cs, "_stamp", AsyncMock())
    monkeypatch.setattr(route, "_out", lambda c: {})
    payload = {"kind": "mi" + "studio.circuit-definition", "schema_version": "1", "name": "c", "saes": SAES,
               "members": _circuit_members(strength), "budget": {"intensity": 1.0, "intensity_range": hi}}
    await route.import_circuit(payload, db=_db())


async def _staged_setup(strength, hi, monkeypatch):
    from src.schemas.staged_steering import StagedSteeringSetupCreate
    from src.services import staged_steering_service as sss

    monkeypatch.setattr(sss, "_resolve_sae", AsyncMock(return_value=SimpleNamespace(
        id="sae_1", layer=3, n_features=100, name="s")))
    monkeypatch.setattr(sss, "_resolve_model", AsyncMock(return_value="m"))
    # A staged setup has no dial: hi is 1.0, so the out-of-range case is strength x 2.
    # The request schema already bounds a strength at 300; the service check is the second line,
    # so the request is built valid and the strength set after validation.
    req = StagedSteeringSetupCreate(
        sae="sae_1", prompts=["p"], features=[{"feature_idx": 1, "strengths": [1.0], "label": "x"}])
    req.features[0].strengths = [strength * hi[1]]
    await sss.create_setup(_db(), req)


async def _profile_export(strength, hi, monkeypatch, version="1"):
    from src.api.v1.endpoints import cluster_profiles as route
    from src.schemas.cluster_profile import ClusterDefinitionV1

    profile = SimpleNamespace(id="clp", name="c", members=_profile_members(strength), steering_scope="all",
                              budget={"intensity": 1.0, "intensity_range": hi})
    monkeypatch.setattr(route, "_get_profile_or_404", AsyncMock(return_value=profile))
    monkeypatch.setattr(route.ClusterProfileService, "to_definition", AsyncMock(return_value=ClusterDefinitionV1(
        name="c", members=_profile_members(strength), budget={"intensity": 1.0, "intensity_range": hi})))
    monkeypatch.setattr(route, "stamps_for", AsyncMock(return_value=[]))
    await route.export_profile("clp", version=version, db=_db())


async def _circuit_export(strength, hi, monkeypatch, version="1"):
    from src.api.v1.endpoints import circuits as route
    from src.services.circuit_service import CircuitService

    circuit = SimpleNamespace(id="crc", name="c", narrative=None, saes=SAES, members=_circuit_members(strength),
                              edges=[], budget={"intensity": 1.0, "intensity_range": hi}, faithfulness=None,
                              steering_scope="all", model_id=None, created_at=None)
    monkeypatch.setattr(route, "_get_or_404", AsyncMock(return_value=circuit))
    monkeypatch.setattr(route.layer_meaning, "refuse_circuit", lambda c: None)
    monkeypatch.setattr(route.CircuitService, "export_definition", AsyncMock(
        return_value=CircuitService._validate("c", None, SAES, _circuit_members(strength), [],
                                              {"intensity": 1.0, "intensity_range": hi})))
    monkeypatch.setattr(route, "stamps_for", AsyncMock(return_value=[]))
    await route.export_circuit("crc", version=version, db=_db())


async def _profile_export_v2(strength, hi, monkeypatch):
    await _profile_export(strength, hi, monkeypatch, version="2")


async def _circuit_export_v2(strength, hi, monkeypatch):
    await _circuit_export(strength, hi, monkeypatch, version="2")


async def _apply_cluster(strength, hi, monkeypatch):
    from src.services import steering_core

    monkeypatch.setattr(steering_core, "_wdec_for", lambda ids, db, device, structure: {L: f"W{L}" for L in ids})

    class _Prof:
        id = "clp"
        model_id = "m"
        saes = [{"layer": 6, "mistudio_sae_id": "s6"}]
        members = [{"layer": 6, "feature_idx": 11, "strength": strength, "sign": 1}]
        budget = {"intensity": 1.0, "intensity_range": hi}

    class _DB:
        def query(self, model):
            class _Q:
                def filter(self, *a, **k):
                    return self

                def first(self):
                    return _Prof()
            return _Q()

    steering_core.resolve_cluster_members("clp", db=_DB(), device="cpu")


async def _apply_circuit(strength, hi, monkeypatch):
    from src.services import steering_core

    monkeypatch.setattr(steering_core, "_wdec_for", lambda ids, db, device, structure: {L: f"W{L}" for L in ids})
    circuit = SimpleNamespace(model_id="m", saes=[{"layer": 13, "mistudio_sae_id": "s"}],
                              members=_circuit_members(strength), budget={"intensity": 1.0, "intensity_range": hi})
    steering_core.resolve_circuit_members(circuit, db=None, device="cpu")


ENTRY_POINTS = {
    "profile_create": _profile_create, "profile_update": _profile_update, "cluster_import": _cluster_import,
    "circuit_create": _circuit_create, "circuit_update": _circuit_update, "circuit_import": _circuit_import,
    "staged_setup": _staged_setup, "profile_export_v1": _profile_export, "profile_export_v2": _profile_export_v2,
    "circuit_export_v1": _circuit_export, "circuit_export_v2": _circuit_export_v2,
    "apply_cluster": _apply_cluster, "apply_circuit": _apply_circuit,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
async def test_each_entry_point_checks_once_and_passes_300(entry, spy, monkeypatch):
    await ENTRY_POINTS[entry](*IN_RANGE, monkeypatch)
    assert len(spy) == 1, f"{entry} called check_range {len(spy)} times"


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
async def test_each_entry_point_refuses_151_at_0_2(entry, spy, monkeypatch):
    with pytest.raises((HTTPException, steering_scope.SteeringRefusal)) as e:
        await ENTRY_POINTS[entry](*OUT_OF_RANGE, monkeypatch)
    code = e.value.detail["code"] if isinstance(e.value, HTTPException) else e.value.code
    assert code == "steering_strength_out_of_range"
    if isinstance(e.value, HTTPException):
        assert e.value.status_code == 422 and e.value.detail["members"][0]["effective"] == 302.0
    assert len(spy) == 1
