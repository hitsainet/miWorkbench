"""Feature 057 FR-057.24 (FTASKS 9.0): per-SAE cluster constants with sources, the route that serves them, the
``057.cluster_alloc`` stamp and re-run predicate, and the E10 register labels (9.6).

Controls (scratch controls.md): restore ``SOLO_DEFAULT_STRENGTH`` in the N = 1 branch; drop the route line; drop the
stamp call in ``create``/``update``; drop the predicate; label the edge correction "pending".
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

from src.api.v1.endpoints import steering as steering_ep
from src.core import gate_thresholds as gt
from src.models.cluster_profile import ClusterProfile
from src.schemas.cluster_profile import ClusterProfileCreate, ClusterProfileUpdate, ProfileBudget, ProfileMember
from src.services import math_fix_stamps as svc
from src.services.cluster_allocation_service import DEFAULT_CONSTANTS, FORMULA_ID
from src.services.cluster_profile_service import ClusterProfileService

FIX = "057.cluster_alloc"


def _settings(json_text):
    return MagicMock(steering_cluster_constants_json=json_text)


# ── The route ────────────────────────────────────────────────────────────────

def test_route_is_in_the_live_app():
    from src.main import app

    # The served schema, not app.routes (memory: app-routes-is-not-a-route-list).
    op = app.openapi()["paths"]["/api/v1/steering/cluster-constants"]["get"]
    assert [p["name"] for p in op["parameters"]] == ["sae_id"]
    assert "ClusterConstantsAnswer" in str(op["responses"]["200"])


@pytest.mark.asyncio
async def test_route_answers_constants_sources_and_default_budget():
    cfg = '{"per_sae": {"sae_x": {"m": 2.0, "M": 4.0}}}'
    with patch.object(steering_ep.SAEManagerService, "get_sae", new=AsyncMock(return_value=MagicMock())), \
            patch.object(steering_ep, "effective", return_value=_settings(cfg)):
        answer = await steering_ep.get_cluster_constants(sae_id="sae_x", db=MagicMock())
    body = answer.model_dump()
    assert set(body) == {"constants", "default_budget", "formula_id"}
    assert body["formula_id"] == FORMULA_ID
    assert body["default_budget"] == pytest.approx(3.0)  # the clamp midpoint of the OVERRIDDEN m, M
    assert set(body["constants"]) == set(DEFAULT_CONSTANTS)
    assert body["constants"]["M"] == {"value": 4.0, "source": {
        "kind": "operator_decision", "ref": "settings.steering_cluster_constants_json", "note": None}}
    assert body["constants"]["a"]["source"]["kind"] == "to_be_measured"
    assert body["constants"]["a"]["source"]["ref"] == "cluster-law-refit"


@pytest.mark.asyncio
async def test_route_404_for_an_unknown_sae():
    with patch.object(steering_ep.SAEManagerService, "get_sae", new=AsyncMock(return_value=None)):
        with pytest.raises(HTTPException) as e:
            await steering_ep.get_cluster_constants(sae_id="sae_nope", db=MagicMock())
    assert e.value.status_code == 404


@pytest.mark.asyncio
async def test_allocation_answer_carries_the_sources_for_mcp():
    """compute_cluster_allocation (MCP) relays /cluster-allocation, so the sources must be in that answer too."""
    from src.schemas.steering import ClusterAllocationMember, ClusterAllocationRequest

    sae = MagicMock(status="ready", local_path="saes/none", n_features=100, layer=12, d_model=16,
                    architecture="jumprelu")
    req = ClusterAllocationRequest(sae_id="sae_x", members=[ClusterAllocationMember(feature_idx=3, layer=12)])
    with patch.object(steering_ep.SAEManagerService, "get_sae", new=AsyncMock(return_value=sae)), \
            patch.object(steering_ep, "effective", return_value=_settings('{"per_sae": {"sae_x": {"a": 3.1}}}')):
        answer = await steering_ep.compute_cluster_strength_allocation(req, db=MagicMock())
    assert answer.B == pytest.approx(2.0) and "solo" in answer.flags
    assert answer.constants_used["a"] == 3.1
    assert answer.constant_sources["a"]["kind"] == "operator_decision"
    assert answer.constant_sources["b"]["kind"] == "to_be_measured"
    assert answer.default_budget == pytest.approx(2.0)


# ── The stamp and the re-run predicate ──────────────────────────────────────

def _member():
    return ProfileMember(feature_idx=3, layer=12, strength=2.0)


@pytest.mark.asyncio
async def test_saving_a_budget_stamps_the_profile(async_session):
    budget = ProfileBudget(B=2.0, B_dir=2.0, formula_id=FORMULA_ID)
    profile = await ClusterProfileService.create(
        async_session, ClusterProfileCreate(name="p", members=[_member()], budget=budget))
    assert (await svc.stamps_for(async_session, "cluster_profile", profile.id)).count(FIX) == 1  # 057.steering_* stamps ride beside it (phase 8)


@pytest.mark.asyncio
async def test_a_profile_without_budget_or_with_the_old_solo_budget_is_not_stamped(async_session):
    bare = await ClusterProfileService.create(async_session, ClusterProfileCreate(name="p", members=[_member()]))
    assert (await svc.stamps_for(async_session, "cluster_profile", bare.id)).count(FIX) == 0
    old = await ClusterProfileService.create(async_session, ClusterProfileCreate(
        name="q", members=[_member()], budget=ProfileBudget(B=10.0, B_dir=10.0, formula_id=FORMULA_ID)))
    assert (await svc.stamps_for(async_session, "cluster_profile", old.id)).count(FIX) == 0
    # Re-saving it with a recomputed budget stamps it.
    await ClusterProfileService.update(async_session, old, ClusterProfileUpdate(
        budget=ProfileBudget(B=2.0, B_dir=2.0, formula_id=FORMULA_ID)))
    assert (await svc.stamps_for(async_session, "cluster_profile", old.id)).count(FIX) == 1


@pytest.mark.asyncio
async def test_rerun_list_names_old_solo_budgets_until_restamped(async_session):
    async_session.add_all([
        ClusterProfile(id="cp_old", name="old", members=[{"feature_idx": 1, "layer": 12, "strength": 10.0}],
                       budget={"B": 10.0, "B_dir": 10.0, "formula_id": FORMULA_ID}),
        ClusterProfile(id="cp_two", name="two", members=[{"feature_idx": 1, "layer": 12}, {"feature_idx": 2,
                                                                                            "layer": 12}],
                       budget={"B": 2.0, "B_dir": 2.0, "formula_id": FORMULA_ID}),
        ClusterProfile(id="cp_none", name="none", members=[{"feature_idx": 1, "layer": 12}], budget=None),
    ])
    await async_session.commit()
    fix = (await svc.rerun_list(async_session, FIX))["fixes"][0]
    assert fix["unchecked_kinds"] == []
    assert [i["id"] for i in fix["items"]] == ["cp_old"]
    assert fix["items"][0]["rerun"]["tool"] == "compute_cluster_allocation"
    await svc.stamp(async_session, "cluster_profile", "cp_old", [FIX])
    assert (await svc.rerun_list(async_session, FIX))["fixes"][0]["items"] == []


# ── 9.6: E10 α and Holm in the register, approved by name ───────────────────

@pytest.mark.parametrize("name, expected", [("edge_alpha", 0.05), ("edge_correction", "holm")])
def test_edge_alpha_and_correction_are_labelled_with_the_operator_approval(name, expected):
    entry = gt.BY_NAME[name]
    assert gt.value(entry) == expected
    assert entry.source_kind == "operator_decision"
    assert "BRD-ENH-018 E10" in entry.source_ref
    assert "approved by name by the operator (Q-OP-23, operator, 2026-12-16)" in entry.source_ref
