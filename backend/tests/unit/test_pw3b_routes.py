"""ENH-014 PW3b's route changes, on the real app and the test database (PW3 FPRD FR-3.0.3, FR-3b.1 to FR-3b.15).

* The two class 2 gates (Q-C1 (a), Q-C2 rows 2 and 10; 047b TD-4): an agent's call, the MCP pod's included, files ONE
  approval, answers 202 and changes nothing; the operator's call (no agent header) runs; an approved id runs once.
* The bulk settings route, which refused an agent a pruning key, is gone (ENH-015 train, Q-E3 (a)): nothing is written.
* The template import routes take the flat body the UI sends, and an export imports back (TD-8, a latent defect: the
  three routes declared two embedded body fields and refused the UI's body).
* `sae_id` re-binds a stored profile (FR-3b.6); `star_color` and `faithfulness` left their request models (Q-E1, D3).
* The ten retired routes were marked and answered `Deprecation: true` for one release (Q-E3 (a)); the ENH-015 train
  removed them (`test_retired_routes_are_gone.py`). The header middleware stays, registered, for the next deprecation.

Controls (train PW3b record): each gate's dependency removed; the arm made to answer False; the import fix reverted on
one route; `sae_id` not applied; the deprecation middleware's registration removed (ENH-015 train record): red.
"""
from __future__ import annotations

import uuid

import httpx
import pytest
from sqlalchemy import func, select

AGENTS = [{"X-MiStudio-Agent": "mcp"}, {"X-MiStudio-Agent": "miassist"}]
HEADER = "X-MiStudio-Approval-Request"


def _app():
    from src.main import app

    return app


async def _call(method, url, headers=None, **kwargs):
    transport = httpx.ASGITransport(app=_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        return await c.request(method, url, headers=headers or {}, **kwargs)


async def _fresh(query):
    from src.core.database import AsyncSessionLocal

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(query)).scalars().all()


async def _approvals(action: str) -> list:
    from src.models.agent_approval import AgentApprovalRequest

    return await _fresh(select(AgentApprovalRequest).where(AgentApprovalRequest.tool_name == action))


async def _approve(rid: str) -> None:
    r = await _call("POST", f"/api/v1/mcp/approvals/{rid}/approve")
    assert r.status_code == 200, r.text[:300]


async def _profile(session) -> str:
    from src.models.cluster_profile import ClusterProfile

    profile = ClusterProfile(name=f"p {uuid.uuid4().hex[:6]}", members=[{"feature_idx": 1, "strength": 1.0}],
                             schema_version="1")
    session.add(profile)
    await session.commit()
    return profile.id


async def _profile_exists(pid: str) -> bool:
    from src.models.cluster_profile import ClusterProfile

    return bool(await _fresh(select(ClusterProfile.id).where(ClusterProfile.id == pid)))


async def _setting(key: str):
    from src.models.app_setting import AppSetting

    rows = await _fresh(select(AppSetting.value).where(AppSetting.key == key))
    return rows[0] if rows else None


# ── the profile delete gate (Q-C2 row 2) ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("headers", AGENTS, ids=lambda h: h["X-MiStudio-Agent"])
async def test_an_agents_profile_delete_files_one_approval_and_deletes_nothing(headers, async_session):
    pid = await _profile(async_session)
    r = await _call("DELETE", f"/api/v1/cluster-profiles/{pid}", headers)
    assert r.status_code == 202 and r.headers.get("X-MiStudio-Approval") == "pending", r.text[:300]
    body = r.json()
    assert body["action"] == "delete_cluster_profile" and body["approval"]["decide_in"] == "miworkbench"
    assert await _profile_exists(pid), "the profile was deleted without the operator's approval"
    rows = await _approvals("delete_cluster_profile")
    assert len(rows) == 1 and rows[0].payload == {"_method": "DELETE",
                                                   "_route": "/api/v1/cluster-profiles/{profile_id}",
                                                   "profile_id": pid}


async def test_the_operators_profile_delete_runs_unchanged(async_session):
    pid = await _profile(async_session)
    r = await _call("DELETE", f"/api/v1/cluster-profiles/{pid}")
    assert r.status_code == 200 and r.json() == {"message": f"Cluster profile {pid} deleted"}
    assert not await _profile_exists(pid)
    assert await _approvals("delete_cluster_profile") == []


async def test_an_approved_profile_delete_runs_once(async_session):
    pid = await _profile(async_session)
    filed = await _call("DELETE", f"/api/v1/cluster-profiles/{pid}", AGENTS[0])
    rid = filed.json()["approval_request_id"]
    await _approve(rid)
    first = await _call("DELETE", f"/api/v1/cluster-profiles/{pid}", {**AGENTS[0], HEADER: rid})
    assert first.status_code == 200, first.text[:300]
    assert not await _profile_exists(pid)
    second = await _call("DELETE", f"/api/v1/cluster-profiles/{pid}", {**AGENTS[0], HEADER: rid})
    assert second.status_code == 409, second.text[:300]


async def test_an_approval_for_one_profile_does_not_delete_another(async_session):
    a, b = await _profile(async_session), await _profile(async_session)
    filed = await _call("DELETE", f"/api/v1/cluster-profiles/{a}", AGENTS[0])
    rid = filed.json()["approval_request_id"]
    await _approve(rid)
    r = await _call("DELETE", f"/api/v1/cluster-profiles/{b}", {**AGENTS[0], HEADER: rid})
    assert r.status_code == 422 and r.json()["detail"]["code"] == "mismatch", r.text[:300]
    assert await _profile_exists(b)


# ── the checkpoint-pruning gate (Q-C2 row 10) ────────────────────────────────────────────────────────────────


def _put(key, value, category="general"):
    return {"key": key, "value": value, "is_sensitive": False, "category": category}


@pytest.mark.parametrize("headers", AGENTS, ids=lambda h: h["X-MiStudio-Agent"])
async def test_an_agents_pruning_write_files_one_approval_and_writes_nothing(headers, async_session):
    r = await _call("PUT", "/api/v1/settings", headers, json=_put("checkpoint_prune_enabled", "true"))
    assert r.status_code == 202 and r.json()["action"] == "set_checkpoint_prune_policy", r.text[:300]
    assert await _setting("checkpoint_prune_enabled") is None
    rows = await _approvals("set_checkpoint_prune_policy")
    assert len(rows) == 1 and rows[0].payload == {"_method": "PUT", "_route": "/api/v1/settings",
                                                   **_put("checkpoint_prune_enabled", "true")}


@pytest.mark.parametrize("headers", AGENTS, ids=lambda h: h["X-MiStudio-Agent"])
async def test_an_agents_pruning_delete_files_one_approval_and_deletes_nothing(headers, async_session):
    assert (await _call("PUT", "/api/v1/settings", json=_put("checkpoint_prune_keep_last", "5"))).status_code == 200
    r = await _call("DELETE", "/api/v1/settings/checkpoint_prune_keep_last", headers)
    assert r.status_code == 202 and r.json()["action"] == "set_checkpoint_prune_policy", r.text[:300]
    assert await _setting("checkpoint_prune_keep_last") == "5"
    rows = await _approvals("set_checkpoint_prune_policy")
    assert len(rows) == 1 and rows[0].payload == {"_method": "DELETE", "_route": "/api/v1/settings/{key}",
                                                   "key": "checkpoint_prune_keep_last"}


async def test_any_other_key_is_not_gated_for_an_agent(async_session):
    r = await _call("PUT", "/api/v1/settings", AGENTS[0], json=_put("labeling_default_batch_size", "8", "labeling"))
    assert r.status_code == 200, r.text[:300]
    assert await _setting("labeling_default_batch_size") == "8"
    r = await _call("DELETE", "/api/v1/settings/labeling_default_batch_size", AGENTS[0])
    assert r.status_code == 204, r.text[:300]
    assert await _approvals("set_checkpoint_prune_policy") == []


async def test_the_operators_pruning_write_runs_unchanged(async_session):
    r = await _call("PUT", "/api/v1/settings", json=_put("checkpoint_prune_enabled", "true"))
    assert r.status_code == 200 and await _setting("checkpoint_prune_enabled") == "true"
    assert (await _call("DELETE", "/api/v1/settings/checkpoint_prune_enabled")).status_code == 204
    assert await _approvals("set_checkpoint_prune_policy") == []


async def test_an_approved_pruning_write_runs_once(async_session):
    body = _put("checkpoint_prune_dry_run", "false")
    filed = await _call("PUT", "/api/v1/settings", AGENTS[0], json=body)
    rid = filed.json()["approval_request_id"]
    await _approve(rid)
    other = await _call("PUT", "/api/v1/settings", {**AGENTS[0], HEADER: rid}, json={**body, "value": "true"})
    assert other.status_code == 422, "an approval for one value wrote another"
    first = await _call("PUT", "/api/v1/settings", {**AGENTS[0], HEADER: rid}, json=body)
    assert first.status_code == 200 and await _setting("checkpoint_prune_dry_run") == "false", first.text[:300]
    second = await _call("PUT", "/api/v1/settings", {**AGENTS[0], HEADER: rid}, json=body)
    assert second.status_code == 409


@pytest.mark.parametrize("headers", [*AGENTS, {}], ids=lambda h: h.get("X-MiStudio-Agent", "ui"))
async def test_the_bulk_route_is_not_the_way_around_the_gate(headers, async_session):
    """It refused an agent a pruning key (403 `prune_policy_needs_approval`, now reserved); since the ENH-015 train it
    is gone for every caller (Q-E3 (a)), so a pruning key is set only through `PUT /settings`, which files the
    request."""
    r = await _call("PUT", "/api/v1/settings/bulk", headers, json={"settings": [
        _put("labeling_default_batch_size", "8", "labeling"), _put("checkpoint_prune_enabled", "true")]})
    assert r.status_code == 405, r.text[:300]
    assert await _setting("checkpoint_prune_enabled") is None and await _setting("labeling_default_batch_size") is None


def test_the_gate_names_the_pruning_keys_the_sweep_reads():
    from src.core.approval_gate import CHECKPOINT_PRUNE_KEYS
    from src.services import checkpoint_retention as retention

    assert CHECKPOINT_PRUNE_KEYS == {retention.SETTING_ENABLED, retention.SETTING_DRY_RUN, retention.SETTING_KEEP_LAST,
                                     retention.SETTING_KEEP_BEST, retention.SETTING_MIN_AGE_HOURS}


@pytest.mark.parametrize("encoded", [True, False], ids=["ui-encoded", "tool-literal"])
async def test_a_saved_endpoint_can_be_deleted(encoded, async_session):
    """The Endpoints tab sends `encodeURIComponent(key)`; the tool sends the key as it is. PW3B-D2 (fixed in train
    W-ENH014b, `{key:path}`): both reach the route, delete exactly that row, and file no approval."""
    from urllib.parse import quote

    key = "endpoint:http://judge.lan:8000/v1"
    other = "endpoint:http://judge.lan:8000/v2"
    for k in (key, other):
        assert (await _call("PUT", "/api/v1/settings", json=_put(k, '{"url": "x"}', "endpoints"))).status_code == 200
    path = quote(key, safe="") if encoded else key
    r = await _call("DELETE", f"/api/v1/settings/{path}", AGENTS[0] if not encoded else None)
    assert r.status_code == 204, r.text[:300]
    assert await _setting(key) is None
    assert await _setting(other) == '{"url": "x"}', "deleting one saved endpoint deleted another"
    assert await _approvals("set_checkpoint_prune_policy") == []
    got = await _call("GET", f"/api/v1/settings/{quote(other, safe='')}")
    assert got.status_code == 200 and got.json()["key"] == other, got.text[:300]


async def test_a_pruning_key_through_the_path_route_keeps_its_gate_and_template(async_session):
    """`{key:path}` must not change the gated route's identity: the filed payload's `_route` is still the OpenAPI
    template the vectors and the gate table name."""
    assert (await _call("PUT", "/api/v1/settings", json=_put("checkpoint_prune_keep_best", "4"))).status_code == 200
    r = await _call("DELETE", "/api/v1/settings/checkpoint_prune_keep_best", AGENTS[0])
    assert r.status_code == 202, r.text[:300]
    (row,) = await _approvals("set_checkpoint_prune_policy")
    assert row.payload == {"_method": "DELETE", "_route": "/api/v1/settings/{key}", "key": "checkpoint_prune_keep_best"}
    assert await _setting("checkpoint_prune_keep_best") == "4"


# ── the template import body (TD-8) and the export round trip ────────────────────────────────────────────────

FAMILIES = {
    "extraction-templates": {"name": "rt extraction", "layer_indices": [0, 2], "hook_types": ["residual"],
                             "max_samples": 1000, "batch_size": 8, "top_k_examples": 10},
    "prompt-templates": {"name": "rt prompts", "prompts": ["a prompt", "another"]},
    "training-templates": {"name": "rt training", "encoder_type": "standard",
                           "hyperparameters": {"hidden_dim": 768, "latent_dim": 4096, "l1_alpha": 0.001,
                                               "learning_rate": 0.0003, "batch_size": 64, "total_steps": 1000}},
    "labeling-prompt-templates": {"name": "rt labeling", "system_message": "You label features.",
                                  "user_prompt_template": "Tokens: {examples_block}", "temperature": 0.2,
                                  "max_tokens": 50, "top_p": 0.9},
}


@pytest.mark.parametrize("kind", sorted(FAMILIES))
async def test_an_export_imports_back_through_the_uis_body(kind, async_session):
    created = await _call("POST", f"/api/v1/{kind}", json=FAMILIES[kind])
    assert created.status_code == 201, created.text[:400]
    tid = created.json()["id"]
    exported = await _call("POST", f"/api/v1/{kind}/export", json=[tid])
    assert exported.status_code == 200, exported.text[:300]
    document = exported.json()
    assert [t["name"] for t in document["templates"]] == [FAMILIES[kind]["name"]]
    deleted = await _call("DELETE", f"/api/v1/{kind}/{tid}")
    assert deleted.status_code in (200, 204), deleted.text[:300]
    # The body `api/<family>.ts` sends: the export document with the flag beside its keys.
    imported = await _call("POST", f"/api/v1/{kind}/import", json={**document, "overwrite_duplicates": False})
    assert imported.status_code == 200, imported.text[:400]
    listed = await _call("GET", f"/api/v1/{kind}", params={"search": FAMILIES[kind]["name"]})
    names = [t["name"] for t in listed.json()["data"]]
    assert FAMILIES[kind]["name"] in names, names


# ── the profile re-bind (FR-3b.6) ─────────────────────────────────────────────────────────────────────────────


async def _sae(session, n_features: int) -> str:
    from src.models.external_sae import ExternalSAE, SAEStatus

    sae_id = f"sae_pw3b{uuid.uuid4().hex[:6]}"
    session.add(ExternalSAE(id=sae_id, name="pw3b", source="local", status=SAEStatus.READY.value,
                            local_path="fixture/sae", n_features=n_features))
    await session.commit()
    return sae_id


async def test_a_patch_with_sae_id_rebinds_the_stored_profile(async_session):
    pid, sae_id = await _profile(async_session), await _sae(async_session, 64)
    r = await _call("PATCH", f"/api/v1/cluster-profiles/{pid}", json={"sae_id": sae_id})
    assert r.status_code == 200 and r.json()["sae_id"] == sae_id, r.text[:300]
    read = await _call("GET", f"/api/v1/cluster-profiles/{pid}")
    assert read.json()["sae_id"] == sae_id
    unbound = await _call("PATCH", f"/api/v1/cluster-profiles/{pid}", json={"sae_id": None})
    assert unbound.status_code == 200 and unbound.json()["sae_id"] is None


async def test_a_rebind_to_an_sae_its_members_do_not_fit_changes_nothing(async_session):
    pid, small = await _profile(async_session), await _sae(async_session, 1)  # the member's index 1 does not fit
    r = await _call("PATCH", f"/api/v1/cluster-profiles/{pid}", json={"sae_id": small, "name": "renamed"})
    assert r.status_code == 400 and "out of bounds" in r.text, r.text[:300]
    read = (await _call("GET", f"/api/v1/cluster-profiles/{pid}")).json()
    assert read["sae_id"] is None and read["name"] != "renamed"
    missing = await _call("PATCH", f"/api/v1/cluster-profiles/{pid}", json={"sae_id": "sae_nope"})
    assert missing.status_code == 400 and "not found" in missing.text


# ── the two fields that left their request models (Q-E1 (a), D3) ─────────────────────────────────────────────


def test_neither_removed_field_is_in_its_request_model():
    from src.api.v1.endpoints.circuits import CircuitUpdate
    from src.schemas.feature import FeatureUpdateRequest

    assert "star_color" not in FeatureUpdateRequest.model_fields
    assert "faithfulness" not in CircuitUpdate.model_fields


async def test_a_feature_patch_carrying_star_color_leaves_the_star(async_session):
    from src.models.external_sae import ExternalSAE, SAEStatus
    from src.models.extraction_job import ExtractionJob, ExtractionStatus
    from src.models.feature import Feature

    tag = uuid.uuid4().hex[:8]
    async_session.add(ExternalSAE(id=f"sae_st{tag}", name="st", source="local", status=SAEStatus.READY.value,
                                  local_path="fixture/sae"))
    async_session.add(ExtractionJob(id=f"ext_st{tag}", external_sae_id=f"sae_st{tag}", config={},
                                    status=ExtractionStatus.COMPLETED))
    async_session.add(Feature(id=f"feat_st{tag}", external_sae_id=f"sae_st{tag}", extraction_job_id=f"ext_st{tag}",
                              neuron_index=0, name="f", activation_frequency=0.1, interpretability_score=0.5,
                              max_activation=1.0))
    await async_session.commit()
    starred = await _call("POST", f"/api/v1/features/feat_st{tag}/star", params={"star_color": "yellow"})
    assert starred.status_code == 200 and starred.json() == {"is_favorite": True, "star_color": "yellow"}
    patched = await _call("PATCH", f"/api/v1/features/feat_st{tag}", json={"star_color": None, "notes": "n"})
    assert patched.status_code == 200, patched.text[:300]
    rows = await _fresh(select(Feature).where(Feature.id == f"feat_st{tag}"))
    assert (rows[0].star_color, rows[0].is_favorite) == ("yellow", True)


async def test_a_circuit_patch_carrying_faithfulness_leaves_it(async_session):
    from src.models.circuit import Circuit

    circuit = Circuit(id=f"crc_pw3b{uuid.uuid4().hex[:6]}", name="c", edges=[], saes=[{"layer": 0, "sae_id": "s"}],
                      members=[{"layer": 0, "member_kind": "feature_ref",
                                "feature": {"feature_idx": 0, "strength": 1.0}}])
    async_session.add(circuit)
    await async_session.commit()
    r = await _call("PATCH", f"/api/v1/circuits/{circuit.id}",
                    json={"name": "c2", "faithfulness": {"necessity": 0.99, "sufficiency": 0.99}})
    assert r.status_code == 200, r.text[:300]
    rows = await _fresh(select(Circuit).where(Circuit.id == circuit.id))
    assert rows[0].name == "c2" and rows[0].faithfulness is None


# ── the retired routes (Q-E3 (a)) ────────────────────────────────────────────────────────────────────────────


def test_exactly_the_listed_routes_are_marked_deprecated():
    from src.core.deprecation import DEPRECATED_ROUTES

    spec = _app().openapi()
    marked = {(m.upper(), p) for p, ops in spec["paths"].items() for m, op in ops.items()
              if isinstance(op, dict) and op.get("deprecated")}
    assert marked == set(DEPRECATED_ROUTES), {"marked only": sorted(marked - set(DEPRECATED_ROUTES)),
                                              "listed only": sorted(set(DEPRECATED_ROUTES) - marked)}


def test_the_deprecation_middleware_is_registered_on_the_app():
    """Read from the live app's middleware stack: the next deprecation needs no new wiring (Q-E3 (a))."""
    from src.core.deprecation import DeprecationHeaderMiddleware

    assert [m for m in _app().user_middleware if m.cls is DeprecationHeaderMiddleware], "not registered in main.py"


async def test_a_deprecated_route_says_so_and_another_does_not():
    """The middleware on a throwaway app: no route of the live app is deprecated now."""
    from fastapi import FastAPI

    from src.core.deprecation import DeprecationHeaderMiddleware

    app = FastAPI()

    @app.post("/old", deprecated=True)
    async def old():
        return {"ok": True}

    @app.get("/kept")
    async def kept():
        return {"ok": True}

    app.add_middleware(DeprecationHeaderMiddleware)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://t") as c:
        retired, plain = await c.post("/old"), await c.get("/kept")
    assert retired.status_code == 200 and retired.headers.get("deprecation") == "true"
    assert plain.status_code == 200 and "deprecation" not in plain.headers


async def test_the_undismiss_route_is_not_retired(async_session):
    """B 121 is not an alias: it RESTORES a dismissed failure (finding against FR-3b.15's list)."""
    r = await _call("DELETE", "/api/v1/task-queue/failed/probe_run/x/dismiss")
    assert r.status_code == 200 and r.json() == {"dismissed": False, "task_type": "probe_run", "source_id": "x"}
    assert "deprecation" not in r.headers


async def _count_profiles() -> int:
    from src.core.database import AsyncSessionLocal
    from src.models.cluster_profile import ClusterProfile

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(func.count()).select_from(ClusterProfile))).scalar_one()
