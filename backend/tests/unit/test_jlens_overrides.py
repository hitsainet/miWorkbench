"""050 P4 (FR-050.7, FR-050.13 to FR-050.17; D20): overrides of a blocked J-lens gate, through the real app.

* The table is append-only at the database (FR-050.17) and the migration carries the model's DDL byte for byte.
* `standing` is keyed by the lens file's SHA-256 and the path class; a revocation ends it.
* An agent's acknowledgement files `acknowledge_jlens_ungated` and dispatches nothing; approving it is a RECORD
  execution (`mcp_approvals.record_writers`) that re-reads the lens digest. The operator's acknowledgement grants at
  once. The D20 sequence end to end: pending, approve, run with the override on the worker's block, run again with no
  new approval, another path class pending, revoke, pending again; a changed lens file asks again.

Controls (050_implementation_controls, P4): M18 (trigger DDL), M7 (record_grant's digest comparison), M17 (a RECORD
writer removed), M8 (standing's lens comparison), the dependency's grant and
filing lines.
"""
from __future__ import annotations

import importlib.util
import pathlib
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import text

from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate, replace_lens

AGENT = {"X-MiStudio-Agent": "mcp"}
MIGRATION = (pathlib.Path(__file__).resolve().parents[2] / "alembic" / "versions"
             / "e016a0050001_jlens_override_events.py")


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.core.config import Settings
    from src.services.jlens_artifact_service import JLensArtifactService

    clear_digest_cache()
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


async def _model(async_session, repo_id):
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name=repo_id, repo_id=repo_id, architecture="llama", params_count=1,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY,
                            # 055's price check runs first on /decompose: a small, readable shape
                            architecture_config={"hidden_size": 64, "vocab_size": 256, "num_hidden_layers": 4}))
    await async_session.commit()
    return model_id


async def _nogo(registry, async_session, name):
    repo_id = f"org/{name}-{uuid.uuid4().hex[:6]}"
    ref = make_artifact(registry, repo_id)
    record_gate(ref, "no_go")
    return ref, await _model(async_session, repo_id)


async def _intervene(client, model_id, slug, *, headers=None, acknowledge=False, reason="testing a NO-GO lens"):
    queued = MagicMock(return_value=MagicMock(id="t1"))
    body = {"model_id": model_id, "prompt": "p", "primitive": "additive", "layers": [0], "direction_token": "x",
            "artifact_id": slug}
    if acknowledge:
        body.update(acknowledge_ungated=True, override_reason=reason)
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/interventions", json=body, headers=headers or {})
    return response, queued


async def _decompose(client, model_id, slug, *, headers=None):
    queued = MagicMock(return_value=MagicMock(id="t1"))
    body = {"model_id": model_id, "prompt": "p", "layers": [0], "control_seed": 1, "artifact_id": slug,
            "acknowledge_ungated": True, "override_reason": "decompose on a NO-GO lens"}
    with patch("src.api.v1.endpoints.jlens.gpu_delay", return_value=queued), \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/decompose", json=body, headers=headers or {})
    return response, queued


def _approvals(tool):
    from src.core.database import get_sync_db
    from src.models.agent_approval import AgentApprovalRequest

    with get_sync_db() as session:
        return [(r.id, r.status, dict(r.payload)) for r in
                session.query(AgentApprovalRequest).filter(AgentApprovalRequest.tool_name == tool).all()]


def _events(slug):
    from src.core.database import get_sync_db
    from src.models.jlens_override import JLensOverrideEvent

    with get_sync_db() as session:
        return [(e.event, e.approval_id, e.path_class, e.origin) for e in
                session.query(JLensOverrideEvent).filter(JLensOverrideEvent.slug == slug)
                .order_by(JLensOverrideEvent.decided_at).all()]


# ── 4.1: the table ────────────────────────────────────────────────────────────────────────────────────────────


def _migration():
    spec = importlib.util.spec_from_file_location("rev_e016a0050001", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_migration_carries_the_models_ddl_on_the_single_head():
    from src.models import jlens_override

    module = _migration()
    assert module.APPEND_ONLY_DDL == jlens_override.APPEND_ONLY_DDL
    assert module.down_revision == "a5e7c2d9f013" and module.revision == "e016a0050001"


def test_the_truncate_migration_carries_the_models_ddl():
    from src.models import jlens_override

    path = MIGRATION.parent / "e016a0050002_jlens_override_events_no_truncate.py"
    spec = importlib.util.spec_from_file_location("rev_e016a0050002", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.NO_TRUNCATE_DDL == jlens_override.NO_TRUNCATE_DDL
    assert module.down_revision == "e016c0540002"


@pytest.mark.parametrize("statement", ["UPDATE jlens_override_events SET reason = 'x'",
                                       "DELETE FROM jlens_override_events",
                                       "TRUNCATE jlens_override_events"])  # 050 debt: TRUNCATE too
@pytest.mark.asyncio
async def test_an_update_or_delete_raises_at_the_database(async_session, statement):
    from src.core.database import get_sync_db
    from src.models.jlens_override import JLensOverrideEvent

    with get_sync_db() as session:
        session.add(JLensOverrideEvent(event="grant", approval_id=str(uuid.uuid4()), lens_sha256="a" * 64,
                                       path_class="intervention", slug="s", reason="r", origin="operator"))
        session.commit()
        with pytest.raises(Exception, match="append-only"):
            session.execute(text(statement))
        session.rollback()


@pytest.mark.asyncio
async def test_the_database_refuses_an_agent_origin_or_an_empty_reason(async_session):
    from src.core.database import get_sync_db

    for origin, reason in (("agent", "r"), ("operator", "  ")):
        with get_sync_db() as session:
            with pytest.raises(Exception):
                session.execute(text(
                    "INSERT INTO jlens_override_events (id, event, approval_id, lens_sha256, path_class, slug, "
                    "reason, origin, decided_at) VALUES (:i, 'grant', 'a', :l, 'intervention', 's', :r, :o, now())"),
                    {"i": str(uuid.uuid4()), "l": "b" * 64, "r": reason, "o": origin})
                session.commit()
            session.rollback()


# ── 4.2: standing, record_grant ───────────────────────────────────────────────────────────────────────────────


def _grant_row(lens, path_class="intervention", event="grant", approval_id=None, slug="s"):
    from src.core.database import get_sync_db
    from src.models.jlens_override import JLensOverrideEvent

    approval_id = approval_id or str(uuid.uuid4())
    with get_sync_db() as session:
        session.add(JLensOverrideEvent(event=event, approval_id=approval_id, lens_sha256=lens, path_class=path_class,
                                       slug=slug, reason="r", origin="operator"))
        session.commit()
    return approval_id


@pytest.mark.asyncio
async def test_standing_is_the_pairs_latest_grant(async_session):
    from src.services import jlens_overrides

    lens = uuid.uuid4().hex * 2
    assert jlens_overrides.standing(lens, "intervention") is None
    grant = _grant_row(lens)
    assert jlens_overrides.standing(lens, "intervention")["approval_id"] == grant
    assert jlens_overrides.standing(lens, "decomposition") is None
    assert jlens_overrides.standing(uuid.uuid4().hex * 2, "intervention") is None
    _grant_row(lens, event="revoke", approval_id=grant)
    assert jlens_overrides.standing(lens, "intervention") is None


@pytest.mark.asyncio
async def test_record_grant_refuses_a_lens_that_changed_since_the_request(async_session, registry):
    from types import SimpleNamespace

    from src.services import jlens_overrides
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, f"org/rg-{uuid.uuid4().hex[:6]}")
    payload = {"slug": ref.slug, "lens_sha256": file_digest(ref.lens_path), "path_class": "intervention",
               "reason": "r"}
    approval = SimpleNamespace(id=str(uuid.uuid4()), payload=payload, requested_by="mcp")
    row = jlens_overrides.record_grant(approval)
    assert (row.event, row.approval_id, row.lens_sha256, row.origin, row.requested_by) == \
        ("grant", approval.id, payload["lens_sha256"], "operator", "mcp")
    replace_lens(ref)
    clear_digest_cache()
    with pytest.raises(JLensRefusal) as refused:
        jlens_overrides.record_grant(approval)
    assert refused.value.code == "jlens_override_lens_changed"


# ── 4.3: the approvals registry ───────────────────────────────────────────────────────────────────────────────


def test_every_record_tool_has_its_writer_and_the_new_actions_are_registered():
    from src.api.v1.endpoints import mcp_approvals
    from src.services import code_rules, jlens_overrides

    writers = mcp_approvals.record_writers()
    assert set(writers) == set(mcp_approvals.RECORD_TOOLS)
    assert writers["acknowledge_jlens_ungated"] is jlens_overrides.record_grant
    assert writers["revoke_jlens_override"] is jlens_overrides.record_revocation
    assert writers["code_rule_approve"] is code_rules.record_approval


@pytest.mark.asyncio
async def test_an_agent_cannot_approve_an_override(client, async_session, registry):
    ref, model_id = await _nogo(registry, async_session, "noagent")
    response, _ = await _intervene(client, model_id, ref.slug, headers=AGENT, acknowledge=True)
    approval_id = response.json()["approval_request_id"]
    refused = await client.post(f"/api/v1/mcp/approvals/{approval_id}/approve", headers=AGENT)
    assert refused.status_code == 403, refused.text
    assert _events(ref.slug) == []


# ── 4.6: the D20 sequence ─────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_d20_sequence_end_to_end(client, async_session, registry):
    from src.models.model import Model
    from src.services import jlens_gate
    from src.services.jlens_gate import PathClass

    ref, model_id = await _nogo(registry, async_session, "d20")
    digest = file_digest(ref.lens_path)

    # 1. The agent asks: pending, nothing dispatched, one approval filed with the lens and the use.
    response, queued = await _intervene(client, model_id, ref.slug, headers=AGENT, acknowledge=True)
    assert response.status_code == 202, response.text
    approval_id = response.json()["approval_request_id"]
    assert response.json()["retry_with_header"] == {}
    assert queued.call_count == 0
    mine = [a for a in _approvals("acknowledge_jlens_ungated") if a[2]["slug"] == ref.slug]
    assert mine == [(approval_id, "pending", {"slug": ref.slug, "lens_sha256": digest, "path_class": "intervention",
                                              "reason": "testing a NO-GO lens"})]
    # Asking again while it waits files nothing new.
    again, queued = await _intervene(client, model_id, ref.slug, headers=AGENT, acknowledge=True)
    assert again.status_code == 202 and again.json()["approval_request_id"] == approval_id and queued.call_count == 0

    # 2. The operator approves: the grant row is written (RECORD), the request is approved.
    approved = await client.post(f"/api/v1/mcp/approvals/{approval_id}/approve")
    assert approved.status_code == 200, approved.text
    assert _events(ref.slug) == [("grant", approval_id, "intervention", "operator")]

    # 3. The agent's re-call runs, and the worker's block carries the override.
    response, queued = await _intervene(client, model_id, ref.slug, headers=AGENT, acknowledge=True)
    assert response.status_code == 202 and queued.call_count == 1, response.text
    row = await async_session.get(Model, model_id)
    block = jlens_gate.worker_recheck({"applies": True, "slug": ref.slug, "lens_sha256": digest}, row,
                                      PathClass.INTERVENTION, uses_lens=True)
    assert block.override["approval_id"] == approval_id and block.to_dict()["override"]["approval_id"] == approval_id

    # 4. A second request of the same use runs with no new approval, even without acknowledging.
    response, queued = await _intervene(client, model_id, ref.slug, headers=AGENT)
    assert queued.call_count == 1
    assert len([a for a in _approvals("acknowledge_jlens_ungated") if a[2]["slug"] == ref.slug]) == 1

    # 5. Another path class asks again.
    response, queued = await _decompose(client, model_id, ref.slug, headers=AGENT)
    assert response.status_code == 202 and response.json()["action"] == "acknowledge_jlens_ungated"
    assert queued.call_count == 0

    # 6. The operator revokes: new runs stop; the listing shows revoked_at.
    revoked = await client.post(f"/api/v1/jlens/overrides/{approval_id}/revoke", json={"reason": "done testing"})
    assert revoked.status_code == 200, revoked.text
    assert revoked.json()["revoked_at"] is not None and revoked.json()["standing"] is False
    response, queued = await _intervene(client, model_id, ref.slug, headers=AGENT)
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_ungated"
    assert queued.call_count == 0
    listed = (await client.get("/api/v1/jlens/overrides", params={"slug": ref.slug})).json()["overrides"]
    assert [(o["approval_id"], o["revoked_at"] is not None) for o in listed] == [(approval_id, True)]
    response, queued = await _intervene(client, model_id, ref.slug, headers=AGENT, acknowledge=True)
    assert response.status_code == 202 and response.json()["approval_request_id"] != approval_id
    assert queued.call_count == 0


@pytest.mark.asyncio
async def test_a_changed_lens_file_has_no_standing_override(client, async_session, registry):
    ref, model_id = await _nogo(registry, async_session, "changed")
    response, queued = await _intervene(client, model_id, ref.slug, acknowledge=True)  # the operator: granted at once
    assert response.status_code == 202 and queued.call_count == 1, response.text
    replace_lens(ref)
    clear_digest_cache()
    response, queued = await _intervene(client, model_id, ref.slug, headers=AGENT, acknowledge=True)
    assert response.status_code == 202 and response.json()["action"] == "acknowledge_jlens_ungated"
    assert queued.call_count == 0


@pytest.mark.asyncio
async def test_the_operators_acknowledgement_grants_at_once(client, async_session, registry):
    ref, model_id = await _nogo(registry, async_session, "operator")
    response, queued = await _intervene(client, model_id, ref.slug, acknowledge=True)
    assert response.status_code == 202 and queued.call_count == 1, response.text
    events = _events(ref.slug)
    assert [(e[0], e[2], e[3]) for e in events] == [("grant", "intervention", "operator")]
    assert [(a[0], a[1]) for a in _approvals("acknowledge_jlens_ungated") if a[2]["slug"] == ref.slug] == \
        [(events[0][1], "approved")]


@pytest.mark.asyncio
async def test_an_override_needs_a_reason(client, async_session, registry):
    ref, model_id = await _nogo(registry, async_session, "noreason")
    response, queued = await _intervene(client, model_id, ref.slug, acknowledge=True, reason="  ")
    assert response.status_code == 422 and response.json()["detail"]["code"] == "jlens_override_reason_required"
    assert queued.call_count == 0 and _events(ref.slug) == []


# ── 4.4: the override routes ──────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_override_routes(client, async_session, registry):
    ref, model_id = await _nogo(registry, async_session, "routes")
    body = {"slug": ref.slug, "path_class": "annotation", "reason": "label the NO-GO lens anyway"}
    pending = await client.post("/api/v1/jlens/overrides", json=body, headers=AGENT)
    assert pending.status_code == 202 and pending.json()["action"] == "acknowledge_jlens_ungated"
    assert _events(ref.slug) == []
    granted = await client.post("/api/v1/jlens/overrides", json=body)
    assert granted.status_code == 201, granted.text
    answer = granted.json()
    assert answer["status"] == "granted" and answer["gate"]["override"]["approval_id"] == \
        answer["override"]["approval_id"]
    standing = await client.post("/api/v1/jlens/overrides", json=body)
    assert standing.status_code == 200 and standing.json()["status"] == "standing"
    assert standing.json()["override"]["approval_id"] == answer["override"]["approval_id"]
    agent_revoke = await client.post(f"/api/v1/jlens/overrides/{answer['override']['approval_id']}/revoke",
                                     json={"reason": "stop"}, headers=AGENT)
    assert agent_revoke.status_code == 202 and agent_revoke.json()["action"] == "revoke_jlens_override"
    assert [e[0] for e in _events(ref.slug)] == ["grant"]
    approved = await client.post(f"/api/v1/mcp/approvals/{agent_revoke.json()['approval_request_id']}/approve")
    assert approved.status_code == 200, approved.text
    assert [e[0] for e in _events(ref.slug)] == ["grant", "revoke"]
    listed = (await client.get("/api/v1/jlens/overrides", params={"slug": ref.slug})).json()["overrides"]
    assert len(listed) == 1 and listed[0]["revoked_at"] is not None and listed[0]["standing"] is False


@pytest.mark.asyncio
async def test_an_open_gate_needs_no_override(client, async_session, registry):
    repo_id = f"org/open-{uuid.uuid4().hex[:6]}"
    ref = make_artifact(registry, repo_id)
    record_gate(ref, "go")
    await _model(async_session, repo_id)
    answer = await client.post("/api/v1/jlens/overrides",
                               json={"slug": ref.slug, "path_class": "intervention", "reason": "r"})
    assert answer.status_code == 200 and answer.json()["status"] == "not_needed"
    assert _events(ref.slug) == []


# ── 050-1 review ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_orm_refuses_an_update_or_delete_before_the_database_sees_it(async_session):
    """Survivor M23: the ORM listeners were untested (the database trigger test runs raw SQL). Each must raise
    `JLensOverrideIsAppendOnly` itself, not the trigger's error."""
    from src.core.database import get_sync_db
    from src.models.jlens_override import JLensOverrideEvent, JLensOverrideIsAppendOnly

    approval_id = _grant_row(uuid.uuid4().hex * 2)
    for change in ("update", "delete"):
        with get_sync_db() as session:
            row = session.query(JLensOverrideEvent).filter(JLensOverrideEvent.approval_id == approval_id).one()
            if change == "update":
                row.reason = "rewritten"
            else:
                session.delete(row)
            with pytest.raises(JLensOverrideIsAppendOnly):
                session.flush()
            session.rollback()


@pytest.mark.asyncio
async def test_revoking_an_ended_grant_does_not_end_the_one_standing_now(async_session):
    """050-1 review finding: `standing` read the pair's LATEST EVENT, so a second revocation of an old, already ended
    grant (the UI's Revoke sent twice, or an agent's revocation approved after the operator had revoked and granted
    again) ended the grant standing now, while the listing still showed that grant unrevoked."""
    from src.services import jlens_overrides

    lens = uuid.uuid4().hex * 2
    old = _grant_row(lens)
    _grant_row(lens, event="revoke", approval_id=old)
    new = _grant_row(lens)
    assert jlens_overrides.standing(lens, "intervention")["approval_id"] == new
    _grant_row(lens, event="revoke", approval_id=old)  # the ended grant revoked again
    assert jlens_overrides.standing(lens, "intervention")["approval_id"] == new
    listed = {e["approval_id"]: e for e in jlens_overrides.list_for("s") if e["lens_sha256"] == lens}
    assert listed[new]["standing"] is True and listed[new]["revoked_at"] is None
    assert listed[old]["standing"] is False
    _grant_row(lens, event="revoke", approval_id=new)
    assert jlens_overrides.standing(lens, "intervention") is None  # the old grant does not come back
