"""Gap G-M (2026-12-19): recording the weights identity of an ACQUIRED J-lens.

An acquired lens (e.g. `llama-3.1-8b-instruct@neuronpedia`) records no weights identity, so its check reads
`not_checked` (warning `identity_unrecorded`) and it cannot be gated (D50); `revalidate_jlens_artifact` only re-checks
staged fits. `POST /api/v1/jlens/identity-records` (MCP `record_jlens_identity`, UI "Record identity") records the
operator's statement of the weights, marked as stated (`weights_identity_attestation`).

* the UI (no agent header) records at once; the identity check then reads `match` and the gate block's warning goes;
* a stated commit other than the loaded one reads `stale` naming `revision`: the record never claims a match;
* every agent, the MCP pod included, files ONE approval and records nothing; the approved re-call records once,
  naming the agent and the approval;
* refused before anything is filed: an unknown lens (404), a lens that already records an identity
  (`jlens_identity_recorded`: a fit's measured identity is never overwritten), a model not registered here
  (`jlens_identity_unreadable`);
* the tool is on the deployed registry and sends the route's payload, once per call.

Controls (record: 0xcc/reviews/debt_1219_2026-12-19.md): the route's registration, the gate dependency, the
already-recorded refusal, the tool's registration and the UI call removed, each RED.
"""
from __future__ import annotations

import json

import httpx
import pytest

from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import _model, registry  # noqa: F401 (fixture)

ROUTE = "/api/v1/jlens/identity-records"
AGENT = {"X-MiStudio-Agent": "claude-desktop"}
POD = {"X-MiStudio-Agent": "mcp"}


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _post(body, headers=None):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        return await client.post(ROUTE, json=body, headers=headers or {})


async def _approvals():
    from sqlalchemy import select

    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest

    async with AsyncSessionLocal() as fresh:
        return (await fresh.execute(select(AgentApprovalRequest))).scalars().all()


def _acquired(registry, repo_id):
    """An acquired lens: a config without `weights_identity`, as the acquisition writes it."""
    ref = make_artifact(registry, repo_id, identity=None)
    (ref.directory / "config.yaml").write_text("model: acquired\ntarget_layer: final\n")
    from src.services.jlens_artifact_service import JLensArtifactService

    return JLensArtifactService(registry).find(repo_id)


def _config(ref):
    from src.services.jspace_documents import read_config

    return read_config(ref.directory / "config.yaml")


@pytest.mark.asyncio
async def test_the_operator_records_an_acquired_lens_and_the_check_reads_match(async_session, registry):
    from src.services import jlens_identity

    ref = _acquired(registry, "org/acq")
    await _model(async_session, "org/acq")
    assert jlens_identity.lens_identity(ref) is None
    response = await _post({"slug": ref.slug, "reason": "the publisher's card names this model"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["identity_check"], body["changed"]) == ("match", [])
    assert body["attestation"]["basis"] == "operator_recorded" and body["attestation"]["by"] == "operator"
    assert body["attestation"]["revision_source"] == "loaded_weights" and body["attestation"]["approval_id"] is None
    config = _config(ref)
    assert config["model"] == "acquired" and config["target_layer"] == "final"  # the rest of the config is kept
    assert json.loads(config["weights_identity_attestation"])["reason"] == "the publisher's card names this model"
    assert jlens_identity.lens_identity(ref).revision == "a" * 40
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        listed = (await client.get("/api/v1/jlens/artifacts")).json()
    block = next(a for a in listed if a["slug"] == ref.slug)["gate"]
    assert block["identity_check"] == "match" and "identity_unrecorded" not in block["warnings"], block


@pytest.mark.asyncio
async def test_a_stated_commit_other_than_the_loaded_one_reads_stale(async_session, registry):
    ref = _acquired(registry, "org/other")
    await _model(async_session, "org/other")
    response = await _post({"slug": ref.slug, "reason": "card", "revision": "b" * 40})
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["identity_check"], body["changed"]) == ("stale", ["revision"])
    assert body["identity"]["revision"] == "b" * 40 and body["attestation"]["revision_source"] == "stated"


@pytest.mark.asyncio
async def test_a_lens_that_records_an_identity_is_refused_and_unchanged(async_session, registry):
    ref = make_artifact(registry, "org/fitted")
    await _model(async_session, "org/fitted")
    before = (ref.directory / "config.yaml").read_bytes()
    response = await _post({"slug": ref.slug, "reason": "r", "revision": "c" * 40})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "jlens_identity_recorded"
    assert (ref.directory / "config.yaml").read_bytes() == before


@pytest.mark.asyncio
async def test_refusals_come_before_anything_is_filed(async_session, registry):
    ref = _acquired(registry, "org/nomodel")  # no model row registered
    unregistered = await _post({"slug": ref.slug, "reason": "r"}, POD)
    assert unregistered.status_code == 409, unregistered.text
    assert unregistered.json()["detail"]["code"] == "jlens_identity_unreadable"
    unknown = await _post({"slug": "nope", "reason": "r"}, POD)
    assert unknown.status_code == 404
    fitted = make_artifact(registry, "org/measured")  # a fit's measured identity
    await _model(async_session, "org/measured")
    recorded = await _post({"slug": fitted.slug, "reason": "r"}, POD)
    assert recorded.status_code == 409 and recorded.json()["detail"]["code"] == "jlens_identity_recorded"
    assert await _approvals() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("headers", [AGENT, POD], ids=["agent", "mcp-pod"])
async def test_an_agents_call_files_one_approval_and_records_nothing(async_session, registry, headers):
    from src.services import jlens_identity

    ref = _acquired(registry, "org/agent")
    await _model(async_session, "org/agent")
    response = await _post({"slug": ref.slug, "reason": "card"}, headers)
    assert response.status_code == 202 and response.headers["X-MiStudio-Approval"] == "pending", response.text
    assert (response.json()["status"], response.json()["action"]) == ("pending_approval", "record_jlens_identity")
    (row,) = await _approvals()
    assert (row.tool_name, row.status, row.payload["slug"]) == ("record_jlens_identity", "pending", ref.slug)
    assert jlens_identity.lens_identity(ref) is None


@pytest.mark.asyncio
async def test_the_approved_recall_records_once_naming_the_agent_and_the_approval(async_session, registry):
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER

    ref = _acquired(registry, "org/approved")
    await _model(async_session, "org/approved")
    body = {"slug": ref.slug, "reason": "card"}
    rid = (await _post(body, POD)).json()["approval_request_id"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as operator:
        assert (await operator.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
    response = await _post(body, {**POD, APPROVAL_REQUEST_HEADER: rid})
    assert response.status_code == 200, response.text
    attestation = response.json()["attestation"]
    assert (attestation["by"], attestation["approval_id"]) == ("agent:mcp", rid)
    (row,) = await _approvals()
    assert row.status == "consumed"


@pytest.mark.asyncio
async def test_an_unrecorded_refusal_names_the_record_tool_next(async_session, registry):
    from src.services import jlens_gate

    refusal = jlens_gate.identity_unrecorded_refusal(slug="org--x@neuronpedia", model_id="m1", what="A gate record")
    assert [n["tool"] for n in refusal.next] == ["record_jlens_identity", "fit_jlens_artifact"]
    assert refusal.next[0]["arguments"] == {"slug": "org--x@neuronpedia"}


def test_the_live_route_gates_every_agent():
    from src.core.approval_gate import EVERY_AGENT, _flat_dependencies, iter_routes
    from src.main import app

    found = [dep.call for path, route in iter_routes(app) if path == ROUTE and "POST" in route.methods
             for dep in _flat_dependencies(route.dependant) if getattr(dep.call, "is_require_consumed_approval", False)]
    assert len(found) == 1, found
    assert (found[0].approval_action, found[0].exempt_agents) == ("record_jlens_identity", EVERY_AGENT)


def test_the_action_is_route_filed_and_caller_executed():
    from src.api.v1.endpoints.mcp_approvals import APPROVABLE_TOOLS, REST_GATED_ACTIONS, Execution

    assert "record_jlens_identity" in REST_GATED_ACTIONS
    assert APPROVABLE_TOOLS["record_jlens_identity"][0] is Execution.CALLER


def test_the_tool_is_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "record_jlens_identity" in deployed_tools(monkeypatch)


def test_the_live_tool_posts_the_routes_payload_once_per_call(monkeypatch):
    from src.core.approval_gate import PendingApproval, pending_approval_body
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER
    from tests.support import result_language_drive as drive

    pending = pending_approval_body(PendingApproval("ar_1", "record_jlens_identity",
                                                    {"_method": "POST", "_route": ROUTE}))
    args = {"slug": "org--m@neuronpedia", "reason": "card", "revision": "d" * 40}
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/identity-records$", status=202, body=pending)
        mcp = drive.build("read,jlens")
        first = drive.call(mcp, "record_jlens_identity", args)
        again = drive.call(mcp, "record_jlens_identity", {**args, "approval_request_id": "ar_1"})
    assert not first.is_error, first.content
    sent = router.calls("POST", r"/jlens/")
    assert [r.url.path for r in sent] == [ROUTE] * 2
    assert router.body(sent[0]) == {"slug": "org--m@neuronpedia", "reason": "card", "revision": "d" * 40}
    assert APPROVAL_REQUEST_HEADER.lower() not in {k.lower() for k in sent[0].headers}
    assert sent[1].headers[APPROVAL_REQUEST_HEADER] == "ar_1"
    assert first.structured_content["approval"]["decide_in"] == "miworkbench"
    assert not again.is_error, again.content


@pytest.mark.asyncio
async def test_the_lens_is_judged_by_the_model_row_whose_weights_are_on_disk(async_session, registry, tmp_path):
    """CI 2026-12-20 (the override case's 409): with two rows naming one repo, the first in table order judged the
    lens even when its weights were gone. The row whose weights are on disk wins. Control: the sort removed -> RED."""
    from src.api.v1.endpoints.jlens import _model_for_lens
    from src.models.model import Model, ModelStatus, QuantizationFormat

    ref = make_artifact(registry, "org/twice")
    on_disk = tmp_path / "weights"
    on_disk.mkdir()
    for ident, path in (("m_gone", str(tmp_path / "deleted")), ("m_here", str(on_disk))):
        async_session.add(Model(id=ident, name="org/twice", repo_id="org/twice", architecture="llama",
                                params_count=1, quantization=QuantizationFormat.FP16, status=ModelStatus.READY,
                                file_path=path))
        await async_session.commit()
    assert (await _model_for_lens(async_session, ref)).id == "m_here"
