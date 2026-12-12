"""050 P4 task 4.7 (FR-050.19, FR-050.32): the gate block an agent reads is the block the REST routes answer, field for
field.

The REST answers come from the real app (`GET /jlens/artifacts/{slug}/gate`, `GET /jlens/artifacts`) on real lens
files and gate records; those exact bodies are then served to the LIVE MCP tools (`get_jlens_gate`,
`list_jlens_artifacts`) through scripted HTTP, and each tool's structured answer must carry every REST field with the
same value (the gate block whole). A tool or an output schema that dropped or renamed a field of the block fails here.

Controls (050_implementation_controls, P4 4.7): the listing's `gate=` stamp removed (REST side), and the MCP tool's
route changed (MCP side).
"""
from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path

import pytest

from src.services.jlens_identity import clear_digest_cache
from tests.support import result_language_drive as drive
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate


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

    async_session.add(Model(id=f"m_{uuid.uuid4().hex[:12]}", name=repo_id, repo_id=repo_id, architecture="llama",
                            params_count=1, quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.commit()


def _through_mcp(monkeypatch, slug: str, gate_body, listing) -> tuple[dict, dict]:
    """`gate_body` None: the gate route answers null, which the scripted transport cannot send as a body, so only the
    listing is driven (the null gate answer's `{}` is the client's, `client.py`, tested with it)."""
    with drive.routed(monkeypatch) as router:
        if gate_body is not None:
            router.on("GET", rf"/api/v1/jlens/artifacts/{slug}/gate$", status=200, body=gate_body)
        router.on("GET", r"/api/v1/jlens/artifacts$", status=200, body=listing)
        mcp = drive.build("read,jlens")
        gate = drive.call(mcp, "get_jlens_gate", {"slug": slug}) if gate_body is not None else None
        listed = drive.call(mcp, "list_jlens_artifacts", {})
        if gate_body is not None:
            assert len(router.calls("GET", rf"/api/v1/jlens/artifacts/{slug}/gate$")) == 1
        assert len(router.calls("GET", r"/api/v1/jlens/artifacts$")) == 1
    assert gate is None or not gate.is_error, gate.content
    assert not listed.is_error, listed.content
    return (gate.structured_content if gate is not None else None), listed.structured_content


def _carries(rest: dict, mcp: dict) -> None:
    """Every REST field, with its value, in the MCP answer (the result language may add its own keys beside them)."""
    for key, value in rest.items():
        assert key in mcp, key
        assert json.dumps(mcp[key], sort_keys=True) == json.dumps(value, sort_keys=True), key


@pytest.mark.asyncio
@pytest.mark.parametrize("state", ["go", "no_go", "go_at_larger_scale", "none"])
async def test_the_mcp_gate_answers_equal_the_rest_answers(client, async_session, registry, monkeypatch, state):
    repo_id = f"org/mcpgate{state.replace('_', '')}{uuid.uuid4().hex[:4]}"
    ref = make_artifact(registry, repo_id)
    if state != "none":
        record_gate(ref, state)
    await _model(async_session, repo_id)
    gate_rest = (await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/gate")).json()
    listing_rest = (await client.get("/api/v1/jlens/artifacts")).json()
    block = next(a["gate"] for a in listing_rest if a["slug"] == ref.slug)
    assert block["state"] == state and block["lens_sha256"]

    gate_mcp, listed_mcp = await asyncio.to_thread(_through_mcp, monkeypatch, ref.slug, gate_rest, listing_rest)

    if state == "none":
        assert gate_rest is None and gate_mcp is None  # v1: no recorded gate answers null; the block is listed
    else:
        _carries(gate_rest, gate_mcp)
        assert gate_mcp["gate"] == block
    rows = listed_mcp["result"]
    assert len(rows) == len(listing_rest)
    for rest_row, mcp_row in zip(listing_rest, rows):
        _carries(rest_row, mcp_row)
    assert next(r for r in rows if r["slug"] == ref.slug)["gate"] == block
