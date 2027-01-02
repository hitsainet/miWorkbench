"""Demo gap G4 (2026-12-19): `miserver_load_model` names the card by UUID.

miServer's `POST /api/models/{id}/load` takes an optional `gpu_uuid` ("GPU-…") in its body, validates it against its
live cards, refuses an unknown one with 422 `GPU_UUID_UNKNOWN` (the live UUIDs in `details`) and may still answer a
pending approval. The relay passes the UUID through unchanged, beside a context ceiling when both are named, and sends
no body when neither is (miServer's automatic placement). An index is never accepted: the argument's pattern refuses it
before anything is sent.

Wiring control (recorded in the commit): drop `load_body["gpu_uuid"] = gpu_uuid` from the relay -> the body tests fail.
"""
from __future__ import annotations

import pytest

from tests.unit.test_miserver_context_ceiling import LOAD, _MiServer, _pending, _requests, live  # noqa: F401

UUID = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"


def test_the_load_tool_takes_a_uuid_never_an_index(live):
    _call, names, tools = live(_MiServer())
    assert names.count("miserver_load_model") == 1
    prop = tools["miserver_load_model"].input_schema["properties"]["gpu_uuid"]
    assert "GPU-" in prop.get("description", "") and "index" in prop["description"]
    assert "gpu_uuid" not in tools["miserver_load_model"].input_schema.get("required", [])


def test_a_named_card_is_the_load_body_once(live):
    miserver = _MiServer()
    call, _, _ = live(miserver)
    result = call("miserver_load_model", {"model_id": 7, "gpu_uuid": UUID})
    assert result["status"] == "pending" and result["decide_in"] == "miserver"
    assert _requests(miserver) == [("GET", "/api/approvals/actions"), LOAD]
    assert miserver.seen[1]["body"] == {"gpu_uuid": UUID}


def test_a_card_and_a_ceiling_travel_together(live):
    miserver = _MiServer()
    call, _, _ = live(miserver)
    call("miserver_load_model", {"model_id": 7, "gpu_uuid": UUID, "context_ceiling": "max"})
    loads = [r for r in miserver.seen if (r["method"], r["path"]) == LOAD]
    assert len(loads) == 1 and loads[0]["body"] == {"context_ceiling": "max", "gpu_uuid": UUID}


def test_no_card_sends_no_body(live):
    miserver = _MiServer()
    call, _, _ = live(miserver)
    call("miserver_load_model", {"model_id": 7})
    assert _requests(miserver) == [("GET", "/api/approvals/actions"), LOAD]
    assert miserver.seen[1]["raw"] == b""


@pytest.mark.parametrize("bad", ["0", "1", "cuda:0", "247aa582"])
def test_an_index_or_a_bare_id_never_leaves(live, bad):
    miserver = _MiServer()
    call, _, _ = live(miserver)
    try:
        result = call("miserver_load_model", {"model_id": 7, "gpu_uuid": bad})
    except Exception as exc:  # noqa: BLE001 - the SDK's argument validation raises
        assert "gpu_uuid" in str(exc)
    else:
        assert "gpu_uuid" in str(result), result
    assert miserver.seen == []


def test_miservers_unknown_uuid_reaches_the_agent_with_the_live_uuids(live):
    body = {"success": False, "data": None, "error": {
        "code": "GPU_UUID_UNKNOWN", "message": "no card GPU-dead on this node",
        "details": {"gpu_uuid": "GPU-dead", "live_gpu_uuids": [UUID]}}}
    miserver = _MiServer(status=422, body=body)
    call, _, _ = live(miserver)
    result = call("miserver_load_model", {"model_id": 7, "gpu_uuid": "GPU-dead"})
    assert result == {"refused": "millm_refused", "status_code": 422, "code": "GPU_UUID_UNKNOWN",
                      "message": "no card GPU-dead on this node",
                      "details": {"gpu_uuid": "GPU-dead", "live_gpu_uuids": [UUID]}}
    assert _requests(miserver) == [("GET", "/api/approvals/actions"), LOAD]
