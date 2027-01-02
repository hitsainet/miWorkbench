"""069 FR-069.21, I69-D9 (FTASKS 9.7): `miserver_import_probe(mistudio_probe_id)` calls miWorkbench's
`send-to-miserver` route ONCE for v1 and v2 alike; the v1 answer is miServer's row exactly as before; a v2 answer
adds `head_state`, `weights`, `bytes_sent`, `weights_seconds` and `weights_bytes_per_s`; a v2 document passed inline is refused
(`definition_needs_weights_file`) and nothing is sent. Payload and call counts asserted on both clients."""
from __future__ import annotations

from tests.unit.test_probe_definition_handoff import (
    DOC,
    PM,
    ROW,
    SEND,
    _call,
    _posts,
    _register,
    _sends,
    send_report,
)

V2_KIND = "mistudio.probe-definition/v2"
V2_DOC = {"kind": V2_KIND, "name": "ssn-mlp", "provenance": {"probe_id": PM}}


def test_v2_by_id_calls_send_route_once():
    report = send_report(V2_DOC, import_answer={"id": ROW["id"], "name": "ssn-mlp", "head_state": "awaiting_weights"},
                         head_state="ready", weights_answer={"head_state": "ready", "head_bytes": 4096},
                         bytes_sent=4096, weights_seconds=0.512, weights_bytes_per_s=8000.0)
    registered = _register(miworkbench_answer=report)
    out = _call(registered, mistudio_probe_id=PM)
    assert _sends(registered[2]) == [(SEND.format(PM), {"on_conflict": "rename"})]
    assert _posts(registered[1]) == [], "the MCP pod posted to miServer itself"
    assert out["probe_id"] == out["id"] == ROW["id"]
    assert (out["head_state"], out["bytes_sent"], out["weights"]) == ("ready", 4096,
                                                                      {"head_state": "ready", "head_bytes": 4096})
    # 069 debt: the upload's measured time and rate reach the agent as miWorkbench recorded them.
    assert (out["weights_seconds"], out["weights_bytes_per_s"]) == (0.512, 8000.0)


def test_the_output_schema_declares_every_key_a_v2_answer_adds():
    """The tool's output-schema wrapper (`scripts/output_overlays.py`) names every key the v2 by-id answer adds beside
    miServer's import row, so an agent reading the schema learns of the upload's outcome."""
    from scripts.output_overlays import OVERLAYS

    overlay = OVERLAYS["miserver_import_probe"]
    report = send_report(V2_DOC, import_answer={"id": ROW["id"], "name": "ssn-mlp"}, weights_answer={},
                         bytes_sent=1, weights_seconds=0.5, weights_bytes_per_s=2.0)
    out = _call(_register(miworkbench_answer=report), mistudio_probe_id=PM)
    added = set(out) - set(report["import_answer"])
    assert added == {"probe_id", "head_state", "weights", "bytes_sent", "weights_seconds", "weights_bytes_per_s",
                     # 070 follow-up: the steer-parity sidecar's outcome, and what miServer still waits for.
                     "steer_parity_file", "steer_parity_state", "steer_parity", "steer_parity_bytes_sent",
                     "steer_parity_seconds", "steer_parity_bytes_per_s", "next", "next_steps"}
    # `next` is miServer's own `ProbeSummary.next` (the base schema explains it) and `next_steps` the result
    # language's; every other added key is the wrapper's.
    explained = set(overlay.wrapper.model_fields) | {"next", "next_steps"}
    assert added <= explained, added - explained


def test_v1_by_id_answer_unchanged():
    """The answer is miServer's import row with `probe_id` beside `id`, and nothing else (I69-D9)."""
    registered = _register(miworkbench_answer=send_report(DOC, import_answer={"id": ROW["id"], "name": "ssn"}))
    out = _call(registered, mistudio_probe_id=PM)
    assert out == {"id": ROW["id"], "name": "ssn", "probe_id": ROW["id"]}
    assert len(_sends(registered[2])) == 1


def test_inline_v2_refused():
    registered = _register()
    out = _call(registered, definition=V2_DOC)
    assert out["refused"] == "definition_needs_weights_file"
    assert out["next"][0]["tool"] == "miserver_import_probe"
    assert out["next"][0]["arguments"] == {"mistudio_probe_id": PM}
    assert _sends(registered[2]) == [] and _posts(registered[1]) == []


def test_a_miserver_refusal_relayed_by_miworkbench_reaches_the_agent():
    import pytest

    from src.mcp_server.client import BackendError

    detail = {"code": "miserver_refused", "step": "weights", "miserver_code": "PROBE_HEAD_TOO_LARGE",
              "message": "too large", "details": None, "miserver_probe_id": ROW["id"],
              "head_state": "awaiting_weights"}
    registered = _register(miworkbench_error=BackendError(413, detail))
    with pytest.raises(BackendError) as caught:
        _call(registered, mistudio_probe_id=PM)
    assert caught.value.status_code == 413 and caught.value.detail["miserver_code"] == "PROBE_HEAD_TOO_LARGE"


SIDECAR_REF = {"path": "ssn-mlp.steer-parity.safetensors", "sha256": "c" * 64, "bytes": 3000}


def test_a_barrier_answer_carries_the_sidecar_and_no_stale_next():
    """070 follow-up: the v2 answer adds the steer-parity sidecar's outcome. Its `next` is miServer's LAST `next`
    (null: nothing awaited), never the import answer's, which named the weights file already sent."""
    imported = {"id": ROW["id"], "name": "ssn-barrier", "head_state": "awaiting_weights",
                "steer_parity_state": "awaiting_sidecar",
                "next": {"route": f"PUT /api/probes/{ROW['id']}/weights", "tool": "miserver_upload_probe_weights",
                         "bytes": 4096, "file": "weights"}}
    report = send_report(V2_DOC, import_answer=imported, weights_answer={"head_state": "ready"}, bytes_sent=4096,
                         steer_parity_file=SIDECAR_REF, steer_parity_state="ready",
                         steer_parity_answer={"steer_parity_state": "ready"}, steer_parity_bytes_sent=3000,
                         steer_parity_seconds=0.1, steer_parity_bytes_per_s=30000.0)
    registered = _register(miworkbench_answer=report)
    out = _call(registered, mistudio_probe_id=PM)
    assert len(_sends(registered[2])) == 1 and _posts(registered[1]) == []
    assert (out["steer_parity_file"], out["steer_parity_state"], out["steer_parity_bytes_sent"]) == (
        SIDECAR_REF, "ready", 3000)
    assert out["steer_parity"] == {"steer_parity_state": "ready"}
    assert (out["steer_parity_seconds"], out["steer_parity_bytes_per_s"]) == (0.1, 30000.0)
    assert out["next"] is None and out["next_steps"] == []


def test_an_awaited_sidecar_names_the_upload_call_with_every_argument():
    """When miServer still waits for the sidecar after the send, `next_steps` is the ONE call that sends it, with the
    miWorkbench id and `file` miServer's own `next` cannot carry."""
    pending = {"route": f"PUT /api/probes/{ROW['id']}/weights?file=steer_parity",
               "tool": "miserver_upload_probe_weights", "bytes": 3000, "file": "steer_parity"}
    report = send_report(V2_DOC, import_answer={"id": ROW["id"], "name": "ssn-barrier"},
                         steer_parity_file=SIDECAR_REF, steer_parity_state="awaiting_sidecar", next=pending)
    out = _call(_register(miworkbench_answer=report), mistudio_probe_id=PM)
    assert out["next"] == pending
    assert out["next_steps"] == [{"tool": "miserver_upload_probe_weights",
                                  "args": {"probe_id": ROW["id"], "mistudio_probe_id": PM, "file": "steer_parity"},
                                  "why": out["next_steps"][0]["why"]}]
    assert "steer-parity" in out["next_steps"][0]["why"]
