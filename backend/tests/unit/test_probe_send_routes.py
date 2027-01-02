"""069 FR-069.21 (FTASKS 7.3, 7.4; FTID §7 item 8f): the two send routes, live in the app, through the real service
against a stub miServer. Each route calls the service once and answers miServer verbatim; the refusals keep
miServer's status and code; a transport failure is 502 `miserver_send_failed` with its step and bytes sent; a probe
with no built definition answers the definition route's 409 and sends nothing."""
from __future__ import annotations

import json
import uuid

import pytest

from src.services import miserver_probe_send as send
from src.services import miserver_read
from tests.unit.test_miserver_probe_send import V1_DOC, FakeClock, StubMiServer, _v2_doc, _weights


async def _probe(session, definition_path) -> str:
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.model import Model, ModelStatus
    from src.models.probe_monitor import ProbeMonitor, ProbeMonitorDataset, ProbeMonitorRun

    model = Model(id=f"m_{uuid.uuid4().hex[:12]}", name="m", status=ModelStatus.READY, file_path="/x",
                  architecture="LlamaForCausalLM", params_count=1)
    dataset = Dataset(id=uuid.uuid4(), name="d", source="local", status=DatasetStatus.READY, raw_path="/x",
                      extra_metadata={})
    session.add_all([model, dataset])
    await session.flush()
    view = ProbeMonitorDataset(name="v", dataset_id=dataset.id, input_column="t", label_column="l",
                               label_mapping={"1": "positive", "0": "negative"}, role="train", counts={})
    session.add(view)
    await session.flush()
    run = ProbeMonitorRun(id=f"pmr_{uuid.uuid4().hex[:12]}", model_id=model.id, train_dataset_id=view.id,
                          eval_dataset_ids=[], config={}, status="completed")
    session.add(run)
    await session.flush()
    probe = ProbeMonitor(run_id=run.id, layer=1, rule="mean", rule_params={}, variant="dense", val_metrics={},
                         definition_path=None if definition_path is None else str(definition_path))
    session.add(probe)
    await session.commit()
    return probe.id


@pytest.fixture
def stub(monkeypatch):
    from src.core.config import settings

    holder = {"server": StubMiServer()}
    monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    monkeypatch.setattr(miserver_read, "_transport_factory", lambda: holder["server"])
    return holder


def _v2_files(tmp_path, size=5000):
    weights, sha = _weights(tmp_path, size)
    definition = tmp_path / "def.probe.json"
    definition.write_text(json.dumps(_v2_doc(weights.name, size, sha)))
    return definition, sha


def test_both_routes_are_live():
    from src.core.approval_gate import iter_routes
    from src.main import app

    live = {(p, m) for p, r in iter_routes(app) for m in (r.methods or ())}
    for suffix in ("send-to-miserver", "send-weights-to-miserver"):
        assert (f"/api/v1/probe-monitors/probes/{{probe_id}}/{suffix}", "POST") in live, suffix


@pytest.mark.asyncio
async def test_send_route_calls_service_once(client, async_session, stub, tmp_path, monkeypatch):
    """The route reaches the service exactly once with the stored document; the answer is miServer's, verbatim."""
    definition, sha = _v2_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    seen = []
    real = send.send

    async def spy(built, *, client, on_conflict):
        seen.append((built.document, built.weights_path.name, on_conflict))
        return await real(built, client=client, on_conflict=on_conflict)

    monkeypatch.setattr(send, "send", spy)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver", json={"on_conflict": "fail"})
    assert r.status_code == 200, r.text
    assert seen == [(json.loads(definition.read_text()), "ssn-mlp.safetensors", "fail")]
    body = r.json()
    assert (body["probe_id"], body["miserver_probe_id"], body["head_state"], body["bytes_sent"]) == (
        probe_id, "pr_000000000077", "ready", 5000)
    assert body["definition_kind"] == "mistudio.probe-definition/v2"
    assert body["import_answer"]["head_state"] == "awaiting_weights"
    # The import answer's `next` named the weights file; after the PUT the report carries miServer's LAST `next`,
    # so a send that left nothing awaited says null, never the stale step.
    assert body["weights_answer"]["head_bytes"] == 5000 and body["next"] is None
    assert body["import_answer"].get("next"), "the stub's import answer must name the weights, or this proves nothing"
    assert [c["method"] for c in stub["server"].calls] == ["POST", "PUT"]


@pytest.mark.asyncio
async def test_send_route_without_a_body_renames(client, async_session, stub, tmp_path):
    definition = tmp_path / "v1.probe.json"
    definition.write_text(json.dumps(V1_DOC))
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver")
    assert r.status_code == 200, r.text
    assert [c["params"] for c in stub["server"].calls] == [{"on_conflict": "rename"}]
    body = r.json()
    assert body["weights_answer"] is None
    # No weights were sent, so nothing was timed: both measurements are present and null.
    assert (body["weights_seconds"], body["weights_bytes_per_s"]) == (None, None)


@pytest.mark.asyncio
async def test_both_routes_answer_the_measured_upload(client, async_session, stub, tmp_path, monkeypatch):
    """069 debt: each route's answer carries the weights `PUT`'s elapsed seconds and bytes per second, as the service
    measured them (a fake clock: 2.5 s for 5000 bytes → 2000.0 B/s)."""
    definition, _ = _v2_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    for suffix, body, seen in (("send-to-miserver", {}, [1, 2]),
                               ("send-weights-to-miserver", {"miserver_probe_id": "pr_abc"}, [0, 1])):
        stub["server"] = StubMiServer()
        clock = FakeClock(stub, seconds=2.5)
        monkeypatch.setattr(send, "_clock", clock)
        r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/{suffix}", json=body)
        assert r.status_code == 200, (suffix, r.text)
        answer = r.json()
        assert (answer["bytes_sent"], answer["weights_seconds"], answer["weights_bytes_per_s"]) == (
            5000, 2.5, 2000.0), suffix
        assert clock.seen == seen, suffix


@pytest.mark.asyncio
async def test_awaiting_weights_after_a_refused_put_names_the_resend(client, async_session, stub, tmp_path):
    stub["server"] = StubMiServer(refuse=("weights", 507, "INSUFFICIENT_STORAGE"))
    definition, _ = _v2_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver", json={})
    assert r.status_code == 507, r.text
    detail = r.json()["detail"]
    assert (detail["code"], detail["miserver_code"], detail["step"]) == (
        "miserver_refused", "INSUFFICIENT_STORAGE", "weights")
    assert (detail["miserver_probe_id"], detail["head_state"]) == ("pr_000000000077", "awaiting_weights")


@pytest.mark.asyncio
async def test_transport_failure_is_502_with_step(client, async_session, stub, tmp_path):
    stub["server"] = StubMiServer(fail_at="weights")
    definition, _ = _v2_files(tmp_path, size=3 << 20)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver", json={})
    assert r.status_code == 502, r.text
    detail = r.json()["detail"]
    assert (detail["code"], detail["step"]) == ("miserver_send_failed", "weights")
    assert detail["bytes_sent"] >= send.CHUNK_BYTES


@pytest.mark.asyncio
async def test_unbuilt_definition_is_409_and_sends_nothing(client, async_session, stub):
    probe_id = await _probe(async_session, None)
    for suffix, body in (("send-to-miserver", {}), ("send-weights-to-miserver", {"miserver_probe_id": "pr_1"})):
        r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/{suffix}", json=body)
        assert r.status_code == 409, r.text
    assert stub["server"].calls == []


@pytest.mark.asyncio
async def test_send_weights_route_puts_once(client, async_session, stub, tmp_path, monkeypatch):
    definition, sha = _v2_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-weights-to-miserver",
                          json={"miserver_probe_id": "pr_abc"})
    assert r.status_code == 200, r.text
    [put] = stub["server"].calls
    assert (put["method"], put["path"], put["bytes"], put["sha256"]) == ("PUT", "/api/probes/pr_abc/weights", 5000,
                                                                          sha)
    body = r.json()
    assert (body["miserver_probe_id"], body["head_state"], body["import_answer"]) == ("pr_abc", "ready", None)


@pytest.mark.asyncio
async def test_send_weights_on_v1_is_404_and_sends_nothing(client, async_session, stub, tmp_path):
    definition = tmp_path / "v1.probe.json"
    definition.write_text(json.dumps(V1_DOC))
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-weights-to-miserver",
                          json={"miserver_probe_id": "pr_abc"})
    assert r.status_code == 404, r.text
    assert r.json()["detail"]["code"] == "definition_weights_absent"
    assert stub["server"].calls == []


@pytest.mark.asyncio
async def test_not_configured_is_503(client, async_session, monkeypatch, tmp_path):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miserver_api_url", "")
    definition = tmp_path / "v1.probe.json"
    definition.write_text(json.dumps(V1_DOC))
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver", json={})
    assert r.status_code == 503 and r.json()["detail"]["code"] == "miserver_not_configured"


# ── 070 follow-up: the steer-parity sidecar through both routes (miServer 056 FR-056.64) ───────────────────────────


def _barrier_files(tmp_path):
    from tests.unit.test_miserver_probe_send import _barrier_built

    built, pins = _barrier_built(tmp_path)
    return tmp_path / "pm_b.probe.json", pins


@pytest.mark.asyncio
async def test_send_route_reports_the_sidecar(client, async_session, stub, tmp_path):
    """One POST: the import, the weights file, then the sidecar `?file=steer_parity`; the report names the sidecar the
    definition carries, miServer's state of it and the bytes sent, and `next` null (nothing left)."""
    stub["server"] = StubMiServer(steer_parity_state="awaiting_sidecar", sidecar_bytes=3000)
    definition, pins = _barrier_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver", json={})
    assert r.status_code == 200, r.text
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights", "steer_parity"]
    body = r.json()
    assert body["steer_parity_file"] == {"path": "ssn-mlp.steer-parity.safetensors", "sha256": pins["parity_sha"],
                                         "bytes": pins["parity_size"]}
    assert (body["head_state"], body["steer_parity_state"], body["steer_parity_bytes_sent"], body["next"]) == (
        "ready", "ready", pins["parity_size"], None)
    assert body["steer_parity_answer"]["steer_parity_state"] == "ready"


@pytest.mark.asyncio
async def test_a_refused_sidecar_keeps_miservers_status_and_says_what_it_holds(client, async_session, stub, tmp_path):
    stub["server"] = StubMiServer(steer_parity_state="awaiting_sidecar", sidecar_bytes=3000,
                                  refuse=("steer_parity", 413, "PROBE_HEAD_TOO_LARGE"))
    definition, _ = _barrier_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-to-miserver", json={})
    assert r.status_code == 413, r.text
    detail = r.json()["detail"]
    assert (detail["code"], detail["miserver_code"], detail["step"]) == (
        "miserver_refused", "PROBE_HEAD_TOO_LARGE", "steer_parity")
    assert detail["details"]["file"] == "steer_parity"
    assert (detail["miserver_probe_id"], detail["head_state"], detail["steer_parity_state"]) == (
        "pr_000000000077", "ready", "awaiting_sidecar")


@pytest.mark.asyncio
async def test_send_weights_route_sends_the_sidecar_with_its_query(client, async_session, stub, tmp_path):
    """`file: steer_parity` → exactly ONE `PUT /api/probes/{id}/weights?file=steer_parity` carrying the sidecar's bytes;
    the weights file is not sent. Control (070 follow-up): the route's `send_steer_parity` branch removed → red."""
    stub["server"] = StubMiServer(steer_parity_state="awaiting_sidecar", sidecar_bytes=3000)
    definition, pins = _barrier_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-weights-to-miserver",
                          json={"miserver_probe_id": "pr_abc", "file": "steer_parity"})
    assert r.status_code == 200, r.text
    [put] = stub["server"].calls
    assert (put["method"], put["path"], put["params"], put["bytes"], put["sha256"]) == (
        "PUT", "/api/probes/pr_abc/weights", {"file": "steer_parity"}, pins["parity_size"], pins["parity_sha"])
    body = r.json()
    assert (body["steer_parity_state"], body["steer_parity_bytes_sent"], body["bytes_sent"]) == (
        "ready", pins["parity_size"], 0)
    assert (body["weights_answer"], body["import_answer"]) == (None, None)


@pytest.mark.asyncio
async def test_send_weights_route_refuses_a_sidecar_the_definition_does_not_name(client, async_session, stub,
                                                                                  tmp_path):
    definition, _ = _v2_files(tmp_path)
    probe_id = await _probe(async_session, definition)
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-weights-to-miserver",
                          json={"miserver_probe_id": "pr_abc", "file": "steer_parity"})
    assert r.status_code == 404, r.text
    assert r.json()["detail"]["code"] == "definition_weights_absent"
    assert stub["server"].calls == []
    r = await client.post(f"/api/v1/probe-monitors/probes/{probe_id}/send-weights-to-miserver",
                          json={"miserver_probe_id": "pr_abc", "file": "head"})
    assert r.status_code == 422 and stub["server"].calls == []
