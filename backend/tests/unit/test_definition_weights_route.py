"""`GET /probe-monitors/probes/{id}/definition/weights` and the v2 export zip (069 FR-069.12, FTASKS 7.1, I69-D4).

Through the REAL routes: the weights route streams the file the document names, after checking its SHA-256 against
the document (409 `definition_weights_mismatch` otherwise); a v1 or unbuilt definition has no weights file (404
`definition_weights_absent`). The v2 export is one zip (document + weights) with both digests in headers.

Controls (0xcc/reviews/069_implementation_controls_2026-12-27.md, section `build`, §7 item 7): the SHA-256 comparison
in `verified_weights` removed → `test_weights_mismatch_is_409` red.
"""
from __future__ import annotations

import hashlib
import io
import json
import uuid
import zipfile

import pytest

pytestmark = pytest.mark.asyncio

API = "/api/v1/probe-monitors"


async def _probe(session, definition_path=None):
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.model import Model, ModelStatus
    from src.models.probe_monitor import ProbeMonitor, ProbeMonitorDataset, ProbeMonitorRun

    model = Model(id=f"m_{uuid.uuid4().hex[:12]}", name="tiny", status=ModelStatus.READY,
                  file_path="/x", architecture="LlamaForCausalLM", params_count=1)
    dataset = Dataset(id=uuid.uuid4(), name="d", source="local", status=DatasetStatus.READY,
                      raw_path="/x", extra_metadata={})
    session.add_all([model, dataset])
    await session.flush()
    view = ProbeMonitorDataset(name="train view", dataset_id=dataset.id, input_column="i", label_column="l",
                               label_mapping={"1": "positive"}, role="train", counts={"positive": 3, "negative": 3})
    session.add(view)
    await session.flush()
    run = ProbeMonitorRun(model_id=model.id, train_dataset_id=view.id, eval_dataset_ids=[], config={},
                          status="completed")
    session.add(run)
    await session.flush()
    probe = ProbeMonitor(run_id=run.id, layer=1, rule="mean", rule_params={}, val_metrics={},
                         architecture="mlp", definition_path=definition_path)
    session.add(probe)
    await session.commit()
    return probe


def _write_v2(tmp_path, probe_id, weights: bytes, *, stated_sha=None):
    name = f"{probe_id}.weights.safetensors"
    (tmp_path / name).write_bytes(weights)
    document = {"kind": "mistudio.probe-definition/v2", "name": "p",
                "head": {"weights_file": {"format": "safetensors", "path": name,
                                          "sha256": stated_sha or hashlib.sha256(weights).hexdigest(),
                                          "bytes": len(weights), "tensors": []}}}
    path = tmp_path / f"{probe_id}.probe.json"
    path.write_text(json.dumps(document, indent=2))
    return path


async def _v2_probe(session, tmp_path, weights=b"\x08" * 4096, *, stated_sha=None):
    probe = await _probe(session)
    probe.definition_path = str(_write_v2(tmp_path, probe.id, weights, stated_sha=stated_sha))
    await session.commit()
    return probe


async def test_weights_bytes_and_header_equal_the_file(client, async_session, tmp_path):
    weights = bytes(range(256)) * 64
    probe = await _v2_probe(async_session, tmp_path, weights)
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 200, r.text
    assert r.content == weights
    assert r.headers["x-weights-sha256"] == hashlib.sha256(weights).hexdigest()
    assert r.headers["content-type"] == "application/octet-stream"
    assert f"{probe.id}.weights.safetensors" in r.headers["content-disposition"]


async def test_weights_mismatch_is_409(client, async_session, tmp_path):
    probe = await _v2_probe(async_session, tmp_path, stated_sha="ab" * 32)
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 409, r.text
    assert r.json()["detail"]["code"] == "definition_weights_mismatch"


async def test_v1_definition_has_no_weights_404(client, async_session, tmp_path):
    probe = await _probe(async_session)
    path = tmp_path / f"{probe.id}.probe.json"
    path.write_text(json.dumps({"kind": "mistudio.probe-definition/v1", "head": {"weights": [0.1]}}))
    probe.definition_path = str(path)
    await async_session.commit()
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 404, r.text
    assert r.json()["detail"]["code"] == "definition_weights_absent"


async def test_unbuilt_definition_has_no_weights_404(client, async_session):
    probe = await _probe(async_session)
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 404, r.text
    assert r.json()["detail"]["code"] == "definition_weights_absent"


async def test_a_missing_weights_file_is_404(client, async_session, tmp_path):
    probe = await _v2_probe(async_session, tmp_path)
    (tmp_path / f"{probe.id}.weights.safetensors").unlink()
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 404 and r.json()["detail"]["code"] == "definition_weights_absent"


async def test_v2_export_is_a_zip_of_both_files_with_both_digests(client, async_session, tmp_path):
    weights = b"\x01\x02" * 5000
    probe = await _v2_probe(async_session, tmp_path, weights)
    document = (tmp_path / f"{probe.id}.probe.json").read_bytes()
    r = await client.get(f"{API}/probes/{probe.id}/export")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"] == "application/zip"
    assert r.headers["x-definition-sha256"] == hashlib.sha256(document).hexdigest()
    assert r.headers["x-weights-sha256"] == hashlib.sha256(weights).hexdigest()
    with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
        assert sorted(archive.namelist()) == sorted([f"{probe.id}.probe.json", f"{probe.id}.weights.safetensors"])
        assert archive.read(f"{probe.id}.probe.json") == document
        assert archive.read(f"{probe.id}.weights.safetensors") == weights
    # The temporary zip is deleted once sent.
    assert not list(tmp_path.glob("*.zip.tmp"))


async def test_v2_export_refuses_a_mismatched_file(client, async_session, tmp_path):
    probe = await _v2_probe(async_session, tmp_path, stated_sha="cd" * 32)
    r = await client.get(f"{API}/probes/{probe.id}/export")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "definition_weights_mismatch"


async def test_v1_export_is_still_the_json(client, async_session, tmp_path):
    probe = await _probe(async_session)
    path = tmp_path / f"{probe.id}.probe.json"
    path.write_text(json.dumps({"kind": "mistudio.probe-definition/v1"}))
    probe.definition_path = str(path)
    await async_session.commit()
    r = await client.get(f"{API}/probes/{probe.id}/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/json"
    assert r.content == path.read_bytes()


async def test_a_failed_zip_leaves_no_temporary_file(async_session, tmp_path, monkeypatch):
    """Review 069-BC: the export zip is written to a temporary file beside the definition; a write that fails part way
    (a full disk while copying a large weights file) removes it. Dropping that cleanup left the suite green, and each
    failed export would leave up to a whole head's bytes behind."""
    from src.services import probe_definition_files as files

    probe = await _v2_probe(async_session, tmp_path)
    real = zipfile.ZipFile.write

    def full_disk(self, filename, arcname=None, *a, **k):
        if str(filename).endswith(".safetensors"):
            raise OSError(28, "No space left on device")
        return real(self, filename, arcname, *a, **k)

    monkeypatch.setattr(zipfile.ZipFile, "write", full_disk)
    with pytest.raises(OSError):
        files.export_zip(probe)
    assert list(tmp_path.glob("*.zip.tmp")) == []


# ── 070 FTASKS 10.4: a steerable barrier's third file, the steer-parity sidecar ─────────────────────────────────────


async def _barrier_probe(session, tmp_path, *, parity=b"\x07" * 2048, stated_parity_sha=None):
    weights = b"\x08" * 4096
    probe = await _probe(session)
    path = _write_v2(tmp_path, probe.id, weights)
    document = json.loads(path.read_text())
    name = f"{probe.id}.steer-parity.safetensors"
    (tmp_path / name).write_bytes(parity)
    document["steering"] = {"parity_file": {"format": "safetensors", "path": name,
                                            "sha256": stated_parity_sha or hashlib.sha256(parity).hexdigest(),
                                            "bytes": len(parity), "tensors": []}}
    path.write_text(json.dumps(document, indent=2))
    probe.definition_path = str(path)
    await session.commit()
    return probe, weights, parity


async def test_steer_parity_route_serves_the_sidecar(client, async_session, tmp_path):
    probe, _weights, parity = await _barrier_probe(async_session, tmp_path)
    r = await client.get(f"{API}/probes/{probe.id}/definition/steer-parity")
    assert r.status_code == 200, r.text
    assert r.content == parity
    assert r.headers["x-steer-parity-sha256"] == hashlib.sha256(parity).hexdigest()
    assert f"{probe.id}.steer-parity.safetensors" in r.headers["content-disposition"]


async def test_steer_parity_mismatch_is_409_everywhere(client, async_session, tmp_path):
    probe, _weights, _parity = await _barrier_probe(async_session, tmp_path, stated_parity_sha="ab" * 32)
    for route in ("definition/steer-parity", "definition/weights", "export"):
        r = await client.get(f"{API}/probes/{probe.id}/{route}")
        assert r.status_code == 409 and r.json()["detail"]["code"] == "definition_weights_mismatch", route


async def test_no_steering_block_has_no_sidecar_404(client, async_session, tmp_path):
    probe = await _v2_probe(async_session, tmp_path)
    r = await client.get(f"{API}/probes/{probe.id}/definition/steer-parity")
    assert r.status_code == 404 and r.json()["detail"]["code"] == "definition_weights_absent"


async def test_barrier_export_is_a_zip_of_three_files(client, async_session, tmp_path):
    probe, weights, parity = await _barrier_probe(async_session, tmp_path)
    r = await client.get(f"{API}/probes/{probe.id}/export")
    assert r.status_code == 200, r.text
    assert r.headers["x-steer-parity-sha256"] == hashlib.sha256(parity).hexdigest()
    with zipfile.ZipFile(io.BytesIO(r.content)) as archive:
        assert sorted(archive.namelist()) == sorted([f"{probe.id}.probe.json", f"{probe.id}.weights.safetensors",
                                                     f"{probe.id}.steer-parity.safetensors"])
        assert archive.read(f"{probe.id}.steer-parity.safetensors") == parity
        assert archive.read(f"{probe.id}.weights.safetensors") == weights


# ── 069 debt: the check hashes a head once while it is unchanged (`file_digest.sha256_cached`) ─────────────────────


@pytest.fixture
def hash_calls(monkeypatch):
    """Every whole-file hash the check makes, by path (a fresh digest cache for the test)."""
    from src.services import file_digest

    file_digest.clear()
    calls = []
    real = file_digest.hash_file

    def counting(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(file_digest, "hash_file", counting)
    yield calls
    file_digest.clear()


async def test_two_downloads_of_an_unchanged_head_hash_it_once(client, async_session, tmp_path, hash_calls):
    weights = bytes(range(256)) * 64
    probe = await _v2_probe(async_session, tmp_path, weights)
    for _ in range(2):
        r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
        assert r.status_code == 200 and r.content == weights, r.text
    name = f"{probe.id}.weights.safetensors"
    assert [c for c in hash_calls if c.endswith(name)] == [str((tmp_path / name).resolve())]


async def test_a_replaced_head_is_hashed_again_and_refused(client, async_session, tmp_path, hash_calls):
    """A remembered digest never outlives the file: a head replaced by a rename (how every build writes) after the
    first download is hashed again and answers 409, not the old file's verdict."""
    import os

    weights = b"\x08" * 4096
    probe = await _v2_probe(async_session, tmp_path, weights)
    assert (await client.get(f"{API}/probes/{probe.id}/definition/weights")).status_code == 200
    target = tmp_path / f"{probe.id}.weights.safetensors"
    staged = tmp_path / "replacement.tmp"
    staged.write_bytes(b"\x09" * 4096)  # same size, other bytes
    os.replace(staged, target)
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "definition_weights_mismatch", r.text
    assert len([c for c in hash_calls if c.endswith(target.name)]) == 2
    # And a file rewritten in place (another size) too.
    target.write_bytes(b"\x08" * 4095)
    r = await client.get(f"{API}/probes/{probe.id}/definition/weights")
    assert r.status_code == 409 and r.json()["detail"]["code"] == "definition_weights_mismatch", r.text
