"""No path that moves a weights file holds it whole in memory (069 FR-069.20; FTASKS 6.6, 7.5; FTID §6).

A 64 MiB synthetic weights file goes through each path under `tracemalloc`; the peak of Python allocations must stay
under 8 MiB. A path that reads the file whole (`read_bytes()`, `hashlib.sha256(data)`, a body built in memory) peaks
at ≥ 64 MiB and fails its case.

Cases: `hash` (`sha256_of_file`), `download` (the weights route's `FileResponse`, driven as ASGI with a sink that
drops each chunk — `httpx.ASGITransport` would buffer the whole body itself), `export_zip` (the v2 export's temporary
zip), `publish` (verification, staging and the upload call, against a fake Hub API), `send` (`send_weights`, the path
both miServer send routes use, FR-069.21, to a stub miServer that hashes the body chunk by chunk and keeps none of it;
merged here from `test_definition_streaming_send.py`, 069 debt).

ADDING A CASE: write `def _case_<name>(world) -> None` that runs the path once over `world.weights_path` (see `World`),
and add it to `CASES` below. Nothing else changes.

Controls (0xcc/reviews/069_implementation_controls_2026-12-27.md, section `build`, §7 item 8d): `sha256_of_file`
replaced by `hashlib.sha256(path.read_bytes())` → `[hash]` red; the publisher's `stage_large_file` replaced by
`write_bytes(read_bytes())` → `[publish]` red; `export_zip` writing the weights with `writestr(read_bytes())` →
`[export_zip]` red; the send's `content=_file_chunks(...)` replaced by `weights_path.read_bytes()` → `[send]` red.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Dict

import pytest

SIZE = 64 * 1024 * 1024
PEAK_LIMIT = 8 * 1024 * 1024
PROBE_ID = "pm_stream"


@dataclass
class World:
    """What every case gets: a built v2 definition on disk whose weights file is 64 MiB."""

    directory: Path
    json_path: Path
    weights_path: Path
    weights_sha256: str
    probe: SimpleNamespace


@pytest.fixture(scope="module")
def world(tmp_path_factory) -> World:
    directory = tmp_path_factory.mktemp("streaming")
    weights_path = directory / f"{PROBE_ID}.weights.safetensors"
    digest = hashlib.sha256()
    block = os.urandom(1 << 20)
    with open(weights_path, "wb") as handle:
        for _ in range(SIZE // len(block)):
            handle.write(block)
            digest.update(block)
    json_path = directory / f"{PROBE_ID}.probe.json"
    from tests.unit.test_probe_definition_v2 import v2_document

    document = v2_document(path=weights_path.name, sha256=digest.hexdigest())
    document["name"] = "probe-stream"
    document["head"]["weights_file"]["bytes"] = SIZE
    json_path.write_text(json.dumps(document, indent=2))
    probe = SimpleNamespace(id=PROBE_ID, definition_path=str(json_path), definition_sha256="d" * 64, published=[],
                            layer_meaning_changed_at=None)
    return World(directory, json_path, weights_path, digest.hexdigest(), probe)


@pytest.fixture()
def settings_at(world, monkeypatch):
    from src.services import probe_definition_files as files_service
    from src.services import probe_definition_publisher as publisher

    fake = SimpleNamespace(resolve_data_path=lambda p: Path(p), data_dir=str(world.directory))
    monkeypatch.setattr(files_service, "settings", fake)
    monkeypatch.setattr(publisher, "settings", fake)
    return fake


# ── the cases ──────────────────────────────────────────────────────────────────────────────────────────────────────


def _case_hash(world: World) -> None:
    from src.ml.safetensors_stream import sha256_of_file

    assert sha256_of_file(world.weights_path) == world.weights_sha256


def _case_download(world: World) -> None:
    from src.api.v1.endpoints import probe_monitors as ep

    class _Result:
        def scalar_one_or_none(self):
            return world.probe

    class _Db:
        async def execute(self, _statement):
            return _Result()

    async def go() -> None:
        response = await ep.get_definition_weights(PROBE_ID, db=_Db())
        digest, sent = hashlib.sha256(), {"bytes": 0}

        async def receive():
            await asyncio.sleep(3600)
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                digest.update(body)
                sent["bytes"] += len(body)

        scope = {"type": "http", "method": "GET", "path": "/", "headers": [], "asgi": {"spec_version": "2.4"}}
        await response(scope, receive, send)
        assert sent["bytes"] == SIZE and digest.hexdigest() == world.weights_sha256

    asyncio.run(go())


def _case_export_zip(world: World) -> None:
    from src.services.probe_definition_files import export_zip

    packed = export_zip(world.probe)
    try:
        assert packed["weights_sha256"] == world.weights_sha256
        assert packed["path"].stat().st_size > SIZE
    finally:
        packed["path"].unlink(missing_ok=True)


def _case_publish(world: World) -> None:
    from src.services.probe_definition_publisher import publish
    from tests.unit.test_probe_definition_publisher import _Db, _FakeApi

    api = _FakeApi()
    publish(_Db(world.probe), PROBE_ID, repo_id="owner/probes", api=api, token="t")
    staged = Path(api.uploaded["folder_path"]) / world.weights_path.name
    assert staged.stat().st_size == SIZE


def _case_send(world: World) -> None:
    from src.core.config import settings
    from src.services import miserver_probe_send as send
    from src.services import miserver_read
    from tests.unit.test_miserver_probe_send import StubMiServer

    server = StubMiServer()

    async def go():
        async with send.make_client() as client:
            return await send.send_weights(world.weights_path, "pr_000000000077", client=client)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(settings, "miserver_api_url", "http://miserver.test")
        patch.setattr(miserver_read, "_transport_factory", lambda: server)
        sent = asyncio.run(go())
    [put] = server.calls
    assert (put["method"], put["bytes"], put["sha256"], sent.bytes_sent) == ("PUT", SIZE, world.weights_sha256, SIZE)
    assert put["largest_chunk"] <= send.CHUNK_BYTES and sent.answer["head_state"] == "ready"


#: name → the path under test.
CASES: Dict[str, Callable[[World], None]] = {
    "hash": _case_hash,
    "download": _case_download,
    "export_zip": _case_export_zip,
    "publish": _case_publish,
    "send": _case_send,
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_large_head_paths_hold_no_whole_file(case, world, settings_at):
    tracemalloc.start()
    try:
        CASES[case](world)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < PEAK_LIMIT, f"{case}: peak {peak:,} bytes of Python allocations for a {SIZE:,}-byte file"


# ── 070 FTASKS 10.5: the same bound for a barrier definition (K = 2, d = 2048) and its three files ─────────────────
#
# A paper-shaped K = 14 head (≈ 625 MB) is too large for a unit test, so the 64 MiB file above stands in for a barrier
# head's weights; beside it sits a real-sized steer-parity sidecar (8 cases × 3 × 2048 float32 ≈ 196 KB). Each
# barrier path moves all three files under the same tracemalloc bound.

BARRIER_ID = "pm_stream_barrier"
BARRIER_D = 2048


@dataclass
class BarrierWorld:
    directory: Path
    json_path: Path
    weights_path: Path
    weights_sha256: str
    parity_path: Path
    parity_sha256: str
    probe: SimpleNamespace


@pytest.fixture(scope="module")
def barrier_world(world, tmp_path_factory) -> BarrierWorld:
    from tests.unit.test_probe_definition_v2 import barrier_document

    directory = tmp_path_factory.mktemp("streaming_barrier")
    weights_path = directory / f"{BARRIER_ID}.weights.safetensors"
    os.link(world.weights_path, weights_path)
    parity_path = directory / f"{BARRIER_ID}.steer-parity.safetensors"
    parity = os.urandom(8 * 3 * BARRIER_D * 4)
    parity_path.write_bytes(parity)
    document = barrier_document(steering=True, k=2)
    document["name"] = "probe-stream-barrier"
    document["model"]["d_model"] = BARRIER_D
    document["head"]["weights_file"].update(path=weights_path.name, sha256=world.weights_sha256, bytes=SIZE)
    document["steering"]["parity_file"].update(
        path=parity_path.name, sha256=hashlib.sha256(parity).hexdigest(), bytes=len(parity),
        tensors=[{"name": f"case.{i}.{p}", "dtype": "F32", "shape": [BARRIER_D]}
                 for i in range(8) for p in ("h_prev", "h_t", "h_new")])
    json_path = directory / f"{BARRIER_ID}.probe.json"
    json_path.write_text(json.dumps(document, indent=2, default=str))
    probe = SimpleNamespace(id=BARRIER_ID, definition_path=str(json_path), definition_sha256="d" * 64, published=[],
                            layer_meaning_changed_at=None)
    return BarrierWorld(directory, json_path, weights_path, world.weights_sha256, parity_path,
                        hashlib.sha256(parity).hexdigest(), probe)


@pytest.fixture()
def barrier_settings_at(barrier_world, monkeypatch):
    from src.services import probe_definition_files as files_service
    from src.services import probe_definition_publisher as publisher

    fake = SimpleNamespace(resolve_data_path=lambda p: Path(p), data_dir=str(barrier_world.directory))
    monkeypatch.setattr(files_service, "settings", fake)
    monkeypatch.setattr(publisher, "settings", fake)
    return fake


def _barrier_hash(w: BarrierWorld) -> None:
    from src.services.probe_definition_files import verified_weights

    files = verified_weights(w.probe)     # hashes the weights file AND the sidecar, each in 1 MiB blocks
    assert files.weights_ref["sha256"] == w.weights_sha256 and files.parity_ref["sha256"] == w.parity_sha256


def _barrier_export_zip(w: BarrierWorld) -> None:
    import zipfile

    from src.services.probe_definition_files import export_zip

    packed = export_zip(w.probe)
    try:
        assert packed["parity_sha256"] == w.parity_sha256
        with zipfile.ZipFile(packed["path"]) as archive:
            assert sorted(archive.namelist()) == sorted(
                [f"{BARRIER_ID}.probe.json", w.weights_path.name, w.parity_path.name])
    finally:
        packed["path"].unlink(missing_ok=True)


def _barrier_publish(w: BarrierWorld) -> None:
    from src.services.probe_definition_publisher import publish
    from tests.unit.test_probe_definition_publisher import _Db, _FakeApi

    api = _FakeApi()
    publish(_Db(w.probe), BARRIER_ID, repo_id="owner/probes", api=api, token="t")
    folder = Path(api.uploaded["folder_path"])
    assert (folder / w.weights_path.name).stat().st_size == SIZE
    assert (folder / w.parity_path.name).stat().st_size == w.parity_path.stat().st_size


BARRIER_CASES: Dict[str, Callable[[BarrierWorld], None]] = {
    "hash": _barrier_hash,
    "export_zip": _barrier_export_zip,
    "publish": _barrier_publish,
}


@pytest.mark.parametrize("case", sorted(BARRIER_CASES))
def test_barrier_paths_hold_no_whole_file(case, barrier_world, barrier_settings_at):
    tracemalloc.start()
    try:
        BARRIER_CASES[case](barrier_world)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < PEAK_LIMIT, f"barrier {case}: peak {peak:,} bytes of Python allocations for a {SIZE:,}-byte head"
