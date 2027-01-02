"""069 FR-069.21 (FTASKS 7.3; FTID §1, §3 "Send", §7 items 8e/8d): a built probe definition goes to miServer BY ID,
the v2 weights file after it in ONE streamed `PUT`, miServer's refusals back verbatim, a transport failure named by
step. The miServer route names are pinned against miServer's own live OpenAPI document (cross-repo).

The stub miServer here is a real `httpx.AsyncBaseTransport` that consumes the request body chunk by chunk (httpx's
`MockTransport` reads the whole body first, which would hide a whole-file read in the sender)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import subprocess
import sys
import tracemalloc
from pathlib import Path

import httpx
import pytest

from src.services import miserver_probe_send as send
from src.services import miserver_read

V1_DOC = {"kind": "mistudio.probe-definition/v1", "name": "ssn-l12"}


def _v2_doc(name: str, size: int, sha: str) -> dict:
    return {"kind": "mistudio.probe-definition/v2", "name": "ssn-mlp",
            "head": {"weights_file": {"format": "safetensors", "path": name, "sha256": sha, "bytes": size,
                                      "tensors": [{"name": "mean", "dtype": "F32", "shape": [4]}]}}}


class StubMiServer(httpx.AsyncBaseTransport):
    """`POST /api/probes/import` answers `head_state` as told; `PUT /api/probes/{id}/weights` streams the body,
    counting and hashing it, and keeps no copy of it.

    With `steer_parity_state` (070 follow-up, miServer 056 FR-056.64/.65) it answers as 056 does: every probe answer
    carries `steer_parity_state`, and `next` names the file still awaited (`ProbeWeightsNext` with `file`), the weights
    file first; `PUT …/weights?file=steer_parity` streams the sidecar and answers it `ready`."""

    def __init__(self, *, head_state: str = "awaiting_weights", refuse: tuple | None = None,
                 fail_at: str | None = None, steer_parity_state: str | None = None, sidecar_bytes: int = 0):
        self.calls: list[dict] = []
        self.head_state = head_state
        self.refuse = refuse  # (step, status, code)
        self.fail_at = fail_at
        self.steer_parity_state = steer_parity_state
        self.sidecar_bytes = sidecar_bytes

    def _with_056(self, answer: dict, probe_id: str) -> dict:
        """miServer 056's `steer_parity_state` and `next` (`routes/management/probes.py::_set_next`). Without it, 055's
        import answer: `next` (no `file`) only while it waits for the weights (`import_probe_definition`)."""
        if self.steer_parity_state is None:
            if answer["head_state"] == "awaiting_weights" and "name" in answer:
                return {**answer, "next": {"route": f"PUT /api/probes/{probe_id}/weights",
                                           "tool": "miserver_upload_probe_weights", "bytes": 0}}
            return answer
        answer = {**answer, "steer_parity_state": self.steer_parity_state, "next": None}
        if answer["head_state"] == "awaiting_weights":
            answer["next"] = {"route": f"PUT /api/probes/{probe_id}/weights", "tool": "miserver_upload_probe_weights",
                              "bytes": 0, "file": "weights"}
        elif self.steer_parity_state == "awaiting_sidecar":
            answer["next"] = {"route": f"PUT /api/probes/{probe_id}/weights?file=steer_parity",
                              "tool": "miserver_upload_probe_weights", "bytes": self.sidecar_bytes,
                              "file": "steer_parity"}
        return answer

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        step = ("import" if path == send.IMPORT_ROUTE
                else "steer_parity" if params.get("file") == "steer_parity" else "weights")
        call = {"method": request.method, "path": path, "params": params, "headers": dict(request.headers),
                "step": step}
        if step != "import":
            digest, count, largest = hashlib.sha256(), 0, 0
            async for chunk in request.stream:
                digest.update(chunk)
                count += len(chunk)
                largest = max(largest, len(chunk))
                if self.fail_at == step and count >= send.CHUNK_BYTES:
                    self.calls.append({**call, "bytes": count})
                    raise httpx.ReadError("connection reset mid-stream")
            call.update(bytes=count, sha256=digest.hexdigest(), largest_chunk=largest)
        else:
            call["body"] = json.loads(await request.aread())
        self.calls.append(call)
        if self.fail_at == step:
            raise httpx.ConnectError("refused")
        if self.refuse and self.refuse[0] == step:
            _, status, code = self.refuse
            details = {"content_length": 1, **({"file": "steer_parity"} if step == "steer_parity" else {})}
            return httpx.Response(status, json={"success": False, "error": {
                "code": code, "message": f"miServer says {code}", "details": details}})
        if step == "import":
            probe_id = "pr_000000000077"
            return httpx.Response(200, json={"success": True, "data": self._with_056(
                {"id": probe_id, "name": call["body"]["name"], "head_state": self.head_state}, probe_id)})
        probe_id = path.split("/")[3]
        if step == "steer_parity":
            self.steer_parity_state = "ready"
            return httpx.Response(200, json={"success": True, "data": self._with_056(
                {"id": probe_id, "head_state": "ready", "steer_parity_bytes": call["bytes"]}, probe_id)})
        return httpx.Response(200, json={"success": True, "data": self._with_056(
            {"id": probe_id, "head_state": "ready", "head_bytes": call["bytes"]}, probe_id)})


@pytest.fixture
def stub(monkeypatch):
    from src.core.config import settings

    holder = {"server": StubMiServer()}
    monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    monkeypatch.setattr(miserver_read, "_transport_factory", lambda: holder["server"])
    return holder


class FakeClock:
    """Stands in for the upload clock (`send._clock`): reads `start`, then `start + seconds`, and records how many
    calls the stub miServer had seen at each reading, so a test pins WHERE the upload is timed (around the `PUT`),
    not only that a number came back. A third reading raises: the upload is timed exactly once."""

    def __init__(self, holder: dict, seconds: float, start: float = 1000.0):
        self.readings = [start, start + seconds]
        self.holder = holder
        self.seen: list[int] = []

    def __call__(self) -> float:
        self.seen.append(len(self.holder["server"].calls))
        return self.readings[len(self.seen) - 1]


def _weights(tmp_path: Path, size: int) -> tuple[Path, str]:
    path = tmp_path / "ssn-mlp.safetensors"
    digest = hashlib.sha256()
    block = bytes(range(256)) * 4096  # 1 MiB
    with path.open("wb") as handle:
        left = size
        while left:
            piece = block[: min(left, len(block))]
            handle.write(piece)
            digest.update(piece)
            left -= len(piece)
    return path, digest.hexdigest()


def _built(tmp_path: Path, size: int) -> tuple[send.Built, str]:
    weights, sha = _weights(tmp_path, size)
    definition = tmp_path / "pm_1.probe.json"
    definition.write_text(json.dumps(_v2_doc(weights.name, size, sha)))
    return send.read_built(definition), sha


async def _send(built: send.Built) -> send.SendResult:
    async with send.make_client() as client:
        return await send.send(built, client=client)


def test_send_streams_weights_once(stub, tmp_path):
    """One import with the built JSON, then exactly ONE `PUT` carrying the file's bytes, `Content-Length` = its size,
    and the sender's peak memory far below the file (64 MiB file, < 8 MiB peak). Controls 8e, 8d."""
    size = 64 << 20
    built, sha = _built(tmp_path, size)
    tracemalloc.start()
    try:
        result = asyncio.run(_send(built))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    server = stub["server"]
    assert [(c["method"], c["path"]) for c in server.calls] == [
        ("POST", send.IMPORT_ROUTE), ("PUT", "/api/probes/pr_000000000077/weights")]
    assert server.calls[0]["body"] == built.document and server.calls[0]["params"] == {"on_conflict": "rename"}
    put = server.calls[1]
    assert put["headers"]["content-length"] == str(size)
    assert "transfer-encoding" not in put["headers"]
    assert put["headers"]["content-type"] == "application/octet-stream"
    assert (put["bytes"], put["sha256"]) == (size, sha)
    assert put["largest_chunk"] <= send.CHUNK_BYTES
    assert peak < 8 << 20, f"the sender held {peak} bytes at once for a {size}-byte file"
    assert (result.head_state, result.bytes_sent, result.miserver_probe_id) == ("ready", size, "pr_000000000077")
    # The real clock times it: a positive duration, and the rate is the bytes over it (the seconds are rounded to the
    # millisecond, the rate is not, so they agree to within half a millisecond's worth of bytes).
    assert result.weights_seconds > 0
    rate = result.weights_bytes_per_s
    assert abs(rate * result.weights_seconds - size) <= rate * 0.0005 + 1


def test_the_weights_upload_is_timed_around_the_put(stub, tmp_path, monkeypatch):
    """069 debt (`SEND_MIN_BYTES_PER_S` is a guess until measured): the clock starts once the import has answered and
    stops once miServer has answered the `PUT`, and the result carries the elapsed seconds and the bytes per second."""
    clock = FakeClock(stub, seconds=2.5)
    monkeypatch.setattr(send, "_clock", clock)
    built, _ = _built(tmp_path, 5000)
    result = asyncio.run(_send(built))
    assert clock.seen == [1, 2], "the upload was not timed from after the import to after the weights answer"
    assert (result.bytes_sent, result.weights_seconds, result.weights_bytes_per_s) == (5000, 2.5, 2000.0)


def test_the_measured_rate_is_rounded_and_never_divides_by_zero():
    sent = send.WeightsSent({"head_state": "ready"}, 5000, 2.00049)
    assert (sent.seconds, sent.bytes_per_s) == (2.0, round(5000 / 2.00049, 1))
    assert send.WeightsSent({}, 5000, 0.0).bytes_per_s is None


def test_ready_answer_skips_weights(stub, tmp_path, monkeypatch):
    stub["server"] = StubMiServer(head_state="ready")
    clock = FakeClock(stub, seconds=1.0)
    monkeypatch.setattr(send, "_clock", clock)
    built, _ = _built(tmp_path, 1000)
    result = asyncio.run(_send(built))
    assert [c["method"] for c in stub["server"].calls] == ["POST"]
    assert (result.head_state, result.weights_answer, result.bytes_sent) == ("ready", None, 0)
    assert (result.weights_seconds, result.weights_bytes_per_s, clock.seen) == (None, None, [])


def test_v1_sends_the_import_only(stub, tmp_path):
    definition = tmp_path / "pm_1.probe.json"
    definition.write_text(json.dumps(V1_DOC))
    built = send.read_built(definition)
    assert not built.is_v2
    result = asyncio.run(_send(built))
    assert [c["method"] for c in stub["server"].calls] == ["POST"]
    assert stub["server"].calls[0]["body"] == V1_DOC and result.weights_answer is None


@pytest.mark.parametrize("step,status,code", [
    ("import", 422, "PROBE_HEAD_SIZE_MISMATCH"), ("import", 413, "PROBE_HEAD_TOO_LARGE"),
    ("weights", 409, "PROBE_HEAD_CEILING_UNKNOWN"), ("weights", 507, "INSUFFICIENT_STORAGE"),
    ("weights", 422, "PROBE_HEAD_SIZE_MISMATCH"), ("weights", 413, "PROBE_HEAD_TOO_LARGE"),
    ("weights", 422, "PROBE_HEAD_SHA_MISMATCH"), ("weights", 422, "PROBE_HEAD_TENSOR_MISMATCH"),
    ("weights", 409, "PROBE_HEAD_NOT_EXPECTED"), ("weights", 404, "PROBE_NOT_FOUND"),
])
def test_miserver_refusal_returned_verbatim(stub, tmp_path, step, status, code):
    stub["server"] = StubMiServer(refuse=(step, status, code))
    built, _ = _built(tmp_path, 1000)
    with pytest.raises(send.MiserverRefused) as caught:
        asyncio.run(_send(built))
    assert caught.value.step == step
    assert caught.value.error == {"http_status": status, "miserver_code": code, "message": f"miServer says {code}",
                                  "details": {"content_length": 1}}
    assert len(stub["server"].calls) == (1 if step == "import" else 2), "a refusal was retried"
    if step == "weights":
        assert caught.value.import_answer["id"] == "pr_000000000077"


@pytest.mark.parametrize("step", ["import", "weights"])
def test_transport_error_names_step(stub, tmp_path, step):
    stub["server"] = StubMiServer(fail_at=step)
    built, _ = _built(tmp_path, 3 << 20)
    with pytest.raises(send.MiserverSendFailed) as caught:
        asyncio.run(_send(built))
    assert caught.value.step == step
    if step == "weights":
        assert caught.value.bytes_sent >= send.CHUNK_BYTES
        assert caught.value.import_answer["id"] == "pr_000000000077"
    else:
        assert caught.value.bytes_sent == 0
    puts = [c for c in stub["server"].calls if c["method"] == "PUT"]
    assert len(puts) == (1 if step == "weights" else 0), "the PUT was retried on its own"


def test_a_missing_weights_file_sends_nothing(stub, tmp_path):
    built, _ = _built(tmp_path, 1000)
    built.weights_path.unlink()
    with pytest.raises(send.WeightsAbsent):
        asyncio.run(_send(built))
    assert stub["server"].calls == []


def test_not_configured_sends_nothing(monkeypatch):
    from src.core.config import settings

    monkeypatch.setattr(settings, "miserver_api_url", "")
    with pytest.raises(send.NotConfigured):
        send.make_client()


def test_timeout_scales_with_size():
    assert send.weights_timeout(1000).read == send.MIN_TIMEOUT_S
    big = 10 * send.SEND_MIN_BYTES_PER_S * int(send.MIN_TIMEOUT_S)
    assert send.weights_timeout(big).read == pytest.approx(big / send.SEND_MIN_BYTES_PER_S)


# ── the route names are miServer's (cross-repo) ────────────────────────────────────────────────────────────────────


def test_routes_pinned_against_miserver_openapi():
    """`POST /api/probes/import` and miServer 055's `PUT /api/probes/{probe_id}/weights`, read from miServer's live
    app. Skips loudly without the sibling, and while miServer's main predates 055 (the weights route not yet there);
    fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` either way."""
    from tests.support.cross_repo import require_cross_repo
    from tests.support.sibling_repos import miserver_package, miserver_python, miserver_repo

    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        message = f"miServer is not checked out at {repo} (set MISERVER_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    code = (f"import json; from {pkg}.main import create_app; app = create_app(); "
            "print(json.dumps({p: sorted(v) for p, v in app.openapi()['paths'].items()}))")
    python = miserver_python(repo)
    out = subprocess.run([str(python) if python.is_file() else sys.executable, "-c", code], cwd=repo,
                         capture_output=True, text=True, timeout=180, env={**os.environ})
    if out.returncode != 0:
        message = f"miServer's app could not be imported here ({out.stderr.strip()[-300:]})"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    paths = json.loads(out.stdout.splitlines()[-1])
    assert "post" in paths.get(send.IMPORT_ROUTE, []), sorted(p for p in paths if p.startswith("/api/probes"))
    if "put" not in paths.get(send.WEIGHTS_ROUTE, []):
        message = (f"miServer at {repo} has no PUT {send.WEIGHTS_ROUTE} yet (miServer 055 not merged there); "
                   "the weights route is unpinned until it is")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)


def test_the_sidecar_query_is_pinned_against_miserver_openapi():
    """070 follow-up: miServer 056's weights route takes `file` with the values this sender sends (`weights`, and
    `steer_parity` for the sidecar), read from miServer's live OpenAPI document. Skips loudly without the sibling or
    while miServer's main predates 056; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` either way."""
    from tests.support.cross_repo import require_cross_repo
    from tests.support.sibling_repos import miserver_package, miserver_python, miserver_repo

    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        message = f"miServer is not checked out at {repo} (set MISERVER_REPO)"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    code = (f"import json; from {pkg}.main import create_app; app = create_app(); "
            f"op = app.openapi()['paths'].get({send.WEIGHTS_ROUTE!r}, {{}}).get('put') or {{}}; "
            "print(json.dumps([p for p in op.get('parameters', []) if p.get('name') == 'file']))")
    python = miserver_python(repo)
    out = subprocess.run([str(python) if python.is_file() else sys.executable, "-c", code], cwd=repo,
                         capture_output=True, text=True, timeout=180, env={**os.environ})
    if out.returncode != 0:
        message = f"miServer's app could not be imported here ({out.stderr.strip()[-300:]})"
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    found = json.loads(out.stdout.splitlines()[-1])
    if not found:
        message = (f"miServer at {repo} has no `file` query on PUT {send.WEIGHTS_ROUTE} (miServer 056 not merged "
                   "there); the sidecar upload is unpinned until it is")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    param = found[0]
    schema = param.get("schema") or {}
    values = set(schema.get("enum") or [v.get("const") for v in schema.get("anyOf", []) if "const" in v])
    assert param.get("in") == "query" and set(send.FILES) <= values, param


async def test_import_answer_without_an_id_puts_nothing(stub, tmp_path):
    """Review 069-BC: miServer answering `awaiting_weights` with no probe id is refused at the import step; nothing is
    `PUT` (without the guard the sender streamed the file to `/api/probes/None/weights`)."""

    class NoId(StubMiServer):
        async def handle_async_request(self, request):
            response = await super().handle_async_request(request)
            if request.url.path == send.IMPORT_ROUTE:
                return httpx.Response(200, json={"success": True, "data": {"head_state": "awaiting_weights"}})
            return response

    stub["server"] = NoId()
    built, _sha = _built(tmp_path, 4096)
    with pytest.raises(send.MiserverRefused) as refused:
        await _send(built)
    assert refused.value.step == "import"
    assert [c["method"] for c in stub["server"].calls] == ["POST"]


# ── 070 follow-up: the steer-parity sidecar (miServer 056 FR-056.64 – .67) ─────────────────────────────────────────

SIDECAR_REFUSALS = [
    # miServer 056's sidecar refusals (sidecar_handoff.md, "Refusals of the sidecar upload"): each carries
    # `details.file: steer_parity`, and each comes back verbatim with the step that sent it.
    (404, "PROBE_NOT_FOUND"), (409, "PROBE_HEAD_NOT_EXPECTED"), (422, "PROBE_HEAD_SIZE_MISMATCH"),
    (409, "PROBE_HEAD_CEILING_UNKNOWN"), (413, "PROBE_HEAD_TOO_LARGE"), (507, "INSUFFICIENT_STORAGE"),
    (422, "PROBE_HEAD_SHA_MISMATCH"), (422, "PROBE_HEAD_TENSOR_MISMATCH"),
]


def _sidecar(tmp_path: Path, size: int) -> tuple[Path, str]:
    path = tmp_path / "ssn-mlp.steer-parity.safetensors"
    data = bytes((i * 7 + 3) % 256 for i in range(min(size, 4096))) * (size // 4096 + 1)
    path.write_bytes(data[:size])
    return path, hashlib.sha256(data[:size]).hexdigest()


def _barrier_built(tmp_path: Path, weights_size: int = 5000, sidecar_size: int = 3000) -> tuple[send.Built, dict]:
    """A built steerable barrier: the document names its weights file and its steer-parity sidecar."""
    weights, weights_sha = _weights(tmp_path, weights_size)
    parity, parity_sha = _sidecar(tmp_path, sidecar_size)
    document = _v2_doc(weights.name, weights_size, weights_sha)
    document["steering"] = {"alpha_recommended": 0.1, "parity_file": {
        "format": "safetensors", "path": parity.name, "sha256": parity_sha, "bytes": sidecar_size,
        "tensors": [{"name": "case.0.h_prev", "dtype": "F32", "shape": [4]}]}}
    definition = tmp_path / "pm_b.probe.json"
    definition.write_text(json.dumps(document))
    return send.read_built(definition), {"weights_sha": weights_sha, "parity_sha": parity_sha,
                                         "parity_size": sidecar_size}


def _sidecar_server(**kw) -> StubMiServer:
    return StubMiServer(steer_parity_state="awaiting_sidecar", sidecar_bytes=3000, **kw)


def test_read_built_names_the_sidecar_beside_the_definition(tmp_path):
    built, _ = _barrier_built(tmp_path)
    assert built.parity_path == tmp_path / "ssn-mlp.steer-parity.safetensors"
    assert built.path_of("steer_parity") == built.parity_path and built.path_of("weights") == built.weights_path
    # A path in the JSON is read as a bare name beside the document, never followed elsewhere.
    document = json.loads((tmp_path / "pm_b.probe.json").read_text())
    document["steering"]["parity_file"]["path"] = "../../etc/x.steer-parity.safetensors"
    (tmp_path / "pm_b.probe.json").write_text(json.dumps(document))
    assert send.read_built(tmp_path / "pm_b.probe.json").parity_path == tmp_path / "x.steer-parity.safetensors"


def test_barrier_send_puts_the_sidecar_after_the_weights(stub, tmp_path):
    """The import, the weights `PUT`, then ONE sidecar `PUT` with `?file=steer_parity`: its body is the sidecar's bytes
    exactly (count and SHA-256), streamed in chunks, `Content-Length` its size. The weights `PUT` carries no query.
    Control (070 follow-up): the sidecar `PUT` removed from `send` → red here."""
    stub["server"] = _sidecar_server()
    built, pins = _barrier_built(tmp_path)
    result = asyncio.run(_send(built))
    server = stub["server"]
    assert [(c["method"], c["path"], c["params"]) for c in server.calls] == [
        ("POST", send.IMPORT_ROUTE, {"on_conflict": "rename"}),
        ("PUT", "/api/probes/pr_000000000077/weights", {}),
        ("PUT", "/api/probes/pr_000000000077/weights", {"file": "steer_parity"}),
    ]
    put = server.calls[2]
    assert (put["bytes"], put["sha256"]) == (pins["parity_size"], pins["parity_sha"])
    assert put["headers"]["content-length"] == str(pins["parity_size"])
    assert put["headers"]["content-type"] == "application/octet-stream"
    assert "transfer-encoding" not in put["headers"] and put["largest_chunk"] <= send.CHUNK_BYTES
    assert server.calls[1]["sha256"] == pins["weights_sha"]
    assert (result.head_state, result.steer_parity_state, result.next) == ("ready", "ready", None)
    assert (result.bytes_sent, result.steer_parity_bytes_sent) == (5000, pins["parity_size"])
    assert result.steer_parity_answer["steer_parity_state"] == "ready"
    assert result.steer_parity_seconds is not None and result.steer_parity_bytes_per_s is not None


def test_the_sidecar_follows_next_when_miserver_already_holds_the_weights(stub, tmp_path):
    """A head miServer already holds answers `ready` at the import; its `next` names the sidecar: only that is sent."""
    stub["server"] = _sidecar_server(head_state="ready")
    built, pins = _barrier_built(tmp_path)
    result = asyncio.run(_send(built))
    assert [(c["method"], c["params"]) for c in stub["server"].calls] == [
        ("POST", {"on_conflict": "rename"}), ("PUT", {"file": "steer_parity"})]
    assert (result.weights_answer, result.bytes_sent) == (None, 0)
    assert (result.steer_parity_state, result.steer_parity_bytes_sent) == ("ready", pins["parity_size"])


def test_a_sidecar_miserver_already_holds_is_not_sent(stub, tmp_path):
    stub["server"] = StubMiServer(steer_parity_state="ready")
    built, _ = _barrier_built(tmp_path)
    result = asyncio.run(_send(built))
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights"]
    assert (result.steer_parity_state, result.steer_parity_answer, result.steer_parity_bytes_sent) == ("ready", None, 0)


def test_a_miserver_before_056_is_never_sent_the_sidecar_and_says_so(stub, tmp_path):
    """055 names no `steer_parity_state` and its `next` has no `file`: the weights file only, and the result's
    `steer_parity_state` stays None (not `ready`), so nobody reads a sent sidecar into it."""

    class Pre056(StubMiServer):
        async def handle_async_request(self, request):
            response = await super().handle_async_request(request)
            if request.url.path == send.IMPORT_ROUTE:
                return httpx.Response(200, json={"success": True, "data": {
                    "id": "pr_000000000077", "name": "ssn-mlp", "head_state": "awaiting_weights",
                    "next": {"route": "PUT /api/probes/pr_000000000077/weights",
                             "tool": "miserver_upload_probe_weights", "bytes": 5000}}})
            return response

    stub["server"] = Pre056()
    built, _ = _barrier_built(tmp_path)
    result = asyncio.run(_send(built))
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights"]
    assert (result.head_state, result.steer_parity_state, result.steer_parity_answer) == ("ready", None, None)


@pytest.mark.parametrize("status,code", SIDECAR_REFUSALS)
def test_a_sidecar_refusal_is_returned_verbatim_with_what_miserver_holds(stub, tmp_path, status, code):
    """Each of miServer 056's sidecar refusals: step `steer_parity`, its code, message and details (`file:
    steer_parity`) unchanged, never retried; `held` is what miServer holds after the weights file went in (head
    `ready`, sidecar `awaiting_sidecar`), not the import's `awaiting_weights`."""
    stub["server"] = _sidecar_server(refuse=("steer_parity", status, code))
    built, _ = _barrier_built(tmp_path)
    with pytest.raises(send.MiserverRefused) as caught:
        asyncio.run(_send(built))
    assert caught.value.step == "steer_parity"
    assert caught.value.error == {"http_status": status, "miserver_code": code, "message": f"miServer says {code}",
                                  "details": {"content_length": 1, "file": "steer_parity"}}
    assert caught.value.held == {"miserver_probe_id": "pr_000000000077", "head_state": "ready",
                                 "steer_parity_state": "awaiting_sidecar"}
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights", "steer_parity"], "a refusal was retried"


def test_a_refused_weights_file_sends_no_sidecar(stub, tmp_path):
    stub["server"] = _sidecar_server(refuse=("weights", 422, "PROBE_HEAD_SHA_MISMATCH"))
    built, _ = _barrier_built(tmp_path)
    with pytest.raises(send.MiserverRefused) as caught:
        asyncio.run(_send(built))
    assert caught.value.step == "weights"
    assert caught.value.held["head_state"] == "awaiting_weights"
    assert caught.value.held["steer_parity_state"] == "awaiting_sidecar"
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights"]


def test_a_sidecar_transport_failure_names_its_step(stub, tmp_path):
    stub["server"] = _sidecar_server(fail_at="steer_parity")
    built, _ = _barrier_built(tmp_path, sidecar_size=3 << 20)
    with pytest.raises(send.MiserverSendFailed) as caught:
        asyncio.run(_send(built))
    assert caught.value.step == "steer_parity" and caught.value.bytes_sent >= send.CHUNK_BYTES
    assert caught.value.held["head_state"] == "ready"
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights", "steer_parity"]


def test_a_missing_sidecar_sends_nothing(stub, tmp_path):
    stub["server"] = _sidecar_server()
    built, _ = _barrier_built(tmp_path)
    built.parity_path.unlink()
    with pytest.raises(send.WeightsAbsent, match="steer-parity file"):
        asyncio.run(_send(built))
    assert stub["server"].calls == []


def test_a_file_asked_for_again_is_not_resent(stub, tmp_path):
    """A miServer whose answer to the sidecar still names the sidecar (a defect there) gets it once: the sender stops
    and reports miServer's `next` as it stands, so two uploads of one file never race in miServer's store."""

    class AsksAgain(StubMiServer):
        async def handle_async_request(self, request):
            response = await super().handle_async_request(request)
            if request.url.params.get("file") == "steer_parity":
                self.steer_parity_state = "awaiting_sidecar"
                body = response.json()
                body["data"].update(steer_parity_state="awaiting_sidecar", next={
                    "route": "PUT /api/probes/pr_000000000077/weights?file=steer_parity",
                    "tool": "miserver_upload_probe_weights", "bytes": 3000, "file": "steer_parity"})
                return httpx.Response(200, json=body)
            return response

    stub["server"] = AsksAgain(steer_parity_state="awaiting_sidecar", sidecar_bytes=3000)
    built, _ = _barrier_built(tmp_path)
    result = asyncio.run(_send(built))
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights", "steer_parity"]
    assert result.steer_parity_state == "awaiting_sidecar" and result.next["file"] == "steer_parity"


def test_awaited_file_reads_next_then_the_states():
    assert send.awaited_file({"next": {"tool": "miserver_upload_probe_weights", "file": "steer_parity"},
                              "head_state": "awaiting_weights"}) == "steer_parity"
    assert send.awaited_file({"next": {"tool": "miserver_upload_probe_weights"}}) == "weights"  # 055: no `file`
    assert send.awaited_file({"head_state": "awaiting_weights"}) == "weights"
    assert send.awaited_file({"head_state": "ready", "steer_parity_state": "awaiting_sidecar"}) == "steer_parity"
    assert send.awaited_file({"head_state": "ready", "steer_parity_state": "ready", "next": None}) is None
    assert send.awaited_file(None) is None


def test_v2_without_a_steering_block_is_unchanged(stub, tmp_path):
    """An MLP (or a barrier with no `steering`) names no sidecar: two requests, as before 056, even against 056."""
    stub["server"] = StubMiServer(steer_parity_state=None)
    built, _ = _built(tmp_path, 1000)
    assert built.parity_path is None and built.parity_ref is None
    asyncio.run(_send(built))
    assert [c["step"] for c in stub["server"].calls] == ["import", "weights"]
