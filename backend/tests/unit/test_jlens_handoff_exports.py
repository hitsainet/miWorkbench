"""BR-135 (1), (5): the two raw exports a reader outside miWorkbench pins (miForge 027's watchlist score).

`GET /api/v1/jlens/handoffs/{id}/document` serves the stored handoff document itself (not the `{document, stale, ...}`
read) and `GET /api/v1/jlens/handoffs/{id}/lens` the lens file it names, each with `X-Content-SHA256`. Both refuse a
handoff miWorkbench would not send itself (stale 409, invalid 422), an unknown one (404) and an agent caller (403).

The last test is cross-repo: the bytes these routes served are handed, at the routes' real paths, to miForge's own
`services.watchlist_source.pin` in miForge's interpreter (`tests/support/miforge_watchlist_driver.py`). Loud skip
without miForge; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`.
"""
from __future__ import annotations

import sys

import copy
import hashlib
import io
import json
import subprocess
from pathlib import Path

import httpx
import pytest
import torch

from src.core.approval_gate import AGENT_HEADER
from src.services import jlens_handoff_builder as hb
from src.services.jlens_handoff_validator import validate
from src.services.jlens_identity import file_digest
from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo
from tests.support.jlens_gate_fixtures import make_artifact
from tests.support.sibling_repos import miforge_python, miforge_repo
from tests.unit.test_jlens_gate_record import registry  # noqa: F401 (fixture)
from tests.unit.test_jlens_handoff_builder import GATE, PROMPTS, VALID, Engine, watchlist
from tests.unit.test_jlens_handoff_routes import _asgi, _publish

D_MODEL = VALID["lens"]["artifact"]["d_model"]


def _write_lens(ref, layers=(1, 3), seed=5):
    g = torch.Generator().manual_seed(seed)
    buf = io.BytesIO()
    torch.save({"J": {layer: torch.randn(D_MODEL, D_MODEL, generator=g) for layer in layers}, "d_model": D_MODEL}, buf)
    ref.lens_path.write_bytes(buf.getvalue())
    from src.services.jlens_identity import clear_digest_cache

    clear_digest_cache()


def _current(registry, repo="org/export", name=None):
    """A handoff that describes the lens as it is now: a real torch lens file, published, the document naming its
    digest; written where the routes read it."""
    ref = make_artifact(registry, repo)
    _write_lens(ref)
    _publish(ref)
    pub = copy.deepcopy(VALID["lens"]["publication"])
    pub["local_lens_sha256"] = file_digest(ref.lens_path)
    facts = hb.LensFacts(slug=ref.slug, lens_sha256=file_digest(ref.lens_path), band_report_sha256="3" * 64,
                         artifact=copy.deepcopy(VALID["lens"]["artifact"]),
                         weights_identity=copy.deepcopy(VALID["weights_identity"]), publication=pub)
    wl = watchlist() if name is None else watchlist(document=dict(VALID["watchlists"][0]["document"], name=name))
    gate = dict(copy.deepcopy(GATE), lens_sha256=file_digest(ref.lens_path))
    doc = hb.build(facts, gate, hb.ExportRequest(profile_record_keys=[]), engine=Engine(), records=[],
                   watchlists=[wl], prompts=PROMPTS, served_dtype="bfloat16")
    assert validate(doc) == []
    hb.write(ref.directory, doc)
    return ref, doc


async def _get(path, headers=None):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        return await client.get(path, headers=headers or {})


@pytest.mark.asyncio
async def test_the_document_route_serves_the_stored_document_itself(registry):
    ref, doc = _current(registry)
    r = await _get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}/document")
    assert r.status_code == 200, r.text
    stored = (ref.directory / hb.HANDOFF_DIR / f"{doc['handoff_id']}.json").read_bytes()
    assert r.content == stored and r.json() == doc            # the document, not the `{document, stale}` read
    assert r.headers["x-content-sha256"] == hashlib.sha256(stored).hexdigest()
    assert r.headers["content-type"].startswith("application/json")


@pytest.mark.asyncio
async def test_the_lens_route_serves_the_file_whose_digest_the_watchlist_names(registry):
    ref, doc = _current(registry)
    r = await _get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}/lens")
    assert r.status_code == 200, r.text
    assert r.content == ref.lens_path.read_bytes()
    digest = hashlib.sha256(r.content).hexdigest()
    assert r.headers["x-content-sha256"] == digest
    assert digest == doc["watchlists"][0]["scoring"]["lens"]["lens_sha256"]
    assert int(r.headers["content-length"]) == len(r.content)


@pytest.mark.asyncio
async def test_a_stale_handoff_is_refused_on_both_routes(registry):
    ref, doc = _current(registry)
    _write_lens(ref, seed=9)  # the lens file changed after the export
    for leaf in ("document", "lens"):
        r = await _get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}/{leaf}")
        assert r.status_code == 409, (leaf, r.text)
        assert r.json()["detail"]["code"] == "jlens_handoff_stale"
        assert "lens_changed" in r.json()["detail"]["stale_reasons"]


@pytest.mark.asyncio
async def test_an_invalid_handoff_is_refused(registry):
    ref, doc = _current(registry)
    path = ref.directory / hb.HANDOFF_DIR / f"{doc['handoff_id']}.json"
    broken = json.loads(path.read_text())
    broken["watchlists"][0]["scoring"].pop("definition_id")
    path.write_text(json.dumps(broken))
    for leaf in ("document", "lens"):
        r = await _get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}/{leaf}")
        assert r.status_code == 422, (leaf, r.text)
        assert r.json()["detail"]["code"] == "jlens_handoff_invalid"


@pytest.mark.asyncio
async def test_unknown_and_agent_callers(registry):
    _ref, doc = _current(registry)
    for leaf in ("document", "lens"):
        assert (await _get(f"/api/v1/jlens/handoffs/ho_0000000000000000/{leaf}")).status_code == 404
        agent = await _get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}/{leaf}", {AGENT_HEADER: "agent:x"})
        assert agent.status_code == 403, agent.text


# ── cross-repo: miForge's own reader on the real shapes ────────────────────────────────────────────────────────


def _miforge():
    root = miforge_repo()
    backend = root / "backend"
    python = miforge_python(root)
    if not python.is_file():
        # CI checks miForge out without its venv. The reader and its `core` imports are standard library only
        # (hashlib, json, pickle, zipfile), so this interpreter runs it faithfully.
        python = Path(sys.executable)
    source = backend / "src" / "services" / "watchlist_source.py"
    if not source.is_file():
        message = (f"miForge's watchlist reader ({source}) or interpreter ({python}) is absent (set MIFORGE_REPO / "
                   f"MIFORGE_PYTHON). Skipping is expected on the public mirror; set {REQUIRE_NEW}=1 to fail instead.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    return backend, python


def _pin(backend, python, served_dir, doc_route, lens_route, name):
    driver = Path(__file__).resolve().parents[1] / "support" / "miforge_watchlist_driver.py"
    out = subprocess.run([str(python), str(driver), str(backend), str(served_dir), doc_route, lens_route, name],
                         capture_output=True, text=True, timeout=300, cwd=str(backend))
    assert out.returncode == 0, out.stderr[-3000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.asyncio
async def test_miforges_reader_pins_what_these_routes_serve(registry, tmp_path):
    backend, python = _miforge()
    ref, doc = _current(registry)
    doc_route = f"/api/v1/jlens/handoffs/{doc['handoff_id']}/document"
    lens_route = f"/api/v1/jlens/handoffs/{doc['handoff_id']}/lens"
    served = tmp_path / "served"
    served.mkdir()
    headers = {}
    for leaf, route in (("document", doc_route), ("lens", lens_route)):
        r = await _get(route)
        assert r.status_code == 200, r.text
        (served / f"{leaf}.body").write_bytes(r.content)
        headers[leaf] = {"content-type": r.headers["content-type"], "content-length": r.headers["content-length"],
                         "x-content-sha256": r.headers["x-content-sha256"]}
    (served / "headers.json").write_text(json.dumps(headers))
    name = doc["watchlists"][0]["document"]["name"]
    pinned = _pin(backend, python, served, doc_route, lens_route, name)
    assert pinned.get("kind") == "Pinned", pinned
    assert pinned["handoff_id"] == doc["handoff_id"]
    assert pinned["lens_sha256"] == file_digest(ref.lens_path)
    assert pinned["layers"] == doc["watchlists"][0]["scoring"]["layers"]
    assert pinned["requests"] == [doc_route, lens_route]   # one read of each, nothing else
