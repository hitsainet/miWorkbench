"""Hub profiles (operator 2026-12-18): `POST /jlens/handoffs/{id}/hub-documents` publishes a handoff's profiles (and
optionally watchlists) beside the lens on the Hub; `GET` of the same path lists the recorded publications.

Driven through the real app (`src.main.app`) and the real service, with only the three Hub calls replaced
(`HubClient`: lens digest, read, commit). Pinned:
- refusals come before any upload: a stale handoff, nothing to publish, no token, a Hub lens absent or not the bytes
  the handoff binds; each uploads nothing and records nothing;
- one commit carries every document and an index listing each file's SHA-256 and the shipped lens digest;
- earlier entries of the same lens survive a later publish, another lens's are dropped;
- the publication is recorded (repo, revision, files, digests) and answered;
- THE TOKEN never appears in the answer, the record, the logs or a refusal, in plain or base64 form.

Wiring controls (W1-W6) are in 0xcc/reviews/hub_profiles_controls_2026-12-18.md.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import re

import httpx
import pytest

from src.services import jlens_handoff_builder as hb
from src.services import jlens_hub_documents as hd
from src.services.jlens_identity import file_digest
from tests.support.jlens_gate_fixtures import make_artifact
from tests.unit.test_jlens_gate_record import registry  # noqa: F401 (fixture)

TOKEN = "hf_SeCrEtToKeN0123456789abcdefWRITE"
SHIPPED = "2" * 64
REPO, BASE = "owner/jacobian-lens", "org/hp/jlens/set"
LENS_FILE = "hp_jacobian_lens.pt"


class FakeHub:
    instances: list["FakeHub"] = []

    def __init__(self, token: str) -> None:
        self.token = token
        self.lens = {f"{BASE}/{LENS_FILE}": SHIPPED}
        self.files: dict[str, bytes] = dict(FakeHub.seed)
        self.commits: list[tuple[str, dict[str, bytes], str]] = []
        FakeHub.instances.append(self)

    seed: dict[str, bytes] = {}

    def head(self, repo):
        return "e" * 40

    def lens_sha256(self, repo, path, revision="main"):
        assert revision == "e" * 40, "the lens must be read at the head the commit builds on"
        return self.lens.get(path)

    def read(self, repo, path):
        return self.files.get(path)

    def commit(self, repo, files, message, parent=None):
        assert parent == "e" * 40, "the documents must be committed on the head the lens was checked at"
        self.commits.append((repo, dict(files), message))
        return "f" * 40


@pytest.fixture
def hub(monkeypatch):
    FakeHub.instances = []
    FakeHub.seed = {}
    monkeypatch.setattr(hd, "HubClient", FakeHub)
    monkeypatch.setattr(hd.publish, "__kwdefaults__", {**hd.publish.__kwdefaults__, "client_factory": FakeHub})
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("src.services.huggingface_sae_service.resolve_hf_token",
                        lambda explicit=None: explicit or None)
    return FakeHub


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


def _current_handoff(registry_root, *, profiles=2, watchlists=1, repo_id="org/hp", handoff_id="ho_00000000000000a1"):
    """A stored handoff that is CURRENT: its lens file and its publication are the latest."""
    from src.services import jlens_publications
    from tests.unit.test_jlens_handoff_builder import VALID

    ref = make_artifact(registry_root, repo_id)
    jlens_publications.record(ref.directory, {"repo": REPO, "revision": "a" * 40, "path_in_repo": BASE,
                                              "files": [LENS_FILE, "config.yaml", "README.md"],
                                              "local_lens_sha256": file_digest(ref.lens_path),
                                              "shipped_lens_sha256": SHIPPED}, "operator")
    doc = json.loads(json.dumps(VALID))
    doc["handoff_id"] = handoff_id
    doc["lens"]["lens_sha256"] = file_digest(ref.lens_path)
    doc["lens"]["publication"] = jlens_publications.latest(ref.directory)
    base_profile = doc["profiles"][0] if doc.get("profiles") else {"kind": hb.KIND_PROFILE}
    doc["profiles"] = []
    for i in range(profiles):
        p = json.loads(json.dumps(base_profile))
        p["profile_id"] = f"pr_{i:016x}"
        p["lens"] = {"slug": ref.slug, "lens_sha256": file_digest(ref.lens_path), "shipped_lens_sha256": SHIPPED}
        doc["profiles"].append(p)
    doc["watchlists"] = doc["watchlists"][:watchlists]
    hb.write(ref.directory, doc)
    return ref, doc


async def _post(handoff_id, body):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        return await client.post(f"/api/v1/jlens/handoffs/{handoff_id}/hub-documents", json=body)


def _forms(secret: str) -> list[str]:
    raw = secret.encode()
    return [secret, base64.b64encode(raw).decode(), base64.urlsafe_b64encode(raw).decode(),
            base64.b64encode(raw).decode().rstrip("=")]


def _assert_absent(secret: str, *texts: str) -> None:
    for text in texts:
        for form in _forms(secret):
            assert form not in text, f"the token leaked ({form[:6]}...)"


@pytest.mark.asyncio
async def test_publish_uploads_one_commit_with_an_index_and_records_it(registry, hub, caplog):
    ref, doc = _current_handoff(registry)
    caplog.set_level(logging.DEBUG)
    r = await _post(doc["handoff_id"], {"access_token": TOKEN, "include_watchlists": True})
    assert r.status_code == 200, r.text
    (client,) = hub.instances
    assert client.token == TOKEN
    (commit,) = client.commits
    repo, files, _ = commit
    assert repo == REPO
    names = sorted(files)
    wl_name = doc["watchlists"][0]["document"]["name"]
    assert names == sorted([f"{BASE}/documents-index.json", f"{BASE}/profiles/pr_{0:016x}.json",
                            f"{BASE}/profiles/pr_{1:016x}.json", f"{BASE}/watchlists/{hd._safe_name(wl_name, 'w')}.json"])
    index = json.loads(files[f"{BASE}/documents-index.json"])
    assert index["kind"] == hd.INDEX_KIND and index["lens"]["shipped_lens_sha256"] == SHIPPED
    for e in index["documents"]:
        assert e["sha256"] == hashlib.sha256(files[f"{BASE}/{e['file']}"]).hexdigest()
        assert e["lens_sha256"] == SHIPPED and e["handoff_id"] == doc["handoff_id"]
    assert json.loads(files[f"{BASE}/profiles/pr_{0:016x}.json"]) == doc["profiles"][0]
    assert json.loads(files[next(n for n in names if "/watchlists/" in n)]) == doc["watchlists"][0]
    body = r.json()
    assert (body["repo"], body["revision"], body["path_in_repo"], body["handoff_id"]) == (
        REPO, "f" * 40, BASE, doc["handoff_id"])
    assert body["index_sha256"] == hashlib.sha256(files[f"{BASE}/documents-index.json"]).hexdigest()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as c:
        listed = await c.get(f"/api/v1/jlens/handoffs/{doc['handoff_id']}/hub-documents")
    assert listed.status_code == 200 and listed.json()["publications"] == [body]
    record_text = (ref.directory / hd.RECORD_FILE).read_text()
    _assert_absent(TOKEN, r.text, listed.text, record_text, caplog.text)


@pytest.mark.asyncio
async def test_profiles_only_by_default(registry, hub):
    _, doc = _current_handoff(registry)
    r = await _post(doc["handoff_id"], {"access_token": TOKEN})
    assert r.status_code == 200, r.text
    assert [f["kind"] for f in r.json()["files"]] == ["profile", "profile"]


@pytest.mark.asyncio
@pytest.mark.parametrize("hub_lens, reason", [(None, "absent"), ("9" * 64, "republished")])
async def test_a_hub_lens_that_is_not_the_bound_bytes_is_refused_before_upload(registry, hub, hub_lens, reason,
                                                                               monkeypatch, caplog):
    ref, doc = _current_handoff(registry)
    original = FakeHub.__init__

    def init(self, token):
        original(self, token)
        self.lens = {} if hub_lens is None else {f"{BASE}/{LENS_FILE}": hub_lens}

    monkeypatch.setattr(FakeHub, "__init__", init)
    r = await _post(doc["handoff_id"], {"access_token": TOKEN})
    assert r.status_code == 409, r.text
    assert r.json()["detail"]["code"] == "jlens_hub_lens_mismatch"
    assert r.json()["detail"]["hub_lens_sha256"] == hub_lens
    assert hub.instances[0].commits == [] and not (ref.directory / hd.RECORD_FILE).exists()
    _assert_absent(TOKEN, r.text, caplog.text)


@pytest.mark.asyncio
async def test_a_stale_handoff_is_refused_before_any_hub_call(registry, hub):
    from src.services import jlens_publications

    ref, doc = _current_handoff(registry)
    jlens_publications.record(ref.directory, {"repo": REPO, "revision": "b" * 40, "path_in_repo": BASE,
                                              "files": [LENS_FILE], "local_lens_sha256": file_digest(ref.lens_path),
                                              "shipped_lens_sha256": "3" * 64}, "operator")
    r = await _post(doc["handoff_id"], {"access_token": TOKEN})
    assert r.status_code == 409 and r.json()["detail"]["code"] == "jlens_publication_stale", r.text
    assert hub.instances == []


@pytest.mark.asyncio
async def test_no_token_and_nothing_to_publish_are_refused(registry, hub):
    _, doc = _current_handoff(registry, profiles=0, watchlists=0)
    nothing = await _post(doc["handoff_id"], {"access_token": TOKEN})
    _, doc2 = _current_handoff(registry, repo_id="org/hq", handoff_id="ho_00000000000000b2")
    no_token = await _post(doc2["handoff_id"], {})
    missing = await _post("ho_0000000000000000", {"access_token": TOKEN})
    assert nothing.status_code == 422 and nothing.json()["detail"]["code"] == "jlens_hub_nothing_to_publish"
    assert no_token.status_code == 400 and no_token.json()["detail"]["code"] == "jlens_hub_token_missing"
    assert missing.status_code == 404
    assert hub.instances == []


@pytest.mark.asyncio
async def test_a_hub_failure_answers_502_without_the_token(registry, hub, monkeypatch, caplog):
    _, doc = _current_handoff(registry)

    def boom(self, repo, files, message, parent=None):
        raise RuntimeError(f"401 Unauthorized for Bearer {TOKEN}")

    monkeypatch.setattr(FakeHub, "commit", boom)
    caplog.set_level(logging.DEBUG)
    r = await _post(doc["handoff_id"], {"access_token": TOKEN})
    assert r.status_code == 502, r.text
    _assert_absent(TOKEN, r.text, caplog.text)


def test_the_index_keeps_this_lens_entries_and_drops_another_lens():
    doc = {"handoff_id": "ho_2", "lens": {"slug": "s", "publication": {"shipped_lens_sha256": SHIPPED,
                                                                         "path_in_repo": BASE, "revision": "r"}}}
    previous = {"kind": hd.INDEX_KIND, "documents": [
        {"file": "profiles/old.json", "lens_sha256": SHIPPED, "sha256": "1" * 64},
        {"file": "profiles/new.json", "lens_sha256": SHIPPED, "sha256": "0" * 64},
        {"file": "profiles/gone.json", "lens_sha256": "7" * 64, "sha256": "1" * 64}]}
    entries = [{"file": "profiles/new.json", "kind": "profile", "id": "new", "name": None, "data": b"{}"}]
    index = hd.build_index(doc, entries, previous)
    assert [e["file"] for e in index["documents"]] == ["profiles/new.json", "profiles/old.json"]
    assert index["documents"][0]["sha256"] == hashlib.sha256(b"{}").hexdigest()


def test_names_are_safe_and_unique():
    doc = {"lens": {"publication": {"shipped_lens_sha256": SHIPPED}},
           "watchlists": [{"document": {"name": "../../x y"}}, {"document": {"name": "../../x y"}}]}
    doc["watchlists"].append({"document": {"name": "_pii"}})
    files = [e["file"] for e in hd.plan(doc, include_profiles=True, include_watchlists=True)]
    assert files == ["watchlists/x-y.json", "watchlists/x-y-2.json", "watchlists/pii.json"]
    consumer = re.compile(r"^(profiles|watchlists)/[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.json$")  # miServer's FILE_RE
    assert all(consumer.match(f) for f in files)
