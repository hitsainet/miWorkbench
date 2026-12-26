"""A J-Lens score head may name its `edit.npz` by reference (debt 2026-12-23 item 6).

`patch.patch_ref = {candidate_id, patch_sha256}`: the scorer fetches `edit.npz` from miForge's patch-file route (the
J-Lens import's client, `MiForgeWsp.get_patch`) and refuses it unless its sha256 is `patch_sha256`. Exactly one of
`edit_npz_b64` and `patch_ref`; inline still scores.
"""
from __future__ import annotations

import base64
import types
import hashlib

import pytest
from pydantic import ValidationError

from src.schemas.wsp_scoring import HeadPatch, JlensScoreRequest
from src.services import jlens_wsp_score as js
from src.services import miforge_wsp_client
from src.services.wsp_score import ScoreRefused
from tests.unit.test_jlens_wsp_reachability import lens_world  # noqa: F401 - the fixture
from tests.unit.test_jlens_wsp_score_deadline import _scorable


class _Forge:
    def __init__(self, served=None, error=None):
        self.served, self.error, self.calls, self.closed = served, error, [], 0

    def __call__(self):
        return self

    def get_patch(self, candidate_id, name):
        self.calls.append((candidate_id, name))
        if self.error is not None:
            raise self.error
        return self.served[candidate_id]

    def close(self):
        self.closed += 1


def _by_ref(body, labels=("candidate",), sha=None):
    """The request with `labels`' patches sent by reference; returns it and the bytes miForge serves per candidate."""
    raw = body.model_dump(mode="json")
    served = {}
    for head in raw["heads"]:
        if head["label"] in labels:
            data = base64.b64decode(head["patch"].pop("edit_npz_b64"))
            cid = f"wspc_{head['label'].replace(':', '')}"
            served[cid] = data
            head["patch"]["patch_ref"] = {"candidate_id": cid,
                                          "patch_sha256": sha or hashlib.sha256(data).hexdigest()}
    return JlensScoreRequest.model_validate(raw), served


def test_a_patch_by_reference_is_fetched_verified_and_scores_as_inline(lens_world, monkeypatch):
    db, body, _ = _scorable(lens_world)
    inline = js.score_request(db, body)
    ref_body, served = _by_ref(body, labels=("candidate", "control:0"))
    forge = _Forge(served)
    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", forge)
    # The same bundle (a second `_scorable` rebuilds it, and the rebuild's sha need not equal the first's).
    added = []
    db2 = types.SimpleNamespace(query=db.query, add=added.append, commit=lambda: None)
    by_ref = js.score_request(db2, ref_body)
    assert sorted(forge.calls) == sorted((cid, "edit.npz") for cid in served)
    assert forge.closed == 2
    inline.pop("scored_at", None), by_ref.pop("scored_at", None)
    assert by_ref["sets"] == inline["sets"]
    assert len(added) == 1


def test_a_patch_whose_bytes_are_not_its_sha256_is_refused(lens_world, monkeypatch):
    db, body, added = _scorable(lens_world)
    ref_body, served = _by_ref(body, sha="0" * 64)
    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", _Forge(served))
    with pytest.raises(ScoreRefused) as exc:
        js.score_request(db, ref_body)
    assert exc.value.code == "patch_ref_sha256_mismatch" and exc.value.status == 409
    assert added == []


@pytest.mark.parametrize("error", [miforge_wsp_client.Unavailable("MIFORGE_API_URL is not set"),
                                   miforge_wsp_client.Refused(404, "candidate_not_found", "no such candidate")])
def test_miforge_unavailable_or_refusing_is_refused_clearly(lens_world, monkeypatch, error):
    db, body, _ = _scorable(lens_world)
    ref_body, _ = _by_ref(body)
    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", _Forge(error=error))
    with pytest.raises(ScoreRefused) as exc:
        js.score_request(db, ref_body)
    assert exc.value.code == "patch_ref_unavailable" and exc.value.status == 503


def test_an_unconfigured_miforge_is_refused_clearly(monkeypatch):
    def unset():
        raise miforge_wsp_client.Unavailable("MIFORGE_API_URL is not set")

    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", unset)
    patch = HeadPatch.model_validate({"manifest": {}, "patch_ref": {"candidate_id": "wspc_x", "patch_sha256": "a" * 64}})
    with pytest.raises(ScoreRefused) as exc:
        js.patch_arrays("candidate", patch)
    assert exc.value.code == "patch_ref_unavailable"


@pytest.mark.parametrize("patch", [
    {"manifest": {}},
    {"manifest": {}, "edit_npz_b64": "AAAA", "patch_ref": {"candidate_id": "wspc_x", "patch_sha256": "a" * 64}},
])
def test_a_patch_carries_exactly_one_source(patch):
    with pytest.raises(ValidationError, match="exactly one of edit_npz_b64 and patch_ref"):
        HeadPatch.model_validate(patch)


def test_an_inline_patch_never_calls_miforge(monkeypatch):
    def never():
        raise AssertionError("an inline patch must not reach miForge")

    monkeypatch.setattr(miforge_wsp_client, "MiForgeWsp", never)
    patch = HeadPatch.model_validate({"manifest": {}, "edit_npz_b64": base64.b64encode(b"npz").decode()})
    assert js.patch_arrays("candidate", patch) == b"npz"


def test_the_published_contract_offers_patch_ref():
    import json
    from pathlib import Path

    doc = json.loads((Path(__file__).resolve().parents[3] / "docs/schemas/miworkbench-wsp-scoring-v1.json").read_text())
    defs = doc["jlens_request"]["$defs"]
    assert set(defs["PatchRef"]["required"]) == {"candidate_id", "patch_sha256"}
    assert "patch_ref" in defs["HeadPatch"]["properties"]
    assert {"patch_ref_sha256_mismatch", "patch_ref_unavailable"} <= set(doc["refusals"])
