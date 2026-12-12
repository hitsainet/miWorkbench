"""The miDataworks fakes are miDataworks' (046-3): built and completed from ITS vendored contract, never miWorkbench's.

miDataworks' paths start with `/api/v1` like miWorkbench's, and several are the same path (`/api/v1/datasets`,
`/api/v1/jobs/{id}`). Before 046-3 the shared completion path (`miserver_fakes.complete_response`) completed any
`/api/v1` answer from miWorkbench's contract, whatever host it was for; harmless while miDataworks' fakes went
unjudged, wrong once they are judged.

Controls (0xcc/reviews/train_w1_2026-11-28.md, part 2):
  `complete_response` treats miDataworks' host as miWorkbench's    → test_a_dataworks_answer_is_completed_from_its_own_contract red
"""
from __future__ import annotations

import httpx


def test_a_dataworks_answer_is_completed_from_its_own_contract():
    from tests.support.dataworks_fakes import contract
    from tests.support.miserver_fakes import complete_response

    request = httpx.Request("GET", "http://dataworks.invalid/api/v1/datasets")
    completed = complete_response(request, httpx.Response(200, json={"items": []}, request=request)).json()
    ref = contract()["responses"]["GET /api/v1/datasets"]["200"]["$ref"].split("/")[-1]
    required = set(contract()["$defs"][ref]["required"])
    assert required <= set(completed), sorted(required - set(completed))
    assert set(completed) <= set(contract()["$defs"][ref]["properties"]), sorted(completed)


def test_a_pending_answer_keeps_its_own_id_in_its_approval():
    from tests.support.dataworks_fakes import completed

    body = completed("DELETE", "/api/v1/versions/v1", {"approval_id": "apr_x", "status": "pending",
                                                         "action": "version_delete"}, "202")
    assert body["approval"]["id"] == "apr_x" and body["approval"]["decide_in"] == "midataworks"
    assert {"request_digest", "expires_at", "hint"} <= set(body)


def test_the_manifest_example_is_the_vendored_documents():
    import json
    from pathlib import Path

    import jsonschema

    from tests.support.dataworks_fakes import MANIFEST_ID, version_manifest

    document = json.loads((Path(__file__).resolve().parents[3] / "src" / "schemas" / "vendored"
                           / "midataworks-dataset-version-v1.json").read_text(encoding="utf-8"))
    assert document["$id"] == MANIFEST_ID
    assert not list(jsonschema.Draft202012Validator(document).iter_errors(version_manifest()))
