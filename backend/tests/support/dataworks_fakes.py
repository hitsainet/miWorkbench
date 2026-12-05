"""miDataworks answers in the shapes its contract declares (`vendored/midataworks-answers-v1.json`, 046-3), for tests
that fake it. A fake built here passes the fake check (`tests/support/contract_fakes.py`), which judges every fake
miDataworks 2xx against the route's entry in its STRICT form since 046-3: an undeclared key, a missing required one
or a wrong type fails the test.

* `answer(key, http_status, **overrides)`: one route's whole answer, every property filled from its definition, then
  `overrides` on top (a shallow merge).
* `pending(**overrides)`: miDataworks' pending `202` (`ApprovalPending`), as `core/agent_origin.py` answers it.
* `version_manifest(...)`: a whole `midataworks.dataset-version` manifest, valid against the vendored document (a
  schema sample cannot be: the document's `oneOf` alternatives and id patterns need real values).
"""
from __future__ import annotations

import copy
import functools
import json
from pathlib import Path
from typing import Any, Optional

CONTRACT = Path(__file__).resolve().parents[2] / "src" / "mcp_server" / "vendored" / "midataworks-answers-v1.json"
H = "0" * 64
#: The vendored document `version_manifest` answers (`backend/src/schemas/vendored/`, byte-equal to docs/schemas/).
MANIFEST_ID = "https://raw.githubusercontent.com/hitsainet/miDataworks/main/docs/schemas/midataworks-dataset-version-v1.json"


@functools.lru_cache(maxsize=1)
def contract() -> dict[str, Any]:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def version_manifest(splits: Optional[dict[str, int]] = None, published: bool = True,
                     version_id: str = "dv_1") -> dict[str, Any]:
    splits = splits or {"train": 120, "test": 80}
    return {
        "kind": "midataworks.dataset-version", "schema_version": "1",
        "producer": {"app": "miDataworks", "build": "b1", "generated_at": "2026-10-16T00:00:00Z"},
        "version": {"dataset": "stakes", "version_id": version_id, "number": 3,
                    "parent_version_id": None, "created_at": "2026-10-16T00:00:00Z",
                    "created_by_origin": "operator",
                    "recipe": {"format": "dw.recipe/v1", "sha256": H}, "seed": 1,
                    "row_key_scheme": "k"},
        "target": {"kind": "dataset", "dataset_target_type": "detector", "trl_type": None,
                   "trl_version": None, "detector_role": None, "miforge_set_kind": None,
                   "contract_reference": None},
        "sources": [{"source_id": "src_1",
                     "origin": {"kind": "hub", "repo_id": "org/raw", "config": None,
                                "split": "train", "revision": "b" * 40},
                     "licence": {"displayed": "MIT", "raw": "mit", "origin": "card_data",
                                 "licence_class": "permits_redistribution", "table_version": 1},
                     "terms_status": "not_recorded", "gated": False, "extensions": {}}],
        "content": {"content_kind": "rows", "columns": [],
                    "splits": [{"name": n, "path": f"data/{n}.parquet", "rows": r, "bytes": 1,
                                "sha256": H, "logical_digest": H, "label_counts": {},
                                "held_out": False, "evaluation_only": False, "extensions": {}}
                               for n, r in splits.items()],
                    "projection": {"label_resolver": "dw.effective-label/v1", "label_column": None,
                                   "omitted_excluded": 0, "omitted_flagged_unresolved": 0,
                                   "overrides_applied": 0},
                    "labelers": [], "calibration": []},
        "caveats": [],
        "publication": ({"state": "published", "repo_id": "org/stakes", "repo_type": "dataset",
                         "visibility": "private", "commit": "a" * 40,
                         "published_at": "2026-10-16T00:00:00Z",
                         "verification": {"result": "hashes_match", "files_checked": 2,
                                          "checked_at": "2026-10-16T00:00:00Z"}}
                        if published else None),
        "extensions": {},
    }


#: `$id` → a whole, valid document, for the sampler (`answer_samples.sample`) to answer where a route's body IS that
#: document (`dataworks_get_version_manifest`).
DOCUMENT_EXAMPLES = {MANIFEST_ID: version_manifest}


def answer(key: str, http_status: str = "200", **overrides: Any) -> Any:
    """A complete answer for one of miDataworks' routes (`key` is the contract's `"<METHOD> <path>"`): every
    property of the entry's FIRST alternative that is not the pending answer, filled; `overrides` on top."""
    from tests.support.answer_samples import sample

    schema = contract()["responses"][key][http_status]
    value = sample(_not_pending(schema), contract())
    if isinstance(value, dict):
        value = {**value, **overrides}
    return value


def _not_pending(schema: dict[str, Any]) -> dict[str, Any]:
    ref = schema.get("$ref", "")
    if ref.startswith("#/$defs/"):
        target = contract()["$defs"][ref.split("/")[-1]]
        alts = target.get("anyOf") or target.get("oneOf")
        if alts:
            return next((a for a in alts if not a.get("$ref", "").endswith("/ApprovalPending")), alts[0])
    return schema


def _union_of(schema: dict[str, Any]) -> Any:
    ref = schema.get("$ref", "")
    target = contract()["$defs"].get(ref.split("/")[-1], {}) if ref.startswith("#/$defs/") else {}
    return target.get("anyOf") or target.get("oneOf") or []


def pending(action: str = "hub_push", **overrides: Any) -> dict[str, Any]:
    """miDataworks' pending `202` for a gated agent call, every field `ApprovalPending` always sends."""
    approval_id = overrides.pop("approval_id", "apr_" + "0" * 32)
    body = {
        "approval_id": approval_id, "status": "pending", "action": action,
        "request_digest": "sha256:" + "0" * 64, "expires_at": "2026-11-29T00:00:00Z",
        "hint": "miDataworks holds this for the operator's approval",
        "approval": {"id": approval_id, "status": "pending", "decide_in": "midataworks", "then": "server_runs",
                     "summary": f"{action} (a test approval)"},
    }
    body.update(overrides)
    body["approval_id"] = approval_id
    return copy.deepcopy(body)


def route_key(method: str, path: str) -> Optional[str]:
    """The contract's key of the route a request names (`/api/v1/versions/dv_1` → `GET /api/v1/versions/{version_id}`),
    or None."""
    from tests.support.contract_fakes import _key_for

    found = _key_for("dataworks", method.upper(), path)
    return found[1] if found and found[0] == "responses" else None


def completed(method: str, path: str, body: Any, status: Optional[str] = None) -> Any:
    """`body` as miDataworks sends it: its own fields, and every field the route's entry always sends that it lacks,
    filled neutrally (`answer_samples.complete`). For a fake that scripts only what its test reads."""
    from tests.support.answer_samples import complete

    key = route_key(method, path)
    if key is None or not isinstance(body, dict):
        return body
    entry = contract()["responses"][key]
    if status is None:
        from tests.support.contract_fakes import own_status

        status = str(own_status("dataworks", method.upper(), path, body))
    schema = entry.get(status)
    if schema is None:
        return body  # a status the route does not declare: the fake check names it
    if body.get("status") == "pending" and "approval_id" in body and status == "202" \
            and "ApprovalPending" in json.dumps(schema) + json.dumps(_union_of(schema)):
        return pending(**body)
    out = complete(schema, body, contract())
    if isinstance(out, dict) and out.get("approval") == {}:
        # an approval row's `approval` is an open object in the contract and the suite's shared shape on the wire
        # (`services/result_language.py` `approval_view`): what the result language reads at the root
        out["approval"] = {"id": str(out.get("id") or out.get("approval_id") or "apr_1"),
                           "status": out.get("status") if out.get("status") in (
                               "pending", "executing", "executed", "failed", "rejected", "expired") else "pending",
                           "decide_in": "midataworks", "then": "server_runs", "summary": "a test approval"}
    return out


def approval_action(method: str, path: str) -> Optional[str]:
    """The approval action miDataworks files for an agent's call to this route (the entry's `x-approval-action`),
    or None for a route it never gates."""
    key = route_key(method, path)
    return contract()["responses"][key].get("x-approval-action") if key else None
