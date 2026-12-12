"""The miServer identity names `miserver_recalibrate_probe` depends on (Feature 039 FTASKS 6.9; miServer 038 FR-38.7).

Read from miServer's OWN `create_app().openapi()` through the sibling checkout (the
`test_miserver_session_api_names.py` pattern): `GET /api/probes/{id}` documents `detector_digest`,
`detector_digest_source` and `identity_algorithm`, and `ProbeRecalibrationRequest` takes
`decision_digest` and `decision_revision`. The tool reads exactly these names; miServer pins its side.
Skips LOUDLY naming `MISERVER_REPO` when miServer is not checked out (the public mirror) or does not serve
them yet; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from tests.support.sibling_repos import miserver_repo, miserver_package, miserver_python
from tests.support.cross_repo import require_cross_repo

SUMMARY_FIELDS = ("detector_digest", "detector_digest_source", "identity_algorithm")
REQUEST_FIELDS = ("decision_digest", "decision_revision")
REQUIRE = require_cross_repo()


def _absent(message: str) -> None:
    if REQUIRE:
        pytest.fail(message)
    pytest.skip("CROSS-REPO, SKIPPED LOUDLY: " + message)


def _openapi() -> dict:
    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        _absent(f"miServer is not checked out at {repo} (set MISERVER_REPO)")
    code = (f"import json; from {pkg}.main import create_app; "
            "print('@@OPENAPI@@' + json.dumps(create_app().openapi()))")
    python = miserver_python(repo)
    interpreter = str(python) if python.is_file() else sys.executable
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DATABASE_URL", "PYTHONPATH"))}
    out = subprocess.run([interpreter, "-B", "-c", code], cwd=repo, env=env, capture_output=True,
                         text=True, timeout=240)
    lines = [ln for ln in out.stdout.splitlines() if ln.startswith("@@OPENAPI@@")]
    if out.returncode != 0 or not lines:
        _absent(f"miServer's app could not be imported at {repo} ({out.stderr.strip()[-300:]})")
    return json.loads(lines[0][len("@@OPENAPI@@"):])


def _resolve(document: dict, schema: dict) -> dict:
    while "$ref" in schema:
        schema = document["components"]["schemas"][schema["$ref"].rsplit("/", 1)[-1]]
    return schema


def _properties_reachable(document: dict, schema: dict, depth: int = 0) -> set:
    """Every property name reachable from a response schema (through refs, allOf/anyOf, data)."""
    if depth > 6 or not isinstance(schema, dict):
        return set()
    schema = _resolve(document, schema)
    names = set((schema.get("properties") or {}).keys())
    for child in list((schema.get("properties") or {}).values()) + [
            *schema.get("allOf", []), *schema.get("anyOf", []), *schema.get("oneOf", [])]:
        names |= _properties_reachable(document, child, depth + 1)
    return names


def test_get_probe_documents_the_identity_names():
    document = _openapi()
    route = (document.get("paths") or {}).get("/api/probes/{probe_id}", {}).get("get")
    if route is None:
        _absent("miServer does not serve GET /api/probes/{probe_id} at "
                f"{miserver_repo()} (set MISERVER_REPO)")
    schema = route["responses"]["200"]["content"]["application/json"]["schema"]
    names = _properties_reachable(document, schema)
    missing = [name for name in SUMMARY_FIELDS if name not in names]
    if missing and not REQUIRE:
        pytest.skip(f"miServer at {miserver_repo()} does not document {missing} yet (miServer 038 S1)")
    assert not missing, missing


def test_the_recalibrate_request_takes_the_identity_fields():
    document = _openapi()
    schema = (document.get("components") or {}).get("schemas", {}).get("ProbeRecalibrationRequest")
    if schema is None:
        _absent(f"miServer at {miserver_repo()} has no ProbeRecalibrationRequest (set MISERVER_REPO)")
    missing = [name for name in REQUEST_FIELDS if name not in (schema.get("properties") or {})]
    if missing and not REQUIRE:
        pytest.skip(f"miServer at {miserver_repo()} does not take {missing} yet (miServer 038 S1)")
    assert not missing, missing

