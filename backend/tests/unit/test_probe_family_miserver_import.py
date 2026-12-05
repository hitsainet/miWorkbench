"""Each member a family export ships is a definition miServer accepts (Feature 041 FPRD §7; FTASKS 14.5).

Cross-repo: the family is exported through the REAL route, and every exported file is validated in miServer's
own venv by miServer's own contract model (`tests/support/miserver_definition_driver.py`, a subprocess — nothing
of miServer is imported here). Skips loudly without a miServer checkout; fails under
`MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`. Per-probe serving PARITY needs the served model and is the live
acceptance (FTASKS 15.3/15.4), not this test.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import zipfile
from pathlib import Path

import pytest

from src.core.config import settings
from tests.support import family_fixtures as ff
from tests.support.random_behaviour import rng_for
from tests.support.sibling_repos import (MISERVER_PACKAGE, miserver_package, miserver_path_or_none, miserver_python,
                                         miserver_repo)
from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo

API = "/api/v1/probe-monitors"
FLAG = REQUIRE_NEW  # either spelling turns it on: tests/support/cross_repo.py
DRIVER = Path(__file__).resolve().parents[1] / "support" / "miserver_definition_driver.py"
#: The published contract the driver checks against when miServer's own `schema_errors` is absent (an older miServer).
SCHEMA = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "probe-definition-v1.json"
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "probe_definition_pre_identity.json"


def _miserver_or_skip() -> Path:
    root = miserver_repo()
    python = miserver_python(root)
    schema = miserver_path_or_none(root, "api", "schemas", "probe.py")
    if schema is None or not schema.is_file() or not python.is_file():
        message = (f"miServer (with an interpreter at {python}) is not at {root}; set MISERVER_REPO, and MISERVER_PYTHON for a checkout with no venv. Skipping is expected on the public "
                   f"mirror; set {FLAG}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    return root


async def test_every_exported_member_imports_into_miserver(client, async_session, request, tmp_path, monkeypatch):
    root = _miserver_or_skip()
    monkeypatch.setattr(settings, "data_dir", tmp_path, raising=False)
    monkeypatch.setattr(settings, "miserver_api_url", "", raising=False)
    key = await ff.catalogue(client, rng_for(request.node.nodeid))
    model = await ff.model(async_session)
    ds = await ff.source(async_session)
    base = json.loads(FIXTURE.read_text())
    for i in range(3):
        probe = await ff.member(async_session, model, ds, key=key, role="primary" if i == 0 else None, layer=i)
        document = {**base, "name": f"{base['name']}-member-{i}"}
        path = tmp_path / "defs" / f"{probe.id}.probe.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))
        probe.definition_path = str(path)
    await async_session.commit()
    archive = await client.get(f"{API}/behaviours/{key}/family/export")
    assert archive.status_code == 200, archive.text
    out_dir = tmp_path / "unzipped"
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zf:
        zf.extractall(out_dir)
    files = sorted(str(p) for p in out_dir.iterdir())
    assert len(files) == 3
    answer = _run_driver(root, files)
    assert answer["verdicts"] == {f: "ok" for f in files}, answer
    # miServer S-1 (`ece9e17d`, DEBT-044-a): its import checks the published schema too, so the driver must have run
    # miServer's own `schema_errors`, not the fallback, against a sibling that has it.
    own_check = miserver_path_or_none(root, "services", "probe_definition_schema.py")
    if own_check is not None and own_check.is_file():
        assert answer["schema_source"] == "miserver", answer

    # Negative control, kept as a test: an undeclared top-level field. miServer's Pydantic mirror allows it
    # (`extra="allow"`); the contract and miServer's import refuse it, and so must this check.
    bad = tmp_path / "defs" / "undeclared.probe.json"
    bad.write_text(json.dumps({**json.loads(Path(files[0]).read_text()), "undeclared_field": 1}))
    refused = _run_driver(root, [str(bad)])["verdicts"][str(bad)]
    assert refused.startswith("schema (") and "undeclared_field" in refused, refused


def _run_driver(root: Path, files: list[str]) -> dict:
    proc = subprocess.run([str(miserver_python(root)), "-c", DRIVER.read_text(), miserver_package(root), str(SCHEMA),
                           *files], cwd=root, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_the_driver_falls_back_to_the_published_schema(tmp_path):
    """An older miServer without `schema_errors`: the driver validates against the published contract itself, so the
    schema half never silently drops out. Run in miServer's interpreter against a stand-in package holding only the
    mirror module (an object with `model_validate`), so the fallback branch is the one that runs."""
    root = _miserver_or_skip()
    pkg = tmp_path / MISERVER_PACKAGE
    (pkg / "api" / "schemas").mkdir(parents=True)
    for d in (pkg, pkg / "api", pkg / "api" / "schemas"):
        (d / "__init__.py").write_text("")
    (pkg / "api" / "schemas" / "probe.py").write_text(
        "class ProbeDefinitionV1:\n    @staticmethod\n    def model_validate(doc):\n        return doc\n")
    doc = tmp_path / "doc.probe.json"
    doc.write_text(json.dumps({"undeclared_field": 1}))
    proc = subprocess.run([str(miserver_python(root)), "-c", DRIVER.read_text(), MISERVER_PACKAGE, str(SCHEMA), str(doc)],
                          cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-2000:]
    answer = json.loads(proc.stdout.strip().splitlines()[-1])
    assert answer["schema_source"] == "vendored", answer
    assert answer["verdicts"][str(doc)].startswith("schema (vendored)"), answer
