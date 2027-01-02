"""F3 (069 review): a rebuild replaces the previous build's files only at its commit.

The weights file (and a barrier's steer-parity sidecar) has one name per probe. The build used to write it in place
before its own checks, and a refusal then removed "its" file: by then the only copy of the head the CURRENT document
names. Now `build` writes every file under a build-specific staged name, and the worker renames them into place under
the row lock just before the commit that records the new document (`promote_files`), restoring the previous files if
that commit fails.

These run the REAL task body (`build_probe_definition.run`) against real rows in the test database, with `build` replaced
by a stand-in that writes its files under staged names exactly as the real one does (`staged_path`, `STAGED_KEY`). The
refusal path through the REAL builder is `test_probe_monitor_pipeline.py`'s
`test_a_refused_rebuild_leaves_the_previous_build_intact`.
"""
from __future__ import annotations

import contextlib
import hashlib

import pytest

from src.schemas.probe_identity import current_revision
from tests.unit.test_probe_decision import make_rows, sync_db  # noqa: F401


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def harness(sync_db, tmp_path, monkeypatch):  # noqa: F811
    import src.services.probe_definition_builder as builder
    import src.workers.probe_monitor_tasks as tasks
    from src.schemas.probe_definition_v2 import ProbeDefinitionV2
    from src.services import file_digest
    from src.services.probe_decision import ensure_decision_snapshot
    from src.workers.base_task import DatabaseTask
    from tests.unit.test_probe_definition_v2 import v2_document

    rows = make_rows(sync_db, tmp_path)
    ensure_decision_snapshot(sync_db, rows.probe)
    monkeypatch.setattr("src.core.config.settings.data_dir", str(tmp_path / "data"), raising=False)
    monkeypatch.setattr("src.core.cancellation.record_progress", lambda *a, **k: None)
    monkeypatch.setattr(tasks, "emit_probe_definition_built", lambda *a, **k: None)
    file_digest.clear()
    state = {"weights": b"", "parity": None, "during": None}

    def fake_build(db, probe_id, **_kwargs):
        """The real builder's file handling: every file under this build's staged name, the document naming the
        final one, the staged pairs handed to the worker under `STAGED_KEY`."""
        from src.models.probe_monitor import ProbeMonitor

        probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).one()
        token = builder.new_build_token()
        final = builder.definition_weights_path(probe_id)
        staged = builder.staged_path(final, token)
        staged.parent.mkdir(parents=True, exist_ok=True)
        staged.write_bytes(state["weights"])
        files = [[str(staged), str(final)]]
        if state["parity"] is not None:
            parity_final = builder.definition_parity_path(probe_id)
            parity_staged = builder.staged_path(parity_final, token)
            parity_staged.write_bytes(state["parity"])
            files.append([str(parity_staged), str(parity_final)])
        if state["during"] is not None:
            state["during"](probe_id)
        document = ProbeDefinitionV2.model_validate(
            v2_document(sha256=_sha(state["weights"]), path=final.name))
        record = {
            "resolved": {
                "vectors": 8, "bytes": 0, "sha256": "",
                "detector_digest": "d" * 64,
                "decision_digest": probe.decision_digest,
                "decision_revision": current_revision(probe.calibration_history),
                "identity_source": "built",
                "rung": int(probe.rung or 0),
            },
            "weights": {"path": str(final), "name": final.name, "sha256": _sha(state["weights"]),
                        "bytes": len(state["weights"])},
            builder.STAGED_KEY: {"token": token, "files": files},
        }
        return document, record

    monkeypatch.setattr(builder, "build", fake_build)

    @contextlib.contextmanager
    def _get_db():
        yield sync_db

    monkeypatch.setattr(DatabaseTask, "get_db", lambda _self: _get_db())

    def run(weights: bytes, parity=None):
        state["weights"], state["parity"] = weights, parity
        result = tasks.build_probe_definition.run(probe_id=rows.probe.id)
        sync_db.expire_all()
        return result

    def on_disk():
        folder = builder.definition_dir()
        return {p.name: p.read_bytes() for p in sorted(folder.iterdir())} if folder.exists() else {}

    yield {"rows": rows, "run": run, "state": state, "db": sync_db, "builder": builder, "on_disk": on_disk}
    file_digest.clear()


def _verified(harness):
    from src.services.probe_definition_files import verified_weights

    return verified_weights(harness["rows"].probe)


def test_a_rebuild_replaces_the_files_only_at_its_commit(harness):
    builder, probe = harness["builder"], harness["rows"].probe
    first = harness["run"](b"A" * 64)
    assert first["status"] == "completed", first
    assert _verified(harness).weights_ref["sha256"] == _sha(b"A" * 64)
    previous = harness["on_disk"]()
    assert sorted(previous) == sorted([f"{probe.id}.probe.json", f"{probe.id}.weights.safetensors"])

    seen = {}

    def during(_probe_id):
        # Mid-build (the GPU work): the previous build's files are untouched and still verify.
        seen["files"] = {k: v for k, v in harness["on_disk"]().items() if not k.startswith(".")}
        seen["sha"] = _verified(harness).weights_ref["sha256"]

    harness["state"]["during"] = during
    import os

    renames = []
    real_replace = os.replace

    def recording(src, dst, *a, **k):
        renames.append((os.path.basename(str(src)), os.path.basename(str(dst))))
        return real_replace(src, dst, *a, **k)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "replace", recording)
        second = harness["run"](b"B" * 64)
    assert second["status"] == "completed", second
    assert seen == {"files": previous, "sha": _sha(b"A" * 64)}
    # Promoted from the staged names, the document LAST: a reader that sees the new document sees its new head.
    promoted = [dst for src, dst in renames if ".build-" in src and not src.endswith(".partial")]
    assert promoted == [f"{probe.id}.weights.safetensors", f"{probe.id}.probe.json"], renames
    now = harness["on_disk"]()
    # Replaced at the commit, nothing staged or kept left behind.
    assert sorted(now) == sorted(previous)
    assert now[f"{probe.id}.weights.safetensors"] == b"B" * 64
    assert _verified(harness).weights_ref["sha256"] == _sha(b"B" * 64)
    assert probe.definition_sha256 == second["sha256"] == _sha(now[f"{probe.id}.probe.json"])
    # The staged pairs are the worker's, never stored.
    assert builder.STAGED_KEY not in probe.definition_build
    assert probe.definition_build["weights"]["path"] == str(builder.definition_weights_path(probe.id))


def test_a_failed_commit_restores_the_previous_files(harness, monkeypatch):
    probe = harness["rows"].probe
    harness["run"](b"A" * 64, parity=b"P" * 32)
    previous = harness["on_disk"]()
    built_sha = probe.definition_sha256
    db = harness["db"]
    real_commit = db.commit
    calls = {"n": 0}

    def failing_commit():
        calls["n"] += 1
        raise RuntimeError("the database went away")

    monkeypatch.setattr(db, "commit", failing_commit)
    with pytest.raises(RuntimeError, match="went away"):
        harness["run"](b"B" * 64)            # no sidecar this time: the previous one is retired at the commit
    monkeypatch.setattr(db, "commit", real_commit)
    db.rollback()
    db.expire_all()
    assert calls["n"] == 1
    # Byte for byte the previous build, the sidecar included; no staged or kept copy left beside.
    assert harness["on_disk"]() == previous
    assert probe.definition_sha256 == built_sha
    assert _verified(harness).weights_ref["sha256"] == _sha(b"A" * 64)


def test_a_failure_before_the_commit_discards_the_staged_files(harness, monkeypatch):
    builder = harness["builder"]
    harness["run"](b"A" * 64)
    previous = harness["on_disk"]()

    def broken(definition, path):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(builder, "write_definition", broken)
    with pytest.raises(OSError):
        harness["run"](b"B" * 64)
    assert harness["on_disk"]() == previous
    assert _verified(harness).weights_ref["sha256"] == _sha(b"A" * 64)


def test_a_sidecar_the_new_document_does_not_name_is_retired(harness):
    probe = harness["rows"].probe
    harness["run"](b"A" * 64, parity=b"P" * 32)
    assert f"{probe.id}.steer-parity.safetensors" in harness["on_disk"]()
    harness["run"](b"B" * 64)
    assert sorted(harness["on_disk"]()) == sorted([f"{probe.id}.probe.json", f"{probe.id}.weights.safetensors"])
    # And a rebuild that carries one again puts it back.
    harness["run"](b"C" * 64, parity=b"Q" * 32)
    assert harness["on_disk"]()[f"{probe.id}.steer-parity.safetensors"] == b"Q" * 32
