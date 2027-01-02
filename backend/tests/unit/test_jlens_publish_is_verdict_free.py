"""051 FR-051.6 / BR-134 (2.2): a publish stays VERDICT-FREE. The files actually uploaded (the outbox the Hub client
receives) never include the gate, the local validation verdict, the acquisition record or a handoff, even when the
artifact directory holds them; and `publications.json` lists exactly those uploaded files.

Control M8 (0xcc/reviews/051_implementation_controls_2026-12-10.md): add `gate.json` to `PUBLISHED_FILES` → red.
"""
from __future__ import annotations

import json

from src.services import jlens_publications
from tests.unit.test_jlens_acquire_worker import TestThePublishWorkerRuns

FORBIDDEN = {"gate.json", "validation.json", "acquisition.json", "publications.json"}


def test_the_upload_carries_no_verdict(tmp_path):
    harness = TestThePublishWorkerRuns()
    with harness._harness(tmp_path) as h:
        ref = h.service.find("org/model")
        assert (ref.directory / "gate.json").is_file() and (ref.directory / "validation.json").is_file(), (
            "the fixture must hold a gate and a verdict, or this proves nothing")
        (ref.directory / "acquisition.json").write_text('{"source": {}}')
        (ref.directory / "handoffs").mkdir()
        (ref.directory / "handoffs" / "ho_1.json").write_text(json.dumps({"kind": "miworkbench.jlens-handoff/v1"}))
        h.task.run(model_id="m_1", target_repo="you/lenses")
        uploaded = h.uploads["files"]
        recorded = jlens_publications.latest(ref.directory)["files"]
    assert uploaded, "nothing was uploaded"
    assert not FORBIDDEN & set(uploaded), uploaded
    assert not any(name.startswith("ho_") or name == "handoffs" for name in uploaded), uploaded
    assert recorded == uploaded
