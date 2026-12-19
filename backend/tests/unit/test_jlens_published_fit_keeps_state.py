"""A PUBLISHING J-lens fit keeps its fp32 fit state as the resumable part `pub-<lens id>` (2026-12-15), so a published
lens can be continued with `resume_from_part`. Runs the REAL fitter, part store and state files (toy model); only the
publish gate is stubbed to its two outcomes. Payload and call count asserted."""

from __future__ import annotations

import json

import pytest
import torch

from tests.unit.test_jlens_resumable_fit import PROMPTS
from tests.unit.test_jlens_resumable_fit_wiring import REPO, _lens, _run, env  # noqa: F401 - the fixture


@pytest.fixture
def gate(monkeypatch):
    """`_validate_and_commit` answering published (or not); counts its calls."""
    from src.workers import jlens_fit_tasks

    calls = {"n": 0, "published": True}

    def commit(**kwargs):
        calls["n"] += 1
        return calls["published"], None, None, None

    monkeypatch.setattr(jlens_fit_tasks, "_validate_and_commit", commit)
    monkeypatch.setattr(jlens_fit_tasks, "_validation_block", lambda report: {})
    monkeypatch.setattr(jlens_fit_tasks, "_unpublished_reason", lambda **k: None)
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "finish_row", lambda *a, **k: True)
    return calls


def _parts(tmp):
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_merge import list_parts

    return {p.label: p for p in list_parts(JLensArtifactService(tmp), REPO)}


def test_the_label_is_derived_from_the_lens_id():
    from src.services.jlens_merge import PART_LABEL_RE, published_state_label

    assert published_state_label("gemma-2-2b") == "pub-gemma-2-2b"
    assert published_state_label("Org--Tiny@fit-20261215") == "pub-org--tiny.fit-20261215"
    long = published_state_label("x" * 200)
    assert len(long) == 64 and PART_LABEL_RE.match(long)


def test_a_published_fit_keeps_a_resumable_part_with_its_provenance(env, gate):
    from src.services.jlens_fit_state import STATE_FILE, fitter_code_digest, read_summary

    out = _run(PROMPTS[:11], corpus="seg1", corpus_construction="records")
    assert gate["n"] == 1 and out["published"] is True
    label = out["state_part"]["part_label"]
    assert label == f"pub-{out['lens_id']}"
    assert out["state_part"]["kept"] is True and out["state_part"]["prompts_total"] == 11
    part = _parts(env)[label]
    assert part.resumable and part.prompts_total == 11 and part.state_bytes > 0
    assert part.published_lens_id == out["lens_id"] and part.corpus_construction == "records"
    prov = read_summary(next(env.glob("*.parts")) / label / STATE_FILE)["provenance"]
    assert prov["fitter_code"] == fitter_code_digest() and prov["corpus_construction"] == "records"
    assert json.loads(prov["weights_identity"]) and prov["dtype"]
    assert "corpus: seg1" in (next(env.glob("*.parts")) / label / "config.yaml").read_text()
    assert (next(env.glob("*.parts")) / label / "fit-corpus-hashes.json").is_file()


def test_resuming_the_published_part_continues_and_counts_cumulatively(env, gate):
    _run(PROMPTS, corpus="all", part_label="whole")
    out = _run(PROMPTS[:11], corpus="seg1")
    label = out["state_part"]["part_label"]
    cont = _run(PROMPTS[11:], corpus="seg2", resume_from_part=label)
    assert (cont["part_label"], cont["prompts_seen"], cont["prompts_this_run"], cont["published"]) == (
        label, 24, 13, False)
    assert gate["n"] == 1  # the continuation is a part: it never reaches the publish gate
    whole, grown = _lens(env, "whole"), _lens(env, label)
    for layer in whole:
        assert torch.equal(whole[layer], grown[layer])
    part = _parts(env)[label]
    assert part.prompts_total == 24 and part.published_lens_id == out["lens_id"]


def test_a_refused_publish_keeps_no_state(env, gate):
    gate["published"] = False
    out = _run(PROMPTS[:6], corpus="a")
    assert out["state_part"] is None and _parts(env) == {}


def test_measure_only_keeps_nothing(env, gate, monkeypatch):
    monkeypatch.setattr("src.services.jlens_fit_measure.record_measurement", lambda **k: {"id": 1})
    out = _run(PROMPTS[:6], corpus="a", measure_only=True)
    assert out["measure_only"] is True and gate["n"] == 0 and _parts(env) == {}
    assert not list(env.glob("*.parts/*"))


def test_a_part_fit_keeps_no_pub_duplicate(env, gate):
    _run(PROMPTS[:6], corpus="a", part_label="g0")
    assert set(_parts(env)) == {"g0"} and gate["n"] == 0


def test_a_failure_keeping_the_state_is_answered_not_raised(env, gate, monkeypatch):
    from src.services import jlens_merge

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(jlens_merge, "keep_part_fit", boom)
    out = _run(PROMPTS[:6], corpus="a")
    assert out["published"] is True and out["state_part"]["kept"] is False
    assert "disk full" in out["state_part"]["error"]


def test_the_parts_route_and_mcp_answer_carry_published_lens_id():
    from src.api.v1.endpoints.jlens import FitPart
    from src.services.jlens_merge import PartSummary

    summary = PartSummary(label="pub-x", layers=[0], lens_sha256="a", corpus="c", n_prompts=1, converged=None,
                          lens_written_at="t", resumable=True, published_lens_id="x")
    assert FitPart(**summary.to_dict()).published_lens_id == "x"
