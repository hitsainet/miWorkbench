"""050 P3 (3.1): the gate state table, `evaluate` and the worker's `recheck` (FTDD 6.2, 6.4; FR-050.8 to .10).

Every row is built on disk the way production writes it (`record_gate` goes through `bind_gate` and `save_gate`), the
current weights are `loaded_weights` (only the cache read is replaced) and the comparison, digests and gate file are
real.

Controls (050_implementation_controls): M1 (`is_blocking` back to `is not GO`), M5 (lens digest comparison deleted),
M6 (band-report digest comparison deleted), M9 (`decision=` dropped from the GO-AT-LARGER-SCALE block).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services.jlens_band_report import GateDecision
from src.services.jlens_gate import (
    GALS_NOTE,
    GateBlock,
    JLensRefusal,
    OverrideNeeded,
    PathClass,
    evaluate,
    recheck,
    stamp,
)
from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate, replace_lens

ROW = SimpleNamespace(id="m_1", repo_id="org/model")


@pytest.fixture(autouse=True)
def _weights(monkeypatch):
    clear_digest_cache()
    loaded_weights(monkeypatch)
    yield
    clear_digest_cache()


def _ref(tmp_path, decision=None, **kw):
    ref = make_artifact(tmp_path, "org/model", **kw)
    if decision is not None:
        record_gate(ref, decision)
    return ref


# ── the state table ─────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("decision, state, note", [
    ("go", "go", None),
    ("go_at_larger_scale", "go_at_larger_scale", GALS_NOTE),
])
def test_go_and_go_at_larger_scale_open_use_and_say_which(tmp_path, decision, state, note):
    ref = _ref(tmp_path, decision)
    block = evaluate(ROW, ref, PathClass.INTERVENTION)
    assert block.to_dict() == {
        "applies": True, "slug": ref.slug, "decision": decision, "state": state, "stale_reason": None,
        "identity_check": "match", "lens_sha256": file_digest(ref.lens_path), "note": note, "override": None,
        "warnings": []}


@pytest.mark.parametrize("decision, setup, state, stale_reason", [
    (None, None, "none", None),
    ("no_go", None, "no_go", None),
    ("go", "replace_lens", "stale", "lens_changed"),
    ("go", "rewrite_band_report", "stale", "band_report_changed"),
    ("go", "legacy_gate", "none", None),
])
def test_the_blocking_states_refuse_ungated(tmp_path, decision, setup, state, stale_reason):
    ref = _ref(tmp_path, decision)
    if setup == "replace_lens":
        replace_lens(ref)
    elif setup == "rewrite_band_report":
        path = Path(ref.directory) / "band-report.json"
        path.write_text(path.read_text().replace('"fixture"', '"fixture, recomputed"'))
    elif setup == "legacy_gate":
        path = Path(ref.directory) / "gate.json"
        stored = json.loads(path.read_text())
        for key in ("schema", "bound"):
            stored.pop(key)
        path.write_text(json.dumps(stored))
    clear_digest_cache()
    with pytest.raises(JLensRefusal) as refused:
        evaluate(ROW, ref, PathClass.INTERVENTION)
    assert refused.value.code == "jlens_ungated"
    gate = refused.value.details["gate"]
    assert gate["state"] == state and gate["stale_reason"] == stale_reason
    assert gate["decision"] == (None if state == "none" else decision)
    # 050 P4 4.4: the override request first (for the refused use), then the gate read
    assert [n["tool"] for n in refused.value.next] == ["request_jlens_override", "get_jlens_gate"]


def test_a_gate_bound_to_other_weights_reads_stale(tmp_path):
    from src.services import jlens_identity
    from tests.support.jlens_gate_fixtures import hub_identity

    ref = _ref(tmp_path, "go")
    # The lens's record changed (a refit that kept the bytes): the gate judged other weights.
    other = hub_identity(repo_id="org/model", revision="f" * 40)
    (Path(ref.directory) / "config.yaml").write_text(f"{jlens_identity.CONFIG_KEY}: {other.model_dump_json()}\n")
    with pytest.MonkeyPatch.context() as mp:
        loaded_weights(mp, revision="f" * 40)
        with pytest.raises(JLensRefusal) as refused:
            evaluate(ROW, ref, PathClass.INTERVENTION)
    assert refused.value.details["gate"]["stale_reason"] == "weights_changed"


def test_a_go_gate_with_an_unrecorded_identity_still_blocks(tmp_path):
    """Cannot happen after 050 (no gate binds an unrecorded identity); a hand-made one still blocks."""
    ref = _ref(tmp_path, "go")
    (Path(ref.directory) / "config.yaml").unlink()
    with pytest.raises(JLensRefusal) as refused:
        evaluate(ROW, ref, PathClass.INTERVENTION)
    gate = refused.value.details["gate"]
    assert gate["identity_check"] == "not_checked" and gate["warnings"] == ["identity_unrecorded"]


def test_a_stale_lens_refuses_before_any_gate_or_override(tmp_path, monkeypatch):
    ref = _ref(tmp_path, "go")
    loaded_weights(monkeypatch, dtype="float16")
    with pytest.raises(JLensRefusal) as refused:
        evaluate(ROW, ref, PathClass.INTERVENTION, standing=lambda sha, cls: {"approval_id": "a1"})
    assert refused.value.code == "jlens_stale_lens"


def test_an_export_refuses_an_unrecorded_identity_whatever_the_override(tmp_path):
    ref = _ref(tmp_path, None, identity=None)
    with pytest.raises(JLensRefusal) as refused:
        evaluate(ROW, ref, PathClass.EXPORT_HF, standing=lambda sha, cls: {"approval_id": "a1"})
    assert refused.value.code == "jlens_identity_unrecorded"


def test_no_lens_is_stamped_not_refused():
    block = evaluate(ROW, None, PathClass.INTERVENTION)
    assert block.to_dict() == {"applies": False, "reason": "no_lens"}
    assert block.ticket() == {"applies": False}


# ── the override hooks (P4 supplies `standing`) ─────────────────────────────────────────────────────────────────


def test_a_standing_override_passes_a_blocking_state_and_is_carried(tmp_path):
    ref = _ref(tmp_path, "no_go")
    seen = []

    def standing(sha, cls):
        seen.append((sha, cls))
        return {"approval_id": "apr_1", "reason": "studying it"}

    block = evaluate(ROW, ref, PathClass.ANNOTATION, standing=standing)
    assert block.state == "no_go" and block.override == {"approval_id": "apr_1", "reason": "studying it"}
    assert seen == [(file_digest(ref.lens_path), PathClass.ANNOTATION)]


def test_an_open_gate_never_consults_overrides(tmp_path):
    ref = _ref(tmp_path, "go")
    block = evaluate(ROW, ref, PathClass.ANNOTATION, standing=lambda sha, cls: pytest.fail("consulted"))
    assert block.override is None


def test_acknowledge_asks_for_an_override(tmp_path):
    ref = _ref(tmp_path)
    with pytest.raises(OverrideNeeded) as need:
        evaluate(ROW, ref, PathClass.DECOMPOSITION, acknowledge=True, reason="why")
    assert need.value.block.state == "none" and need.value.reason == "why"
    assert need.value.path_class is PathClass.DECOMPOSITION


# ── the worker's re-check ───────────────────────────────────────────────────────────────────────────────────────


def test_recheck_passes_the_ticket_the_route_issued(tmp_path):
    ref = _ref(tmp_path, "go")
    ticket = evaluate(ROW, ref, PathClass.INTERVENTION).ticket()
    assert recheck(ticket, ROW, ref, PathClass.INTERVENTION).state == "go"


def test_recheck_refuses_a_lens_changed_since_queued(tmp_path):
    ref = _ref(tmp_path, "go")
    ticket = evaluate(ROW, ref, PathClass.INTERVENTION).ticket()
    replace_lens(ref)
    clear_digest_cache()
    with pytest.raises(JLensRefusal) as refused:
        recheck(ticket, ROW, ref, PathClass.INTERVENTION)
    assert refused.value.code == "jlens_lens_changed_since_queued"


@pytest.mark.parametrize("ticket", [None, {}, {"applies": False}])
def test_recheck_refuses_work_on_a_lens_without_a_ticket(tmp_path, ticket):
    ref = _ref(tmp_path, "go")
    with pytest.raises(JLensRefusal) as refused:
        recheck(ticket, ROW, ref, PathClass.INTERVENTION)
    assert refused.value.code == "gate_ticket_missing"


def test_recheck_refuses_a_gate_that_turned_no_go_while_queued(tmp_path):
    ref = _ref(tmp_path, "go")
    ticket = evaluate(ROW, ref, PathClass.INTERVENTION).ticket()
    record_gate(ref, "no_go")
    with pytest.raises(JLensRefusal) as refused:
        recheck(ticket, ROW, ref, PathClass.INTERVENTION)
    assert refused.value.code == "jlens_ungated"


def test_stamp_puts_the_block_on_the_answer():
    answer = stamp({"x": 1}, GateBlock(applies=False, reason="no_lens"))
    assert answer == {"x": 1, "gate": {"applies": False, "reason": "no_lens"}}


def test_a_go_gate_on_weights_nothing_identifies_still_blocks(tmp_path):
    """050-1 review (survivor M05): the lens and its GO gate agree, but the CURRENT weights are miServer's
    `instantiated` ones, so the check is `not_checked` (rule 2). The block's state is `go`; only the identity clause of
    `GateBlock.blocked` keeps it closed. The earlier test above deletes the lens's config, which also makes the gate
    read stale, so it passed with that clause removed."""
    from src.services import jlens_identity

    ref = _ref(tmp_path, "go")
    lens = jlens_identity.lens_identity(ref)
    current = lens.model_copy(update={"unrecorded": {**lens.unrecorded, "origin": jlens_identity.INSTANTIATED}})
    assert jlens_identity.compare(lens, current).result == "not_checked"
    with pytest.raises(JLensRefusal) as refused:
        evaluate(ROW, ref, PathClass.INTERVENTION, current=current)
    assert refused.value.code == "jlens_ungated"
    gate = refused.value.details["gate"]
    assert gate["state"] == "go" and gate["identity_check"] == "not_checked"
