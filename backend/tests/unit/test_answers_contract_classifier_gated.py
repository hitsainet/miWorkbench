"""ENH014-CLASSIFIER-GATING (operator, 2026-11-30, about 12:30 AM ET): the two classifier rows miServer's train PW1-S
proposed, now in miWorkbench's classifier copy (`src/api/contract_tools.py`), as CLASSIFIER-EVIDENCE-ROW was.

- **newly gated**: a covered route gains its `x-approval-action` marker in the SAME change that adds its pending 202
  (itself "new status code"). Its 2xx answers only grew, so the change is additive.
- **conditional form added**: an `allOf` gains a member conditioned on ONE discriminator value the old document never
  named (an approval read's history form for a new action). It constrains only objects that could not exist before.

Every other change of a marker or of an `allOf`'s length stays unlisted, so breaking. The pairs are miServer's
(`tests/unit/api/test_answers_contract_classifier_gated.py` at PW1-S `a73f8bb7`) on miWorkbench's three-section
document, plus what miWorkbench adds:
- **newly covered with its gate** (ENH014-D10-ROW3, operator 2026-11-30, the third row): a route moving from
  `excluded` to the typed `responses` section is additive ONLY when it arrives with its gate (marker and pending JSON
  202) in the same change, and every answer its `excluded` row listed is still sent in the same form. The case is
  PW3a's `DELETE /extractions/{id}` gate (D10): a 204 with no body or a text/plain 202, then a JSON pending 202 too.
  The negative pairs: the move without its 202, without its marker, dropping an old answer, or with another typed
  status, each stays breaking;
- the writer, on a planted file, writes a newly gated route and a gated move as revision + 1 and refuses a marker
  without its 202 and a move without its 202, leaving the committed bytes as they were (the producer side:
  `write_contract` is what every regeneration runs).

Controls (integration record, train W-ENH014): each row removed from `ADDITIVE_ROWS`; the 202 condition dropped; the
old-document check dropped from `conditional_members`. Row 3's (record `train_w-enh014b_2026-11-30.md`): the row
removed from `ADDITIVE_ROWS`; the marker, 202, only-202 and old-answers conditions of `_gate_arrival` each dropped.
"""

from __future__ import annotations

import copy
import hashlib

import pytest

from src.api import contract_tools as tools
from src.api.answers_contract import BreakingAnswerChange, write_contract

PENDING = {"$ref": "#/$defs/Pending"}


@pytest.fixture(autouse=True)
def _no_live_code_sets(monkeypatch):
    """Synthetic bodies declare none of the live registry's sets (as `test_answers_contract_classifier.py`)."""
    from src.api import answers_code_sets

    monkeypatch.setattr(answers_code_sets, "CODE_SETS", {})


def _form(action: str, ref: str) -> dict:
    return {
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"result": {"$ref": f"#/$defs/{ref}"}}},
    }


def _doc() -> dict:
    return {
        "responses": {
            "DELETE /s/{}": {"200": {"$ref": "#/$defs/Deleted"}},
            "POST /m": {"200": {"$ref": "#/$defs/Deleted"}, "202": PENDING, "x-approval-action": "model_load"},
        },
        "excluded": {"DELETE /x/{}": {"reason": "answers 204 with no body"}},
        "not_covered": {},
        "$defs": {
            "Deleted": {"type": "object", "properties": {"n": {"type": "integer"}}},
            "Pending": {"type": "object", "properties": {"approval_id": {"type": "string"}}},
            "Read": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "result": {}},
                "allOf": [_form("model_load", "Deleted")],
            },
        },
    }


def _rows(old: dict, new: dict) -> set[tuple[str, str, bool]]:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new)}


def test_the_two_rows_are_additive_and_named_as_miserver_names_them():
    assert tools.NEWLY_GATED == "newly gated" and tools.CONDITIONAL_FORM_ADDED == "conditional form added"
    assert {tools.NEWLY_GATED, tools.CONDITIONAL_FORM_ADDED} <= tools.ADDITIVE_ROWS
    assert tools.APPROVAL_MARKER == "x-approval-action"


def test_a_route_that_becomes_gated_with_its_pending_202_is_additive():
    old, new = _doc(), _doc()
    new["responses"]["DELETE /s/{}"].update({"202": PENDING, "x-approval-action": "session_delete"})
    rows = _rows(old, new)
    assert ("responses.DELETE /s/{}.x-approval-action", "newly gated", False) in rows
    assert ("responses.DELETE /s/{}.202", "new status code", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_the_marker_without_a_new_202_is_breaking():
    old, new = _doc(), _doc()
    new["responses"]["DELETE /s/{}"]["x-approval-action"] = "session_delete"
    assert ("responses.DELETE /s/{}.x-approval-action", "unlisted change", True) in _rows(old, new)


def test_a_marker_changed_or_removed_is_breaking():
    old, new = _doc(), _doc()
    new["responses"]["POST /m"]["x-approval-action"] = "model_unload"
    assert ("responses.POST /m.x-approval-action", "unlisted change", True) in _rows(old, new)
    gone = _doc()
    del gone["responses"]["POST /m"]["x-approval-action"]
    assert ("responses.POST /m.x-approval-action", "unlisted change", True) in _rows(_doc(), gone)


def _excluded_doc() -> dict:
    """`_doc()` whose excluded row is the D10 route's shape: a 204 with no body, or a 202 with a text/plain note."""
    doc = _doc()
    doc["excluded"]["DELETE /x/{}"] = {"media_type": "text/plain", "reason": "queued: a plain-text note",
                                       "statuses": {"202": "text/plain", "204": None}}
    return doc


def _gated_move(doc: dict) -> dict:
    """The D10 change on `doc`: the gate brings the route into `responses` with its pending JSON 202, and the old
    answers (the 204 with no body, the text/plain 202) are kept in `x-no-body` and `x-variants`."""
    del doc["excluded"]["DELETE /x/{}"]
    doc["responses"]["DELETE /x/{}"] = {"202": PENDING, "x-approval-action": "delete_x", "x-no-body": ["204"],
                                        "x-variants": {"text/plain": "queued: a plain-text note"}}
    return doc


def test_row_three_is_additive_and_named():
    assert tools.NEWLY_COVERED_WITH_GATE == "newly covered with its gate"
    assert tools.NEWLY_COVERED_WITH_GATE in tools.ADDITIVE_ROWS


def test_a_route_moved_from_excluded_into_responses_with_its_gate_is_additive():
    """ENH014-D10-ROW3: the move arrives with its gate (marker and pending 202), and the old answers are still sent."""
    old = _excluded_doc()
    new = _gated_move(_excluded_doc())
    rows = _rows(old, new)
    assert ("responses.DELETE /x/{}", "newly covered with its gate", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_a_route_moved_from_excluded_without_its_202_stays_breaking():
    """The negative pair: the marker arrives, the pending 202 does not (the old text 202 alone is no gate)."""
    old, new = _excluded_doc(), _gated_move(_excluded_doc())
    del new["responses"]["DELETE /x/{}"]["202"]
    rows = _rows(old, new)
    assert ("responses.DELETE /x/{}", "moved between excluded and responses", True) in rows
    assert tools.breaking(tools.classify(old, new))


def test_a_route_moved_from_excluded_without_its_marker_stays_breaking():
    old, new = _excluded_doc(), _gated_move(_excluded_doc())
    del new["responses"]["DELETE /x/{}"]["x-approval-action"]
    assert ("responses.DELETE /x/{}", "moved between excluded and responses", True) in _rows(old, new)


def test_a_gated_move_that_drops_an_old_answer_stays_breaking():
    """The 204 with no body (or the text/plain note) is no longer declared: a consumer reading it would lose it."""
    old = _excluded_doc()
    no_204 = _gated_move(_excluded_doc())
    del no_204["responses"]["DELETE /x/{}"]["x-no-body"]
    assert ("responses.DELETE /x/{}", "moved between excluded and responses", True) in _rows(old, no_204)
    no_text = _gated_move(_excluded_doc())
    del no_text["responses"]["DELETE /x/{}"]["x-variants"]
    assert ("responses.DELETE /x/{}", "moved between excluded and responses", True) in _rows(old, no_text)


def test_a_gated_move_that_also_types_another_answer_stays_breaking():
    """Only the gate's 202 may be new JSON: a typed 200 is a retyping of an answer the route did not describe."""
    old, new = _excluded_doc(), _gated_move(_excluded_doc())
    new["responses"]["DELETE /x/{}"]["200"] = {"$ref": "#/$defs/Deleted"}
    assert ("responses.DELETE /x/{}", "moved between excluded and responses", True) in _rows(old, new)


def test_a_gated_move_from_a_row_that_lists_no_answer_stays_breaking():
    """ENH-014 train review F2: `_gate_arrival` proves the old answers survive by walking the `excluded` row's
    `statuses`; a row with none (empty, or the key missing) proved nothing and passed vacuously. It stays breaking.
    Control: the emptiness check removed from `_gate_arrival` → red."""
    for broken in ({}, None):
        old = _excluded_doc()
        if broken is None:
            del old["excluded"]["DELETE /x/{}"]["statuses"]
        else:
            old["excluded"]["DELETE /x/{}"]["statuses"] = broken
        rows = _rows(old, _gated_move(_excluded_doc()))
        assert ("responses.DELETE /x/{}", "moved between excluded and responses", True) in rows, (broken, rows)


def test_the_moves_the_new_row_does_not_name_stay_breaking():
    """Out of `responses` into `excluded`, and `excluded` into `not_covered`, are unchanged by row 3."""
    old, new = _gated_move(_excluded_doc()), _excluded_doc()
    assert ("excluded.DELETE /x/{}", "moved out of responses (to excluded)", True) in _rows(old, new)
    gone = _excluded_doc()
    gone["not_covered"]["DELETE /x/{}"] = gone["excluded"].pop("DELETE /x/{}")
    assert ("not_covered.DELETE /x/{}", "moved between excluded and not_covered", True) in _rows(_excluded_doc(), gone)


def test_a_new_actions_result_form_is_additive():
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].insert(0, _form("a_new_action", "Deleted"))
    rows = _rows(old, new)
    assert ("$defs.Read.allOf[0]", "conditional form added", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_a_form_for_a_value_the_old_document_named_is_breaking():
    """`model_load` already existed: its results were constrained by nothing new before, so a form narrows objects
    that could exist."""
    old = _doc()
    old["$defs"]["Read"]["allOf"] = []
    new = copy.deepcopy(old)
    new["$defs"]["Read"]["allOf"] = [_form("model_load", "Deleted")]
    assert ("$defs.Read.allOf[0]", "unlisted change", True) in _rows(old, new)


def test_an_added_member_of_another_shape_is_breaking():
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].append({"required": ["result"]})
    assert ("$defs.Read.allOf[1]", "unlisted change", True) in _rows(old, new)


def test_an_old_member_still_compares_and_a_dropped_one_is_breaking():
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"] = [_form("model_load", "Pending"), _form("a_new_action", "Deleted")]
    rows = _rows(old, new)
    assert ("$defs.Read.allOf[0].then.properties.result.$ref", "retyped", True) in rows
    dropped = _doc()
    dropped["$defs"]["Read"]["allOf"] = [_form("x_one", "Deleted"), _form("x_two", "Deleted")]
    assert ("$defs.Read.allOf", "unlisted change", True) in _rows(_doc(), dropped)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_writer_takes_a_newly_gated_route_and_refuses_a_marker_without_its_202(tmp_path):
    path = tmp_path / "miworkbench-answers-v1.json"
    assert write_contract(path, _doc())["revision"] == 1
    gated = _doc()
    gated["responses"]["DELETE /s/{}"].update({"202": PENDING, "x-approval-action": "session_delete"})
    assert write_contract(path, gated)["revision"] == 2
    before = _sha(path)
    bare = copy.deepcopy(gated)
    bare["responses"]["POST /m"]["x-approval-action"] = "model_unload"
    with pytest.raises(BreakingAnswerChange, match="x-approval-action"):
        write_contract(path, bare)
    assert _sha(path) == before


def test_the_writer_takes_a_gated_move_and_refuses_one_without_its_202(tmp_path):
    """Row 3, producer side: the writer writes the D10-shaped move as revision + 1, and refuses the move without its
    pending 202 with the committed bytes left as they were."""
    path = tmp_path / "miworkbench-answers-v1.json"
    assert write_contract(path, _excluded_doc())["revision"] == 1
    before = _sha(path)
    bare = _gated_move(_excluded_doc())
    del bare["responses"]["DELETE /x/{}"]["202"]
    bare["responses"]["DELETE /x/{}"]["200"] = {"$ref": "#/$defs/Deleted"}
    with pytest.raises(BreakingAnswerChange, match="moved between excluded and responses"):
        write_contract(path, bare)
    assert _sha(path) == before
    assert write_contract(path, _gated_move(_excluded_doc()))["revision"] == 2


# ── ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10; miServer 047's row and cases) ─────────────────
# An approval action's stored-result union may GAIN a member; removing or changing one stays breaking.


def _union_doc(*members: str, defs: tuple[str, ...] = ("JLensOverride", "WatchlistArmed")) -> dict:
    union = [{"$ref": f"#/$defs/{m}"} for m in members] + [{"type": "null"}]
    d = {
        "responses": {"POST /a": {"200": {"$ref": "#/$defs/ApprovalRead"}}},
        "excluded": {},
        "not_covered": {},
        "$defs": {name: {"type": "object", "properties": {"x": {"type": "integer"}}} for name in defs},
    }
    d["$defs"]["ApprovalRead"] = {
        "type": "object",
        "properties": {"action": {"type": "string"}, "result": {}},
        "allOf": [
            {
                "if": {"properties": {"action": {"const": "jlens_ungated_use"}}, "required": ["action"]},
                "then": {"properties": {"result": {"anyOf": union}}},
            }
        ],
    }
    return d


def test_the_d62_row_is_named_as_miserver_names_it():
    assert tools.APPROVAL_RESULT_MEMBER_ADDED == "approval result member added"
    assert tools.APPROVAL_RESULT_MEMBER_ADDED in tools.ADDITIVE_ROWS


def test_an_approval_result_union_that_gains_a_member_is_additive():
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    assert _rows(old, new) == {
        ("$defs.ApprovalRead.allOf[0].then.properties.result.anyOf[1]", tools.APPROVAL_RESULT_MEMBER_ADDED, False)
    }


def test_an_approval_result_union_that_loses_a_member_is_breaking():
    old, new = _union_doc("JLensOverride", "WatchlistArmed"), _union_doc("WatchlistArmed")
    assert tools.breaking(tools.classify(old, new))


def test_a_gained_member_beside_a_removed_one_is_breaking():
    old = _union_doc("JLensOverride")
    new = _union_doc("WatchlistArmed", "JLensOverride2", defs=("JLensOverride", "WatchlistArmed", "JLensOverride2"))
    assert tools.breaking(tools.classify(old, new))


def test_a_kept_members_definition_that_changed_is_still_classified():
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    new["$defs"]["JLensOverride"]["properties"]["x"] = {"type": "string"}
    assert tools.breaking(tools.classify(old, new))


def test_an_added_members_changed_definition_is_classified():
    """The added member's own definition existed before and changed: `_follow` must still compare it."""
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    new["$defs"]["WatchlistArmed"]["properties"]["x"] = {"type": "string"}
    assert tools.breaking(tools.classify(old, new))


def test_a_union_gaining_a_member_outside_an_approval_result_stays_breaking():
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    for d in (old, new):
        d["$defs"]["Other"] = d["$defs"].pop("ApprovalRead")
        d["responses"]["POST /a"]["200"] = {"$ref": "#/$defs/Other"}
    assert tools.breaking(tools.classify(old, new))


# --- ROLE-SET-WIDENING (operator, 2026-12-13, ET) -------------------------------------------------
# Widening a producer-declared role code set (``x-code-set`` + ``x-role-code-set: true``) is additive,
# because consumers must refuse a role they do not know (miDataworks FR-021.34). Any other enum widened
# stays breaking. The same cases are in every copy of the classifier.

ROLE_PATH = "$defs.Mark.properties.role.enum"


def _role_doc(values: list[str], **marks: object) -> dict:
    node: dict = {"type": "string", "enum": values, **marks}
    return {
        "responses": {"GET /m": {"200": {"$ref": "#/$defs/Mark"}}},
        "excluded": {},
        "$defs": {"Mark": {"type": "object", "properties": {"role": node}, "required": ["role"]}},
    }


ROLE_MARKS = {tools.CODE_SET: "x.Role", tools.ROLE_CODE_SET: True}


def test_a_role_code_set_that_gains_a_value_is_additive():
    old = _role_doc(["a", "b"], **ROLE_MARKS)
    new = _role_doc(["a", "b", "c"], **ROLE_MARKS)
    rows = _rows(old, new)
    assert (ROLE_PATH, tools.ROLE_SET_WIDENED, False) in rows
    assert not tools.breaking(tools.classify(old, new)), rows
    # the marker kept on both sides: the same
    assert not tools.breaking(tools.classify(_role_doc(["a"], **ROLE_MARKS), new))


def test_declaring_the_role_set_and_widening_it_in_one_revision_is_breaking():
    # The marker must be on BOTH sides: adding it and a value in one change is an ordinary widening.
    old = _role_doc(["a", "b"])
    new = _role_doc(["a", "b", "c"], **ROLE_MARKS)
    assert (ROLE_PATH, "enum widened", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))
    # the marker dropped in the same change as a widening: breaking too
    assert tools.breaking(tools.classify(_role_doc(["a"], **ROLE_MARKS), _role_doc(["a", "b"])))


@pytest.mark.parametrize(
    "marks",
    [
        {},
        {tools.CODE_SET: "x.Role"},
        {tools.ROLE_CODE_SET: True},
        {tools.CODE_SET: "x.Role", tools.ROLE_CODE_SET: "yes"},
    ],
    ids=["undeclared", "code-set-only", "role-marker-only", "marker-not-true"],
)
def test_an_ordinary_enum_widening_stays_breaking(marks):
    old, new = _role_doc(["a", "b"]), _role_doc(["a", "b", "c"], **marks)
    assert (ROLE_PATH, "enum widened", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))


def test_a_role_set_that_loses_a_value_is_breaking():
    old = _role_doc(["a", "b"], **ROLE_MARKS)
    for values in (["a"], ["a", "c"]):
        assert tools.breaking(tools.classify(old, _role_doc(values, **ROLE_MARKS)))


def test_the_role_marker_must_be_the_registrys():
    doc = _role_doc(["a"], **ROLE_MARKS)
    assert not tools.code_set_problems(doc, {"x.Role": {"enum": ["a"], tools.ROLE_CODE_SET: True}})
    assert tools.code_set_problems(doc, {"x.Role": {"enum": ["a"]}})
    assert tools.code_set_problems(_role_doc(["a"], **{tools.ROLE_CODE_SET: True}), {})


# ── APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A; from miServer 1a00116b) ──
# miForge's save-base route leaves `gpu_start` for a new `base_save` under v1. The marker change is additive only when
# the new action is new, takes over every result member the old action held for the route, and the old action keeps
# them (an approval row filed before still validates). Everything else about a marker change stays breaking.

H = "#/$defs/{}__history"


def _union_form(action: str, *refs: str) -> dict:
    members = [{"$ref": H.format(r)} for r in refs] + [{"type": "null"}]
    return {
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"result": {"anyOf": members}}},
    }


def _moved_doc(marker: str = "gpu_start", forms: list | None = None, batch: list | None = None) -> dict:
    defs = {
        "Pending": {"type": "object", "properties": {"approval_id": {"type": "string"}}},
        "Saved": {"type": "object", "properties": {"id": {"type": "string"}}},
        "Saved__history": {"type": "object", "properties": {"id": {"type": "string"}}},
        "Run__history": {"type": "object", "properties": {"run": {"type": "string"}}},
        "PendingOrSaved": {"anyOf": [{"$ref": "#/$defs/Pending"}, {"$ref": "#/$defs/Saved"}]},
        "Read": {
            "type": "object",
            "properties": {"action": {"type": "string"}, "result": {}},
            "allOf": forms if forms is not None else [_union_form("gpu_start", "Saved", "Run")],
        },
    }
    if batch is not None:
        defs["Batch"] = {"type": "object", "properties": {"action": {"type": "string"}}, "allOf": batch}
    return {
        "responses": {"POST /save": {"202": {"$ref": "#/$defs/PendingOrSaved"}, "x-approval-action": marker}},
        "excluded": {},
        "$defs": defs,
    }


TAKEN_OVER = [_union_form("gpu_start", "Saved", "Run"), _union_form("base_save", "Saved")]
MARKER_PATH = "responses.POST /save.x-approval-action"


def test_a_marker_moved_to_a_new_action_that_takes_over_the_routes_result_is_additive():
    old, new = _moved_doc(), _moved_doc("base_save", TAKEN_OVER)
    rows = _rows(old, new)
    assert (MARKER_PATH, tools.MARKER_MOVED_TO_NEW_ACTION, False) in rows
    assert ("$defs.Read.allOf[1]", "conditional form added", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_the_row_holds_across_every_approval_definition():
    old = _moved_doc(batch=[_union_form("gpu_start", "Saved", "Run")])
    assert not tools.breaking(tools.classify(old, _moved_doc("base_save", TAKEN_OVER, batch=list(TAKEN_OVER))))
    # One definition (the batch answer) left without the takeover: breaking.
    half = _moved_doc("base_save", TAKEN_OVER, batch=[_union_form("gpu_start", "Saved", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(old, half)


def test_a_marker_moved_to_an_action_the_old_document_named_is_breaking():
    existing = [_union_form("gpu_start", "Saved", "Run"), _union_form("delete", "Run")]
    old = _moved_doc(forms=existing)
    new = _moved_doc("delete", [_union_form("gpu_start", "Saved", "Run"), _union_form("delete", "Run", "Saved")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(old, new)


def test_a_marker_moved_without_the_result_takeover_is_breaking():
    new = _moved_doc("base_save", [_union_form("gpu_start", "Saved", "Run"), _union_form("base_save", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(_moved_doc(), new)
    bare = _moved_doc("base_save", [_union_form("gpu_start", "Saved", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(_moved_doc(), bare)


def test_the_old_action_losing_the_routes_member_is_breaking():
    new = _moved_doc("base_save", [_union_form("gpu_start", "Run"), _union_form("base_save", "Saved")])
    rows = _rows(_moved_doc(), new)
    assert (MARKER_PATH, "unlisted change", True) in rows
    assert tools.breaking(tools.classify(_moved_doc(), new))


def test_a_marker_moved_when_the_old_action_held_nothing_for_the_route_is_breaking():
    old = _moved_doc(forms=[_union_form("gpu_start", "Run")])
    new = _moved_doc("base_save", [_union_form("gpu_start", "Run"), _union_form("base_save", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(old, new)


def test_a_marker_removed_stays_breaking_even_beside_a_new_form():
    new = _moved_doc("base_save", TAKEN_OVER)
    del new["responses"]["POST /save"]["x-approval-action"]
    assert (MARKER_PATH, "unlisted change", True) in _rows(_moved_doc(), new)
