"""The writer classifies every difference and refuses a breaking one (046 FR-046.13, SH3, SH12, TD11; FTASKS 6.5).

Ported from miServer's `tests/unit/api/test_answers_contract_classifier.py` (044, `4a09a469`): one synthetic
before-and-after pair per row of the table (miServer FR-044.16, row for row), plus an unlisted change, which must come
out breaking (the classifier fails closed). miWorkbench adds the third section, `not_covered`: `not_covered` ->
`responses` or `excluded` is additive (`newly covered`), any move out of `responses` is breaking, and every other move
is unlisted, so breaking. Then the writer on a planted file: a removal is refused and leaves the committed bytes as
they were; an always-sent new field raises `revision` by exactly 1.

Controls: M15, twice (a removal called additive; an unlisted change called additive).
"""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from src.api import contract_tools as tools
from src.api.answers_contract import BreakingAnswerChange, write_contract


@pytest.fixture(autouse=True)
def _no_live_code_sets(monkeypatch):
    """The writer's tests run on synthetic bodies, which declare none of the LIVE registry's sets. Since ENH-014 PW3b
    the registry holds entries (`answers_code_sets.CODE_SETS`), and the writer refuses a body that leaves a live
    entry undeclared, so each test here starts with an empty registry, as it did when these tests were written. The
    committed contract is checked against the live registry by `test_answers_code_sets.py`."""
    from src.api import answers_code_sets

    monkeypatch.setattr(answers_code_sets, "CODE_SETS", {})

ENVELOPE = {"$ref": "#/$defs/Env"}


def _base() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://hitsai.net/schemas/miworkbench-answers-v1.json",
        "kind": "miworkbench.answer-contract/v1",
        "title": "t",
        "description": "d",
        "responses": {"GET /a": {"200": copy.deepcopy(ENVELOPE)}},
        "excluded": {
            "GET /m": {
                "media_type": "text/plain",
                "reason": "text",
                "x-schema": {"$ref": "#/$defs/Fixed"},
            }
        },
        "not_covered": {"GET /n": {"reason": "no tool or sibling calls it"}},
        "errors": {"http": {"$ref": "#/$defs/Err"}},
        "external": {},
        "coverage": {"typed": 1, "unions": 0, "excluded": 1, "not_covered": 1, "untyped": 0},
        "$defs": {
            "Env": {
                "type": "object",
                "properties": {"data": {"$ref": "#/$defs/Item"}},
                "required": ["data"],
            },
            "Item": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "s": {"type": "string", "format": "date-time"},
                    "k": {"type": "string", "enum": ["a", "b"]},
                    "c": {"const": "x"},
                    "xs": {"type": "array", "items": {"type": "integer"}},
                    "opt": {"type": "string"},
                    "u": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "m": {"type": "object", "additionalProperties": {"type": "integer"}},
                },
                "allOf": [
                    {
                        "if": {"properties": {"c": {"const": "x"}}},
                        "then": {"properties": {"n": {"type": "integer"}}},
                    }
                ],
                "required": ["c", "k", "m", "n", "s", "u", "xs"],
            },
            "Other": {
                "type": "object",
                "properties": {"z": {"type": "integer"}},
                "required": ["z"],
            },
            "Err": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
            # Reached only through an `excluded` entry's `x-` key (a path the walk does not follow).
            "Fixed": {
                "type": "object",
                "properties": {"z": {"type": "integer"}},
                "required": ["z"],
            },
        },
    }


def _item(doc: dict) -> dict:
    return doc["$defs"]["Item"]


def _rows(old: dict, new: dict) -> set[tuple[str, bool]]:
    return {(c.row, c.breaking) for c in tools.classify(old, new)}


# Each case: (row, edit of the new document, breaking?)
CASES = [
    ("new route", lambda d: d["responses"].__setitem__("GET /b", copy.deepcopy(ENVELOPE)), False),
    (
        "new route",
        lambda d: d["excluded"].__setitem__("GET /t", {"media_type": "text/csv", "reason": "r"}),
        False,
    ),
    (
        "new status code",
        lambda d: d["responses"]["GET /a"].__setitem__("202", copy.deepcopy(ENVELOPE)),
        False,
    ),
    (
        "new optional field",
        lambda d: _item(d)["properties"].__setitem__("o2", {"type": "string"}),
        False,
    ),
    (
        "new always-sent field",
        lambda d: (
            _item(d)["properties"].__setitem__("a2", {"type": "integer"}),
            _item(d)["required"].append("a2"),
        ),
        False,
    ),
    ("descriptive", lambda d: _item(d).__setitem__("description", "now described"), False),
    ("descriptive", lambda d: d["$defs"].__setitem__("Fresh", {"type": "object"}), False),
    ("descriptive", lambda d: d.__setitem__("title", "another title"), False),
    ("removed", lambda d: d["responses"].pop("GET /a"), True),
    ("removed", lambda d: d["responses"]["GET /a"].pop("200"), True),
    ("removed", lambda d: _item(d)["properties"].pop("opt"), True),
    ("retyped", lambda d: _item(d)["properties"]["n"].__setitem__("type", "string"), True),
    (
        "retyped",
        lambda d: d["$defs"]["Env"]["properties"].__setitem__("data", {"$ref": "#/$defs/Other"}),
        True,
    ),
    ("retyped", lambda d: _item(d)["properties"]["s"].__setitem__("format", "date"), True),
    (
        "retyped",
        lambda d: _item(d)["properties"]["xs"]["items"].__setitem__("type", "string"),
        True,
    ),
    ("made required", lambda d: _item(d)["required"].append("opt"), True),
    ("enum widened", lambda d: _item(d)["properties"]["k"]["enum"].append("c"), True),
    ("enum widened", lambda d: _item(d)["properties"]["c"].__setitem__("const", "y"), True),
    ("sometimes absent", lambda d: _item(d)["required"].remove("n"), True),
    (
        "moved out of responses (to excluded)",
        lambda d: (
            d["excluded"].__setitem__("GET /a", {"media_type": "text/plain", "reason": "r"})
            or d["responses"].pop("GET /a")
        ),
        True,
    ),
    # FR-046.13's section moves.
    (
        "moved out of responses (to not_covered)",
        lambda d: d["not_covered"].__setitem__("GET /a", {"reason": "r"}) or d["responses"].pop("GET /a"),
        True,
    ),
    (
        "newly covered",
        lambda d: d["responses"].__setitem__("GET /n", copy.deepcopy(ENVELOPE)) or d["not_covered"].pop("GET /n"),
        False,
    ),
    (
        "newly covered",
        lambda d: d["excluded"].__setitem__("GET /n", {"media_type": None, "reason": "no content"})
        or d["not_covered"].pop("GET /n"),
        False,
    ),
    (
        "moved between excluded and not_covered",
        lambda d: d["not_covered"].__setitem__("GET /m", {"reason": "r"}) or d["excluded"].pop("GET /m"),
        True,
    ),
    ("new route", lambda d: d["not_covered"].__setitem__("GET /n2", {"reason": "r"}), False),
    ("removed", lambda d: d["not_covered"].pop("GET /n"), True),
    ("descriptive", lambda d: d["not_covered"]["GET /n"].__setitem__("reason", "another reason"), False),
    (tools.UNLISTED, lambda d: d["not_covered"]["GET /n"].__setitem__("x-note", 1), True),
    (tools.UNLISTED, lambda d: _item(d)["properties"]["n"].__setitem__("minimum", 0), True),
    # 044 review round 1 (R1-7): one case per path the classifier walks, each a breaking difference
    # that a dropped branch would turn into "no change" or additive.
    (tools.UNLISTED, lambda d: d["excluded"]["GET /m"].__setitem__("media_type", "text/csv"), True),
    (
        tools.UNLISTED,
        lambda d: d["responses"]["GET /a"].__setitem__("x-approval-action", "start_labeling"),
        True,
    ),
    (tools.UNLISTED, lambda d: d.__setitem__("kind", "miworkbench.answer-contract/v2"), True),
    (
        tools.UNLISTED,
        lambda d: d.__setitem__("$schema", "http://json-schema.org/draft-07/schema#"),
        True,
    ),
    (tools.UNLISTED, lambda d: d["errors"].__setitem__("other", {"$ref": "#/$defs/Err"}), True),
    ("removed", lambda d: d["errors"].pop("http"), True),
    ("removed", lambda d: d["$defs"].pop("Other"), True),
    (tools.UNLISTED, lambda d: _item(d)["properties"]["k"].__setitem__("enum", ["a"]), True),
    (tools.UNLISTED, lambda d: _item(d)["properties"].__setitem__("n", True), True),
    (
        "retyped",
        lambda d: _item(d)["properties"]["u"]["anyOf"][0].__setitem__("type", "string"),
        True,
    ),
    (
        "retyped",
        lambda d: _item(d)["properties"]["m"]["additionalProperties"].__setitem__("type", "string"),
        True,
    ),
    (
        "retyped",
        lambda d: _item(d)["allOf"][0]["then"]["properties"]["n"].__setitem__("type", "string"),
        True,
    ),
    ("removed", lambda d: d["$defs"]["Err"]["properties"].pop("code"), True),
    ("removed", lambda d: d["$defs"]["Fixed"]["properties"].pop("z"), True),
    # Train CL (CLASSIFIER-EVIDENCE-ROW, 2026-11-29): a free value gains a set. With the producer's declaration it is
    # additive; without it, breaking. F3-2: an introduced enum used to read "enum widened".
    (
        "code set introduced",
        lambda d: _item(d)["properties"]["opt"].update(
            enum=["p", "q"], **{tools.CODE_SET: "X.SET"}
        ),
        False,
    ),
    (
        "constraint introduced",
        lambda d: _item(d)["properties"]["opt"].update(enum=["p", "q"]),
        True,
    ),
    (
        "code set introduced",
        lambda d: _item(d)["properties"]["opt"].update(const="p", **{tools.CODE_SET: "X.ONE"}),
        False,
    ),
    ("constraint introduced", lambda d: _item(d)["properties"]["opt"].update(const="p"), True),
    (
        "code set introduced",
        lambda d: _item(d)["properties"]["opt"].update(pattern="^p", **{tools.CODE_SET: "X.RE"}),
        False,
    ),
    ("constraint introduced", lambda d: _item(d)["properties"]["opt"].update(pattern="^p"), True),
    # `const: null` compares equal to an absent `const`: it is still introduced.
    ("constraint introduced", lambda d: _item(d)["properties"]["opt"].update(const=None), True),
    (
        "descriptive",
        lambda d: _item(d)["properties"]["k"].__setitem__(tools.CODE_SET, "X.K"),
        False,
    ),
    # A published set is a commitment: a new value is breaking with the declaration too.
    (
        "enum widened",
        lambda d: _item(d)["properties"]["k"].update(
            enum=["a", "b", "c"], **{tools.CODE_SET: "X.K"}
        ),
        True,
    ),
    ("enum widened", lambda d: _item(d)["properties"]["k"].pop("enum"), True),
    ("enum widened", lambda d: _item(d)["properties"]["c"].pop("const"), True),
    # Gap 1: a NEW field in an open object narrows a key that could already be sent with any value.
    (
        "constraint introduced",
        lambda d: _item(d)["properties"].__setitem__("code", {"type": "string", "enum": ["e1"]}),
        True,
    ),
    (
        "code set introduced",
        lambda d: _item(d)["properties"].__setitem__(
            "code", {"type": "string", "enum": ["e1"], tools.CODE_SET: "X.CODES"}
        ),
        False,
    ),
    (
        "constraint introduced",
        lambda d: (
            _item(d)["properties"].__setitem__("a3", {"const": "v"}),
            _item(d)["required"].append("a3"),
        ),
        True,
    ),
    (
        "constraint introduced",
        lambda d: (
            d["$defs"].__setitem__(
                "Detail",
                {"type": "object", "properties": {"code": {"type": "string", "enum": ["e1"]}}},
            ),
            _item(d)["properties"].__setitem__("detail", {"$ref": "#/$defs/Detail"}),
        ),
        True,
    ),
    (
        "constraint introduced",
        lambda d: _item(d)["properties"].__setitem__(
            "codes", {"type": "array", "items": {"anyOf": [{"pattern": "^e"}, {"type": "null"}]}}
        ),
        True,
    ),
]


@pytest.mark.parametrize(
    ("row", "edit", "is_breaking"), CASES, ids=[f"{i}-{c[0]}" for i, c in enumerate(CASES)]
)
def test_each_row_of_the_table(row, edit, is_breaking):
    old = _base()
    new = _base()
    edit(new)
    changes = tools.classify(old, new)
    assert (row, is_breaking) in {(c.row, c.breaking) for c in changes}, changes
    assert bool(tools.breaking(changes)) is is_breaking, changes


# ── train CL: the evidence row, gap 1 and the declaration check ─────────────────────────────────────────────────


def _changes(edit) -> list[tuple[str, str, bool]]:
    old, new = _base(), _base()
    edit(new)
    return sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))


def test_the_old_open_object_gains_its_first_property_code_with_an_enum():
    """W-3's case C: `detail` was an object with no properties (any key, any value); `code` gains an enum."""
    old, new = _base(), _base()
    old["$defs"]["Err"]["properties"]["detail"] = {"type": "object"}
    new["$defs"]["Err"]["properties"]["detail"] = {
        "type": "object",
        "properties": {"code": {"type": "string", "enum": ["e1", "e2"]}},
    }
    rows = sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))
    assert rows == [
        ("$defs.Err.properties.detail.properties.code", "new optional field", False),
        ("$defs.Err.properties.detail.properties.code.enum", "constraint introduced", True),
    ]


def test_each_narrowed_node_of_a_new_field_is_rated_on_its_own():
    """Two sets in one new field: one declared, one not. The undeclared one alone makes it breaking."""
    rows = _changes(
        lambda d: _item(d)["properties"].__setitem__(
            "pair",
            {
                "type": "object",
                "properties": {
                    "a": {"enum": ["x"], tools.CODE_SET: "X.A"},
                    "b": {"enum": ["y"]},
                },
            },
        )
    )
    assert rows == [
        ("$defs.Item.properties.pair", "new optional field", False),
        ("$defs.Item.properties.pair.properties.a.enum", "code set introduced", False),
        ("$defs.Item.properties.pair.properties.b.enum", "constraint introduced", True),
    ]


def test_a_new_field_referencing_an_already_published_definition_narrows_nothing_new():
    """`Item.k`'s enum was published already: a new field that reuses `Item` adds no new set."""
    rows = _changes(
        lambda d: d["$defs"]["Other"]["properties"].__setitem__("it", {"$ref": "#/$defs/Item"})
    )
    assert rows == [("$defs.Other.properties.it", "new optional field", False)]


def test_a_condition_and_example_data_are_not_narrowings():
    rows = _changes(
        lambda d: _item(d)["properties"].__setitem__(
            "w",
            {
                "type": "object",
                "examples": [{"enum": ["not a schema"]}],
                "allOf": [
                    {"if": {"properties": {"c": {"const": "x"}}}, "then": {"required": ["c"]}}
                ],
            },
        )
    )
    assert rows == [("$defs.Item.properties.w", "new optional field", False)]


def test_a_changed_pattern_is_unlisted_with_or_without_a_declaration():
    for declared in ({}, {tools.CODE_SET: "X.RE"}):
        old, new = _base(), _base()
        _item(old)["properties"]["opt"].update(pattern="^p", **declared)
        _item(new)["properties"]["opt"].update(pattern="^q", **declared)
        assert [(c.row, c.breaking) for c in tools.classify(old, new)] == [(tools.UNLISTED, True)]


def test_a_closed_object_is_not_narrowed_by_a_new_field():
    """Only an open object let the key through before; a closed one refused it (the rule's own condition)."""
    old, new = _base(), _base()
    for doc in (old, new):
        doc["$defs"]["Other"]["additionalProperties"] = False
    new["$defs"]["Other"]["properties"]["e"] = {"enum": ["x"]}
    assert sorted((c.row, c.breaking) for c in tools.classify(old, new)) == [
        ("new optional field", False)
    ]


@pytest.mark.parametrize("declared", ["", 1, True, ["X.A"], {"name": "X.A"}])
def test_an_empty_or_non_string_declaration_is_no_declaration(declared):
    """Only a non-empty string names a registry entry (combined round review, D3: miForge's and miDataworks' copies
    counted `""` and a non-string as a declaration). A copy vendored from another producer never passes this
    repository's writer check, so the classifier itself must not read such a value as evidence."""
    rows = _changes(lambda d: _item(d)["properties"].__setitem__("fresh", {"enum": ["x"], tools.CODE_SET: declared}))
    assert rows == [
        ("$defs.Item.properties.fresh", "new optional field", False),
        ("$defs.Item.properties.fresh.enum", "constraint introduced", True),
    ]


def test_a_named_declaration_is_one_and_a_missing_one_is_not():
    """The two sides of the case above, so it cannot pass by rating everything one way."""
    named = _changes(lambda d: _item(d)["properties"].__setitem__("fresh", {"enum": ["x"], tools.CODE_SET: "X.A"}))
    bare = _changes(lambda d: _item(d)["properties"].__setitem__("fresh", {"enum": ["x"]}))
    assert named[1] == ("$defs.Item.properties.fresh.enum", "code set introduced", False)
    assert bare[1] == ("$defs.Item.properties.fresh.enum", "constraint introduced", True)


def test_gap_1_walks_a_new_fields_then_and_else():
    """A condition's `if` constrains nothing, but its `then` and `else` do constrain what is sent (combined round
    review, G5: miDataworks' copy did not walk them). Each set under them is rated as any other in a new field."""
    rows = _changes(
        lambda d: _item(d)["properties"].__setitem__(
            "w",
            {
                "type": "object",
                "if": {"properties": {"c": {"const": "x"}}},
                "then": {"properties": {"t": {"enum": ["a"]}}},
                "else": {"properties": {"e": {"pattern": "^b", tools.CODE_SET: "X.RE"}}},
            },
        )
    )
    assert rows == [
        ("$defs.Item.properties.w", "new optional field", False),
        ("$defs.Item.properties.w.else.properties.e.pattern", "code set introduced", False),
        ("$defs.Item.properties.w.then.properties.t.enum", "constraint introduced", True),
    ]


def test_the_rows_are_the_table():
    additive = {
        "new route",
        "new status code",
        "new optional field",
        "new always-sent field",
        "descriptive",
        "vendored schema revised (additive)",
        "newly covered",
        "code set introduced",
        # ENH014-CLASSIFIER-GATING (operator, 2026-11-30): `test_answers_contract_classifier_gated.py`.
        "newly gated",
        "conditional form added",
        # ENH014-D10-ROW3 (operator, 2026-11-30): the same file's row-3 cases.
        "newly covered with its gate",
        # ENH-015 helper A, item 4 (2026-12-01): `test_answers_contract_approval_when.py`.
        "approval condition published",
        # ENH016-APPROVAL-RESULT-UNION (suite D62, 2026-12-10): `test_answers_contract_classifier_gated.py`.
        "approval result member added",
        # ROLE-SET-WIDENING (operator, 2026-12-13): `test_answers_contract_classifier_gated.py`; every copy carries it.
        "role code set widened",
        # RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18): tests at the end of this file.
        "response union member added",
        # APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A):
        # `test_answers_contract_classifier_gated.py`.
        "approval marker moved to a new action",
        # VERDICT-VALUE-WIDENING and STOP-REASON-WIDENING (A2; operator, Sean McIntyre, 2026-12-19 for miWorkbench's copies).
        "verdict value widened (A2, D33/D34)",
        "stop reason widened (A2, D34)",
    }
    assert additive == tools.ADDITIVE_ROWS
    assert tools.Change("p", tools.INTRODUCED).breaking
    assert not tools.Change("p", tools.CODE_SET_INTRODUCED).breaking


def _declared(**node) -> dict:
    doc = _base()
    _item(doc)["properties"]["opt"].update(node)
    return doc


@pytest.mark.parametrize(
    ("node", "registry", "problem"),
    [
        ({"enum": ["p", "q"], "x-code-set": "S"}, {"S": {"enum": ["q", "p"]}}, None),
        ({"const": "p", "x-code-set": "S"}, {"S": {"const": "p"}}, None),
        ({"pattern": "^p", "x-code-set": "S"}, {"S": {"pattern": "^p"}}, None),
        ({"enum": ["p", "q"], "x-code-set": "S"}, {}, "names no registry entry"),
        ({"enum": ["p", "q"], "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "is not the code's set"),
        ({"enum": ["p"], "x-code-set": "S"}, {"S": {"enum": ["p", "q"]}}, "is not the code's set"),
        ({"const": "p", "x-code-set": "S"}, {"S": {"const": "q"}}, "is not the code's"),
        ({"pattern": "^p", "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "proves"),
        ({"x-code-set": "S"}, {"S": {"enum": ["p"]}}, "needs exactly one"),
        (
            {"enum": ["p"], "const": "p", "x-code-set": "S"},
            {"S": {"enum": ["p"]}},
            "needs exactly one",
        ),
        ({"enum": ["p"], "x-code-set": ""}, {}, "is not a registry name"),
        ({}, {"S": {"enum": ["p"]}}, "declared by no node"),
    ],
)
def test_code_set_problems(node, registry, problem):
    found = tools.code_set_problems(_declared(**node), registry)
    if problem is None:
        assert found == []
    else:
        assert len(found) == 1 and problem in found[0], found


def test_code_set_problems_names_the_node_path():
    found = tools.code_set_problems(_declared(enum=["p"], **{"x-code-set": "S"}), {})
    assert found == [
        "$defs.Item.properties.opt: x-code-set 'S' names no registry entry (answers_code_sets)"
    ]


def test_the_writer_refuses_an_unproven_code_set_and_writes_a_proven_one(tmp_path):
    from src.api.answers_contract import UnprovenCodeSet

    path = tmp_path / "miworkbench-answers-v1.json"
    write_contract(path, _body(), code_sets={})
    before = _sha(path)
    typed = _declared(enum=["p", "q"], **{tools.CODE_SET: "X.SET"})
    with pytest.raises(UnprovenCodeSet, match="names no registry entry"):
        write_contract(path, typed, code_sets={})
    with pytest.raises(UnprovenCodeSet, match="is not the code's set"):
        write_contract(path, typed, code_sets={"X.SET": {"enum": ["p"]}})
    assert _sha(path) == before
    doc = write_contract(path, typed, code_sets={"X.SET": {"enum": ["p", "q"]}})
    assert doc["revision"] == 2
    # The same set without the declaration is breaking: the writer refuses it as a narrowing.
    other = tmp_path / "other.json"
    write_contract(other, _body(), code_sets={})
    with pytest.raises(BreakingAnswerChange, match="constraint introduced"):
        write_contract(other, _declared(enum=["p", "q"]), code_sets={})


def test_the_writer_checks_the_live_registry_by_default(tmp_path, monkeypatch):
    """The default `code_sets` is `answers_code_sets.registry()`: the wiring, not a parameter a caller must pass."""
    from src.api import answers_code_sets
    from src.api.answers_contract import UnprovenCodeSet

    path = tmp_path / "miworkbench-answers-v1.json"
    write_contract(path, _body())
    typed = _declared(enum=["p", "q"], **{tools.CODE_SET: "X.SET"})
    with pytest.raises(UnprovenCodeSet):
        write_contract(path, typed)
    monkeypatch.setattr(
        answers_code_sets, "registry", lambda _sets=None: {"X.SET": {"enum": ["p", "q"]}}
    )
    assert write_contract(path, typed)["revision"] == 2


# ── train CL, the operator's answer to question 3: a newly covered route is walked for value sets ─────────────


def _newly_covered(schema: dict) -> list[tuple[str, str, bool]]:
    old, new = _base(), _base()
    new["not_covered"].pop("GET /n")
    new["responses"]["GET /n"] = {"200": schema}
    return sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))


def test_a_newly_covered_route_with_an_undeclared_set_is_breaking():
    rows = _newly_covered({"type": "object", "properties": {"k": {"type": "string", "enum": ["a"]}}})
    assert ("responses.GET /n", "newly covered", False) in rows
    assert ("responses.GET /n.200.properties.k.enum", "constraint introduced", True) in rows


def test_a_newly_covered_route_with_a_declared_set_is_additive():
    rows = _newly_covered(
        {"type": "object", "properties": {"k": {"type": "string", "enum": ["a"], tools.CODE_SET: "X.K"}}}
    )
    assert ("responses.GET /n.200.properties.k.enum", "code set introduced", False) in rows
    assert not [r for r in rows if r[2]], rows


def test_a_newly_covered_route_through_a_new_definition_is_walked():
    old, new = _base(), _base()
    new["not_covered"].pop("GET /n")
    new["$defs"]["NAnswer"] = {"type": "object", "properties": {"p": {"pattern": "^x"}}}
    new["responses"]["GET /n"] = {"200": {"$ref": "#/$defs/NAnswer"}}
    rows = sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))
    assert ("$defs.NAnswer.properties.p.pattern", "constraint introduced", True) in rows


def test_a_newly_covered_route_with_no_set_stays_additive():
    rows = _newly_covered({"type": "object", "properties": {"k": {"type": "string"}}})
    assert not [r for r in rows if r[2]], rows


def test_a_rename_is_a_removal_plus_an_addition():
    old, new = _base(), _base()
    _item(new)["properties"]["optional"] = _item(new)["properties"].pop("opt")
    rows = _rows(old, new)
    assert ("removed", True) in rows and ("new optional field", False) in rows


def test_equal_documents_have_no_change():
    assert tools.classify(_base(), _base()) == []


def test_a_change_inside_a_referenced_definition_is_seen_through_equal_text():
    """The route's own schema text is equal (`$ref` Env); the change is two references down."""
    old, new = _base(), _base()
    _item(new)["properties"].pop("n")
    assert ("removed", True) in _rows(old, new)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _body() -> dict:
    body = _base()
    return body


def test_the_writer_writes_revision_1_then_refuses_a_removal(tmp_path):
    path = tmp_path / "miworkbench-answers-v1.json"
    first = write_contract(path, _body())
    assert first["revision"] == 1
    assert first["content_sha256"] == tools.content_digest(first)
    before = _sha(path)
    smaller = _body()
    _item(smaller)["properties"].pop("opt")
    with pytest.raises(BreakingAnswerChange, match="miworkbench-answers-v2.json"):
        write_contract(path, smaller)
    assert _sha(path) == before


def test_an_always_sent_new_field_raises_the_revision_by_exactly_one(tmp_path):
    path = tmp_path / "miworkbench-answers-v1.json"
    write_contract(path, _body())
    bigger = _body()
    _item(bigger)["properties"]["a2"] = {"type": "integer"}
    _item(bigger)["required"].append("a2")
    doc = write_contract(path, bigger)
    assert doc["revision"] == 2
    assert json.loads(path.read_text())["revision"] == 2
    # Equal again: nothing is written, the revision stays.
    assert write_contract(path, bigger)["revision"] == 2


# ── the re-vendor row (miServer FR-044.16, suite decision 2026-11-25): same `$id`, new sha256 in `external` ─

SID = "https://hitsai.net/schemas/doc-v1.json"
DOC_V1 = {
    "$id": SID,
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "required": ["a"],
    "$defs": {"Inner": {"type": "object", "properties": {"x": {"type": "integer"}}}},
}


def _doc_sha(doc: dict) -> str:
    return hashlib.sha256(tools.render(doc).encode()).hexdigest()


def _with_external(doc: dict) -> dict:
    contract = _base()
    contract["external"] = {SID: {"file": "docs/schemas/doc-v1.json", "sha256": _doc_sha(doc)}}
    return contract


def _resolver(*docs: dict):
    known = {_doc_sha(d): d for d in docs}
    return lambda sid, sha: known.get(sha) if sid == SID else None


def test_an_additive_re_vendor_passes_as_one_change():
    new = copy.deepcopy(DOC_V1)
    new["properties"]["b"] = {"type": "integer"}  # a new optional field in the vendored schema
    new["$defs"]["Inner"]["description"] = "described"
    changes = tools.classify(_with_external(DOC_V1), _with_external(new), _resolver(DOC_V1, new))
    assert [(c.row, c.breaking) for c in changes] == [("vendored schema revised (additive)", False)]


def test_a_re_vendor_that_changes_only_a_comment_is_additive():
    new = {**copy.deepcopy(DOC_V1), "$comment": "a note"}
    changes = tools.classify(_with_external(DOC_V1), _with_external(new), _resolver(DOC_V1, new))
    assert [(c.row, c.breaking) for c in changes] == [("vendored schema revised (additive)", False)]


def test_a_breaking_re_vendor_is_breaking_and_names_what_broke():
    new = copy.deepcopy(DOC_V1)
    new["$defs"]["Inner"]["properties"].pop("x")  # removed two levels down, under $defs
    changes = tools.classify(_with_external(DOC_V1), _with_external(new), _resolver(DOC_V1, new))
    assert [(c.row, c.path) for c in tools.breaking(changes)] == [
        ("removed", "$defs.Inner.properties.x")
    ]


def test_a_re_vendor_whose_copies_cannot_be_read_fails_closed():
    new = copy.deepcopy(DOC_V1)
    new["properties"]["b"] = {"type": "integer"}
    for resolve in (None, _resolver(new)):  # no resolver; the OLD bytes not found
        changes = tools.classify(_with_external(DOC_V1), _with_external(new), resolve)
        assert [(c.row, c.breaking) for c in changes] == [(tools.UNLISTED, True)]


def test_external_entries_added_removed_and_moved():
    old, new = _with_external(DOC_V1), _with_external(DOC_V1)
    new["external"]["https://x/new.json"] = {"file": "docs/schemas/new.json", "sha256": "0"}
    assert [(c.row, c.breaking) for c in tools.classify(old, new)] == [("descriptive", False)]
    assert [(c.row, c.breaking) for c in tools.classify(new, old)] == [("removed", True)]
    moved = _with_external(DOC_V1)
    moved["external"][SID]["file"] = "docs/schemas/elsewhere.json"
    assert [(c.row, c.breaking) for c in tools.classify(old, moved)] == [(tools.UNLISTED, True)]


def test_the_git_resolver_finds_old_bytes_in_history(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    target = tmp_path / "docs" / "schemas" / "doc-v1.json"
    target.parent.mkdir(parents=True)
    target.write_text(tools.render(DOC_V1))
    git("add", "-A")
    git("-c", "user.email=t@x", "-c", "user.name=t", "commit", "-qm", "v1")
    new = copy.deepcopy(DOC_V1)
    new["properties"]["b"] = {"type": "integer"}
    target.write_text(tools.render(new))  # re-vendored in the working tree, not committed
    resolve = tools.git_resolver(tmp_path, {SID: "docs/schemas/doc-v1.json"})
    assert resolve(SID, _doc_sha(DOC_V1)) == DOC_V1  # from history
    assert resolve(SID, _doc_sha(new)) == new  # from the working tree
    assert resolve(SID, "0" * 64) is None
    assert resolve("https://x/unknown.json", _doc_sha(DOC_V1)) is None


def test_the_writer_accepts_an_additive_re_vendor_and_refuses_a_breaking_one(tmp_path, monkeypatch):
    import src.api.answers_contract as gen

    path = tmp_path / "miworkbench-answers-v1.json"
    write_contract(path, _with_external(DOC_V1))
    additive = copy.deepcopy(DOC_V1)
    additive["properties"]["b"] = {"type": "integer"}
    breaking_doc = copy.deepcopy(DOC_V1)
    breaking_doc["properties"]["a"]["type"] = "integer"
    monkeypatch.setattr(gen, "resolver", lambda *docs: _resolver(DOC_V1, additive, breaking_doc))
    assert write_contract(path, _with_external(additive))["revision"] == 2
    before = _sha_file(path)
    with pytest.raises(BreakingAnswerChange, match="retyped"):
        write_contract(path, _with_external(breaking_doc))
    assert _sha_file(path) == before


def _sha_file(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C) -------------
# miServer's cases (74ba0182) plus the 049 review's F1: an answer that was X and becomes
# anyOf [X, Y], or oneOf [X, Y] where Y is a $ref to a schema whose schema_version const differs
# from X's, is additive; any other change beside it stays breaking.
ROUTE = "GET /a"
STATUS = "200"
PATH = f"responses.{ROUTE}.{STATUS}"
ANSWER = {"$ref": "#/$defs/Env"}
V1 = {"$ref": "#/$defs/V1"}
V2 = {"$ref": "#/$defs/V2"}
V2_ID = "https://hitsai.net/schemas/x-v2.json"
V2_DOC = {
    "$id": V2_ID,
    "$ref": "#/$defs/XV2",
    "$defs": {"XV2": {"type": "object", "properties": {"schema_version": {"const": "2"}}}},
}


def _vdoc() -> dict:
    doc = _base()
    for v in ("1", "2", "3"):
        doc["$defs"][f"V{v}"] = {
            "type": "object",
            "properties": {"schema_version": {"const": v}, "n": {"type": "integer"}},
        }
    doc.setdefault("external", {})
    _answer(doc, copy.deepcopy(V1))
    return doc


def _answer(doc: dict, schema: dict) -> None:
    doc["responses"][ROUTE][STATUS] = schema


def _union_rows(old: dict, new: dict, resolve=None) -> set:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new, resolve)}


def test_the_response_union_row_is_additive_and_named_as_miservers() -> None:
    assert tools.RESPONSE_UNION_MEMBER_ADDED in tools.ADDITIVE_ROWS
    assert tools.RESPONSE_UNION_MEMBER_ADDED == "response union member added"


def test_an_any_of_member_added_is_additive() -> None:
    old, new = _base(), _base()
    _answer(new, {"anyOf": [copy.deepcopy(ANSWER), {"$ref": "#/$defs/Item"}]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.anyOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_a_one_of_member_of_another_schema_version_is_additive() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_a_one_of_member_in_an_external_document_is_read_through_the_resolver() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(new, {"oneOf": [copy.deepcopy(V1), {"$ref": V2_ID}]})
    new.setdefault("external", {})[V2_ID] = {"file": "docs/schemas/x-v2.json", "sha256": "ab"}

    def resolve(sid: str, sha: str):
        return copy.deepcopy(V2_DOC) if (sid, sha) == (V2_ID, "ab") else None

    rows = _union_rows(old, new, resolve)
    assert (f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False) in rows, rows
    assert not any(b for *_, b in rows), rows
    # Without the document its version cannot be read: fail closed.
    assert any(b for *_, b in _union_rows(old, new, None))


def test_a_one_of_widening_an_existing_union_is_additive() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(old, {"oneOf": [copy.deepcopy(V1)]})
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_a_response_union_still_follows_its_old_member() -> None:
    """The old member's text is equal; a definition it references that changed is still seen."""
    old, new = _vdoc(), _vdoc()
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    new["$defs"]["V1"]["properties"]["n"] = {"type": "string"}
    assert any(b for *_, b in _union_rows(old, new))


@pytest.mark.parametrize(
    "members",
    [
        [{"$ref": "#/$defs/V2"}, {"$ref": "#/$defs/Other"}],  # old member changed, one added
        [{"$ref": "#/$defs/V2"}, {"$ref": "#/$defs/V3"}],  # old member dropped, versions distinct
        [{"$ref": "#/$defs/V1"}, {"$ref": "#/$defs/V2", "title": "t"}],  # added member not a bare $ref
        [{"$ref": "#/$defs/V2"}],  # replaced, nothing added
        [{"$ref": "#/$defs/V1"}],  # no member added
        [{"$ref": "#/$defs/V1"}, {"$ref": "#/$defs/V1"}],  # F1: duplicate member
        [{"$ref": "#/$defs/V1"}, {}],  # F1: an added member that accepts anything
        [{"$ref": "#/$defs/V1"}, {"$ref": "#/$defs/V1", "title": "t"}],  # F1: the same schema retitled
        [{"$ref": "#/$defs/V1"}, {"$ref": "#/$defs/V1b"}],  # F1: an added member of the SAME version
        [{"$ref": "#/$defs/V1"}, {"$ref": "#/$defs/Item"}],  # F1: an added member with no version
    ],
    ids=[
        "member-changed",
        "member-dropped-versioned",
        "ref-with-siblings",
        "member-replaced",
        "none-added",
        "duplicate",
        "empty-member",
        "retitled",
        "same-version",
        "no-version",
    ],
)
def test_a_one_of_that_could_match_twice_or_changes_a_member_stays_breaking(members: list) -> None:
    old, new = _vdoc(), _vdoc()
    new["$defs"]["V1b"] = copy.deepcopy(new["$defs"]["V1"])
    _answer(new, {"oneOf": members})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_duplicate_any_of_member_stays_breaking() -> None:
    old, new = _base(), _base()
    _answer(new, {"anyOf": [copy.deepcopy(ANSWER), copy.deepcopy(ANSWER)]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_response_union_that_drops_an_old_member_stays_breaking() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(old, {"anyOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    _answer(new, {"anyOf": [copy.deepcopy(V1), {"$ref": "#/$defs/Other"}]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_union_with_other_keys_beside_it_stays_breaking() -> None:
    old, new = _vdoc(), _vdoc()
    _answer(new, {"type": "object", "oneOf": [copy.deepcopy(V1), copy.deepcopy(V2)]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_union_widened_outside_a_route_answer_stays_breaking() -> None:
    old, new = _base(), _base()
    new["$defs"]["Item"] = {"anyOf": [copy.deepcopy(old["$defs"]["Item"]), {"type": "string"}]}
    assert any(b for *_, b in _union_rows(old, new))


# F1 extension: disjointness by discriminator const (`schema_version` or `kind`); a member that is
# itself a union contributes each branch.
def _branch(**consts: str) -> dict:
    return {"type": "object", "properties": {k: {"const": v} for k, v in consts.items()}}


def _cluster_doc(old_union: list) -> dict:
    doc = _vdoc()
    doc["$defs"].update(
        {
            "CV1": _branch(schema_version="1", kind="mistudio.cluster-definition"),
            "CB1": _branch(kind="mistudio.cluster-bundle"),
            "CV2": _branch(schema_version="2", kind="mistudio.cluster-definition"),
            "CV2x": _branch(schema_version="2", kind="mistudio.cluster-definition"),
            "KA": _branch(kind="k"),
            "KB": _branch(kind="k"),
            "CU1": {"oneOf": old_union},
        }
    )
    _answer(doc, {"$ref": "#/$defs/CU1"})
    return doc


CLUSTER_V1 = [{"$ref": "#/$defs/CV1"}, {"$ref": "#/$defs/CB1"}]


def test_a_cluster_union_gaining_a_v2_of_another_kind_is_additive() -> None:
    old, new = _cluster_doc(CLUSTER_V1), _cluster_doc(CLUSTER_V1)
    _answer(new, {"oneOf": [{"$ref": "#/$defs/CU1"}, {"$ref": "#/$defs/CV2"}]})
    rows = _union_rows(old, new)
    assert rows == {(f"{PATH}.oneOf[1]", tools.RESPONSE_UNION_MEMBER_ADDED, False)}, rows


def test_the_same_kind_and_no_schema_version_stays_breaking() -> None:
    old, new = _cluster_doc(CLUSTER_V1), _cluster_doc(CLUSTER_V1)
    _answer(old, {"$ref": "#/$defs/KA"})
    _answer(new, {"oneOf": [{"$ref": "#/$defs/KA"}, {"$ref": "#/$defs/KB"}]})
    assert any(b for *_, b in _union_rows(old, new))


def test_a_nested_branch_matching_the_new_member_stays_breaking() -> None:
    nested = [{"$ref": "#/$defs/CB1"}, {"$ref": "#/$defs/CV2x"}]
    old, new = _cluster_doc(nested), _cluster_doc(nested)
    _answer(new, {"oneOf": [{"$ref": "#/$defs/CU1"}, {"$ref": "#/$defs/CV2"}]})
    assert any(b for *_, b in _union_rows(old, new))


def test_two_added_members_that_overlap_each_other_stay_breaking() -> None:
    old, new = _vdoc(), _vdoc()
    new["$defs"]["V2b"] = copy.deepcopy(new["$defs"]["V2"])
    _answer(new, {"oneOf": [copy.deepcopy(V1), copy.deepcopy(V2), {"$ref": "#/$defs/V2b"}]})
    assert any(b for *_, b in _union_rows(old, new))


# ── FR-057.26-NULLABLE-TARGET-LAYER (operator, Sean McIntyre, 2026-12-18; ENH-018 057-C) ─────────────────────────

def _recipe_v2_doc(target_layer: dict, other: dict | None = None) -> dict:
    doc = _base()
    doc["$defs"]["RecipeProvenanceV2"] = {
        "type": "object",
        "properties": {"target_layer": target_layer, "corpus": other or {"type": "string", "title": "Corpus"}},
        "required": ["corpus", "target_layer"],
    }
    doc["$defs"]["Env"]["properties"]["recipe"] = {"$ref": "#/$defs/RecipeProvenanceV2"}
    doc["$defs"]["Env"]["required"] = ["data", "recipe"]
    return doc


SHIPPED = {"default": "penultimate", "title": "Target Layer", "type": "string"}
NULLABLE = {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Target Layer"}


@pytest.mark.parametrize("nullable", [NULLABLE, {**NULLABLE, "default": None}])
def test_the_one_accepted_nullable_widening_is_additive(nullable):
    """The answers form (no default) and the vendored document's form (`default: null`) are both accepted."""
    changes = tools.classify(_recipe_v2_doc(SHIPPED), _recipe_v2_doc(nullable))
    assert [(c.path, c.row, c.breaking) for c in changes] == [
        ("$defs.RecipeProvenanceV2.properties.target_layer", tools.NULLABLE_WIDENED, False)]
    assert tools.NULLABLE_WIDENED_UNDER_V1 == frozenset({"$defs.RecipeProvenanceV2.properties.target_layer"})
    assert tools.NULLABLE_WIDENED not in tools.ADDITIVE_ROWS


def test_the_same_widening_of_any_other_field_stays_breaking():
    old = _recipe_v2_doc(SHIPPED, {"type": "string", "title": "Corpus"})
    new = _recipe_v2_doc(SHIPPED, {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Corpus"})
    assert [(c.row, c.breaking) for c in tools.classify(old, new)] == [(tools.NULLABLE_WIDENED, True)]
    # Item.opt, a field of another definition: breaking too.
    a, b = _base(), _base()
    _item(b)["properties"]["opt"] = {"anyOf": [{"type": "string"}, {"type": "null"}]}
    assert (tools.NULLABLE_WIDENED, True) in _rows(a, b)


@pytest.mark.parametrize("new", [
    {"anyOf": [{"type": "integer"}, {"type": "null"}], "title": "Target Layer"},  # retyped as well
    {"anyOf": [{"type": "string"}, {"type": "null"}], "title": "Target"},  # another key changed
    {"anyOf": [{"type": "string"}, {"type": "null"}], "default": "final", "title": "Target Layer"},  # not null
    {"anyOf": [{"type": "null"}, {"type": "string"}], "title": "Target Layer"},  # not the rendered form
    {"type": "integer", "title": "Target Layer"},  # plain retype
])
def test_any_other_change_to_the_accepted_field_stays_breaking(new):
    changes = tools.classify(_recipe_v2_doc(SHIPPED), _recipe_v2_doc(new))
    assert changes and any(c.breaking for c in changes), changes


def _probe_v2_doc(ref: str, holder: str = "ProbeDefinitionV2") -> dict:
    """A contract whose `holder.provenance` points at `ref`; both provenance definitions exist (ProvenanceV2 a superset)."""
    doc = _base()
    base = {"type": "object", "properties": {"derived_from": {"type": "string"}}, "required": ["derived_from"]}
    doc["$defs"]["Provenance"] = copy.deepcopy(base)
    doc["$defs"]["ProvenanceV2"] = {**copy.deepcopy(base), "properties": {"derived_from": {"type": "string"},
                                                                          "coverage": {"type": "integer"}}}
    doc["$defs"]["OtherV2"] = copy.deepcopy(doc["$defs"]["ProvenanceV2"])
    doc["$defs"][holder] = {"type": "object", "properties": {"provenance": {"$ref": ref}}, "required": ["provenance"]}
    doc["$defs"]["Env"]["properties"]["definition"] = {"$ref": f"#/$defs/{holder}"}
    doc["$defs"]["Env"]["required"] = ["data", "definition"]
    return doc


def test_the_one_accepted_retarget_is_additive():
    """D51 (operator, 2026-12-28): ProbeDefinitionV2.provenance, Provenance -> ProvenanceV2, accepted under v1."""
    changes = tools.classify(_probe_v2_doc("#/$defs/Provenance"), _probe_v2_doc("#/$defs/ProvenanceV2"))
    assert [(c.path, c.row, c.breaking) for c in changes] == [
        ("$defs.ProbeDefinitionV2.properties.provenance.$ref", tools.RETARGETED, False)]
    assert tools.RETARGETED_UNDER_V1 == frozenset({
        ("$defs.ProbeDefinitionV2.properties.provenance.$ref", "#/$defs/Provenance", "#/$defs/ProvenanceV2")})
    assert tools.RETARGETED not in tools.ADDITIVE_ROWS


@pytest.mark.parametrize("old,new,holder", [
    ("#/$defs/Provenance", "#/$defs/OtherV2", "ProbeDefinitionV2"),  # the same path, another definition
    ("#/$defs/ProvenanceV2", "#/$defs/Provenance", "ProbeDefinitionV2"),  # the reverse move
    ("#/$defs/Provenance", "#/$defs/ProvenanceV2", "SomethingElse"),  # the same move at another path
])
def test_any_other_retarget_stays_breaking(old, new, holder):
    changes = tools.classify(_probe_v2_doc(old, holder), _probe_v2_doc(new, holder))
    assert [(c.row, c.breaking) for c in changes if c.path.endswith(".$ref")] == [("retyped", True)], changes


def test_a2_widening_rows_carry_the_operators_approval_for_miworkbenchs_copies():
    """Operator, 2026-12-19: both A2 widening rows cover miWorkbench's own copies, scoped to their paths."""
    from src.api import contract_tools as ct

    for approval in (ct.VERDICT_VALUE_WIDENING_APPROVAL, ct.STOP_REASON_WIDENING_APPROVAL):
        assert approval["approved_by"] == "Sean McIntyre (operator)"
        assert approval["approved_on"] == "2026-12-19"
        assert "miWorkbench's own copy" in approval["why"]
    assert ct.VERDICT_VALUE_WIDENED_PATHS == frozenset({"$defs.Verdict.properties.value.enum",
                                                        "$defs.WspVerdictRef.properties.value.enum"})
    assert ct.VERDICT_VALUES_ADDED_UNDER_V1 == frozenset({"mixed", "out_of_scope"})
    assert ct.STOP_REASONS_ADDED_UNDER_V1 == frozenset({"abstained"})


def test_a2_verdict_widening_in_miworkbenchs_probe_definition_copy_is_additive():
    """`$defs.WspVerdictRef.properties.value.enum` (probe-definition-v1.json) gaining mixed/out_of_scope is additive;
    another value or another path stays breaking."""
    from src.api import contract_tools as ct

    def doc(name, values):
        return {"$defs": {name: {"type": "object", "properties": {"value": {"type": "string", "enum": values}}}}}

    old = ["passed", "failed"]
    changes = ct.classify(doc("WspVerdictRef", old), doc("WspVerdictRef", old + ["mixed", "out_of_scope"]))
    assert [(c.path, c.row) for c in changes] == [("$defs.WspVerdictRef.properties.value.enum",
                                                   ct.VERDICT_VALUE_WIDENED)]
    assert ct.breaking(changes) == []
    assert ct.breaking(ct.classify(doc("WspVerdictRef", old), doc("WspVerdictRef", old + ["other"])))
    assert ct.breaking(ct.classify(doc("Other", old), doc("Other", old + ["mixed"])))


def test_a2_stop_reason_abstained_is_additive_only_at_its_path():
    from src.api import contract_tools as ct

    def node(values):
        return {"anyOf": [{"type": "string", "enum": values}, {"type": "null"}]}

    def classify(a, b):
        run = ct._Classifier({}, {}, None)
        run.schema(node(a), node(b), "properties.stop_reason")
        return run.changes

    changes = classify(["budget"], ["budget", "abstained"])
    assert [(c.path, c.row) for c in changes] == [("properties.stop_reason.anyOf[0].enum", ct.STOP_REASON_WIDENED)]
    assert ct.breaking(changes) == []
    assert ct.breaking(classify(["budget"], ["budget", "other"]))
