"""The evidence for every code set the answer contract publishes (train CL; FR-046.13's copy of miServer FR-044.16's
`code set introduced` row).

The operator's decision CLASSIFIER-EVIDENCE-ROW (2026-11-29): a free field may gain an `enum`, `const` or `pattern`
inside v1 only when a test in the producer proves the set is what its own code can send, and that test fails when the
code's set grows without the contract. This is that test for miWorkbench (ported from miServer's
`tests/unit/api/test_answers_code_sets.py`). The registry is empty (train CL types nothing new here), so the committed
file must declare nothing; the mechanism is proven on planted entries.
"""

from __future__ import annotations

import enum
import json
from typing import Literal, Optional

import pytest
import sqlalchemy as sa

from src.api import answers_code_sets as sets
from src.api import contract_tools as tools
from src.api.answers_contract import DEFAULT_PATH as CONTRACT_PATH


def test_the_committed_contract_proves_every_declaration_against_the_live_authorities():
    committed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert tools.code_set_problems(committed, sets.live_registry()) == []


def test_each_entry_renders_what_its_authority_reads():
    for name, entry in sets.CODE_SETS.items():
        assert entry.authority in sets.AUTHORITIES, name
        assert sets.registry()[name] == entry.constraint()
        assert frozenset(entry.values) == entry.read(), (
            f"{name}: the rendered set is not the code's"
        )


def test_miworkbench_declares_exactly_its_code_sets():
    """Pinned so each entry arrives with its own evidence row here (and its nodes named). ENH-014 PW3b added the first
    two: the routes its tools newly cover answer `Literal` fields (CL-Q3). ENH-015 helper A (item 5) the next three:
    miAssist's M-2 producer finding 4 (`test_probe_run_status_set.py` holds the probe run's writers to its set). 050 P4
    the sixth: `POST /jlens/overrides`, newly covered by `request_jlens_override`, answers a `Literal` status. 069 (ENH-019) the seventh: the forecast's head ceiling `basis`."""
    assert set(sets.CODE_SETS) == {"cluster_profile_import_status", "tokenize_preview_token_type",
                                   "probe_run_status", "approval_status", "probe_view_role",
                                   "jlens_override_grant_status", "probe_head_ceiling_basis"}
    committed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    text = json.dumps(committed)
    for name in sets.CODE_SETS:
        assert f'"{tools.CODE_SET}": "{name}"' in text, name


# ── the mechanism, on planted entries ──────────────────────────────────────────────────────────────────────────


class Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


def _table(*values: str) -> sa.Table:
    listed = ", ".join("'" + v.replace("'", "''") + "'" for v in values)
    return sa.Table(
        "t",
        sa.MetaData(),
        sa.Column("status", sa.String),
        sa.CheckConstraint(f"status IN ({listed})", name="status_known"),
    )


def test_the_authority_readers():
    assert sets.literal_values(Literal["a", "b"]) == {"a", "b"}
    assert sets.literal_values(Optional[Literal["a"]]) == {"a"}  # noqa: UP045 - the Optional form is the case
    assert sets.enum_values(Colour) == {"red", "blue"}
    assert sets.check_values(_table("a", "it's"), "status_known", "status") == {"a", "it's"}
    with pytest.raises(KeyError):
        sets.check_values(_table("a"), "other", "status")
    with pytest.raises(ValueError, match="is not"):
        sets.check_values(_table("a"), "status_known", "kind")


def _planted(values: tuple[str, ...], read) -> dict[str, sets.CodeSet]:
    return {"t.STATUS": sets.CodeSet("t.STATUS", values, "CHECK", read)}


def _doc(enum_values: list[str]) -> dict:
    return {
        "$defs": {
            "Row": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": enum_values, tools.CODE_SET: "t.STATUS"}
                },
            }
        }
    }


def test_the_code_set_growing_without_the_contract_is_red():
    """Drift: the CHECK gains a value the committed contract does not list. The live side sees it."""
    committed = _doc(["a", "b"])
    same = _planted(
        ("a", "b"), lambda: sets.check_values(_table("a", "b"), "status_known", "status")
    )
    assert tools.code_set_problems(committed, sets.live_registry(same)) == []
    grown = _planted(
        ("a", "b"), lambda: sets.check_values(_table("a", "b", "c"), "status_known", "status")
    )
    found = tools.code_set_problems(committed, sets.live_registry(grown))
    assert found and "is not the code's set" in found[0], found


def test_a_rendered_set_that_drifts_from_its_authority_is_caught():
    """The second half of the evidence: `values` (what the model renders) must equal what the authority reads."""
    entry = sets.CodeSet("t.STATUS", ("a", "b"), "CHECK", lambda: frozenset({"a", "b", "c"}))
    assert frozenset(entry.values) != entry.read()


def test_code_set_renders_the_set_and_the_declaration(monkeypatch):
    from pydantic import BaseModel

    planted = _planted(("a", "b"), lambda: frozenset({"a", "b"}))
    monkeypatch.setattr(sets, "CODE_SETS", planted)

    class Row(BaseModel):
        status: str = sets.code_set("t.STATUS", description="d")

    schema = Row.model_json_schema()
    assert schema["properties"]["status"] == {
        "description": "d",
        "enum": ["a", "b"],
        "title": "Status",
        "type": "string",
        tools.CODE_SET: "t.STATUS",
    }
    assert schema["required"] == ["status"]
    assert tools.code_set_problems(schema, sets.registry()) == []
