"""The code sets the answer contract may publish as an `enum`, `const` or `pattern` (train CL; FR-046.13's copy of
miServer FR-044.16's `code set introduced` row, operator decision CLASSIFIER-EVIDENCE-ROW, 2026-11-29).

A field that was free may gain a set inside v1 only when the set is what miWorkbench's own code can send. Three parts
keep that true (design: miServer `0xcc/reviews/train_cl_2026-11-29.md` §2; the same form in every producer):

- **The declaration.** The model field renders its set and `x-code-set: <name>` from this registry, through
  `code_set(name)`; nothing is typed in by hand.
- **The writer** (`answers_contract.write_contract`) refuses a body whose declarations `contract_tools.
  code_set_problems` finds unproven against `registry()`.
- **The evidence test** (`tests/unit/test_answers_code_sets.py`) runs the same check on the committed file with each
  entry's authority READ LIVE (a `Literal`'s arguments, an Enum's members, a CHECK's `IN` list from the table
  metadata), so it goes red when the code's set grows without the contract.

Ported from miServer's `miserver/api/schemas/answers_code_sets.py` (train CL). miWorkbench's registry is empty: train
CL types nothing new here (the operator's brief).
"""

from __future__ import annotations

import enum
import re
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from src.api.contract_tools import CODE_SET

#: The three kinds of authority the decision accepts as "what the code can send".
AUTHORITIES = ("Literal", "enum", "CHECK")


@dataclass(frozen=True)
class CodeSet:
    """One set the contract publishes. `values` is what the model renders; `read()` reads `authority` live."""

    name: str
    values: tuple[Any, ...]
    authority: str
    read: Callable[[], frozenset[Any]]
    #: `enum` (the default), `const` (one value) or `pattern` (`values` holds the one regular expression).
    key: str = "enum"

    def constraint(self) -> dict[str, Any]:
        if self.key == "enum":
            return {"enum": list(self.values)}
        return {self.key: self.values[0]}


def literal_values(annotation: Any) -> frozenset[Any]:
    """The arguments of a `Literal[...]` (through `Optional`/unions of Literals)."""
    if typing.get_origin(annotation) is typing.Literal:
        return frozenset(typing.get_args(annotation))
    out: set[Any] = set()
    for arg in typing.get_args(annotation):
        if arg is not type(None):
            out |= literal_values(arg)
    return frozenset(out)


def enum_values(kind: type[enum.Enum]) -> frozenset[Any]:
    return frozenset(member.value for member in kind)


_IN = re.compile(r"^\s*\(?\s*(\w+)\s+IN\s*\((.*)\)\s*\)?\s*$", re.IGNORECASE | re.DOTALL)


def check_values(table: Any, constraint: str, column: str) -> frozenset[str]:
    """The quoted values of the CHECK named `constraint` on `table` (a SQLAlchemy `Table`), which must read
    `<column> IN ('a', 'b', ...)`. Anything else raises: a CHECK this cannot read proves nothing."""
    for c in table.constraints:
        if getattr(c, "name", None) == constraint:
            text = str(getattr(c, "sqltext", ""))
            found = _IN.match(text)
            if not found or found.group(1) != column:
                raise ValueError(f"{table.name}.{constraint} is not `{column} IN (...)`: {text!r}")
            return frozenset(
                v.replace("''", "'") for v in re.findall(r"'((?:[^']|'')*)'", found.group(2))
            )
    raise KeyError(f"{table.name} has no CHECK named {constraint!r}")


def _module_literal(module: str, name: str) -> Callable[[], frozenset[Any]]:
    """Reads a module-level `Literal` alias LIVE (the probe run status, a view's role)."""

    def read() -> frozenset[Any]:
        import importlib

        return literal_values(getattr(importlib.import_module(module), name))

    return read


def _module_enum(module: str, name: str) -> Callable[[], frozenset[Any]]:
    """Reads an Enum's members LIVE (the approval status)."""

    def read() -> frozenset[Any]:
        import importlib

        return enum_values(getattr(importlib.import_module(module), name))

    return read


def _field_literal(module: str, model: str, field_name: str) -> Callable[[], frozenset[Any]]:
    """Reads a model field's `Literal` LIVE, imported only when read (the schema modules import this one)."""

    def read() -> frozenset[Any]:
        import importlib

        return literal_values(getattr(importlib.import_module(module), model).model_fields[field_name].annotation)

    return read


#: name -> the set. ENH-014 PW3b (047b, 2026-11-30): the first entries. PW3b's tools cover two routes whose answers
#: hold a `Literal`, and a newly covered route's sets are a narrowing that needs this evidence (CL-Q3). Each authority
#: is the field the route's own code validates its answer through, so a value the code could send outside the set
#: would fail there first.
CODE_SETS: dict[str, CodeSet] = {
    # POST /cluster-profiles/import: each definition's outcome (`ImportItemResult.status`, set by the route's loop).
    "cluster_profile_import_status": CodeSet(
        "cluster_profile_import_status", ("imported", "imported_unbound", "blocked", "error"), "Literal",
        _field_literal("src.schemas.cluster_profile", "ImportItemResult", "status")),
    # 050 P4: POST /jlens/overrides, what the request did (`OverrideGrantAnswer.status`; the route sets each one).
    "jlens_override_grant_status": CodeSet(
        "jlens_override_grant_status", ("granted", "standing", "not_needed"), "Literal",
        _field_literal("src.api.v1.endpoints.jlens", "OverrideGrantAnswer", "status")),
    # POST /datasets/tokenize-preview: each token's kind (`TokenInfo.type`).
    "tokenize_preview_token_type": CodeSet(
        "tokenize_preview_token_type", ("special", "regular"), "Literal",
        _field_literal("src.schemas.dataset", "TokenInfo", "type")),
    # ENH-015 helper A, item 5 (miAssist M-2 producer finding 4, its M-4 §3.2 rows): three fields miAssist reads that the
    # contract typed as free strings. Each authority is the one set every writer goes through (enumerated beside it).
    # A probe run's status (`ProbeRunAnswer.status`): `models.probe_monitor.ProbeRunStatus`, which the model's
    # `status_known` validator enforces on every ORM write.
    "probe_run_status": CodeSet(
        "probe_run_status", ("pending", "running", "completed", "failed", "cancelled"), "Literal",
        _module_literal("src.models.probe_monitor", "ProbeRunStatus")),
    # An approval request's status (`ApprovalResponse.status`): `models.agent_approval.ApprovalStatus`, the only
    # values any writer (the routes, the gate, the expiry sweep, the migrations e008 and e045) stores.
    "approval_status": CodeSet(
        "approval_status", ("pending", "approved", "denied", "expired", "consumed", "failed"), "enum",
        _module_enum("src.models.agent_approval", "ApprovalStatus")),
    # A probe dataset view's role (the view answers, a page item, a rows page, a behaviour's view):
    # `schemas.probe_monitor.DatasetRole`, the registration's only role field (the one writer; the Literal has only
    # ever grown, so no stored role lies outside it).
    "probe_view_role": CodeSet(
        "probe_view_role", ("train", "eval", "calibration", "blend_fit", "everyday_text", "nonsense_text", "supplement"),
        "Literal", _module_literal("src.schemas.probe_monitor", "DatasetRole")),
    # 069 (ENH-019): where a probe head's size ceiling came from (`services.probe_size.Basis`, the one writer).
    "probe_head_ceiling_basis": CodeSet(
        "probe_head_ceiling_basis", ("override", "checkpoint_headers", "weight_files", "unknown"),
        "Literal", _module_literal("src.services.probe_size", "Basis")),
}


def registry(sets: dict[str, CodeSet] | None = None) -> dict[str, dict[str, Any]]:
    """name -> the constraint the model renders (what `code_set_problems` checks a document against)."""
    return {
        name: entry.constraint() for name, entry in (CODE_SETS if sets is None else sets).items()
    }


def live_registry(sets: dict[str, CodeSet] | None = None) -> dict[str, dict[str, Any]]:
    """name -> the constraint as each authority reads it NOW (the evidence test's side)."""
    out: dict[str, dict[str, Any]] = {}
    for name, entry in (CODE_SETS if sets is None else sets).items():
        read = entry.read()
        out[name] = (
            {"enum": sorted(read, key=repr)}
            if entry.key == "enum"
            else {entry.key: next(iter(read))}
        )
    return out


def code_set(name: str, **kwargs: Any) -> Any:
    """A model field that publishes registry entry `name` as its set, with the declaration beside it."""
    entry = CODE_SETS[name]
    extra = {**kwargs.pop("json_schema_extra", {}), **entry.constraint(), CODE_SET: name}
    return Field(json_schema_extra=extra, **kwargs)
