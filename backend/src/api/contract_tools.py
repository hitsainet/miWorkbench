"""Pure transforms of answer-contract documents (046 FTID §3.2; miServer TD12's shape). STANDARD LIBRARY ONLY (IC-2):
the contract writer (`src/api/answers_contract.py`), the generator, the test-only answer checks (the middleware and the
fake check) and the cross-repo consumer test all use them, and that last one must run where only the standard
library and pytest are installed.

Ported from miServer's `miserver/api/schemas/contract_tools.py` (044, origin/main `4a09a469`) so both apps judge a
contract the same way. Differences, each from 046's FPRD:

- `is_typed` (FR-046.4) has no envelope case (miWorkbench answers carry none), and `Any` at a field is untyped: a
  typed object may hold declared maps (`dict[str, X]`, values free), never a bare `Any` field;
- the classifier knows the third section, `not_covered` (FR-046.13): `not_covered` -> `responses` (or `excluded`)
  is additive, a route newly called by a tool; every move OUT of `responses` is breaking; anything unlisted is
  breaking (fails closed).
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

OPEN_KEY = "additionalProperties"
#: TD4: a field a route sometimes leaves out (`answer_fields.may_be_absent()`); never `required` in the contract.
MAY_BE_ABSENT = "x-may-be-absent"
#: WT9: a field holding JSON an earlier release wrote; beneath it the contract keeps types and drops every `required`.
HISTORY_FORM = "x-history-form"
DEFS_REF = "#/$defs/"
HISTORY_SUFFIX = "__history"
#: The two top-level keys a digest leaves out (TD11): the writer sets both.
UNDIGESTED = ("revision", "content_sha256")
#: Keys that only annotate a schema: a schema made of these alone accepts anything (Pydantic's `Any`).
_ANNOTATIONS = frozenset({"title", "description", "default", "examples", "deprecated", "readOnly", "writeOnly",
                          "$comment"})


def render(doc: dict[str, Any]) -> str:
    """The committed byte form (FR-046.1): sorted keys, two-space indent, `ensure_ascii=False`, a trailing newline."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    """Every dict below `node`, depth first (the node itself included)."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def always_sent_required(node: Any) -> None:
    """SH7 / TD4, in place: every object schema with `properties` requires every property not marked
    `x-may-be-absent`, and the marker is removed. An object whose list comes out empty carries no `required`."""
    for schema in list(_walk(node)):
        props = schema.get("properties")
        if not isinstance(props, dict):
            continue
        required = []
        for name, prop in props.items():
            if isinstance(prop, dict) and prop.pop(MAY_BE_ABSENT, False):
                continue
            required.append(name)
        if required:
            schema["required"] = sorted(required)
        else:
            schema.pop("required", None)


def open_objects(node: Any) -> Any:
    """SH7, in place: delete every `additionalProperties: false`. A schema-valued `additionalProperties` (a map) stays."""
    for schema in _walk(node):
        if schema.get(OPEN_KEY) is False:
            del schema[OPEN_KEY]
    return node


#: The `format` values a contract never declares (046 P7 finding, 2026-11-26; the live regression fixed on 046-1 by
#: `fix/046-1-datetime-format`). Both need an RFC 3339 offset, and the routes serialise naive datetimes without one
#: (`2026-11-26T10:15:00.123456`, a `DateTime` column through a Pydantic model): a consumer that checks formats would
#: refuse every such answer. The value stays a string.
OFFSET_FORMATS = frozenset({"date-time", "time"})


def drop_offset_formats(node: Any) -> int:
    """In place: delete every `format` keyword in `OFFSET_FORMATS` (a property NAMED `format` is a schema, not a
    string, so it stays). Returns how many."""
    count = 0
    for schema in _walk(node):
        if isinstance(schema.get("format"), str) and schema["format"] in OFFSET_FORMATS:
            del schema["format"]
            count += 1
    return count


def strict_form(node: Any) -> Any:
    """TD5 / SH13, on a COPY: every object with `properties` refuses keys it does not declare (`additionalProperties:
    false`), which is how a check catches a fake, an answer or a model that carries an undeclared key (MW3).

    Exactly miServer's rule (`miserver/api/schemas/contract_tools.strict_form`), so both apps judge a contract the same
    way: maps (only `additionalProperties`) are left alone; a schema that DECLARES its extras (`additionalProperties`
    already present) keeps them; a condition (`if`/`then`/`else`) and an `allOf` member are partial views of one
    object, so they are not closed themselves (their own nested objects are)."""
    out = copy.deepcopy(node)

    def close(value: Any, conditional: bool) -> None:
        if isinstance(value, dict):
            if not conditional and isinstance(value.get("properties"), dict) and OPEN_KEY not in value:
                value[OPEN_KEY] = False
            for key, sub in value.items():
                if key == "properties" and isinstance(sub, dict):
                    for prop in sub.values():
                        close(prop, False)
                elif key == "allOf" and isinstance(sub, list):
                    for member in sub:
                        close(member, True)
                else:
                    close(sub, key in ("if", "then", "else"))
        elif isinstance(value, list):
            for item in value:
                close(item, False)

    close(out, False)
    return out


def _refs(node: Any) -> list[str]:
    return [s["$ref"][len(DEFS_REF):] for s in _walk(node)
            if isinstance(s.get("$ref"), str) and s["$ref"].startswith(DEFS_REF)]


def reachable_defs(roots: list[Any], defs: dict[str, Any]) -> dict[str, Any]:
    """FR-046.15: only the definitions a `#/$defs/<name>` reference reaches from `roots`, sorted by name."""
    seen: dict[str, Any] = {}
    pending = sorted({name for root in roots for name in _refs(root)})
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen[name] = defs[name]
        pending.extend(sorted(set(_refs(defs[name])) - set(seen)))
    return dict(sorted(seen.items()))


def history_form(node: Any, defs: dict[str, Any]) -> Any:
    """WT9: a copy of `node` with no `required` at any depth, whose every reference points at a `<Name>__history` copy
    of its definition (made in `defs`, likewise without `required`). The live definitions keep theirs. `__history` is
    not a suffix Pydantic produces, so a copy's name cannot collide with a component's."""
    out = copy.deepcopy(node)

    def strip(schema: Any) -> None:
        for s in _walk(schema):
            s.pop("required", None)
            ref = s.get("$ref")
            if isinstance(ref, str) and ref.startswith(DEFS_REF):
                name = ref[len(DEFS_REF):]
                if not name.endswith(HISTORY_SUFFIX):
                    target = name + HISTORY_SUFFIX
                    s["$ref"] = DEFS_REF + target
                    if target not in defs:
                        defs[target] = copy.deepcopy(defs[name])
                        strip(defs[target])

    strip(out)
    return out


def apply_history_forms(defs: dict[str, Any]) -> list[str]:
    """In place: every property marked `x-history-form` is replaced by its `history_form`, and the marker removed.
    Returns the marked properties as `<Definition>.<property>`, sorted (the writer states them in `description`)."""
    marked = []
    for name in sorted(defs):
        props = defs[name].get("properties") if isinstance(defs[name], dict) else None
        if not isinstance(props, dict):
            continue
        for prop, schema in sorted(props.items()):
            if isinstance(schema, dict) and schema.pop(HISTORY_FORM, False):
                props[prop] = history_form(schema, defs)
                marked.append(f"{name}.{prop}")
    return marked


def _deref(schema: Any, defs: dict[str, Any]) -> Any:
    seen = 0
    while isinstance(schema, dict) and isinstance(schema.get("$ref"), str) and schema["$ref"].startswith(DEFS_REF):
        schema = defs.get(schema["$ref"][len(DEFS_REF):], {})
        seen += 1
        if seen > 50:
            return {}
    return schema


def is_any(schema: Any) -> bool:
    """Pydantic's `Any`: a schema that constrains nothing (no keys, or annotations only)."""
    return isinstance(schema, dict) and not (set(schema) - _ANNOTATIONS)


def _field_typed(schema: Any, defs: dict[str, Any], external: frozenset[str] | set[str], seen: set[str],
                 depth: int) -> bool:
    """A FIELD's schema (FR-046.4): anything but a bare `Any`; inside it, an object's fields and a list's items are
    held to the same rule. A map's values (`additionalProperties`) are free: `dict[str, Any]` is a declared map."""
    if depth > 40:
        return True
    if is_any(schema):
        return False
    if not isinstance(schema, dict):
        return True
    ref = schema.get("$ref")
    if isinstance(ref, str):
        if not ref.startswith(DEFS_REF):
            return ref in external
        name = ref[len(DEFS_REF):]
        if name in seen:
            return True
        return _field_typed(defs.get(name, {}), defs, external, seen | {name}, depth + 1)
    for key in ("anyOf", "oneOf", "allOf"):
        if isinstance(schema.get(key), list):
            members = [m for m in schema[key] if _deref(m, defs).get("type") != "null"]
            if not all(_field_typed(m, defs, external, seen, depth + 1) for m in members):
                return False
    props = schema.get("properties")
    if isinstance(props, dict):
        if not all(_field_typed(p, defs, external, seen, depth + 1) for p in props.values()):
            return False
    if schema.get("type") == "array" or "items" in schema:
        items = schema.get("items")
        if items is None or not _field_typed(items, defs, external, seen, depth + 1):
            return False
    return True


def is_typed(schema: Any, defs: dict[str, Any], external: frozenset[str] | set[str] = frozenset(),
             _depth: int = 0) -> bool:
    """FR-046.4. Typed: an object with named properties (none of them a bare `Any`, at any depth); an array of typed
    items; an `anyOf`/`oneOf` whose non-null members are all typed; an external `$ref` listed in `external`. Not
    typed: `{}`, an object without properties, a top-level map, an array of untyped items, anything else."""
    if _depth > 40 or not isinstance(schema, dict) or not schema:
        return False
    ref = schema.get("$ref")
    if isinstance(ref, str) and not ref.startswith(DEFS_REF):
        return ref in external
    resolved = _deref(schema, defs)
    if not isinstance(resolved, dict) or not resolved:
        return False
    for key in ("anyOf", "oneOf"):
        if key in resolved:
            members = [m for m in resolved[key] if _deref(m, defs).get("type") != "null"]
            return bool(members) and all(is_typed(m, defs, external, _depth + 1) for m in members)
    props = resolved.get("properties")
    if isinstance(props, dict) and props:
        return _field_typed(schema, defs, external, set(), 0)
    if resolved.get("type") == "array":
        return is_typed(resolved.get("items") or {}, defs, external, _depth + 1)
    return False


def content_digest(doc: dict[str, Any]) -> str:
    """TD11 / FR-046.14: sha256 of the rendered document with `revision` and `content_sha256` left out."""
    body = {k: v for k, v in doc.items() if k not in UNDIGESTED}
    return hashlib.sha256(render(body).encode("utf-8")).hexdigest()


# ── the classifier (FR-046.13: SH12's table, miServer FR-044.16 row for row, plus the section moves) ─────────────

#: The table, by row name. Every row not marked additive is breaking, and so is anything no row names.
#: ENH014-CLASSIFIER-GATING's two rows (operator, 2026-11-30), as miServer `contract_tools.py` names them.
NEWLY_GATED = "newly gated"
CONDITIONAL_FORM_ADDED = "conditional form added"
#: ENH014-D10-ROW3 (operator, 2026-11-30): the third row, for a route that leaves `excluded` because it gained a gate.
NEWLY_COVERED_WITH_GATE = "newly covered with its gate"
#: ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10): an approval action's result union gains a member.
APPROVAL_RESULT_MEMBER_ADDED = "approval result member added"
#: Where that row applies: the `result` of one action's conditional member of `ApprovalRead`.
_APPROVAL_RESULT_PATH = re.compile(r"^\$defs\.ApprovalRead\.allOf\[\d+\]\.then\.properties\.result$")
#: RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C). See
#: `ADDITIVE_ROWS`.
RESPONSE_UNION_MEMBER_ADDED = "response union member added"
#: Where that row applies: one status code's answer schema in `responses`.
_RESPONSE_ANSWER_PATH = re.compile(r"^responses\.[^.]+ [^.]+(?:\.[^.]+)*?\.[1-5]\d\d$")
#: VERDICT-VALUE-WIDENING (operator, Sean McIntyre, 2026-12-18: "Classifier row"; miForge A2 `a2-build`, the same row
#: in every copy; miWorkbench's copy approved by Sean McIntyre (operator) on 2026-12-19): a WSP verdict's `value` enum GAINS `mixed` (D33) and/or `out_of_scope` (D34), keeping every old value,
#: at exactly `VERDICT_VALUE_WIDENED_PATHS` (miForge's `Verdict` and miWorkbench's `WspVerdictRef`, the derived probe's
#: copy of the same value). Any other value, any removal, or any other path stays breaking ("enum widened").
VERDICT_VALUE_WIDENED = "verdict value widened (A2, D33/D34)"
VERDICT_VALUE_WIDENED_PATHS = frozenset({"$defs.Verdict.properties.value.enum",
                                         "$defs.WspVerdictRef.properties.value.enum"})
VERDICT_VALUES_ADDED_UNDER_V1 = frozenset({"mixed", "out_of_scope"})
VERDICT_VALUE_WIDENING_APPROVAL = {
    "approved_by": "Sean McIntyre (operator)", "approved_on": "2026-12-19",
    "why": "016 A2 D33/D34: the verdict gains mixed and out_of_scope; published as a classifier row. The operator's "
           "approval covers miWorkbench's own copy, scoped to exactly VERDICT_VALUE_WIDENED_PATHS (including "
           "$defs.WspVerdictRef.properties.value.enum in probe-definition-v1.json)",
}
#: STOP-REASON-WIDENING (operator, Sean McIntyre, 2026-12-19, the same form; covers miForge's copy and miWorkbench's): `stop_reason` gains `abstained`.
STOP_REASON_WIDENED = "stop reason widened (A2, D34)"
STOP_REASON_WIDENED_PATHS = frozenset({
    "properties.stop_reason.anyOf[0].enum",
    "external.https://hitsai.net/schemas/miforge-wsp-run-v1.json.properties.stop_reason.anyOf[0].enum",
})
STOP_REASONS_ADDED_UNDER_V1 = frozenset({"abstained"})
STOP_REASON_WIDENING_APPROVAL = {
    "approved_by": "Sean McIntyre (operator)", "approved_on": "2026-12-19",
    "why": "016 A2 (D34): stop_reason abstained, an additive change with one classifier row in the operator's name. "
           "The operator's approval covers miWorkbench's own copy, scoped to exactly STOP_REASON_WIDENED_PATHS",
}
#: ROLE-SET-WIDENING (operator, 2026-12-13, ET): a producer-declared role code set gains values. See `ADDITIVE_ROWS`.
ROLE_SET_WIDENED = "role code set widened"
#: The declaration that a code set (``x-code-set``) is a ROLE set: a consumer must refuse a role it does not know
#: (miDataworks FR-021.34), so a reader of the old set is never misled by a new value. Valid only beside ``x-code-set``
#: (``code_set_problems`` refuses it alone); the producer renders it from its code-set registry, never by hand.
ROLE_CODE_SET = "x-role-code-set"
#: The route annotation a gated route carries in the contract (`answers_contract.py`).
APPROVAL_MARKER = "x-approval-action"
#: APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A; miForge's save-base route
#: leaving `gpu_start` for a new `base_save`). See `ADDITIVE_ROWS` and `_marker_moved`.
MARKER_MOVED_TO_NEW_ACTION = "approval marker moved to a new action"
#: ENH-015 helper A (item 4, 2026-12-01): what a gated route waits on, beside its `APPROVAL_MARKER` (`always`,
#: `field:<location>.<name>`, `state:<name>`; the suite's convention, miDataworks 022 FR-022.30).
WHEN_MARKER = "x-approval-when"
#: Its row: a gated entry (one carrying `APPROVAL_MARKER`) GAINS the marker. It only describes a gate the route
#: already had (or gains in the same change), so a consumer that ignores it loses nothing. A marker that changes or
#: disappears, or one on an entry with no `APPROVAL_MARKER`, stays unlisted (breaking): a gate's condition moving is a
#: behaviour change a consumer must be told about.
APPROVAL_CONDITION_PUBLISHED = "approval condition published"

ADDITIVE_ROWS = frozenset({
    "new route",
    "new status code",
    # VERDICT-VALUE-WIDENING and STOP-REASON-WIDENING (A2): emitted only at their paths, for their values.
    VERDICT_VALUE_WIDENED,
    STOP_REASON_WIDENED,
    "new optional field",
    "new always-sent field",
    "descriptive",
    "vendored schema revised (additive)",
    "newly covered",  # FR-046.13: `not_covered` -> `responses` or `excluded`
    # CLASSIFIER-EVIDENCE-ROW (operator, 2026-11-29; train CL, miServer FR-044.16): a free value gains an `enum`,
    # `const` or `pattern` its node declares the producer's code set (`x-code-set`). The writer refuses an unproven
    # declaration (`code_set_problems`); the evidence test keeps the committed one equal to the code's set.
    "code set introduced",
    # ENH014-CLASSIFIER-GATING (operator, 2026-11-30, about 12:30 AM ET; miServer train PW1-S's rows, FR-044.16): a
    # covered route that becomes gated gains its `x-approval-action` marker in the same change that adds its pending
    # 202 (itself "new status code"); and an approval read's `allOf` gains a conditional member keyed on an action value
    # the old document never named. Every other change of a marker or of an `allOf`'s length stays unlisted.
    NEWLY_GATED,
    CONDITIONAL_FORM_ADDED,
    # ENH014-D10-ROW3 (operator, 2026-11-30): a route moving from `excluded` to the typed `responses` section is
    # additive ONLY when it arrives with its gate (its `x-approval-action` marker and its pending JSON 202) in the same
    # change, and every answer the `excluded` row listed is still answered in the same form (`_gate_arrival`).
    NEWLY_COVERED_WITH_GATE,
    # ENH-015 helper A, item 4 (2026-12-01): a gated entry gains its `x-approval-when` (miAssist M-5 review R-1).
    APPROVAL_CONDITION_PUBLISHED,
    # ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10; miServer 047's row): an approval action's
    # stored-result union (`$defs.ApprovalRead.allOf[i].then.properties.result.anyOf`) GAINS a member while keeping
    # every old one. A member removed (or changed) stays breaking, as does a union gaining a member anywhere else.
    APPROVAL_RESULT_MEMBER_ADDED,
    # ROLE-SET-WIDENING (operator, 2026-12-13, ET): an ``enum`` that GAINS values while keeping every old one is
    # additive ONLY on a node the producer declares a role code set (``x-code-set`` with ``x-role-code-set:
    # true``, proven against the code's set by ``code_set_problems``), because consumers must refuse a role they
    # do not know (miDataworks FR-021.34). Any other enum widened stays breaking ("enum widened"), and so does a
    # role value removed. Every copy of this classifier (miServer, miDataworks, miForge) carries the same row.
    ROLE_SET_WIDENED,
    # RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C): a route's
    # answer schema (`responses.<route>.<status>`) that was one schema X, or a `oneOf`/`anyOf`
    # union, becomes a `oneOf`/`anyOf` union that keeps every old member UNCHANGED (X itself, or
    # each old member, by its text) and gains members. A reader of the old answer still reads
    # every answer it read before. An old member changed or dropped, any other key changed beside
    # the union, or the same shape anywhere but a route's answer stays breaking. Every copy of
    # this classifier (miServer, miDataworks, miForge, miAssist) carries the same row.
    RESPONSE_UNION_MEMBER_ADDED,
    # APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A; miServer 1a00116b):
    # a route's `x-approval-action` marker that changes from action X to action Y is additive ONLY when (1) Y is
    # new in this change (the old document never names it), (2) every approval definition that kept a result form
    # for X holding members for this route (the `__history` forms of the definitions the route's old answers reach)
    # now has a form for Y holding every one of them, and (3) X's form still holds them, so an approval row filed
    # before (action X, a result of this route) still validates. At least one such member must exist. A marker
    # removed, moved to an action the old document named, moved without the result takeover, or X losing a member
    # stays breaking. Every copy of this classifier (miServer, miWorkbench, miDataworks, miForge) carries the row.
    MARKER_MOVED_TO_NEW_ACTION,
})
UNLISTED = "unlisted change"
#: PW3 FPRD Q-E3 (a) (operator, 2026-11-29): ENH-014's ten retired routes leave the contract in ONE breaking
#: revision, the miWorkbench train after their deprecation release (PW3b), with miAssist's re-pin in the same release
#: round. The table still rates each `removed`, a breaking row; this decision accepts exactly these rows under v1, and
#: nothing else (a retired route moved to another section first, or any other removal, stays breaking). Literal,
#: because this module is standard library only: `test_retired_routes_are_gone.py` holds it equal to
#: `core.deprecation.RETIRED_ROUTES`.
RETIRED_UNDER_V1 = frozenset({
    "not_covered.DELETE /api/v1/datasets/{dataset_id}/tokenization",
    "not_covered.POST /api/v1/cluster-profiles/export-bundle",
    "not_covered.POST /api/v1/datasets",
    "not_covered.POST /api/v1/extractions/{extraction_id}/label",
    "not_covered.POST /api/v1/features/{feature_id}/favorite",
    "not_covered.POST /api/v1/saes/delete",
    "not_covered.POST /api/v1/steering/compare",
    "not_covered.POST /api/v1/steering/experiments/delete",
    "not_covered.POST /api/v1/steering/sweep",
    "not_covered.PUT /api/v1/settings/bulk",
})
#: ENH016-W-GATE-ROUTE (operator, 2026-12-09; miWorkbench 050 FR-050.7, task 4.5): agents now record a J-lens gate
#: through the approval route `POST /api/v1/jlens/gate-requests` (`record_jlens_gate`), and `POST /api/v1/jlens/gate`
#: is the operator's (it refuses every agent, `jlens_gate_record_needs_approval`). No tool calls the operator's route
#: any more, so it leaves the typed `responses` section for `not_covered`. The table rates that move breaking; this
#: decision accepts exactly this one row under v1 and nothing else (any other route leaving `responses` stays
#: breaking). Literal, as `RETIRED_UNDER_V1` is; `test_jlens_gate_requests.py` pins it.
MOVED_OUT_TO_NOT_COVERED = "moved out of responses (to not_covered)"
MOVED_UNDER_V1 = frozenset({
    "not_covered.POST /api/v1/jlens/gate",
})
#: FR-057.26-NULLABLE-TARGET-LAYER (operator, Sean McIntyre, 2026-12-18; ENH-018 057-C): a property schema
#: `{type: T, default: d, ...}` that becomes `{anyOf: [{type: T}, {type: null}], ...}` (default null or absent) with every other
#: key unchanged is a NULLABLE WIDENING: a reader of the old answer must now accept null. The table rates it breaking
#: (`NULLABLE_WIDENED` is not in `ADDITIVE_ROWS`); this decision accepts exactly ONE path under v1,
#: `RecipeProvenanceV2.target_layer` (jlens-artifact/v2: a target its publisher does not state is null and named in
#: `unrecorded`, never defaulted), wherever that definition is classified (the answers `$defs` and the vendored
#: `jlens-artifact-v2.json`). The same widening of any other field, or any other change to this one, stays breaking.
NULLABLE_WIDENED = "nullable widened"
NULLABLE_WIDENED_UNDER_V1 = frozenset({
    "$defs.RecipeProvenanceV2.properties.target_layer",
})
#: D51 (operator, Sean McIntyre, 2026-12-28 ~7:40 AM ET; suite commit 1dd8fd0; miWorkbench 071 debt D071-8):
#: probe-definition/v2's `provenance` moves from `Provenance` to `ProvenanceV2`, a subclass whose only addition is the
#: optional `derived_from.coverage` (071 FR-071.17, G-B5). The table rates a `$ref` retarget `retyped`, a breaking row;
#: this decision accepts exactly this ONE retarget under v1 (this path, from this `$ref`, to this `$ref`) and nothing
#: else: any other retarget, the same path to another definition, or a retarget to a subclass elsewhere stays breaking.
#: probe-definition/v1 is unchanged. Literal, as `RETIRED_UNDER_V1` is; `test_answers_contract_classifier.py` pins it.
RETARGETED = "retargeted (accepted under v1)"
RETARGETED_UNDER_V1 = frozenset({
    ("$defs.ProbeDefinitionV2.properties.provenance.$ref", "#/$defs/Provenance", "#/$defs/ProvenanceV2"),
})
#: The same narrowing without the declaration: breaking (train CL; it read "enum widened", miForge debt F3-2).
INTRODUCED = "constraint introduced"
CODE_SET_INTRODUCED = "code set introduced"
#: The declaration that a node's `enum`, `const` or `pattern` is the producer's code set (miServer
#: `0xcc/reviews/train_cl_2026-11-29.md` §2.1). Its value names an entry of `src/api/answers_code_sets.py`.
CODE_SET = "x-code-set"
#: The keys that narrow a value to a set (or a shape).
CONSTRAINTS = ("enum", "const", "pattern")
_DESCRIPTIVE = ("description", "title", "$comment", CODE_SET, ROLE_CODE_SET)
_RETYPING = ("type", "format")
#: Keys derived from others and not compared on their own: `coverage` (from the sections), and the two the writer sets.
_DERIVED_TOP = ("coverage", "revision", "content_sha256")
SECTIONS = ("responses", "excluded", "not_covered")


@dataclass(frozen=True)
class Change:
    path: str
    row: str

    @property
    def accepted_retirement(self) -> bool:
        """A route Q-E3 (a) retired, leaving `not_covered` (`RETIRED_UNDER_V1`)."""
        return self.row == "removed" and self.path in RETIRED_UNDER_V1

    @property
    def accepted_move(self) -> bool:
        """The one route ENH016-W-GATE-ROUTE moves from `responses` to `not_covered` (`MOVED_UNDER_V1`)."""
        return self.row == MOVED_OUT_TO_NOT_COVERED and self.path in MOVED_UNDER_V1

    @property
    def accepted_nullable(self) -> bool:
        """The one field FR-057.26-NULLABLE-TARGET-LAYER widens to nullable (`NULLABLE_WIDENED_UNDER_V1`)."""
        return self.row == NULLABLE_WIDENED and self.path in NULLABLE_WIDENED_UNDER_V1

    @property
    def accepted_retarget(self) -> bool:
        """The one `$ref` retarget D51 accepts (`RETARGETED_UNDER_V1`; the row is only ever given to that triple)."""
        return self.row == RETARGETED and self.path in {p for p, _, _ in RETARGETED_UNDER_V1}

    @property
    def breaking(self) -> bool:
        return (self.row not in ADDITIVE_ROWS and not self.accepted_retirement and not self.accepted_move
                and not self.accepted_nullable and not self.accepted_retarget)

    def __str__(self) -> str:
        return f"{self.row}: {self.path}"


#: `resolve(sid, sha256)` -> the vendored document with that `$id` whose bytes have that sha256, or None.
Resolver = Callable[[str, str], "dict[str, Any] | None"]


class _Classifier:
    def __init__(self, old: dict[str, Any], new: dict[str, Any], resolve: Resolver | None = None) -> None:
        #: Every string the old document holds: "conditional form added" needs a value it never named.
        self.old_strings: set[str] = set(_strings(old))
        self.old_defs: dict[str, Any] = old.get("$defs", {}) or {}
        self.new_defs: dict[str, Any] = new.get("$defs", {}) or {}
        #: RESPONSE-UNION-MEMBER-ADDED (049 review F1): where a `oneOf` member's `$ref` resolves.
        self.old_external: dict[str, Any] = old.get("external") or {}
        self.new_external: dict[str, Any] = new.get("external") or {}
        self.changes: list[Change] = []
        self.compared: set[tuple[str, str]] = set()
        self.resolve = resolve

    def external(self, a: dict[str, Any], b: dict[str, Any]) -> None:
        """An entry removed is breaking, a new one additive (its `$ref` site is classified where it appears), a moved
        file unlisted. The SAME `$id` and file with a new sha256 (a re-vendor) is classified by running this
        classifier on the two documents: additive passes as one `vendored schema revised (additive)` change, anything
        else is breaking. A copy that cannot be read fails closed."""
        for sid in sorted(set(a) | set(b)):
            path = f"external.{sid}"
            if sid not in b:
                self.add(path, "removed")
            elif sid not in a:
                self.add(path, "descriptive")
            elif a[sid] != b[sid]:
                if a[sid].get("file") != b[sid].get("file"):
                    self.add(f"{path}.file", UNLISTED)
                    continue
                old_doc = self.resolve(sid, a[sid]["sha256"]) if self.resolve else None
                new_doc = self.resolve(sid, b[sid]["sha256"]) if self.resolve else None
                if old_doc is None or new_doc is None:
                    self.add(f"{path}.sha256", UNLISTED)
                    continue
                inner = _Classifier(old_doc, new_doc)
                inner.schema(_without_defs(old_doc), _without_defs(new_doc), path)
                inner.sweep()
                bad = [c for c in inner.changes if c.breaking]
                if bad:
                    self.changes.extend(bad)
                else:
                    self.add(f"{path}.sha256", "vendored schema revised (additive)")

    def sweep(self) -> None:
        """Compare every definition both sides hold that nothing compared yet (miServer 044 R1-4)."""
        for name in sorted(set(self.old_defs) & set(self.new_defs)):
            if (name, name) not in self.compared:
                self.compared.add((name, name))
                self.schema(self.old_defs[name], self.new_defs[name], f"$defs.{name}")

    def add(self, path: str, row: str) -> None:
        self.changes.append(Change(path, row))

    def schema(self, old: Any, new: Any, path: str) -> None:
        if old != new and self._response_union_widened(old, new, path):
            return
        if old != new and _nullable_widening(old, new):
            self.add(path, NULLABLE_WIDENED)
            return
        if old == new:
            self._follow(new)
            return
        if not isinstance(old, dict) or not isinstance(new, dict):
            self.add(path, UNLISTED)
            return
        old_ref, new_ref = old.get("$ref"), new.get("$ref")
        if old_ref != new_ref:
            self.add(f"{path}.$ref",
                     RETARGETED if (f"{path}.$ref", old_ref, new_ref) in RETARGETED_UNDER_V1 else "retyped")
        elif isinstance(old_ref, str) and old_ref.startswith(DEFS_REF):
            name = old_ref[len(DEFS_REF):]
            if (name, name) not in self.compared:
                self.compared.add((name, name))
                if name not in self.new_defs:
                    self.add(f"$defs.{name}", "removed")
                elif name in self.old_defs:
                    self.schema(self.old_defs[name], self.new_defs[name], f"$defs.{name}")
        for key in sorted(set(old) | set(new)):
            if key == "$ref":
                continue
            a, b = old.get(key), new.get(key)
            sub = f"{path}.{key}"
            if a == b and not (key in CONSTRAINTS and (key in old) != (key in new)):
                # (A `const: null` added or dropped equals the absent key: train CL counts it.)
                self._follow(b)
                continue
            if key in _DESCRIPTIVE:
                self.add(sub, "descriptive")
            elif key in _RETYPING:
                self.add(sub, "retyped")
            elif key == "properties":
                self.properties(a or {}, b or {}, old, new, sub)
            elif key == "required":
                self.required(set(a or ()), set(b or ()), old.get("properties") or {}, new.get("properties") or {},
                              path)
            elif key in CONSTRAINTS and key not in old:
                # Train CL: a free value narrowed; additive only with the producer's declaration.
                self.add(sub, _introduced(new))
            elif key == "enum":
                # ROLE-SET-WIDENING: a declared role code set that keeps every old value and gains some is additive.
                kept = set(map(_key, a or ())) <= set(map(_key, b or ()))
                gained = set(map(_key, b or ())) - set(map(_key, a or ()))
                if key in new and gained and kept and _role_set(old) and _role_set(new):
                    self.add(sub, ROLE_SET_WIDENED)
                    continue
                values = {json.loads(v) for v in gained}
                if key in new and gained and kept and sub in VERDICT_VALUE_WIDENED_PATHS \
                        and values <= VERDICT_VALUES_ADDED_UNDER_V1:
                    self.add(sub, VERDICT_VALUE_WIDENED)
                    continue
                if key in new and gained and kept and sub in STOP_REASON_WIDENED_PATHS \
                        and values <= STOP_REASONS_ADDED_UNDER_V1:
                    self.add(sub, STOP_REASON_WIDENED)
                    continue
                # Dropped, or a value added: wider. Only values removed: narrowed, unlisted.
                widened = key not in new or set(map(_key, b or ())) - set(map(_key, a or ()))
                self.add(sub, "enum widened" if widened else UNLISTED)
            elif key == "const":
                self.add(sub, "enum widened")
            elif (key == "items" or (key == OPEN_KEY and isinstance(a, dict) and isinstance(b, dict))
                  or (key in ("if", "then", "else") and isinstance(a, dict) and isinstance(b, dict))):
                self.schema(a, b, sub)
            elif key == "allOf" and isinstance(a, list) and isinstance(b, list) and len(b) > len(a):
                self.conditional_members(a, b, sub)
            elif (key == "anyOf" and isinstance(a, list) and isinstance(b, list) and len(b) > len(a)
                  and _APPROVAL_RESULT_PATH.match(path)):
                self.result_members(a, b, sub)
            elif key in ("anyOf", "oneOf", "allOf") and isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    self.schema(x, y, f"{sub}[{i}]")
            else:
                self.add(sub, UNLISTED)

    def _response_union_widened(self, old: Any, new: Any, path: str) -> bool:
        """RESPONSE-UNION-MEMBER-ADDED: True (and the row recorded) only when `new` is
        `{oneOf|anyOf: [...]}` and nothing else, at a route's answer path, holding every old member
        unchanged and at least one new member. miServer's rule, unchanged."""
        if not (
            isinstance(old, dict) and isinstance(new, dict) and _RESPONSE_ANSWER_PATH.match(path)
        ):
            return False
        keys = [k for k in ("oneOf", "anyOf") if k in new]
        if len(keys) != 1 or set(new) != {keys[0]} or not isinstance(new[keys[0]], list):
            return False
        key = keys[0]
        if set(old) == {key} and isinstance(old[key], list):
            old_members = old[key]
        elif "oneOf" in old or "anyOf" in old:
            return False
        else:
            old_members = [old]
        new_keys = [_key(m) for m in new[key]]
        if len(set(new_keys)) != len(new_keys):
            return False  # F1: a value matching two equal members fails `oneOf`
        if any(_key(m) not in new_keys for m in old_members):
            return False
        if len(new[key]) <= len(old_members):
            return False
        old_keys = {_key(m) for m in old_members}
        added = [m for m in new[key] if _key(m) not in old_keys]
        if key == "oneOf" and not self._versions_disjoint(old_members, added):
            return False  # F1: `oneOf` rejects a value two members accept
        for i, member in enumerate(new[key]):
            if _key(member) not in old_keys:
                self.add(f"{path}.{key}[{i}]", RESPONSE_UNION_MEMBER_ADDED)
            self._follow(member)
        return True

    def _versions_disjoint(self, old_members: list[Any], added: list[Any]) -> bool:
        """F1 (miServer 049 review): under `oneOf` every added member must be a bare `$ref`,
        disjoint from every old member and from every other added member, so no value can match two
        members. Two members are disjoint when every pair of their branches has a discriminator
        key both declare (`schema_version` or `kind` const) whose consts differ. A branch that
        cannot be read, or a pair sharing no discriminator key, fails closed."""
        if not all(isinstance(m, dict) and set(m) == {"$ref"} for m in added):
            return False
        old_b = [self._branches(m, old=True) for m in old_members]
        new_b = [self._branches(m, old=False) for m in added]
        if any(b is None for b in old_b + new_b):
            return False
        for i, mine in enumerate(new_b):
            others = old_b + new_b[i + 1 :]
            if not all(_disjoint(mine, other) for other in others):
                return False
        return True

    def _branches(self, member: Any, old: bool) -> list[dict[str, Any]] | None:
        """The discriminator consts of each branch `member` names: a branch that is itself a
        `oneOf`/`anyOf` contributes each of its branches. References are followed through local
        `$defs` and at most one `external` document (read through the resolver)."""
        defs: Any = self.old_defs if old else self.new_defs
        external: Any = self.old_external if old else self.new_external
        return self._walk_branches(member, defs, external, 0)

    def _walk_branches(self, node: Any, defs: Any, external: Any, depth: int) -> list[dict[str, Any]] | None:
        """miServer 8be04fad's `_branches`, unchanged in effect."""
        if depth > 16 or not isinstance(node, dict):
            return None
        ref = node.get("$ref")
        if isinstance(ref, str):
            if ref.startswith("#/$defs/"):
                target = defs.get(ref[len("#/$defs/") :]) if isinstance(defs, dict) else None
                if target is None:
                    return None
                return self._walk_branches(target, defs, external, depth + 1)
            # Only a bare-path external `$ref` is resolved.
            row = None if "#" in ref or not isinstance(external, dict) else external.get(ref)
            if not (isinstance(row, dict) and self.resolve and isinstance(row.get("sha256"), str)):
                return None
            doc = self.resolve(ref, row["sha256"])
            if not isinstance(doc, dict):
                return None
            top = {k: v for k, v in doc.items() if k != "$defs"}
            return self._walk_branches(top, doc.get("$defs") or {}, {}, depth + 1)
        for key in ("oneOf", "anyOf"):
            if isinstance(node.get(key), list) and node[key]:
                out: list[dict[str, Any]] = []
                for sub in node[key]:
                    got = self._walk_branches(sub, defs, external, depth + 1)
                    if got is None:
                        return None
                    out.extend(got)
                return out
        props = node.get("properties")
        marks: dict[str, Any] = {}
        for name in DISCRIMINATORS:
            spec = props.get(name) if isinstance(props, dict) else None
            if isinstance(spec, dict) and "const" in spec:
                marks[name] = spec["const"]
        return [marks]

    def conditional_members(self, a: list[Any], b: list[Any], path: str) -> None:
        """ENH014-CLASSIFIER-GATING row 2: an `allOf` that GAINS members. Each old member must be found in the new list by
        its `if` (then compared as usual), and each added member must be a condition on one discriminator value the old
        document never named (`{"if": {"properties": {P: {"const": V}}, "required": [P]}, "then": ...}`): it constrains
        only objects that could not have existed before. Anything else is unlisted (breaking). miServer's rule, unchanged."""
        old_by_if = {_key(m.get("if")) if isinstance(m, dict) else _key(m): m for m in a}
        seen: set[str] = set()
        for i, member in enumerate(b):
            ident = _key(member.get("if")) if isinstance(member, dict) else _key(member)
            if ident in old_by_if and ident not in seen:
                seen.add(ident)
                self.schema(old_by_if[ident], member, f"{path}[{i}]")
                continue
            value = _discriminator(member)
            if value is None or value in self.old_strings:
                self.add(f"{path}[{i}]", UNLISTED)
            else:
                self.add(f"{path}[{i}]", CONDITIONAL_FORM_ADDED)
                self._follow(member)
        if len(seen) != len(old_by_if) or len(old_by_if) != len(a):
            self.add(path, UNLISTED)

    def result_members(self, a: list[Any], b: list[Any], path: str) -> None:
        """ENH016-APPROVAL-RESULT-UNION (D62): every old member must still be in the new union (found by its text; a
        definition it references that changed is still classified by the sweep); each new member is "approval result
        member added". An old member missing is unlisted (breaking). miServer's rule, unchanged."""
        new_keys = [_key(m) for m in b]
        for i, member in enumerate(a):
            if _key(member) not in new_keys:
                self.add(f"{path}[{i}]", UNLISTED)
        old_keys = {_key(m) for m in a}
        for i, member in enumerate(b):
            if _key(member) not in old_keys:
                self.add(f"{path}[{i}]", APPROVAL_RESULT_MEMBER_ADDED)
                self._follow(member)

    def _follow(self, node: Any) -> None:
        """Compare, once each, the definitions `node` references: equal text can reference changed content."""
        for name in sorted(set(_refs(node))):
            if (name, name) in self.compared:
                continue
            self.compared.add((name, name))
            if name not in self.new_defs:
                self.add(f"$defs.{name}", "removed")
            elif name in self.old_defs:
                self.schema(self.old_defs[name], self.new_defs[name], f"$defs.{name}")

    def properties(self, a: dict[str, Any], b: dict[str, Any], old: dict[str, Any], new: dict[str, Any],
                   path: str) -> None:
        new_required = set(new.get("required") or ())
        for name in sorted(set(a) | set(b)):
            sub = f"{path}.{name}"
            if name not in b:
                self.add(sub, "removed")
            elif name not in a:
                self.add(sub, "new always-sent field" if name in new_required else "new optional field")
                if old.get(OPEN_KEY) is not False:
                    # Gap 1 (train CL): in an open object the key could already be sent with any value, so each set
                    # the new field's schema imposes is a narrowing.
                    self.narrowed(b[name], sub, set())
                self._follow(b[name])
            else:
                self.schema(a[name], b[name], sub)

    def narrowed(self, node: Any, path: str, seen: set[str]) -> None:
        """Rate every `enum`, `const` and `pattern` in a new field's schema (train CL, gap 1), following references
        into definitions the old document lacks. A definition the old document holds was published already; an `if`
        is a condition and constrains nothing."""
        if isinstance(node, list):
            for i, item in enumerate(node):
                self.narrowed(item, f"{path}[{i}]", seen)
            return
        if not isinstance(node, dict):
            return
        for key in CONSTRAINTS:
            if key in node:
                self.add(f"{path}.{key}", _introduced(node))
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(DEFS_REF):
            name = ref[len(DEFS_REF):]
            if name not in self.old_defs and name in self.new_defs and name not in seen:
                seen.add(name)
                self.narrowed(self.new_defs[name], f"$defs.{name}", seen)
        for key, sub in sorted(node.items()):
            if key in _NOT_NARROWING:
                continue
            if key == "properties" and isinstance(sub, dict):
                for prop, schema in sorted(sub.items()):
                    self.narrowed(schema, f"{path}.properties.{prop}", seen)
            elif isinstance(sub, (dict, list)):
                self.narrowed(sub, f"{path}.{key}", seen)

    def required(self, a: set[str], b: set[str], old_props: dict[str, Any], new_props: dict[str, Any],
                 path: str) -> None:
        for name in sorted(b - a):
            if name in old_props:
                self.add(f"{path}.required.{name}", "made required")
        for name in sorted(a - b):
            if name in new_props:
                self.add(f"{path}.required.{name}", "sometimes absent")

    def routes(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        old_s = {s: old.get(s, {}) or {} for s in SECTIONS}
        new_s = {s: new.get(s, {}) or {} for s in SECTIONS}
        keys = sorted(set().union(*old_s.values(), *new_s.values()))
        for key in keys:
            was = next((s for s in SECTIONS if key in old_s[s]), None)
            now = next((s for s in SECTIONS if key in new_s[s]), None)
            if was is None:
                self.add(f"{now}.{key}", "new route")
            elif now is None:
                self.add(f"{was}.{key}", "removed")
            elif was != now:
                if was == "not_covered":
                    self.add(f"{now}.{key}", "newly covered")
                    if now == "responses":
                        # Train CL (the operator's answer of 2026-11-29 to its question 3): the route's
                        # answers were already sent, undescribed, so each set its schema imposes is a
                        # narrowing, rated as gap 1 rates a new field's.
                        for status, schema in sorted((new_s[now][key] or {}).items()):
                            if status[:1].isdigit():
                                self.narrowed(schema, f"{now}.{key}.{status}", set())
                        self._follow(new_s[now][key])
                elif was == "responses":
                    self.add(f"{now}.{key}", f"moved out of responses (to {now})")
                elif was == "excluded" and now == "responses" and _gate_arrival(old_s[was][key], new_s[now][key]):
                    # ENH014-D10-ROW3: the only JSON the route now answers is the gate's pending 202, and every
                    # answer it sent before is still sent in the same form, so a consumer that read it loses nothing.
                    self.add(f"{now}.{key}", NEWLY_COVERED_WITH_GATE)
                    self._follow(new_s[now][key])
                else:
                    self.add(f"{now}.{key}", f"moved between {was} and {now}")
            elif now == "responses":
                self.statuses(old_s[now][key], new_s[now][key], f"responses.{key}")
            elif old_s[now][key] != new_s[now][key]:
                a, b = old_s[now][key], new_s[now][key]
                only_reason = {k: v for k, v in a.items() if k != "reason"} == {k: v for k, v in b.items()
                                                                                  if k != "reason"}
                self.add(f"{now}.{key}", "descriptive" if only_reason else UNLISTED)

    def statuses(self, a: dict[str, Any], b: dict[str, Any], path: str) -> None:
        for status in sorted(set(a) | set(b)):
            sub = f"{path}.{status}"
            if not status[:1].isdigit():
                if a.get(status) == b.get(status):
                    continue
                if (status == APPROVAL_MARKER and status not in a and isinstance(b.get(status), str)
                        and "202" in b and "202" not in a):
                    # ENH014-CLASSIFIER-GATING row 1: the route became gated, and its pending 202 is new in the same
                    # change (rated "new status code" on its own). Its 2xx answers only grew.
                    self.add(sub, NEWLY_GATED)
                elif (status == WHEN_MARKER and status not in a and isinstance(b.get(status), str)
                      and isinstance(b.get(APPROVAL_MARKER), str)):
                    self.add(sub, APPROVAL_CONDITION_PUBLISHED)
                elif status == APPROVAL_MARKER and _marker_moved(
                    a, b, self.old_defs, self.new_defs, self.old_strings
                ):
                    self.add(sub, MARKER_MOVED_TO_NEW_ACTION)
                else:
                    self.add(sub, UNLISTED)
                continue
            if status not in b:
                self.add(sub, "removed")
            elif status not in a:
                self.add(sub, "new status code")
                self._follow(b[status])
            else:
                self.schema(a[status], b[status], sub)

    def top(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        self.routes(old, new)
        for key in sorted(set(old) | set(new)):
            if key in (*SECTIONS, "$defs") or key in _DERIVED_TOP:
                continue
            a, b = old.get(key), new.get(key)
            if a == b:
                if key == "errors":
                    self._follow(b)
                continue
            if key in _DESCRIPTIVE:
                self.add(key, "descriptive")
            elif key == "external" and isinstance(a, dict) and isinstance(b, dict):
                self.external(a, b)
            elif key == "errors" and isinstance(a, dict) and isinstance(b, dict):
                for name in sorted(set(a) | set(b)):
                    if name not in b:
                        self.add(f"errors.{name}", "removed")
                    elif name not in a:
                        self.add(f"errors.{name}", UNLISTED)
                    else:
                        self.schema(a[name], b[name], f"errors.{name}")
            else:
                self.add(key, UNLISTED)
        self.sweep()
        for name in sorted(set(self.new_defs) - set(self.old_defs)):
            self.add(f"$defs.{name}", "descriptive")
        for name in sorted(set(self.old_defs) - set(self.new_defs)):
            if not any(c.path == f"$defs.{name}" for c in self.changes):
                self.add(f"$defs.{name}", "removed")


def _gate_arrival(was: Any, now: Any) -> bool:
    """ENH014-D10-ROW3: does an `excluded` row's move into `responses` arrive with its gate, and only with it?

    `now` must carry the `x-approval-action` marker (a string) and a JSON `202`, and no other JSON status: a typed body
    for an answer the route already sent is a retyping, not a gate. Every status `was` listed must still be answered in
    its old form: no body (in `x-no-body`) or the same media type (in `x-variants`)."""
    if not isinstance(was, dict) or not isinstance(now, dict):
        return False
    if not isinstance(now.get(APPROVAL_MARKER), str):
        return False
    if {k for k in now if k[:1].isdigit()} != {"202"}:  # the pending 202 present, and the only typed answer
        return False
    statuses = was.get("statuses")
    if not isinstance(statuses, dict) or not statuses:
        # ENH-014 train review F2: an `excluded` row always lists what it answered; one that lists nothing cannot show
        # its old answers survive, so the move is not proven additive (the loop below would pass it vacuously).
        return False
    no_body = set(now.get("x-no-body") or ())
    variants = set((now.get("x-variants") or {}).keys())
    for status, media in statuses.items():
        if media is None and status not in no_body:
            return False
        if media is not None and media not in variants:
            return False
    return True


#: Keys `narrowed` does not descend into: the reference (followed), a condition (`if`, `not`), example data, and keys
#: that hold no schema.
_NOT_NARROWING = ("$ref", "if", "not", "default", "examples", *CONSTRAINTS, *_DESCRIPTIVE)


def _nullable_widening(old: Any, new: Any) -> bool:
    """FR-057.26-NULLABLE-TARGET-LAYER: `old` is `{type: T, ...}` (T one scalar type name, never null) and `new` is
    the same schema with `type` replaced by `anyOf: [{type: T}, {type: null}]` and its default null or absent; every
    other key equal. Whether the change is ACCEPTED is decided by its path (`Change.accepted_nullable`)."""
    if not (isinstance(old, dict) and isinstance(new, dict)):
        return False
    kind = old.get("type")
    if not isinstance(kind, str) or kind == "null" or "anyOf" in old or "type" in new:
        return False
    if new.get("anyOf") != [{"type": kind}, {"type": "null"}] or new.get("default") is not None:
        return False
    rest = ("type", "anyOf", "default")
    return {k: v for k, v in old.items() if k not in rest} == {k: v for k, v in new.items() if k not in rest}


def _introduced(node: dict[str, Any]) -> str:
    """The row for a constraint `node` newly carries: additive only when it declares it the producer's code set."""
    declared = node.get(CODE_SET)
    return CODE_SET_INTRODUCED if isinstance(declared, str) and declared else INTRODUCED


def _role_set(node: dict[str, Any]) -> bool:
    """ROLE-SET-WIDENING: ``node`` is a producer-declared role code set (both markers, the code set named)."""
    declared = node.get(CODE_SET)
    return isinstance(declared, str) and bool(declared) and node.get(ROLE_CODE_SET) is True


def code_set_problems(doc: Any, registry: dict[str, dict[str, Any]]) -> list[str]:
    """What is unproven about `doc`'s `x-code-set` declarations against `registry` (train CL): name -> the one
    constraint the producer's code proves, `{"enum": [...]}`, `{"const": v}` or `{"pattern": p}`. Empty when every
    declaration names an entry and carries exactly its constraint (an `enum` compared as a set), and every entry is
    named. The writer refuses a body with problems; the evidence test runs this on the committed file with the
    registry read from its authorities live."""
    out: list[str] = []
    named: set[str] = set()

    def visit(node: Any, path: str) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                visit(item, f"{path}[{i}]")
            return
        if not isinstance(node, dict):
            return
        if ROLE_CODE_SET in node and (CODE_SET not in node or node[ROLE_CODE_SET] is not True):
            out.append(f"{path}: {ROLE_CODE_SET} is valid only as true beside {CODE_SET}")
        if CODE_SET in node:
            name = node[CODE_SET]
            held = [k for k in CONSTRAINTS if k in node]
            if not isinstance(name, str) or not name:
                out.append(f"{path}: {CODE_SET} {name!r} is not a registry name")
            elif name not in registry:
                out.append(f"{path}: {CODE_SET} {name!r} names no registry entry (answers_code_sets)")
            elif len(held) != 1:
                named.add(name)
                out.append(f"{path}: {CODE_SET} {name!r} needs exactly one of {', '.join(CONSTRAINTS)}, has {held}")
            else:
                named.add(name)
                key = held[0]
                proven = registry[name]
                if (node.get(ROLE_CODE_SET) is True) != (proven.get(ROLE_CODE_SET) is True):
                    # ROLE-SET-WIDENING: the role marker is the registry's, never typed in by hand.
                    out.append(f"{path}: {ROLE_CODE_SET} differs from registry entry {name!r}")
                if set(proven) - {ROLE_CODE_SET} != {key}:
                    out.append(f"{path}: carries {key}, its registry entry {name!r} proves {sorted(proven)}")
                elif key == "enum":
                    if not isinstance(node["enum"], list) or set(map(_key, node["enum"])) != set(
                            map(_key, proven["enum"])):
                        out.append(f"{path}.enum: {node['enum']!r} is not the code's set {sorted(proven['enum'])!r} "
                                   f"({name})")
                elif node[key] != proven[key]:
                    out.append(f"{path}.{key}: {node[key]!r} is not the code's {proven[key]!r} ({name})")
        for key, sub in sorted(node.items()):
            visit(sub, f"{path}.{key}" if path else key)

    visit(doc, "")
    for name in sorted(set(registry) - named):
        out.append(f"registry entry {name!r} is declared by no node of the document")
    return out


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _discriminator(member: Any) -> str | None:
    """`V` when `member` is `{"if": {"properties": {P: {"const": V}}, "required": [P]}, "then": {...}}` with a string
    `V`; else None."""
    if not isinstance(member, dict) or set(member) != {"if", "then"}:
        return None
    cond = member["if"]
    if not isinstance(cond, dict) or set(cond) != {"properties", "required"}:
        return None
    props, req = cond["properties"], cond["required"]
    if not isinstance(props, dict) or len(props) != 1 or req != list(props):
        return None
    (only,) = props.values()
    if not isinstance(only, dict) or set(only) != {"const"} or not isinstance(only["const"], str):
        return None
    only_const: str = only["const"]
    return only_const


def _without_defs(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k != "$defs"}


def git_resolver(root: Any, files: dict[str, str]) -> Resolver:
    """A `Resolver` over a git checkout: `files` maps each `$id` to its path under `root`; the bytes are looked for in
    the working tree, then in every commit that touched the file, by sha256 (the `git` command only)."""
    import subprocess
    from pathlib import Path

    def resolve(sid: str, sha: str) -> "dict[str, Any] | None":
        rel = files.get(sid)
        if rel is None:
            return None
        here = Path(root) / rel
        if here.is_file() and hashlib.sha256(here.read_bytes()).hexdigest() == sha:
            found: dict[str, Any] = json.loads(here.read_bytes())
            return found
        try:
            revs = subprocess.run(["git", "rev-list", "--all", "--", rel], cwd=root, capture_output=True, text=True,
                                  check=True, timeout=60).stdout.split()
        except (OSError, subprocess.SubprocessError):
            revs = []
        for rev in revs:
            shown = subprocess.run(["git", "show", f"{rev}:{rel}"], cwd=root, capture_output=True, timeout=60)
            if shown.returncode == 0 and hashlib.sha256(shown.stdout).hexdigest() == sha:
                shown_doc: dict[str, Any] = json.loads(shown.stdout)
                return shown_doc
        return None

    return resolve


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def _action_results(defs: dict[str, Any]) -> dict[str, dict[str, set[str]]]:
    """Per definition, per approval action: the members (by text) of the stored-result union of that action's
    conditional form (`allOf[i] = {"if": <action const>, "then": {"properties": {"result": {"anyOf": [...]}}}}`)."""
    out: dict[str, dict[str, set[str]]] = {}
    for name, node in defs.items():
        members = node.get("allOf") if isinstance(node, dict) else None
        if not isinstance(members, list):
            continue
        for member in members:
            action = _discriminator(member)
            if action is None:
                continue
            result = ((member["then"] or {}).get("properties") or {}).get("result")
            union = result.get("anyOf") if isinstance(result, dict) else None
            if isinstance(union, list):
                out.setdefault(name, {})[action] = {_key(m) for m in union}
    return out


def _route_history_members(entry: dict[str, Any], defs: dict[str, Any]) -> set[str]:
    """The history-form references (`#/$defs/<N>__history`, by text) of every definition N the route's answers reach."""
    reached: set[str] = set()
    pending = [n for status, ans in entry.items() if status[:1].isdigit() for n in _refs(ans)]
    while pending:
        name = pending.pop()
        if name in reached or name not in defs:
            continue
        reached.add(name)
        pending.extend(_refs(defs[name]))
    return {_key({"$ref": f"{DEFS_REF}{n}{HISTORY_SUFFIX}"}) for n in reached}


def _marker_moved(
    a: dict[str, Any], b: dict[str, Any], old_defs: dict[str, Any], new_defs: dict[str, Any], old_strings: set[str]
) -> bool:
    """APPROVAL-MARKER-MOVED-TO-NEW-ACTION (see `ADDITIVE_ROWS`): the route's marker moved from X to a NEW action Y
    that takes over every result member X's form held for this route, while X keeps them."""
    x, y = a.get(APPROVAL_MARKER), b.get(APPROVAL_MARKER)
    if not isinstance(x, str) or not isinstance(y, str) or x == y or y in old_strings:
        return False
    route = _route_history_members(a, old_defs)
    new_forms = _action_results(new_defs)
    found = False
    for name, forms in _action_results(old_defs).items():
        held = route & forms.get(x, set())
        if not held:
            continue
        now = new_forms.get(name, {})
        if not held <= now.get(x, set()) or not held <= now.get(y, set()):
            return False
        found = True
    return found




#: RESPONSE-UNION-MEMBER-ADDED (049 review F1): the consts that tell two `oneOf` branches apart.
DISCRIMINATORS = ("schema_version", "kind")


def _disjoint(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    """Every pair of branches across `a` and `b` declares a discriminator key both carry, with
    different consts."""
    return all(any(k in y and x[k] != y[k] for k in x) for x in a for y in b)

def classify(old: dict[str, Any], new: dict[str, Any], resolve: Resolver | None = None) -> list[Change]:
    """Every difference between two contract documents, each mapped onto a row of FR-046.13's table. A difference no
    row names is `unlisted change`, which is breaking (fails closed). A rename is a removal plus an addition."""
    run = _Classifier(old, new, resolve)
    run.top(old, new)
    return run.changes


def breaking(changes: list[Change]) -> list[Change]:
    return [c for c in changes if c.breaking]
