"""The backend's one miForge read outside MCP, `GET /api/v1/wsp/heldout-uses` (`src/services/wsp_heldout_uses.py`,
called by the bundle route), held to miForge's vendored answer contract (046 MF6, decision Q4).

The reader checks each row by hand (`_well_formed`: `owner`, `set_name`, `row_ids_sha256` strings, `heldout_uses` a
non-negative integer). Every key it requires must be a key miForge's `WspHeldoutUse` REQUIRES, with the same JSON type,
so a miForge change that drops or retypes one is red here before the bundle route refuses every build. And the fake
row its unit tests use (`tests/support/wsp_world.use_row`, answered by `FakeForgeUses`) must validate against the
entry, strictly, so the fake cannot agree with the reader by construction.

Controls (0xcc/reviews/train_w1_2026-11-28.md, part 2):
  `use_row` gains an undeclared key                → test_the_fake_row_is_miforges red
  `_well_formed` reads a key miForge does not send → test_every_key_the_reader_requires_is_one_miforge_always_sends red
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[2]
CONTRACT = BACKEND / "src" / "mcp_server" / "vendored" / "miforge-answers-v1.json"
READER = BACKEND / "src" / "services" / "wsp_heldout_uses.py"
JSON_TYPES = {"str": "string", "int": "integer"}


def _entry() -> dict:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    return contract


def _required_by_the_reader() -> dict[str, str]:
    """`{key: JSON type}` the reader's `_well_formed` checks, read from its AST: each `isinstance(row.get(K), T)`,
    where K is a literal or the variable of a comprehension over a tuple of literals."""
    tree = ast.parse(READER.read_text(encoding="utf-8"))
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_well_formed")
    loops = {gen.target.id: [e.value for e in gen.iter.elts] for node in ast.walk(fn)
             if isinstance(node, ast.GeneratorExp) for gen in node.generators
             if isinstance(gen.target, ast.Name) and isinstance(gen.iter, ast.Tuple)}
    found: dict[str, str] = {}
    for node in ast.walk(fn):
        if not (isinstance(node, ast.Call) and getattr(node.func, "id", None) == "isinstance"):
            continue
        target, kind = node.args[0], getattr(node.args[1], "id", None)
        if not (isinstance(target, ast.Call) and isinstance(target.func, ast.Attribute) and target.func.attr == "get"
                and getattr(target.func.value, "id", None) == "row" and kind in JSON_TYPES):
            continue
        arg = target.args[0]
        keys = [arg.value] if isinstance(arg, ast.Constant) else loops.get(getattr(arg, "id", None), [])
        for key in keys:
            found[key] = JSON_TYPES[kind]
    return found


def test_every_key_the_reader_requires_is_one_miforge_always_sends():
    contract = _entry()
    entry = contract["responses"]["GET /api/v1/wsp/heldout-uses"]["200"]
    answer = contract["$defs"][entry["$ref"].split("/")[-1]]
    row = contract["$defs"][answer["properties"]["heldout_uses"]["items"]["$ref"].split("/")[-1]]
    reads = _required_by_the_reader()
    assert reads == {"owner": "string", "set_name": "string", "row_ids_sha256": "string",
                     "heldout_uses": "integer"}, reads  # the scan reads the reader (a blind scan passes nothing)
    for key, kind in reads.items():
        assert key in row["required"], (key, row["required"])
        assert row["properties"][key].get("type") == kind, (key, row["properties"][key])
    assert "heldout_uses" in answer["required"]


def test_the_fake_row_is_miforges():
    import jsonschema
    from referencing import Registry, Resource
    from referencing.jsonschema import DRAFT202012

    from src.api.contract_tools import strict_form
    from tests.support.wsp_world import use_row

    contract = _entry()
    registry = Registry().with_resource(contract["$id"], Resource.from_contents(strict_form(contract),
                                                                                 default_specification=DRAFT202012))
    validator = jsonschema.Draft202012Validator(
        {"$ref": contract["$id"] + "#/responses/GET ~1api~1v1~1wsp~1heldout-uses/200"}, registry=registry)
    body = {"heldout_uses": [use_row("eval-pmd_0df63ef937a4", "a" * 64), use_row("x", "b" * 64, owner="other")]}
    errors = [e.message for e in validator.iter_errors(body)]
    assert not errors, errors
