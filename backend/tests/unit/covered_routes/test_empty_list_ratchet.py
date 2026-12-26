"""The empty-list ratchet across a key's worlds (debt 7, operator decision 2026-12-19).

`covered_route_empty_lists.json` records, per CASE (`<key>` for the key's own world, `<key> @<world>` for a second
world of `covered_route_cases.WORLDS`), the lists that case's answer leaves empty; each case asserts its own entry
exactly. A path is a typed item model no served instance was compared with only when NO world of its key serves it
filled: `covered_route_unfilled.json` names those paths with the reason no valid world fills them, and must equal that
set. These checks read the committed files and the case list only (no database).
"""
from __future__ import annotations

import json

from tests.support import covered_route_cases as crc


def _operator_cases() -> dict[str, list[crc.Case]]:
    out: dict[str, list[crc.Case]] = {}
    for key in sorted(crc.covered_keys()):
        for case in crc.cases_for(key):
            if case.caller == "operator":
                out.setdefault(key, []).append(case)
    return out


def _recorded() -> dict[str, list[str]]:
    return json.loads(crc.EMPTY_LISTS_PATH.read_text(encoding="utf-8"))


def _unfilled() -> dict[str, dict[str, str]]:
    return json.loads(crc.UNFILLED_PATH.read_text(encoding="utf-8"))


def test_every_recorded_entry_names_a_live_case():
    """A recorded entry with no case (a world dropped, a key renamed) is stale: red."""
    live = {c.ratchet_key for cases in _operator_cases().values() for c in cases}
    stale = sorted(set(_recorded()) - live)
    assert not stale, f"recorded empty lists for cases that do not exist: {stale}"


def test_every_second_world_fills_what_its_first_leaves_empty():
    """A second world earns its place: its answer fills at least one list the key's own world records empty."""
    recorded = _recorded()
    for key, cases in _operator_cases().items():
        first = set(recorded.get(key, []))
        for case in cases:
            if case.world:
                mine = set(recorded.get(case.ratchet_key, []))
                assert first - mine, f"{case.id}: fills nothing its key's own world leaves empty ({sorted(first)})"


def _hidden_in(path: str, empties: set[str]) -> bool:
    """`path` is not served at all in a world whose answer leaves one of its enclosing lists empty (`a` for `a[].b`)."""
    return any(path.startswith(q + "[]") or path.startswith(q + ".") or q == "." for q in empties if q != path)


def unfilled_paths(recorded: dict[str, list[str]]) -> dict[str, set[str]]:
    """Per key, the paths NO world serves filled: empty in some world, and in every other world either empty too or
    not served at all (an enclosing list empty). A nested path no world fills is counted even where the key's first
    world never reaches it (its enclosing list empty there)."""
    out: dict[str, set[str]] = {}
    for key, cases in _operator_cases().items():
        per_world = [set(recorded.get(c.ratchet_key, [])) for c in cases]
        candidates = set().union(*per_world) if per_world else set()
        never = {p for p in candidates if all(p in e or _hidden_in(p, e) for e in per_world)}
        if never:
            out[key] = never
    return out


def test_unfilled_is_every_path_no_world_fills_and_says_why():
    want = unfilled_paths(_recorded())
    unfilled = _unfilled()
    got = {key: set(paths) for key, paths in unfilled.items()}
    assert got == want, ("covered_route_unfilled.json is not the paths no world of its key fills: "
                         f"extra {sorted((k, sorted(v - want.get(k, set()))) for k, v in got.items() if v - want.get(k, set()))}, "
                         f"missing {sorted((k, sorted(v - got.get(k, set()))) for k, v in want.items() if v - got.get(k, set()))}")
    for key, paths in unfilled.items():
        for path, why in paths.items():
            assert isinstance(why, str) and len(why) > 20, f"{key} {path}: no reason recorded"


def test_the_worlds_are_wired_into_the_cases():
    """`WORLDS` entries become cases (removing the multi-world wiring leaves none)."""
    assert crc.WORLDS, "no second worlds registered"
    for key, worlds in crc.WORLDS.items():
        names = {c.world for c in crc.cases_for(key) if c.world}
        assert names == set(worlds), (key, names, set(worlds))
