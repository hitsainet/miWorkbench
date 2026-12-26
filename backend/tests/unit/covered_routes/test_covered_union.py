"""The per-router HTTP-case modules, together, cover every covered route (046 FTASKS 9.3; FR-046.17 as amended).

Each `test_<router>_answers.py` beside this file states its `ROUTER` and its `CASES`. Their union must EQUAL the
committed contract's covered set (`responses` and `excluded`), each router must have exactly one module, and no two
modules may share a key. A router with no module is named.

Control M34 (record): one router's module deleted → this test red, naming the router.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

from tests.support import covered_route_cases as crc

HERE = Path(__file__).resolve().parent


def _modules() -> dict[str, set[str]]:
    """module file name → (its ROUTER, the keys of its CASES), each module loaded from its file."""
    out = {}
    for path in sorted(HERE.glob("test_*_answers.py")):
        spec = importlib.util.spec_from_file_location(f"_covered_union_{path.stem}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        out[path.name] = (module.ROUTER, {c.key for c in module.CASES})
    return out


def test_every_router_has_one_module_and_their_union_is_the_covered_set():
    modules = _modules()
    by_router: dict[str, list[str]] = {}
    for name, (router, _keys) in modules.items():
        by_router.setdefault(router, []).append(name)
    assert not [r for r, names in by_router.items() if len(names) > 1], by_router
    for name, (router, _keys) in modules.items():
        assert name == f"test_{Path(router).stem}_answers.py", (name, router)

    routers = crc.routers()
    missing = sorted(set(routers) - set(by_router))
    assert not missing, f"routers with covered routes and no HTTP-case module: {missing}"
    assert not sorted(set(by_router) - set(routers)), "a module for a router with no covered route"

    union: set[str] = set()
    for name, (_router, keys) in sorted(modules.items()):
        assert not (union & keys), f"{name} repeats keys of another module: {sorted(union & keys)}"
        union |= keys
    # Both sides come from the authority: the contract file's covered set, and the walker's (the live tools' routes
    # plus the sibling routes), which does not read the file (review round 1, finding 5).
    for label, covered in (("contract", set(crc.covered_keys())), ("walker", set(crc.walker_covered_keys()))):
        assert union == covered, (f"{label}: covered keys no module runs: {sorted(covered - union)}; "
                                  f"keys outside the covered set: {sorted(union - covered)}")
    # ... plus the four PW3b routers (extraction, prompt and training templates; settings; integration, train W-ENH014)
    # the 29 routers of FPRD §6 plus main.py (FTASKS 9.2), plus neuronpedia.py (ENH-014 PW3a), plus wsp_experiments.py
    # (ENH-014 PW3a's WSP slice, train W-ENH014c)
    # ENH-016 train 2: plus jlens_records.py (054). ENH-018 057-B: plus training_advice.py. 057-C: plus math_fixes.py.
    # 056: plus jlens_wsp.py and jlens_wsp_import.py (their tools' routes entered the covered set).
    # 2026-12-21 GPU-start preflight: plus gpu_starts.py.
    assert len(modules) == 42


#: The empty-list ratchet's recorded size (review round 1, finding 8): it may only shrink. Lower these as rows are
#: seeded; raising them is red.
# ENH-014 PW3a: +4 keys, +5 paths, routes newly covered whose world rows leave a list empty (recorded in its
# build record); the ratchet still only shrinks from here.
# ENH-014 PW3b (integration, train W-ENH014): +2 keys, +2 paths, two successful imports whose answer lists the items
# that failed or warned (`errors`, `results[].warnings`), empty on a clean import.
# ENH-014 PW3a's WSP slice (train W-ENH014c): +2 keys, +3 paths. A start answers a NEW experiment (no verdict, so no
# held-out use lines; no program re-runs yet), and an evaluation answers one that had no verdict (no use lines): each
# list is empty by what the route does, and the reads of the same model fill both (`heldout_uses[]`, `reruns[]`).
# ENH-016 050 (review of push 050-1): +8 keys, +9 paths. The world lens now carries a recorded identity and a bound
# GO gate, so the governed J-lens routes reach their 2xx: a clean GO gate has no warnings (`gate.warnings`, seven
# routes and the listing's `[].gate.warnings`), and the world's band report holds no measured profiles (`profiles`).
# ENH-016 train 2 (B5, 051-B, 052, 053, 054, 055): +17 keys, +30 paths. The branches' new J-lens routes, covered for
# the first time on the train (their own heads recorded some entries without raising these totals). Each list is
# empty because the world holds none of that record yet (a demo's runs, a watchlist's calibrations, a clean gate's
# warnings, a fresh comparison's concepts); seeding them is recorded train-2 debt.
# debt2 item 4: -4 keys, -5 paths. Seeded: a steering comparison with a concept (the list and the detail), a decoder
# annotation (the proposals), a stored handoff, a measured corpus band, a stored overlap check (whose reports now show
# `reports[].sets[].sample_row_ids`, empty on a clean check, in place of `reports`). Still empty by what the routes do
# (as of the review): clean gates' warnings, a NEW demo's runs (POST), an overlap check's sample_row_ids on a clean check.
# debt2 review: -1 key, -2 paths. A swap demo's runs and a watchlist's calibrations are stored rows (the GPU task fills
# their figures later, the record exists without it), so the world seeds one of each.
# train 3: +1 key / +2 paths, `GET .../document-v2` (the world lens answers the same v1 document as `.../document`).
# train 3: +1 key / +1 path, `POST .../documents/validate-v2` (the world's v2 recipe has no per-layer applicability,
# as its v1 sibling `POST .../documents/validate` records).
# 053 D-053-A: +1 key / +1 path, `POST /jlens/fit` (`groups` lists an automatic grouped fit's groups; the covered
# case plans one pass, so it is empty there; the grouped answer is pinned by test_jlens_fit_groups.py).
# debt B item 6 (2026-12-15): -1 key, -5 paths. The world's watchlist calibrated once, stored as the calibrate task
# stores it (a version carrying the set's judge-independence warning): the list's and detail's `latest.warnings`, and a
# new version's copied `latest.warnings` and its watchlist's `calibrations`; a new watchlist with a control set. Still empty by what the routes do: a clean
# GO gate's warnings, a NEW demo's runs, a clean overlap check's sample_row_ids, the first (hand-typed) version's
# warnings beside the calibrated one, a new watchlist's warnings.
# 057-A CI fix: +1 path, `settings.steering_v2_export_enabled.processes` on GET /environment. A read-only row has no
# processes by what the route does (every SHOWN_READ_ONLY row records the same path); 057-D makes it runtime-writable.
# 057-C: +1 path, `settings.wsp_relative_tolerance_enabled.processes` on GET /environment, the same read-only row shape
# (057 FR-057.46; 057-D turns it on with miForge 028 deployed, FTASKS 13.3).
# 057-C 14.4: +4 keys / +12 paths. FR-057.30's watchlist `caveats` (+1 key, `GET /jlens/watchlists`, and +5 paths on
# the list, detail, create and new-version answers): the world's concepts are single-piece, so no caveat by what the
# route does (the multi-piece caveat is pinned by test_watchlist_caveat.py). Phase 12's three math-fixes reads (+3 keys,
# +6 paths): the world stamps no artifact and every predicate kind checks, so `stamps`, `missing`, `unchecked_kinds`
# and the re-run `items` are empty by what the routes do (filled answers: test_math_fixes_routes.py). Debt: seed one
# computed-before artifact into the world so the re-run list's items are compared here too.
# Debt 7 (2026-12-19): -5 keys / -14 paths. A path inside a list of items is empty only when NO item serves it filled
# (`empty_lists`): one filled item is a served instance of the item model, which is what finding 8 asks for (a
# calibrated version's warnings beside a first hand-typed one's, a dataset's tokenizations beside an untokenized one's).
# Seeded: the overlap cases' world lens was fitted on a multihop row (`sample_row_ids` filled), and the handoff detail
# carries a profile, a watchlist template and a calibration independence warning (+1 path: that profile's own
# `gate.warnings`, empty on a clean GO gate). Still recorded, each empty by what the route does in a valid world: a
# clean gate's `warnings` (its only value is `identity_unrecorded`, which a gated or governed use refuses), a NEW swap
# demo's `runs`, a new watchlist's `warnings`, a valid handoff's `violations`, and the world band report's `profiles`.
# Debt 7 second worlds (operator, 2026-12-19): a key may have more than one world (`crc.WORLDS`), each recorded under
# `<key> @<world>`. The totals below now cap the paths NO world of a key fills (`covered_route_unfilled.json`, each with
# its reason), which is what the ratchet is about: 113 keys / 205 paths before the second worlds, 20 / 50 after.
EMPTY_LIST_KEYS, EMPTY_LIST_PATHS = 20, 50


def test_the_empty_list_ratchet_names_only_covered_json_routes_and_only_shrinks():
    """Round 2, finding 5: each recorded key is a covered JSON route, so its own operator case compares it exactly
    (a key no case observes cannot hide there), and the recorded totals never grow."""
    import json

    recorded = json.loads(crc.EMPTY_LISTS_PATH.read_text(encoding="utf-8"))
    responses = set(crc._contract()["responses"])
    keys = {entry.split(" @", 1)[0] for entry in recorded}  # `<key> @<world>`: a second world of the key
    assert not sorted(keys - responses), sorted(keys - responses)
    assert all(paths and paths == sorted(set(paths)) for paths in recorded.values()), "sorted, distinct, non-empty"
    unfilled = json.loads(crc.UNFILLED_PATH.read_text(encoding="utf-8"))
    assert len(unfilled) <= EMPTY_LIST_KEYS, len(unfilled)
    assert sum(len(p) for p in unfilled.values()) <= EMPTY_LIST_PATHS, sum(len(p) for p in unfilled.values())
