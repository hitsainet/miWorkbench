"""070 FR-070.15 (FTASKS 2.4): both barrier case files are what `scripts/generate_barrier_cases.py` builds.

Consumers vendor them byte for byte (miServer 055: barrier-probe-cases.json; miServer 056: barrier-steer-cases.json;
miForge 034: barrier-probe-cases.json). Stale? `cd backend && python -m scripts.generate_barrier_cases`, read the diff.

The comparison is the generator's own (`gen.stale`, `gen.differences`): structure, keys, strings, booleans and integers
exactly, numbers within the cross-CPU tolerance (PR #19 CI, 2026-12-28: the CI runner's torch kernels changed 47 to 76
float64 values of barrier-steer-cases.json in the last digits, at most 3.4e-14 relative, and an exact byte compare
called it stale). The published text must also be the generator's layout of itself, so a hand edit of its form shows.

Control (PR #19 CI fold-in, recorded in 0xcc/reviews/070_implementation_controls_2026-12-28.md): `CASE_KAPPA = 20.0`
→ `20.00001` in the generator → `test_published_file_is_the_generators_output[barrier-steer-cases.json]` red.
"""
from __future__ import annotations

import json
import math

import pytest
import torch

from scripts import generate_barrier_cases as gen


@pytest.mark.parametrize("path", list(gen.GENERATORS), ids=lambda p: p.name)
def test_published_file_is_the_generators_output(path):
    with torch.no_grad():
        document = gen.GENERATORS[path]()
    found = gen.stale(path, document)
    assert found == [], f"{path.name} is stale: run python -m scripts.generate_barrier_cases\n" + "\n".join(found[:20])


@pytest.mark.parametrize("path", list(gen.GENERATORS), ids=lambda p: p.name)
def test_published_text_is_the_generators_layout(path):
    text = path.read_text()
    assert gen.render(json.loads(text)) == text


def test_kinds():
    assert json.loads(gen.PROBE_CASES.read_text())["kind"] == "mi.barrier-probe-cases/1"
    steer = json.loads(gen.STEER_CASES.read_text())
    assert steer["kind"] == "mi.barrier-steer-cases/1"
    assert steer["rule"] == "mi.barrier-steer/1"


def test_check_mode_reports_a_stale_file(tmp_path, monkeypatch):
    stale = tmp_path / "barrier-probe-cases.json"
    stale.write_text("{}\n")
    monkeypatch.setattr(gen, "GENERATORS", {stale: gen.probe_cases})
    assert gen.main(["--check"]) == 1
    assert stale.read_text() == "{}\n"


# ── the comparison: float noise passes, everything else is a difference ──────────────────────────────────────────

DOC = {"kind": "k", "cases": [{"x": 0.1, "n": 3, "s": "a", "b": True, "z": None, "v": [1.5, -2.0, float("nan")]}]}


def _with(path, value):
    doc = json.loads(json.dumps(DOC))
    target = doc
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return doc


def test_float_noise_at_the_measured_size_is_no_difference():
    same = json.loads(json.dumps(DOC))
    assert gen.differences(same, _with(["cases", 0, "x"], 0.1 * (1 + 3.4e-14))) == []
    assert gen.differences(same, _with(["cases", 0, "v", 1], -2.0 - 6.3e-13)) == []
    assert gen.differences(same, same) == []  # NaN equals NaN


@pytest.mark.parametrize("path,value", [
    (["cases", 0, "x"], 0.1 * (1 + 1e-6)),   # a real numeric change
    (["cases", 0, "n"], 4),                  # an integer
    (["cases", 0, "n"], 3.0),                # an integer become a float
    (["cases", 0, "s"], "b"),                # a string
    (["cases", 0, "b"], False),              # a boolean
    (["cases", 0, "b"], 1),                  # a boolean become an integer
    (["cases", 0, "z"], 0.0),                # a null
    (["cases", 0, "v"], [1.5, -2.0]),        # a length
    (["cases", 0, "v", 2], 0.0),             # NaN against a number
    (["kind"], "k2"),
])
def test_anything_but_float_noise_is_a_difference(path, value):
    found = gen.differences(json.loads(json.dumps(DOC)), _with(path, value))
    assert len(found) == 1 and found[0].startswith("/" + "/".join(map(str, path))), found


def test_a_key_added_or_reordered_is_a_difference():
    added = _with(["cases", 0, "extra"], 1)
    assert gen.differences(json.loads(json.dumps(DOC)), added) != []
    reordered = {"cases": DOC["cases"], "kind": DOC["kind"]}
    assert gen.differences(json.loads(json.dumps(DOC)), json.loads(json.dumps(reordered))) != []


def test_the_comparison_reaches_every_number_of_the_real_files():
    """Not vacuous on the published files: a float, moved by 1e-6 relative, is found (every 50th of those at least
    1e-4 in size, where the relative tolerance governs; nearer zero the absolute one does, as the module text says)."""
    for path in gen.GENERATORS:
        published = json.loads(path.read_text())
        floats = []

        def walk(node, where):
            if isinstance(node, float) and math.isfinite(node) and abs(node) >= 1e-4:
                floats.append(where)
            elif isinstance(node, dict):
                for key, value in node.items():
                    walk(value, where + [key])
            elif isinstance(node, list):
                for i, value in enumerate(node):
                    walk(value, where + [i])

        walk(published, [])
        assert len(floats) > 100, (path.name, len(floats))
        for where in floats[::50]:
            moved = json.loads(path.read_text())
            target = moved
            for key in where[:-1]:
                target = target[key]
            target[where[-1]] *= 1 + 1e-6
            assert len(gen.differences(published, moved)) == 1, (path.name, where)
