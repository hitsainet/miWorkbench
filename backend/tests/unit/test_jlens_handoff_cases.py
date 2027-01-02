"""051 FR-051.4 (R1, R8, R9): every case of `docs/schemas/jlens-handoff-cases.json` runs, and the files are what
`tests/support/make_jlens_handoff_cases.py` generates.

Controls (0xcc/reviews/051_implementation_controls_2026-12-10.md): M5 swap the subtraction in the definition →
`test_scoring` red; M6 delete a runner loop body → its count assertion red; M18 the aggregation ignores the stated
`window_aggregation` (always mean, then always max) → `test_aggregation_follows_case` red.
"""
from __future__ import annotations

import json

import pytest
import torch

from src.services import jlens_scoring_definitions as sd
from src.services.jlens_handoff_validator import validate
from tests.support import make_jlens_handoff_cases as gen

DATA = json.loads(gen.CASES_PATH.read_text(encoding="utf-8"))


def _close(got: float, expected: float) -> bool:
    return abs(got - expected) <= max(DATA["golden_relative_tolerance"] * abs(expected), DATA["golden_absolute_floor"])


def _t(rows) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.float32)


def _score(case) -> torch.Tensor:
    return sd.score_tokens(
        case["definition_id"],
        {int(L): _t(v) for L, v in case["residuals"].items()},
        {int(L): _t(v) for L, v in case["lens"].items()},
        {int(t): _t(v) for t, v in case["unembedding_rows"].items()},
        case["concept_token_ids"], case["control_token_ids"])


def _same(a, b, path="$") -> list[str]:
    """Structural equality: text, ints, bools, keys and lengths exact; floats at rel 1e-9 (the expected values come
    from float64 BLAS, whose last digits move with the CPU, so CI's runner differs from the machine that generated
    the file; the suite rule for goldens: numbers at a tolerance, text exact)."""
    if isinstance(a, float) or isinstance(b, float):
        if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return [path]
        return [] if abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300) else [path]
    if type(a) is not type(b):
        return [path]
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return [path + " keys"]
        return [d for k in a for d in _same(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list):
        if len(a) != len(b):
            return [path + " len"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _same(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def test_the_committed_files_are_the_generated_ones():
    diffs = _same(json.loads(gen.CASES_PATH.read_text(encoding="utf-8")), json.loads(gen.render()))
    assert not diffs, ("python -m tests.support.make_jlens_handoff_cases", diffs[:10])
    assert gen.PROMPTS_PATH.read_text(encoding="utf-8") == gen.render_prompts()


def test_the_file_states_its_golden_tolerance():
    assert DATA["golden_relative_tolerance"] == 1e-5 and DATA["golden_absolute_floor"] == 1e-5


def test_scoring():
    ran, failures = 0, []
    for case in DATA["scoring_cases"]:
        per = _score(case)
        for p, row in enumerate(case["expected"]["per_position"]):
            for c, value in enumerate(row):
                if not _close(float(per[p, c]), value):
                    failures.append((case["name"], "position", p, c))
        for window, values in case["expected"]["windows"].items():
            got = sd.aggregate(per, case["window_masks"][window], case["window_aggregation"])
            if values is None:
                assert got is None, (case["name"], window)
                continue
            for c, value in enumerate(values):
                if not _close(float(got[c]), value):
                    failures.append((case["name"], window, c))
        ran += 1
    assert not failures, failures[:10]
    assert ran == len(DATA["scoring_cases"]) >= 4


def test_aggregation_follows_case():
    """Cases of both aggregations exist, and on each the maximum and the mean differ, so a hard-wired aggregation fails."""
    seen = set()
    for case in DATA["scoring_cases"]:
        per = _score(case)
        got = sd.aggregate(per, case["window_masks"]["all"], case["window_aggregation"])
        expected = case["expected"]["windows"]["all"]
        assert all(_close(float(g), e) for g, e in zip(got, expected)), case["name"]
        other = "max" if case["window_aggregation"] == "mean" else "mean"
        assert (sd.aggregate(per, case["window_masks"]["all"], other) - got).abs().max() > 1e-3, case["name"]
        seen.add(case["window_aggregation"])
    assert seen == {"mean", "max"}


def test_the_cases_cover_a_multi_piece_token_and_two_layers():
    cases = DATA["scoring_cases"]
    assert any(len(ids) > 1 for c in cases for ids in c["concept_token_ids"])
    assert any(len(c["layers"]) == 2 for c in cases)


def test_aggregate_has_no_default():
    with pytest.raises(TypeError):
        sd.aggregate(torch.zeros(2, 1), [True, True])  # type: ignore[call-arg]


def test_directions():
    ran = 0
    bases = set()
    for case in DATA["direction_cases"]:
        rows = {int(t): _t(v) for t, v in case["unembedding_rows"].items()}
        lens = {int(L): _t(v) for L, v in case["lens"].items()} if case["lens"] else None
        got = sd.direction_vectors(case["direction_basis"], rows, case["token_ids"], lens, case["layers"])
        expected = case["expected"]["values"]
        assert len(got) == len(expected) == len(case["expected"]["vectors"]), case["name"]
        if case["direction_basis"] == "jacobian_pullback":
            assert len(got) == len(case["layers"])
        for g, e, enc in zip(got, expected, case["expected"]["vectors"]):
            assert all(_close(float(a), b) for a, b in zip(g, e)), case["name"]
            from src.api.jlens_handoff_contract import tensor_from_vector
            assert torch.allclose(tensor_from_vector(enc), _t(e))
        bases.add(case["direction_basis"])
        ran += 1
    assert ran == len(DATA["direction_cases"]) >= 4
    assert bases == {"unembedding_row_mean_unit", "jacobian_pullback"}


def test_handoffs():
    ran = 0
    for case in DATA["handoff_cases"]:
        violations = validate(case["document"])
        assert (violations[0]["rule"] if violations else None) == case["rule"], (case["name"], violations)
        ran += 1
    assert ran == len(DATA["handoff_cases"])
    assert {c["rule"] for c in DATA["handoff_cases"]} == {None, "R1", "R2", "R3", "R4", "R5", "R6", "R7"}


def test_the_prompt_list():
    prompts = json.loads(gen.PROMPTS_PATH.read_text(encoding="utf-8"))
    assert prompts["version"] == 1 and len(prompts["prompts"]) == 8
    assert all(isinstance(p, str) and p for p in prompts["prompts"])


def test_bias_nonzero_scores_without_the_bias():
    """057 FTDD 4.3 (miServer M14): the bias case's expected scores are its base case's; the scorer ignores the
    unembedding bias. miServer 049 runs this case after it removes its bias rows."""
    cases = {c["name"]: c for c in DATA["scoring_cases"]}
    bias, base = cases["bias_nonzero"], DATA["scoring_cases"][0]
    assert any(abs(v) > 0.1 for v in bias["unembedding_bias"].values())
    assert bias["expected"] == base["expected"]
    per = _score(bias)
    for p, row in enumerate(bias["expected"]["per_position"]):
        assert all(_close(float(per[p, c]), v) for c, v in enumerate(row))


def test_the_definition_states_bias_and_norm_as_fields():
    d = sd.REGISTRY[sd.DEFINITION_ID]
    assert d.terms() == {"unembedding_bias": "excluded", "final_norm": False}
