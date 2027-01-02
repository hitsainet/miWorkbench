"""
Band-report metrics, boundary derivation, and the Phase-0 gate.

Two product rules are asserted structurally here rather than trusted:

  * bands are EARNED — no default exists anywhere, so a model whose profile
    cannot support a split gets no boundaries and the product draws nothing;
  * a NO-GO is a RESULT — it constructs, records and blocks, because a gate
    that can only say yes is not a gate.

The null controls get their own tests because each is the difference between a
finding and an arithmetic artifact: adjacent positions share context, so raw
autocorrelation is high for a model with no cross-position structure at all;
and any k directions explain some variance, so raw FVE says nothing until the
random-direction control says what k random ones explain.

MUTATION CONTROLS (each must turn this file red):
  * give derive_boundaries a default when the profile is flat -> "no bands" fails
  * return the raw autocorrelation as the finding                -> "null" fails
  * return raw FVE instead of the excess                         -> "excess" fails
  * default control_seed                                         -> "seed required" fails
  * make decide_gate accept an empty rationale                   -> "rationale" fails
  * treat GO_AT_LARGER_SCALE as blocking again (050 M1, D18)    -> "opens use" fails
  * reference agreement in a gate condition                      -> "BR-004" fails
"""

from __future__ import annotations

import ast
import inspect

import pytest
import torch

from src.ml.jlens_metrics import (
    LayerProfile,
    cross_layer_cka,
    derive_boundaries,
    effective_dimensionality,
    excess_fve,
    excess_kurtosis,
    fraction_variance_explained,
    linear_cka,
    occupancy,
    shuffled_null_autocorrelation,
    top1_autocorrelation,
)
from src.services.jlens_band_report import (
    BandReport,
    GateDecision,
    build_band_report,
    decide_gate,
)


# ------------------------------------------------------------------ metrics


def test_excess_kurtosis_is_zero_for_a_normal_sample():
    torch.manual_seed(0)
    assert excess_kurtosis(torch.randn(20000)) == pytest.approx(0.0, abs=0.15)


def test_excess_kurtosis_is_positive_for_a_sharpened_distribution():
    torch.manual_seed(1)
    heavy = torch.randn(20000) * torch.where(torch.rand(20000) < 0.05, 6.0, 0.3)
    assert excess_kurtosis(heavy) > 3.0


def test_effective_dimensionality_counts_directions_not_rank():
    """Rank reports full for almost any real matrix — the same answer for every
    model. The participation ratio distinguishes them."""
    concentrated = torch.zeros(10, 10)
    concentrated[0, 0] = 10.0
    concentrated += torch.eye(10) * 1e-3
    assert effective_dimensionality(concentrated) < 2.0

    spread = torch.eye(10)
    assert effective_dimensionality(spread) == pytest.approx(10.0, abs=0.01)


def test_linear_cka_is_one_for_a_rotation_and_lower_for_unrelated():
    torch.manual_seed(2)
    x = torch.randn(64, 8)
    q, _ = torch.linalg.qr(torch.randn(8, 8))
    assert linear_cka(x, x @ q) == pytest.approx(1.0, abs=1e-6)
    assert linear_cka(x, torch.randn(64, 8)) < 0.5


def test_cross_layer_cka_is_symmetric_with_a_unit_diagonal():
    torch.manual_seed(3)
    reps = {0: torch.randn(32, 6), 1: torch.randn(32, 6)}
    grid = cross_layer_cka(reps)
    assert grid[0][0] == pytest.approx(1.0, abs=1e-6)
    assert grid[0][1] == pytest.approx(grid[1][0], abs=1e-9)


def test_occupancy_is_bounded_by_the_budget():
    assert occupancy([4, 4, 4], k=4) == pytest.approx(1.0)
    assert occupancy([2, 2], k=4) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        occupancy([1], k=0)


# ------------------------------------------------------------- null controls


def test_autocorrelation_null_is_what_makes_the_raw_figure_meaningful():
    """A repeated token gives a high RAW autocorrelation and the null matches it.

    Without the comparison this reads as cross-position structure when it is
    the arithmetic consequence of one token repeating.
    """
    repeated = [7] * 20
    raw = top1_autocorrelation(repeated)
    null = shuffled_null_autocorrelation(repeated, seed=11)

    assert raw == pytest.approx(1.0)
    assert null == pytest.approx(1.0)

    profile = LayerProfile(layer=0, autocorrelation=raw, autocorrelation_null=null)
    assert profile.excess_autocorrelation == pytest.approx(0.0, abs=1e-9)


def test_real_position_structure_survives_the_null():
    structured = [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    raw = top1_autocorrelation(structured)
    null = shuffled_null_autocorrelation(structured, seed=12)
    assert raw - null > 0.2


def test_excess_fve_is_the_finding_not_the_raw_figure():
    """k random directions explain a surprising amount of variance.

    A report claiming "these directions explain X% of the variance" says
    nothing until it says what X random ones explain.
    """
    torch.manual_seed(4)
    d_model, k = 32, 8
    activations = torch.randn(256, d_model)

    random_dirs = torch.randn(k, d_model)
    raw = fraction_variance_explained(activations, random_dirs)
    assert raw > 0.15, "control directions explain nothing; fixture is degenerate"

    excess = excess_fve(activations, random_dirs, control_seed=5)
    assert abs(excess) < 0.1, "random directions should show ~no excess"


def test_excess_fve_is_positive_for_genuinely_aligned_directions():
    torch.manual_seed(6)
    d_model, k = 32, 4
    basis = torch.linalg.qr(torch.randn(d_model, k)).Q.T
    coeffs = torch.randn(256, k)
    activations = coeffs @ basis + torch.randn(256, d_model) * 0.05
    assert excess_fve(activations, basis, control_seed=7) > 0.5


def test_control_seed_is_required_not_defaulted():
    """The excess is the finding, so an unreconstructible control invalidates it."""
    params = inspect.signature(excess_fve).parameters
    assert params["control_seed"].default is inspect.Parameter.empty

    params = inspect.signature(build_band_report).parameters
    assert params["control_seed"].default is inspect.Parameter.empty


# --------------------------------------------------------------- boundaries


def flat_profiles(n=8):
    return [LayerProfile(layer=i, kurtosis=1.0) for i in range(n)]


def structured_profiles():
    # Rises through the middle, peaks late — the shape a band split describes.
    values = [0.1, 0.1, 0.2, 1.5, 2.0, 2.4, 3.0, 6.0, 2.0, 1.0]
    return [LayerProfile(layer=i, kurtosis=v) for i, v in enumerate(values)]


def test_a_flat_profile_yields_no_bands():
    """The honest answer, and what keeps unearned shading off the screen."""
    assert derive_boundaries(flat_profiles()) is None


def test_too_few_layers_yields_no_bands():
    assert derive_boundaries([LayerProfile(layer=i, kurtosis=float(i)) for i in range(3)]) is None


def test_a_profile_with_no_kurtosis_yields_no_bands():
    assert derive_boundaries([LayerProfile(layer=i) for i in range(8)]) is None


def test_boundaries_come_from_this_models_own_profile():
    bounds = derive_boundaries(structured_profiles())
    assert bounds is not None
    # Median of the profile is 1.75; L4 (2.0) is the first layer above it, and
    # L7 (6.0) is the peak. Computed from the fixture rather than asserted from
    # intuition — the first draft of this test guessed L3 and was wrong.
    assert bounds["workspace_start"] == 4
    assert bounds["motor_start"] == 7
    # The published figures, on a model with 10 layers, would be nonsense.
    assert bounds["workspace_start"] != 40 and bounds["motor_start"] != 90


def test_boundaries_track_the_profile_rather_than_a_constant():
    """Shift the profile and the boundaries must move with it.

    A single-shape test passes against a hardcoded pair — the "fixtures agree
    by construction" trap that let two mutations survive in the viewer.
    """
    shifted = [
        LayerProfile(layer=i, kurtosis=v)
        for i, v in enumerate([0.1, 0.1, 0.1, 0.1, 0.1, 1.5, 2.0, 3.0, 8.0, 1.0])
    ]
    a = derive_boundaries(structured_profiles())
    b = derive_boundaries(shifted)
    assert a != b
    assert b["workspace_start"] == 5 and b["motor_start"] == 8


def test_report_without_boundaries_says_bands_are_not_shown():
    report = build_band_report("m1", flat_profiles(), control_seed=3)
    assert report.has_bands is False
    assert report.boundaries is None
    assert "do not transfer" in report.derivation


def test_report_with_boundaries_states_how_they_were_derived():
    report = build_band_report("m1", structured_profiles(), control_seed=3)
    assert report.has_bands is True
    assert "this model's own" in report.derivation


#: The published boundaries. Measured on one specific model; BR-002 says they
#: must be impossible to port here BY CONSTRUCTION.
_PUBLISHED_BOUNDARIES = (38, 40, 90, 92)


def _jlens_modules():
    """Every jlens module, DISCOVERED — not a hand-list.

    MIS-E2E-090. This guard used to name two modules, `jlens_metrics` and
    `jlens_band_report`. Mutation M13 put the literals in
    `jlens_band_service.py`, a sibling it did not scan, and the suite stayed
    green. A guard whose scope is narrower than its claim is the shape this
    audit found three times (BR-002's two modules, `EXPECTED_CALLS`' 16 of 116,
    `REQUIRED_TABLES`' 17 of 36).
    """
    import importlib
    import pkgutil

    import src.ml as ml_pkg
    import src.services as svc_pkg

    found = []
    for pkg in (ml_pkg, svc_pkg):
        for info in pkgutil.iter_modules(pkg.__path__):
            if "jlens" not in info.name:
                continue
            found.append(importlib.import_module(f"{pkg.__name__}.{info.name}"))
    assert len(found) >= 6, (
        f"only {len(found)} jlens modules discovered — the scan is broken, and "
        f"a broken scan agrees with everything"
    )
    return found


def _embedded_numbers(module):
    """Numeric and string constants reachable in the COMPILED module.

    Compiling rather than reading the AST is what closes the second half of
    MIS-E2E-090. Mutation M12 wrote the same constants as `4 * 10` and
    `int("90")`: no `ast.Constant` node holds 40 or 90, so an AST scan for
    literals saw nothing. CPython folds `4 * 10` to `40` at compile time, and
    `int("90")` leaves `"90"` in `co_consts`, so both are visible here.

    PYTHON 3.13 (2026-10-21). A class body now stores its own first source line
    as a constant (`LOAD_CONST <line>; STORE_NAME __firstlineno__`), so
    `@dataclass` on line 92 of `jlens_acquire_service` read as "embeds 92" and
    the guard failed on a line number, not a band boundary. That one store is
    skipped — and only when the value is loaded nowhere else in the same body,
    so a real `92` in a class at line 92 still counts. Two scan gaps closed at
    the same time: a folded tuple (`(38, 40)` is ONE constant) is now opened,
    and 3.14's `LOAD_SMALL_INT` (small ints leave `co_consts`) is read too.
    """
    import dis

    code = compile(inspect.getsource(module), module.__name__, "exec")
    seen = []

    def add(const):
        if isinstance(const, (int, float)) and not isinstance(const, bool):
            seen.append(const)
        elif isinstance(const, str):
            try:
                seen.append(int(const))
            except ValueError:
                pass
        elif isinstance(const, (tuple, frozenset)):
            for item in const:
                add(item)
        elif hasattr(const, "co_consts"):
            walk(const)

    def walk(c):
        ins = list(dis.get_instructions(c))
        line_store = {
            a.argval
            for a, b in zip(ins, ins[1:])
            if a.opname == "LOAD_CONST" and b.opname == "STORE_NAME" and b.argval == "__firstlineno__"
        }
        loads = [i.argval for i in ins if i.opname in ("LOAD_CONST", "RETURN_CONST")]
        for value in line_store:
            # One load is the __firstlineno__ store itself; a second is real use.
            if loads.count(value) <= 1:
                line_store_only.add((id(c), value))
        for const in c.co_consts:
            if isinstance(const, int) and (id(c), const) in line_store_only:
                continue
            add(const)
        for i in ins:
            if i.opname == "LOAD_SMALL_INT":
                add(i.argval)

    line_store_only = set()

    walk(code)
    return seen


def test_no_band_constant_exists_in_any_jlens_module():
    """BR-002: porting must be impossible BY CONSTRUCTION, not by policy."""
    for module in _jlens_modules():
        for value in _embedded_numbers(module):
            assert value not in _PUBLISHED_BOUNDARIES, (
                f"{module.__name__} embeds {value}, one of the published band "
                f"boundaries. Those were measured on a different model; a "
                f"reader who sees them here will believe they transfer."
            )


def test_the_scan_sees_a_computed_constant():
    """Negative control in-test: an AST-literal scan would miss these."""
    import types

    probe = types.ModuleType("probe")
    probe_src = "def f():\n    return 4 * 10, int('90')\n"
    probe.__dict__["__source__"] = probe_src

    code = compile(probe_src, "probe", "exec")
    found = []

    def walk(c):
        for const in c.co_consts:
            if isinstance(const, (int, float)) and not isinstance(const, bool):
                found.append(const)
            elif isinstance(const, str):
                try:
                    found.append(int(const))
                except ValueError:
                    pass
            elif hasattr(const, "co_consts"):
                walk(const)

    walk(code)
    assert 40 in found, "the folder no longer catches `4 * 10`"
    assert 90 in found, "the folder no longer catches `int('90')`"


# --------------------------------------------------------------------- gate


def report_for_gate():
    return build_band_report("m1", structured_profiles(), control_seed=3)


def test_go_when_the_claim_set_replicates():
    record = decide_gate("m1", report_for_gate(), True, False, "all four claims replicate")
    assert record.decision is GateDecision.GO
    assert record.is_blocking() is False


def test_no_go_is_a_first_class_recordable_outcome():
    """A gate that can only say yes is not a gate."""
    record = decide_gate(
        "m1", report_for_gate(), False, False, "selectivity did not replicate"
    )
    assert record.decision is GateDecision.NO_GO
    assert record.is_blocking() is True
    assert record.rationale
    assert record.band_report.model_id == "m1"


def test_go_at_larger_scale_opens_use_like_go():
    """D18 (050 FR-050.1): GO-AT-LARGER-SCALE does not block. It stays its own
    value because every result made under it says so (BR-136), not because it
    blocks. Pinned test changed, not removed: it used to assert the opposite."""
    record = decide_gate(
        "m1", report_for_gate(), False, True, "band structure present, capacity limits absent"
    )
    assert record.decision is GateDecision.GO_AT_LARGER_SCALE
    assert record.is_blocking() is False


def test_a_decision_without_a_rationale_is_refused():
    with pytest.raises(ValueError, match="rationale"):
        decide_gate("m1", report_for_gate(), True, False, "   ")


def test_a_no_go_model_can_still_have_no_bands():
    """The two are independent: bands describe geometry, the gate describes claims."""
    record = decide_gate(
        "m1", build_band_report("m1", flat_profiles(), control_seed=3), False, False, "flat"
    )
    assert record.decision is GateDecision.NO_GO
    assert record.band_report.has_bands is False


def test_gate_never_scores_next_token_agreement():
    """BR-004, enforced rather than documented.

    The J-lens is deliberately worse than the logit lens on agreement through
    most of the network, so a gate rewarding it fails good models and passes
    bad ones. Agreement is DESCRIBED in the per-layer profile and appears in no
    condition here.
    """
    from src.services import jlens_band_report

    tree = ast.parse(inspect.getsource(jlens_band_report))
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)):
            label = node.id if isinstance(node, ast.Name) else node.attr
            assert "agreement" not in label.lower(), (
                f"{label!r} in the gate's executable path — agreement may be "
                "described but never scored (BR-004)"
            )

    # ...and it IS available to describe, on the profile.
    assert "next_token_agreement" in LayerProfile.__dataclass_fields__


# ── ENH-016 053 FR-9: the paper's 25-point subsample, labelled beside every layer ─────────────────────────────────


def test_subsample_indices_on_31_layers():
    from src.ml.jlens_metrics import paper_subsample

    assert paper_subsample(range(31)) == [0, 1, 3, 4, 5, 6, 8, 9, 10, 11, 13, 14, 15, 16, 18, 19, 20, 21, 23, 24, 25,
                                          26, 28, 29, 30]


def test_subsample_indices_on_32_layers():
    from src.ml.jlens_metrics import paper_subsample

    assert paper_subsample(range(32)) == [0, 1, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 25, 26,
                                          27, 28, 30, 31]


def test_at_most_25_layers_coincide():
    from src.ml.jlens_metrics import LayerProfile
    from src.services.jlens_band_report import build_band_report

    report = build_band_report("m", [LayerProfile(layer=i, kurtosis=float(i)) for i in range(25)], control_seed=1)
    assert report.layer_sets["coincide"] is True and report.layer_sets["paper_25_point"] is None
    assert report.layer_sets["every_layer"]["layers"] == list(range(25))


def test_sets_are_labelled_and_not_swapped():
    """The every-layer set holds every layer and the top-level boundaries; the paper set holds the 25 points, their
    depths 0-100, and boundaries derived from THOSE points only. Built so the two sets' boundaries differ."""
    from src.ml.jlens_metrics import LayerProfile, derive_boundaries, paper_subsample
    from src.services.jlens_band_report import build_band_report

    # A kurtosis profile whose sustained rise starts at layer 2 (a pair 2-3); 2 is dropped by the subsample on 31
    # layers, so the paper set's workspace starts later.
    values = [0.0] * 31
    for layer, v in {2: 5.0, 3: 5.0, 10: 6.0, 11: 6.0, 20: 9.0, 21: 9.0}.items():
        values[layer] = v
    profiles = [LayerProfile(layer=i, kurtosis=v) for i, v in enumerate(values)]
    report = build_band_report("m", profiles, control_seed=1)
    every, paper = report.layer_sets["every_layer"], report.layer_sets["paper_25_point"]
    assert (every["label"], paper["label"]) == ("every_layer", "paper_25_point")
    assert every["layers"] == list(range(31)) and every["boundaries"] == report.boundaries
    sub = paper_subsample(range(31))
    assert paper["layers"] == sub and len(paper["depth_pct"]) == 25
    assert paper["depth_pct"][0] == 0.0 and paper["depth_pct"][-1] == 100.0
    assert paper["boundaries"] == derive_boundaries([p for p in profiles if p.layer in set(sub)])
    assert paper["boundaries"] != every["boundaries"], "fixture does not separate the two sets"


def test_the_saved_report_carries_both_sets_and_the_prompts_provenance(tmp_path):
    import json as _json

    from src.ml.jlens_metrics import LayerProfile
    from src.services.jlens_band_report import build_band_report
    from src.services.jlens_band_service import save_band_report

    report = build_band_report("m", [LayerProfile(layer=i, kurtosis=float(i % 7)) for i in range(32)], control_seed=1)
    path = save_band_report(tmp_path, report, provenance={"prompts_source": "eval set multihop",
                                                         "disjoint_from_fit_corpus": True})
    stored = _json.loads(path.read_text())
    assert stored["layer_sets"]["paper_25_point"]["layers"] == report.layer_sets["paper_25_point"]["layers"]
    assert (stored["prompts_source"], stored["disjoint_from_fit_corpus"]) == ("eval set multihop", True)


def test_the_band_route_forwards_the_prompts_provenance():
    import ast
    import inspect

    from src.api.v1.endpoints import jlens

    tree = ast.parse(inspect.getsource(jlens.compute_band_report))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Call)
             and getattr(n.func.func, "id", None) == "gpu_delay"]
    assert len(calls) == 1
    sent = {k.arg: ast.unparse(k.value) for k in calls[0].keywords}
    # Part C gap 6: the route forwards a local `prompts_source` that starts as the request's and is replaced by the
    # sample's own name only for a dataset/version source when the caller named none.
    assert sent["prompts_source"] == "prompts_source"
    assigned = [ast.unparse(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and [ast.unparse(t) for t in n.targets] == ["prompts_source"]]
    assert assigned == ["request.prompts_source", "sampled_name"], assigned
    assert sent["disjoint_from_fit_corpus"] == "request.disjoint_from_fit_corpus"


def test_the_read_route_serves_both_labelled_sets_and_the_provenance(tmp_path, monkeypatch):
    """BR-111 ("both labelled sets visible on the page"): the stored sets must reach the read the UI and
    get_jlens_band_report use, not only the file."""
    import asyncio

    from src.api.v1.endpoints import jlens as endpoint
    from src.ml.jlens_metrics import LayerProfile
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_band_report import build_band_report
    from src.services.jlens_band_service import save_band_report
    from tests.support.jlens_gate_fixtures import make_artifact
    from tests.unit.test_jlens_gate_record import loaded_weights

    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    loaded_weights(monkeypatch)
    ref = make_artifact(tmp_path, "org/tiny")
    report = build_band_report("org/tiny", [LayerProfile(layer=i, kurtosis=float(i % 7)) for i in range(32)],
                               control_seed=1)
    save_band_report(ref.directory, report, provenance={"prompts_source": "eval set multihop",
                                                        "disjoint_from_fit_corpus": True})
    answer = asyncio.run(endpoint.band_report(ref.slug))
    assert answer.layer_sets["paper_25_point"]["layers"] == report.layer_sets["paper_25_point"]["layers"]
    assert answer.layer_sets["every_layer"]["label"] == "every_layer"
    assert (answer.prompts_source, answer.disjoint_from_fit_corpus) == ("eval set multihop", True)


def test_cross_layer_cka_matches_pairwise_linear_cka_and_reports_each_pair():
    """2026-12-13: the grid is computed once per pair with per-layer norms; it must equal the pairwise
    definition, and `on_pair` must count the off-diagonal pairs."""
    torch.manual_seed(3)
    reps = {layer: torch.randn(40, 6) * (layer + 1) for layer in range(5)}
    reps[2] = reps[1] @ torch.linalg.qr(torch.randn(6, 6))[0]
    seen = []
    grid = cross_layer_cka(reps, on_pair=lambda done, total: seen.append((done, total)))
    for i in reps:
        for j in reps:
            assert grid[i][j] == pytest.approx(linear_cka(reps[i], reps[j]), abs=1e-9), (i, j)
    assert seen == [(n, 10) for n in range(1, 11)]


def test_cross_layer_cka_does_not_recompute_norms_per_pair(monkeypatch):
    """The waste was each pair recomputing both layers' X^T X: n layers need n norm products and
    n(n-1)/2 cross products, not 3 n^2."""
    reps = {layer: torch.randn(20, 4) for layer in range(6)}
    calls = {"n": 0}
    real = torch.Tensor.__matmul__

    def counting(self, other):
        calls["n"] += 1
        return real(self, other)

    monkeypatch.setattr(torch.Tensor, "__matmul__", counting)
    cross_layer_cka(reps)
    assert calls["n"] == 6 + 15
