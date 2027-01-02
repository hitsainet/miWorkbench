"""Generator of `docs/schemas/jlens-handoff-cases.json` and `docs/schemas/jlens-test-vector-prompts.json`
(ENH-016 051 FR-051.4, TQ9; R1, R8, R9).

Expected numbers come from an INDEPENDENT float64 NumPy reference written from the definition's and the bases' TEXT
(the schema's `x-scoring-definitions` and `x-direction-bases`), never from `services/jlens_scoring_definitions.py`:
a case the kernel wrote for itself would agree by construction. Inputs are rounded to float32 first so every
implementation reads the same numbers. Deterministic (seeds in the case lists).

The scoring cases keep the layout miServer 047 staged against FR-051.4 (a) (`scoring_cases`, `residuals`, `lens`,
`unembedding_rows`, `window_masks`, `expected.per_position` `[position][concept]`, `expected.windows` per window,
`null` for an empty window), so its replay reads them unchanged.

Run from `backend/`: `python -m tests.support.make_jlens_handoff_cases` (writes both files);
`tests/unit/test_jlens_handoff_cases.py` holds the committed files to `render()`.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "schemas"
CASES_PATH = SCHEMAS / "jlens-handoff-cases.json"
PROMPTS_PATH = SCHEMAS / "jlens-test-vector-prompts.json"

DEFINITION_ID = "jlens.concept_minus_mean_control_logit/1"
GOLDEN_RELATIVE_TOLERANCE = 1e-5
GOLDEN_ABSOLUTE_FLOOR = 1e-5
D_MODEL = 8

PROMPTS = [
    "The library opens at nine in the morning on weekdays.",
    "A light rain fell over the hills during the afternoon.",
    "She painted the fence a pale shade of green.",
    "The train to the coast leaves from the second platform.",
    "Fresh bread was cooling on the kitchen counter.",
    "The river runs past the old mill and under the bridge.",
    "He wrote a short letter to his cousin about the garden.",
    "The meeting moved to the larger room after lunch.",
]

#: (name, seed, aggregation, layers, positions, prompt_boundary, concept piece ids, control piece ids)
SCORING = [
    ("two_layers_mean_multi_piece", 11, "mean", [3, 7], 6, 4, [[17, 4], [9], [23]], [[2], [30]]),
    ("two_layers_max_multi_piece", 12, "max", [3, 7], 6, 4, [[17, 4], [9], [23]], [[2], [30]]),
    ("one_layer_max_four_concepts", 13, "max", [5], 5, 2, [[1], [6], [11, 12, 13], [28]], [[3], [19], [25]]),
    ("no_response_positions_mean", 14, "mean", [0, 1], 4, 4, [[7], [8]], [[14], [21]]),
]

#: (name, seed, basis, layers, token piece ids)
DIRECTIONS = [
    ("unembedding_single_piece", 21, "unembedding_row_mean_unit", [2, 5], [7]),
    ("unembedding_multi_piece", 22, "unembedding_row_mean_unit", [4], [3, 11, 19]),
    ("pullback_two_layers_multi_piece", 23, "jacobian_pullback", [2, 5], [3, 11]),
    ("pullback_one_layer", 24, "jacobian_pullback", [6], [9]),
]


def _f32(a: np.ndarray) -> np.ndarray:
    return np.asarray(a, dtype=np.float32).astype(np.float64)


def vector(values: np.ndarray) -> dict[str, Any]:
    raw = np.asarray(values, dtype="<f4").tobytes()
    return {"dtype": "float32", "byteorder": "little", "shape": [int(np.asarray(values).size)],
            "data_b64": base64.b64encode(raw).decode("ascii"), "sha256": hashlib.sha256(raw).hexdigest()}


def _scoring_reference(residuals, lens, rows, concepts, controls, aggregation, masks):
    """From the definition's text: J_L h, raw logit of each token's FIRST piece, concept minus the mean control logit,
    mean over layers; then the aggregation over each window's positions (None for an empty window)."""
    per_layer = []
    for layer in residuals:
        y = residuals[layer] @ lens[layer].T
        c = np.stack([y @ rows[ids[0]] for ids in concepts], axis=1)
        k = np.stack([y @ rows[ids[0]] for ids in controls], axis=1).mean(1)
        per_layer.append(c - k[:, None])
    per_position = np.mean(np.stack(per_layer), axis=0)
    windows = {}
    for name, mask in masks.items():
        sel = per_position[np.asarray(mask, dtype=bool)]
        windows[name] = None if sel.shape[0] == 0 else (sel.mean(0) if aggregation == "mean" else sel.max(0))
    return per_position, windows


def scoring_cases() -> list[dict[str, Any]]:
    out = []
    for name, seed, aggregation, layers, T, boundary, concepts, controls in SCORING:
        rng = np.random.default_rng(seed)
        residuals = {L: _f32(rng.normal(0, 1.0, (T, D_MODEL))) for L in layers}
        lens = {L: _f32(np.eye(D_MODEL) + rng.normal(0, 0.3, (D_MODEL, D_MODEL))) for L in layers}
        piece_ids = sorted({t for ids in concepts + controls for t in ids})
        rows = {t: _f32(rng.normal(0, 1.0, D_MODEL)) for t in piece_ids}
        masks = {"all": [True] * T, "prompt": [p < boundary for p in range(T)],
                 "response": [p >= boundary for p in range(T)]}
        per_position, windows = _scoring_reference(residuals, lens, rows, concepts, controls, aggregation, masks)
        out.append({
            "name": name, "definition_id": DEFINITION_ID, "window_aggregation": aggregation, "layers": layers,
            "d_model": D_MODEL, "positions": T, "prompt_boundary": boundary,
            "residuals": {str(L): residuals[L].tolist() for L in layers},
            "lens": {str(L): lens[L].tolist() for L in layers},
            "unembedding_rows": {str(t): rows[t].tolist() for t in piece_ids},
            "concept_token_ids": concepts, "control_token_ids": controls, "window_masks": masks,
            "expected": {"per_position": per_position.tolist(),
                         "windows": {k: (None if v is None else v.tolist()) for k, v in windows.items()}},
        })
    # 057 FTDD 4.3 (miServer M14): the definition excludes the unembedding bias. The same residuals, lens and rows
    # as the first case plus a non-zero bias vector; the expected scores are the first case's, unchanged.
    base = out[0]
    rng = np.random.default_rng(99)
    bias_case = dict(base, name="bias_nonzero",
                     unembedding_bias={t: float(_f32(rng.normal(0, 2.0, 1))[0]) for t in base["unembedding_rows"]},
                     note="unembedding_bias is excluded by the definition: a scorer that adds it fails this case")
    out.append(bias_case)
    return out


def _direction_reference(basis, rows, token_ids, lens, layers):
    m = np.mean(np.stack([rows[t] for t in token_ids]), axis=0)
    if basis == "unembedding_row_mean_unit":
        return [m / np.linalg.norm(m)]
    out = []
    for L in layers:
        v = lens[L].T @ m
        out.append(v / np.linalg.norm(v))
    return out


def direction_cases() -> list[dict[str, Any]]:
    out = []
    for name, seed, basis, layers, token_ids in DIRECTIONS:
        rng = np.random.default_rng(seed)
        rows = {t: _f32(rng.normal(0, 1.0, D_MODEL)) for t in token_ids}
        lens = {L: _f32(np.eye(D_MODEL) + rng.normal(0, 0.3, (D_MODEL, D_MODEL))) for L in layers}
        expected = _direction_reference(basis, rows, token_ids, lens, layers)
        case = {"name": name, "direction_basis": basis, "d_model": D_MODEL, "layers": layers,
                "token_ids": token_ids, "unembedding_rows": {str(t): rows[t].tolist() for t in token_ids},
                "lens": ({str(L): lens[L].tolist() for L in layers} if basis == "jacobian_pullback" else None),
                "expected": {"vectors": [vector(v) for v in expected], "values": [v.tolist() for v in expected]}}
        out.append(case)
    return out


# ---------------------------------------------------------------------------------------------------- handoffs

LOCAL = "1" * 64
SHIPPED = "2" * 64
OTHER = "9" * 64


def _gate(state: str = "go") -> dict[str, Any]:
    return {"applies": True, "slug": "example-lens", "decision": "go" if state == "go" else state, "state": state,
            "stale_reason": None, "identity_check": "match", "lens_sha256": LOCAL, "note": None, "override": None,
            "warnings": []}


def _lens_ref() -> dict[str, Any]:
    return {"slug": "example-lens", "lens_sha256": LOCAL, "shipped_lens_sha256": SHIPPED}


def _profile(basis: str = "jacobian_pullback") -> dict[str, Any]:
    rng = np.random.default_rng(31)
    vecs = [vector(rng.normal(0, 1, D_MODEL)) for _ in range(2)]
    return {
        "kind": "miworkbench.jlens-intervention-profile/v1", "profile_id": "pr_example", "lens": _lens_ref(),
        "primitive": "additive", "layers": [2, 5], "strength": 4.0, "clamp": None,
        "direction_tolerance": {"metric": "cosine", "min": 0.9999, "dtype": "float32"},
        "directions": [{"role": "direction", "token": " test", "token_ids": [7], "direction_basis": basis,
                        "positions": "all", "layers": [2, 5],
                        "vectors": vecs if basis == "jacobian_pullback" else vecs[:1]}],
        "evidence": {"record_key": "rk_example", "evidence_rung": 2, "separated_from_control": True, "n_trials": 50,
                     "measured_positions": "last-per-prompt", "excess_top1_over_control": 0.3,
                     "excess_top5_over_control": 0.4,
                     "control": {"k": 8, "seed": 0, "construction": "gaussian_unit_norm"}},
        "acknowledged_unvalidated": None, "gate": _gate(),
    }


def _watchlist() -> dict[str, Any]:
    recipe = {"model_id": "example-org/example-model", "corpus": "example", "n_prompts": 1, "seq_len": 8,
              # 057 FR-057.25/.26: the target and the five position fields are required.
              "target_layer": "final", "target_position_scope": "all_subsequent",
              "source_position_aggregation": "mean_over_valid_positions", "skip_first_positions": 16,
              "skip_last_position": True, "position_aggregation": "sum_tprime_mean_t"}
    return {
        "document": {"kind": "mistudio.jspace-watchlist/v1", "name": "example", "recipe": recipe,
                     "scoring_definition": "jlens.concept_minus_mean_control_logit/1",
                     "concepts": [{"token": " test", "threshold": 1.5}, {"token": " exam", "threshold": 0.5}],
                     "templates": []},
        "scoring": {
            "definition_id": DEFINITION_ID, "window_aggregation": "mean", "lens": _lens_ref(), "layers": [2, 5],
            "control_set": {"tokens": [" table", " river"], "token_ids": [[14], [21]],
                            "source": {"kind": "inline", "version_id": None, "manifest_sha256": None}},
            "concepts": [{"concept_index": 0, "token": " test", "token_ids": [7], "threshold": 1.5},
                         {"concept_index": 1, "token": " exam", "token_ids": [9], "threshold": 0.5}],
            "calibration": {"scope": "all", "window_aggregation": "mean", "independence_warnings": []},
            "test_vectors": {"tolerance": 0.0012, "tolerance_rule": "2x_measured_float32_vs_served_dtype_min_1e-4",
                             "tolerance_measured_difference": 0.0006, "served_dtype": "bfloat16",
                             "vectors": [{"prompt_index": 0, "prompt_token_ids": [1, 2, 3], "window": "all",
                                          "expected": [{"concept_index": 0, "per_position": [0.1, 0.2, 0.3],
                                                        "aggregated": 0.2},
                                                       {"concept_index": 1, "per_position": [0.0, 0.0, 0.3],
                                                        "aggregated": 0.1}]}]},
        },
    }


def valid_handoff() -> dict[str, Any]:
    recipe = {"model_id": "example-org/example-model", "corpus": "example", "n_prompts": 1, "seq_len": 8,
              # 057 FR-057.25/.26: the target and the five position fields are required.
              "target_layer": "final", "target_position_scope": "all_subsequent",
              "source_position_aggregation": "mean_over_valid_positions", "skip_first_positions": 16,
              "skip_last_position": True, "position_aggregation": "sum_tprime_mean_t"}
    return {
        "kind": "miworkbench.jlens-handoff/v1", "handoff_id": "ho_example", "created_at": "2026-12-10T00:00:00Z",
        "producer": {"app": "miworkbench", "commit": None},
        "lens": {"slug": "example-lens", "lens_sha256": LOCAL, "band_report_sha256": "3" * 64,
                 "artifact": {"kind": "mistudio.jlens-artifact/v1", "slug": "example-lens", "d_model": D_MODEL,
                              "n_layers": 8, "n_vocab": 32, "layers": [2, 5], "size_bytes": 1024, "recipe": recipe,
                              "validation": {}},
                 "publication": {"repo": "example-org/example-lenses", "revision": "a" * 40,
                                 "path_in_repo": "example-lens", "files": ["example-lens_jacobian_lens.pt",
                                                                           "config.yaml"],
                                 "local_lens_sha256": LOCAL, "shipped_lens_sha256": SHIPPED,
                                 "published_at": "2026-12-09T00:00:00Z", "published_by": "operator"}},
        "weights_identity": {"repo_id": "example-org/example-model", "revision": "a1" * 20, "quantization": "BF16",
                             "dtype": "bfloat16", "origin": "hub", "weights_sha256": None, "base": None,
                             "commits_since_load": 0, "unrecorded": {"weights_sha256": "hub_identified_by_revision"}},
        "identity_check": "match", "gate": _gate(), "lens_gate": "go", "override": None,
        "watchlists": [_watchlist()], "profiles": [_profile()],
    }


def _override() -> dict[str, Any]:
    return {"approval_id": "ap_1", "approved_at": "2026-12-09T00:00:00Z", "reason": "pilot", "lens_sha256": LOCAL,
            "path_class": "export_miserver", "slug": "example-lens", "requested_by": "operator",
            "decided_in": "miworkbench"}


def handoff_cases() -> list[dict[str, Any]]:
    """`rule` null: valid. Otherwise the FIRST rule id a validator must report (the document breaks only it)."""
    cases: list[dict[str, Any]] = [{"name": "valid_go", "rule": None, "document": valid_handoff()}]

    def case(name, rule, mutate):
        doc = copy.deepcopy(valid_handoff())
        mutate(doc)
        cases.append({"name": name, "rule": rule, "document": doc})

    def ungated_with_override(d):
        d["gate"] = None
        d["lens_gate"] = "ungated"
        d["override"] = _override()
    case("valid_ungated_with_override", None, ungated_with_override)

    def single_shared_unembedding(d):
        d["profiles"][0] = _profile("unembedding_row_mean_unit")
    case("valid_unembedding_one_shared_vector", None, single_shared_unembedding)

    def no_go_no_override(d):
        d["gate"].update(state="no_go", decision="no_go")
        d["lens_gate"] = "no_go"
    case("r1_no_go_without_override", "R1", no_go_no_override)

    def gate_without_decision(d):
        d["gate"]["decision"] = None
    case("r2_gate_without_decision", "R2", gate_without_decision)

    def lens_gate_not_mapped(d):
        d["lens_gate"] = "go_at_larger_scale"
    case("r2_lens_gate_not_the_gates", "R2", lens_gate_not_mapped)

    def gate_bound_elsewhere(d):
        d["gate"]["lens_sha256"] = OTHER
    case("r3_gate_bound_to_another_file", "R3", gate_bound_elsewhere)

    def publication_of_another(d):
        d["lens"]["publication"]["local_lens_sha256"] = OTHER
    case("r3_publication_of_another_file", "R3", publication_of_another)

    def override_elsewhere(d):
        ungated_with_override(d)
        d["override"]["lens_sha256"] = OTHER
    case("r4_override_bound_to_another_file", "R4", override_elsewhere)

    def profile_other_lens(d):
        d["profiles"][0]["lens"]["shipped_lens_sha256"] = OTHER
    case("r5_profile_names_other_shipped_bytes", "R5", profile_other_lens)

    def no_direction_tolerance(d):
        d["profiles"][0]["direction_tolerance"] = None
    case("r5_no_direction_tolerance", "R5", no_direction_tolerance)

    def pullback_count(d):
        d["profiles"][0]["directions"][0]["vectors"] = d["profiles"][0]["directions"][0]["vectors"][:1]
    case("r5_pullback_vector_count", "R5", pullback_count)

    def unembedding_count(d):
        p = _profile("jacobian_pullback")
        p["directions"][0]["direction_basis"] = "unembedding_row_mean_unit"
        p["layers"] = p["directions"][0]["layers"] = [2, 5, 6]
        d["profiles"][0] = p
    case("r5_unembedding_vector_count", "R5", unembedding_count)

    def bad_sha(d):
        d["profiles"][0]["directions"][0]["vectors"][0]["sha256"] = OTHER
    case("r5_vector_sha256_mismatch", "R5", bad_sha)

    def layer_uncovered(d):
        d["profiles"][0]["layers"] = [2, 5, 6]
    case("r5_layer_without_vector", "R5", layer_uncovered)

    def mixed_positions(d):
        extra = copy.deepcopy(d["profiles"][0]["directions"][0])
        extra.update(role="partner", positions="generated")
        d["profiles"][0]["directions"].append(extra)
    case("r5_mixed_positions", "R5", mixed_positions)

    def clamp_without_values(d):
        d["profiles"][0].update(primitive="clamp", strength=None, clamp=None)
    case("r5_clamp_without_clamp", "R5", clamp_without_values)

    def unknown_definition(d):
        d["watchlists"][0]["scoring"]["definition_id"] = "jlens.unknown/1"
    case("r6_unknown_definition", "R6", unknown_definition)

    def aggregation_mismatch(d):
        d["watchlists"][0]["scoring"]["window_aggregation"] = "max"
    case("r6_aggregation_differs_from_calibration", "R6", aggregation_mismatch)

    def no_scope(d):
        del d["watchlists"][0]["scoring"]["calibration"]["scope"]
    case("r6_calibration_without_scope", "R6", no_scope)

    def zero_tolerance(d):
        d["watchlists"][0]["scoring"]["test_vectors"]["tolerance"] = 0.0
    case("r6_zero_tolerance", "R6", zero_tolerance)

    def gap_in_indices(d):
        d["watchlists"][0]["scoring"]["concepts"][1]["concept_index"] = 2
        d["watchlists"][0]["scoring"]["test_vectors"]["vectors"][0]["expected"][1]["concept_index"] = 2
    case("r7_concept_indices_not_contiguous", "R7", gap_in_indices)

    return cases


def build() -> dict[str, Any]:
    return {
        "version": 1,
        "about": (
            "miWorkbench J-Lens handoff cases (ENH-016 051 FR-051.4; producer miWorkbench; miServer vendors it "
            "byte-identical). scoring_cases: golden activations replayed through the definition named, compared per "
            "position and per window with golden_comparison. direction_cases: token piece ids and unembedding rows "
            "(plus the lens matrices for jacobian_pullback) -> the direction vectors, expected.vectors in the handoff "
            "encoding and expected.values as numbers, compared elementwise with golden_comparison (the sha256 names "
            "the carried bytes, not a recomputation). handoff_cases: rule null is valid; otherwise the first rule id "
            "of x-rules a validator reports. golden_relative_tolerance is the CPU golden tolerance of these cases, "
            "not the serving test_vectors.tolerance of a handoff."),
        "golden_relative_tolerance": GOLDEN_RELATIVE_TOLERANCE,
        "golden_absolute_floor": GOLDEN_ABSOLUTE_FLOOR,
        "golden_comparison": "abs(got - expected) <= max(golden_relative_tolerance * abs(expected), "
                             "golden_absolute_floor)",
        "scoring_cases": scoring_cases(),
        "direction_cases": direction_cases(),
        "handoff_cases": handoff_cases(),
    }


def render() -> str:
    return json.dumps(build(), indent=1, ensure_ascii=False) + "\n"


def render_prompts() -> str:
    doc = {"version": 1,
           "about": ("Public test-vector prompts of miWorkbench J-Lens handoffs (051 TQ9, PD-051-17): a handoff's "
                     "test vectors name a prompt by its index here and carry its token ids. No user or dataset text."),
           "prompts": PROMPTS}
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    CASES_PATH.write_text(render(), encoding="utf-8")
    PROMPTS_PATH.write_text(render_prompts(), encoding="utf-8")
    print(f"wrote {CASES_PATH} and {PROMPTS_PATH}")
