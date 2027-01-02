"""056 FR-2 (tasks 2.1, 2.3): the J-Lens scoring kind's contract shapes and the CPU scorer's arithmetic.

Controls (0xcc/reviews/056_implementation_controls_2026-12-18.md): 5 (drop the refit baseline from the comparisons the
scorer requires) → `test_result_holds_all_comparisons` red; the request validator's control requirement removed →
`test_a_layers_request_names_every_comparison` red.
"""
from __future__ import annotations

import hashlib
import math

import pytest
import torch
from pydantic import ValidationError

from src.schemas import wsp_scoring as ws
from src.services import jlens_wsp_score as js

D, V, LAYERS = 8, 16, (1, 2)
HEX = "a" * 64


def _norm(x: torch.Tensor) -> torch.Tensor:
    return x / x.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-6)


def _rows(seed: int, n_rows: int = 3, positions: int = 5, k: int = 4):
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n_rows):
        probs = torch.softmax(torch.randn(positions, V, generator=g, dtype=torch.float64), -1)
        top = torch.topk(probs, k, dim=-1)
        rows.append(js.CapturedRow(residuals=torch.randn(positions, D, generator=g),
                                   model_topk_ids=top.indices, model_topk_probs=top.values))
    return rows


def _lens(seed: int):
    g = torch.Generator().manual_seed(seed)
    return {layer: js.LensHead(matrix=(torch.eye(D) + 0.1 * torch.randn(D, D, generator=g)).to(torch.float16))
            for layer in LAYERS}


def _heads():
    return {"parent": _lens(1), "candidate": _lens(2), "control:0": _lens(3), "control:1": _lens(4),
            "baseline:refit": _lens(5), "baseline:logit_lens": js.logit_lens(LAYERS)}


def _score(heads):
    w_u = torch.randn(V, D, generator=torch.Generator().manual_seed(9))
    rows = {layer: _rows(10 + layer) for layer in LAYERS}
    return js.score_layers(heads, LAYERS, rows, w_u, _norm, top_k=3, control_seed=7)


def _response(heads_out, n_rows=3):
    return {
        "kind": ws.JLENS_RESPONSE_KIND, "bundle_kind": "jlens_layers", "bundle_sha256": HEX,
        "heldout_ref_sha256": HEX, "layers": list(LAYERS), "scored_at": "2026-12-18T00:00:00Z",
        "call_id": "wsc_0123456789ab",
        "sets": [{"name": "eval", "view_id": "v1", "role": "eval", "row_ids_sha256": HEX,
                  "scored_row_ids_sha256": HEX, "rows": n_rows, "row_groups": [0, 0, 1], "heads": heads_out}],
    }


def _request(labels, bundle_kind="jlens_layers"):
    return {"kind": ws.JLENS_REQUEST_KIND, "bundle_kind": bundle_kind, "bundle_id": "wsb_0123456789ab",
            "bundle_sha256": HEX, "run_ref": {"miforge_run_id": "run1"},
            "heldout_ref": {"owner": "miworkbench", "sets": [
                {"name": "eval", "view_id": "v1", "role": "eval", "rows": 3, "row_ids_sha256": HEX}]},
            "heads": [{"label": lab} for lab in labels]}


def test_result_holds_all_comparisons():
    out = _score(_heads())
    assert set(out) == {"parent", "candidate", "control:0", "control:1", "baseline:refit", "baseline:logit_lens"}
    for label, result in out.items():
        assert [f["layer"] for f in result["layers"]] == list(LAYERS), label
    # The generator refuses to assemble an answer without the refit, the logit lens or a random edit (FR-2).
    for drop in ("baseline:refit", "baseline:logit_lens", "candidate"):
        heads = _heads()
        heads.pop(drop)
        with pytest.raises(ValueError, match=drop):
            _score(heads)
    heads = _heads()
    heads.pop("control:0"), heads.pop("control:1")
    with pytest.raises(ValueError, match="control"):
        _score(heads)
    # And the answer validates against the published J-Lens result shape.
    ws.JlensScoreResponse.model_validate(_response(out))


def test_no_activation_fields_in_result():
    """044's rule: numbers per row at most, never a residual, a readout vector or text. Exact key sets, and no list in
    the answer is longer than the set's row count."""
    out = _score(_heads())
    doc = ws.JlensScoreResponse.model_validate(_response(out)).model_dump(mode="json")
    head = doc["sets"][0]["heads"]["candidate"]
    assert set(head) == {"layers", "watchlist"} and head["watchlist"] is None
    fig = head["layers"][0]
    assert set(fig) == {"layer", "checks", "band", "diagnostics", "rows"}
    assert set(fig["band"]) == {"kurtosis", "autocorrelation", "autocorrelation_null", "excess_autocorrelation",
                                "effective_dimensionality", "excess_fve"}
    assert set(fig["diagnostics"]) == {"kl_to_model_mean", "top1_agreement", "topk_overlap"}
    assert set(fig["rows"]) == {"kl_to_model", "top1_agreement"}

    def walk(value, path=""):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(inner, f"{path}.{key}")
        elif isinstance(value, list):
            assert len(value) <= 3, f"{path} holds {len(value)} entries: more than the rows scored"
            for inner in value:
                walk(inner, path)
        elif isinstance(value, str):
            assert path.endswith((".detail", ".check", ".status", ".kind", ".bundle_kind", "sha256", ".scored_at",
                                  ".call_id", ".name", ".view_id", ".role")), path
    walk(doc)


def test_the_logit_lens_has_no_dictionary_figures_and_parent_is_reproducible():
    out = _score(_heads())
    logit = out["baseline:logit_lens"]["layers"][0]
    assert logit["band"]["effective_dimensionality"] is None and logit["band"]["excess_fve"] is None
    assert {c["status"] for c in logit["checks"]} == {"not_run"}
    parent = out["parent"]["layers"][0]
    assert {c["check"]: c["status"] for c in parent["checks"]} == {"structural": "pass", "envelope": "pass"}
    assert parent["band"]["effective_dimensionality"] is not None
    assert out == _score(_heads())  # seeded: the same call answers the same figures


def test_a_non_finite_candidate_fails_its_structural_check():
    heads = _heads()
    bad = heads["candidate"][1].matrix.clone()
    bad[0, 0] = float("inf")
    heads["candidate"][1] = js.LensHead(matrix=bad)
    fig = _score(heads)["candidate"]["layers"][0]
    assert {c["check"]: c["status"] for c in fig["checks"]}["structural"] == "fail"


def test_kl_over_topk_plus_tail_by_hand():
    ids = torch.tensor([[0, 1]])
    p = torch.tensor([[0.5, 0.3]], dtype=torch.float64)
    logits = torch.log(torch.tensor([[0.4, 0.3, 0.3]], dtype=torch.float64))
    # The tail bucket counts: the model leaves 0.2 outside its top-k, the readout 0.3.
    expected = 0.5 * math.log(0.5 / 0.4) + 0.3 * math.log(0.3 / 0.3) + 0.2 * math.log(0.2 / 0.3)
    assert float(js.kl_topk_tail(ids, p, logits)[0]) == pytest.approx(expected, abs=1e-12)


def test_a_layers_request_names_every_comparison():
    ok = ws.JlensScoreRequest.model_validate(_request(
        ["parent", "candidate", "control:0", "baseline:refit", "baseline:logit_lens"]))
    assert ok.top_k == 5
    for labels in (["parent", "candidate", "baseline:refit", "baseline:logit_lens"],
                   ["candidate", "control:0", "baseline:logit_lens"],
                   ["candidate", "control:0", "baseline:refit"]):
        with pytest.raises(ValidationError, match="names every comparison"):
            ws.JlensScoreRequest.model_validate(_request(labels))
    # A watchlist is compared against two of the probe baselines, never the lens ones.
    ws.JlensScoreRequest.model_validate(_request(["candidate", "baseline:diff_of_means"], "jlens_watchlist"))
    with pytest.raises(ValidationError, match="compared against"):
        ws.JlensScoreRequest.model_validate(_request(["candidate", "baseline:refit"], "jlens_watchlist"))
    with pytest.raises(ValidationError):
        ws.JlensScoreRequest.model_validate(_request(["candidate", "baseline:logistic_regression"]))


def test_the_control_list_fills_a_call_and_no_more():
    """D29: K >= 30 controls `control:<n>`; a call holds at most JLENS_MAX_HEADS_PER_CALL heads (miForge splits)."""
    base = ["parent", "candidate", "baseline:refit", "baseline:logit_lens"]
    fits = base + [f"control:{n}" for n in range(ws.JLENS_MAX_HEADS_PER_CALL - len(base))]
    ws.JlensScoreRequest.model_validate(_request(fits))
    with pytest.raises(ValidationError):
        ws.JlensScoreRequest.model_validate(_request(fits + ["control:999"]))


def test_the_probe_kind_is_unchanged_by_the_jlens_kind():
    """Additive: the probe request and response schemas are exactly the models they were; the J-Lens pair sits beside
    them under their own keys."""
    contract = ws.scoring_contract()
    assert contract["request"] == ws.WspScoreRequest.model_json_schema()
    assert contract["response"] == ws.WspScoreResponse.model_json_schema()
    assert contract["jlens_request"]["properties"]["kind"]["const"] == ws.JLENS_REQUEST_KIND
    assert contract["jlens_response"]["properties"]["kind"]["const"] == ws.JLENS_RESPONSE_KIND
    assert hashlib.sha256(ws.contract_text().encode()).hexdigest()  # renders


# ── jlens_watchlist judged like a probe (operator ruling 2026-12-19; miForge 025) ──────────────────────────────

_WL_ROLES = ["threshold_fit", "threshold_fit", "held_out", "held_out"]
_WL_LABELS = [0, 1, 0, 1]


def _wl_heads():
    return {"parent": {"row_concept_scores": [[0.1, 0.2], [0.9, 0.3], [0.5, 0.1], [0.2, 0.8]],
                       "thresholds": [0.4, 0.5]},
            "candidate": {"row_concept_scores": [[0.0, 0.1], [0.7, 0.9], [0.3, 0.6], [0.4, 0.2]],
                          "thresholds": [0.35, 0.55]},
            "control:0": {"row_concept_scores": [[0.2, 0.2], [0.2, 0.2], [0.2, 0.2], [0.2, 0.2]],
                          "thresholds": [None, 0.5]}}


def _wl_response(heads_out, set_role="calibration"):
    r = _response(heads_out, n_rows=4)
    r["bundle_kind"], r["layers"] = "jlens_watchlist", []
    r["sets"][0].update(role=set_role, row_groups=None)
    return r


def test_every_watchlist_head_carries_row_scores_and_the_sets_labels():
    out = js.score_watchlist(_wl_heads(), _WL_LABELS, _WL_ROLES)
    for label, head in out.items():
        wl = head["watchlist"]
        assert wl["labels"] == _WL_LABELS, label
        assert len(wl["scores"]) == 4
    # the row score is the largest per-concept score, in row order
    assert out["candidate"]["watchlist"]["scores"] == pytest.approx([0.1, 0.9, 0.6, 0.4])
    assert out["parent"]["watchlist"]["scores"] == pytest.approx([0.2, 0.9, 0.5, 0.8])
    # realised rate: held_out negatives only (row 2)
    assert out["parent"]["watchlist"]["realised_rates"] == [1.0, 0.0]
    assert out["control:0"]["watchlist"]["realised_rates"][0] is None
    ws.JlensScoreResponse.model_validate(_wl_response(out))


def test_an_unlabelled_set_carries_no_scores_or_labels():
    out = js.score_watchlist(_wl_heads(), None, _WL_ROLES)
    assert all(h["watchlist"]["scores"] is None and h["watchlist"]["labels"] is None for h in out.values())
    ws.JlensScoreResponse.model_validate(_wl_response(out, set_role="eval"))


def test_the_contract_refuses_heads_that_disagree_about_rows():
    out = js.score_watchlist(_wl_heads(), _WL_LABELS, _WL_ROLES)
    bad = {k: {"watchlist": dict(v["watchlist"])} for k, v in out.items()}
    bad["candidate"]["watchlist"]["labels"] = [1, 0, 0, 1]
    with pytest.raises(ValidationError):
        ws.JlensScoreResponse.model_validate(_wl_response(bad))
    bad = {k: {"watchlist": dict(v["watchlist"])} for k, v in out.items()}
    bad["parent"]["watchlist"]["labels"] = None
    with pytest.raises(ValidationError):
        ws.JlensScoreResponse.model_validate(_wl_response(bad))


def test_the_published_contract_names_watchlist_scores_and_labels():
    props = ws.scoring_contract()["jlens_response"]["$defs"]["JlensWatchlistFigures"]["properties"]
    assert {"scores", "labels"} <= set(props)
