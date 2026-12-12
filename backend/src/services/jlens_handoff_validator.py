"""The handoff contract's own rules, beyond JSON Schema (ENH-016 051 FR-051.3; FTID 3.3; PD-051-12).

`validate(doc)` returns every violation `{"rule", "path", "message"}` (an empty list is valid). The rule ids are the
schema's `x-rules` and the ids each invalid case in `docs/schemas/jlens-handoff-cases.json` names, so miServer's
implementation is held to the same ids. Structure first (the pydantic models, i.e. the generated schema); the rules
run on a structurally valid document only.
"""
from __future__ import annotations

import base64
import hashlib
from typing import Any, Dict, List

from pydantic import ValidationError

from ..schemas.jlens_handoff import KIND_HANDOFF, KIND_PROFILE, LENS_GATE_OF_STATE, parse
from .jlens_scoring_definitions import REGISTRY

RULES: Dict[str, str] = {
    "R1": "an open gate (state go or go_at_larger_scale, applies, identity_check match) or an override record is "
          "present",
    "R2": "a present gate has decision; lens_gate is the gate's state mapped by x-lens-gate-mapping (no gate: ungated)",
    "R3": "gate.lens_sha256 (top level of the 050 GateBlock) and lens.publication.local_lens_sha256 equal "
          "lens.lens_sha256",
    "R4": "override.lens_sha256 equals lens.lens_sha256",
    "R5": "profiles name this lens (slug, lens_sha256, shipped_lens_sha256) and carry direction_tolerance; every "
          "(token, layer) of a profile has a vector; each vector's sha256 matches its bytes (float32, little-endian, "
          "row-major) and its byte length matches its shape; a jacobian_pullback direction has len(vectors) == "
          "len(layers); an unembedding_row_mean_unit direction has 1 or len(layers) vectors; all directions of a "
          "profile share one positions value; a clamp profile carries clamp with clamp_basis and values",
    "R6": "every watchlist has a complete scoring block: a registered definition_id, window_aggregation in {mean, max} "
          "equal to calibration.window_aggregation, calibration.scope, test_vectors.tolerance > 0, and a lens ref "
          "naming this lens",
    "R7": "concepts are addressed by concept_index; indices are unique and contiguous from 0 per watchlist, and every "
          "test-vector expected entry names one of them",
}

STRUCTURE = "structure"


def _v(rule: str, path: str, message: str) -> Dict[str, str]:
    return {"rule": rule, "path": path, "message": message}


def _vector_problems(vec: Dict[str, Any]) -> List[str]:
    try:
        raw = base64.b64decode(vec["data_b64"], validate=True)
    except Exception:  # noqa: BLE001 - any decoding failure is the same violation
        return ["data_b64 is not base64"]
    out = []
    if hashlib.sha256(raw).hexdigest() != vec["sha256"]:
        out.append("sha256 does not match the bytes")
    if len(raw) != 4 * vec["shape"][0]:
        out.append(f"{len(raw)} bytes for shape {vec['shape']} float32")
    return out


def _profile_rules(p: Dict[str, Any], path: str, lens: Dict[str, Any] | None) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    if lens is not None:
        for field in ("slug", "lens_sha256"):
            if p["lens"][field] != lens[field]:
                out.append(_v("R5", f"{path}/lens/{field}", f"the profile names another lens ({field})"))
        if p["lens"]["shipped_lens_sha256"] != lens["publication"]["shipped_lens_sha256"]:
            out.append(_v("R5", f"{path}/lens/shipped_lens_sha256", "the profile names other shipped bytes"))
    if not p.get("direction_tolerance"):
        out.append(_v("R5", f"{path}/direction_tolerance", "a profile carries direction_tolerance"))
    if p["primitive"] == "clamp":
        clamp = p.get("clamp")
        if not clamp or clamp.get("clamp_basis") != "authored_value" or not clamp.get("values"):
            out.append(_v("R5", f"{path}/clamp", "a clamp profile carries clamp_basis authored_value and values"))
    positions = {d["positions"] for d in p["directions"]}
    if len(positions) > 1:
        out.append(_v("R5", f"{path}/directions", f"directions of one profile mix positions {sorted(positions)}"))
    for i, d in enumerate(p["directions"]):
        dpath = f"{path}/directions/{i}"
        n_v, n_l = len(d["vectors"]), len(d["layers"])
        if d["direction_basis"] == "jacobian_pullback" and n_v != n_l:
            out.append(_v("R5", f"{dpath}/vectors", f"jacobian_pullback needs one vector per layer ({n_v} for {n_l})"))
        if d["direction_basis"] == "unembedding_row_mean_unit" and n_v not in (1, n_l):
            out.append(_v("R5", f"{dpath}/vectors", f"unembedding_row_mean_unit needs 1 or {n_l} vectors, not {n_v}"))
        missing = sorted(set(p["layers"]) - set(d["layers"]))
        if missing:
            out.append(_v("R5", f"{dpath}/layers", f"token {i} has no vector at profile layers {missing}"))
        for j, vec in enumerate(d["vectors"]):
            for problem in _vector_problems(vec):
                out.append(_v("R5", f"{dpath}/vectors/{j}", problem))
    return out


def _watchlist_rules(w: Dict[str, Any], path: str, lens: Dict[str, Any]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    s = w["scoring"]
    spath = f"{path}/scoring"
    if s["definition_id"] not in REGISTRY:
        out.append(_v("R6", f"{spath}/definition_id", f"{s['definition_id']!r} is not a registered definition"))
    if s["window_aggregation"] != s["calibration"]["window_aggregation"]:
        out.append(_v("R6", f"{spath}/window_aggregation",
                      "window_aggregation differs from calibration.window_aggregation"))
    if not s["calibration"].get("scope"):
        out.append(_v("R6", f"{spath}/calibration/scope", "calibration.scope is required"))
    if not s["test_vectors"]["tolerance"] > 0:
        out.append(_v("R6", f"{spath}/test_vectors/tolerance", "test_vectors.tolerance must be > 0"))
    if (s["lens"]["slug"], s["lens"]["lens_sha256"], s["lens"]["shipped_lens_sha256"]) != (
            lens["slug"], lens["lens_sha256"], lens["publication"]["shipped_lens_sha256"]):
        out.append(_v("R6", f"{spath}/lens", "the scoring block names another lens"))
    indices = [c["concept_index"] for c in s["concepts"]]
    if sorted(indices) != list(range(len(indices))):
        out.append(_v("R7", f"{spath}/concepts", f"concept_index values {indices} are not unique and contiguous from 0"))
    known = set(indices)
    for i, vector in enumerate(s["test_vectors"]["vectors"]):
        for e in vector["expected"]:
            if e["concept_index"] not in known:
                out.append(_v("R7", f"{spath}/test_vectors/vectors/{i}", f"concept_index {e['concept_index']} unknown"))
    return out


def validate(doc: Dict[str, Any]) -> List[Dict[str, str]]:
    """Every violation of the schema's structure and rules R1 to R7; `[]` when the document is valid."""
    try:
        model = parse(doc)
    except (ValidationError, ValueError) as exc:
        return [_v(STRUCTURE, "", str(exc).splitlines()[0])]
    d = model.model_dump(mode="json")
    if d["kind"] == KIND_PROFILE:
        return _profile_rules(d, "", None)
    assert d["kind"] == KIND_HANDOFF
    out: List[Dict[str, str]] = []
    gate, override, lens = d["gate"], d["override"], d["lens"]
    open_gate = (gate is not None and gate["applies"] and gate.get("state") in ("go", "go_at_larger_scale")
                 and gate.get("identity_check") == "match")
    if not open_gate and override is None:
        out.append(_v("R1", "/gate", "neither an open gate nor an override record is present"))
    if gate is not None and not gate.get("decision"):
        out.append(_v("R2", "/gate/decision", "a present gate has decision"))
    expected_lens_gate = LENS_GATE_OF_STATE.get(gate.get("state"), "ungated") if gate is not None else "ungated"
    if d["lens_gate"] != expected_lens_gate:
        out.append(_v("R2", "/lens_gate", f"lens_gate {d['lens_gate']!r} is not the gate's ({expected_lens_gate!r})"))
    if gate is not None and gate.get("lens_sha256") != lens["lens_sha256"]:
        out.append(_v("R3", "/gate/lens_sha256", "the gate is bound to another lens file"))
    if lens["publication"]["local_lens_sha256"] != lens["lens_sha256"]:
        out.append(_v("R3", "/lens/publication/local_lens_sha256", "the publication is of another lens file"))
    if override is not None and override["lens_sha256"] != lens["lens_sha256"]:
        out.append(_v("R4", "/override/lens_sha256", "the override is bound to another lens file"))
    for i, p in enumerate(d["profiles"]):
        out.extend(_profile_rules(p, f"/profiles/{i}", lens))
    for i, w in enumerate(d["watchlists"]):
        out.extend(_watchlist_rules(w, f"/watchlists/{i}", lens))
    return out
