"""Writer of `docs/schemas/miworkbench-jlens-handoff-v1.json` (ENH-016 051 FR-051.1; FTID 3.2; IC-1, IC-3).

Generated from `src/schemas/jlens_handoff.py`, the rule table of `services/jlens_handoff_validator.py` and the scoring
registry of `services/jlens_scoring_definitions.py`. `tests/unit/test_jlens_handoff_schema_sync.py` regenerates and
compares; `MIWORKBENCH_WRITE_CONTRACTS=1` on that test rewrites the file.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import torch

from ..schemas import jlens_handoff as h
from ..services import jlens_scoring_definitions as defs
from ..services.jlens_handoff_validator import RULES

DEFAULT_PATH = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miworkbench-jlens-handoff-v1.json"
SCHEMA_ID = "https://hitsai.net/schemas/miworkbench-jlens-handoff-v1.json"

DIRECTION_BASES_TEXT = {
    "unembedding_row_mean_unit": (
        "m = mean over the token's piece ids of W_U[id] (the served model's unembedding rows), v = m / ||m||, float32; "
        "the SAME v at every layer listed (one shared vector, or one identical vector per layer). miServer recomputes "
        "it from the served unembedding."),
    "jacobian_pullback": (
        "m as above; v_L = J_L^T m / ||J_L^T m||, float32, with J_L the lens's fitted matrix at layer L (the readout's "
        "pull-back); exactly one vector per layer, in `layers` order. miServer recomputes it from the mounted lens "
        "whose digest the profile names, and refuses JLENS_NOT_MOUNTED when that lens is not mounted."),
}

DIGESTS_TEXT = (
    "Two digests. A field named lens_sha256 is miWorkbench's LOCAL lens file digest. The bytes miServer mounts are "
    "always named shipped_lens_sha256 (lens.publication.shipped_lens_sha256; the shipped_lens_sha256 of scoring and "
    "profile lens refs); miServer verifies a mounted file against shipped_lens_sha256, never against lens_sha256. The "
    "handoff's gate is the 050 GateBlock as stamped on results: its bound digest is TOP-LEVEL gate.lens_sha256.")

VECTOR_ENCODING_TEXT = (
    "A vector is float32, little-endian, row-major, shape [d_model], base64 in data_b64; sha256 is the SHA-256 of the "
    "raw bytes. A consumer's recomputed vector must reach direction_tolerance (cosine, default 0.9999) against it.")


def canonical(obj: Any) -> str:
    """Canonical JSON for digests and byte comparisons (IC-3; `dataset_version_manifest.canonical_sha256`'s form)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def vector_from_tensor(t: torch.Tensor) -> Dict[str, Any]:
    """The handoff's encoding of a 1-D tensor (IC-4)."""
    raw = t.detach().to("cpu", torch.float32).contiguous().numpy().astype("<f4").tobytes()
    return {"dtype": "float32", "byteorder": "little", "shape": [int(t.numel())],
            "data_b64": base64.b64encode(raw).decode("ascii"), "sha256": hashlib.sha256(raw).hexdigest()}


def tensor_from_vector(v: Dict[str, Any]) -> torch.Tensor:
    """Decode a vector, refusing bytes whose SHA-256 is not the one carried."""
    import numpy as np

    raw = base64.b64decode(v["data_b64"], validate=True)
    if hashlib.sha256(raw).hexdigest() != v["sha256"]:
        raise ValueError("vector sha256 does not match its bytes")
    return torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy()).reshape(v["shape"])


def generate() -> Dict[str, Any]:
    all_defs: Dict[str, Any] = {}
    refs = []
    for kind, model in h.MODELS.items():
        schema = model.model_json_schema(ref_template="#/$defs/{model}")
        all_defs.update(schema.pop("$defs", {}))
        all_defs[model.__name__] = schema
        refs.append({"$ref": f"#/$defs/{model.__name__}"})
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "miWorkbench J-Lens handoff v1",
        "description": (
            "What miWorkbench hands miServer for a J-Lens: kinds miworkbench.jlens-handoff/v1 and "
            "miworkbench.jlens-intervention-profile/v1 (ENH-016 051). The four shipped J-space kinds are embedded "
            "unchanged from jspace-contracts-v1.json; WeightsIdentity is model-weights-identity-cases.json's. Beyond "
            "this structure a document must meet x-rules (rule ids shared with jlens-handoff-cases.json). An override "
            "record travels for display only: it authorizes nothing in miServer. x-scoring-definition-terms states, per scoring "
            "definition, the terms its text gives in words: unembedding_bias excluded and final_norm false (057 "
            "FTDD 4.3; additive beside x-scoring-definitions, whose values stay text). Generated from "
            "backend/src/schemas/jlens_handoff.py; do not edit."),
        "anyOf": refs,
        "x-rules": dict(RULES),
        "x-digests": DIGESTS_TEXT,
        "x-scoring-definitions": {d.id: d.text for d in defs.REGISTRY.values()},
        # 057 FTDD 4.3, additive beside the text map (whose values stay strings for its existing readers).
        "x-scoring-definition-terms": {d.id: d.terms() for d in defs.REGISTRY.values()},
        "x-window-aggregations": dict(defs.WINDOW_AGGREGATION_TEXT),
        "x-calibration-scopes": list(h.CALIBRATION_SCOPES),
        "x-direction-bases": dict(DIRECTION_BASES_TEXT),
        "x-vector-encoding": VECTOR_ENCODING_TEXT,
        "x-lens-gate-mapping": {**h.LENS_GATE_OF_STATE, "no gate": "ungated"},
        "$defs": dict(sorted(all_defs.items())),
    }


def render() -> str:
    return json.dumps(generate(), indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def write(path: Path = DEFAULT_PATH) -> None:
    path.write_text(render(), encoding="utf-8")
