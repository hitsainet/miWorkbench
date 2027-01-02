"""Generator of the steering contracts published in push 057-A (FTDD 4.2): `cluster-definition-v2.json`,
`circuit-definition-v2.json`, `steering-definition-v1.json` (JSON Schemas from `src/schemas/steering_documents.py`)
and `steering-document-cases.json`. Owner miWorkbench; consumer miServer 049 (053, 054 later).

Regenerate: `cd backend && MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_steering_document_cases.py`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from src.schemas.steering_documents import (
    STEERING_DEFINITION_KIND,
    CircuitDefinitionV2,
    ClusterDefinitionV2,
    SteeringDefinitionV1,
)
from src.services.steering_scope import (
    BOUND_SOURCE,
    EFFECTIVE_BOUND,
    SENSING_EPSILON,
    SENSING_FLOOR,
    SENSING_SOURCE,
    SIGN_RULE,
)

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "schemas"
BASE_ID = "https://hitsai.net/schemas/"
CASES_FILE = "steering-document-cases.json"
KIND_PREFIX = "mi" + "studio."
CLUSTER_KIND, CIRCUIT_KIND = KIND_PREFIX + "cluster-definition", KIND_PREFIX + "circuit-definition"
TOLERANCE = {"atol": 1e-5, "rtol": 1e-5}

SCHEMA_FILES = {
    "cluster-definition-v2.json": (ClusterDefinitionV2, "miWorkbench Cluster Definition v2",
                                   CLUSTER_KIND + " version 2: v1's fields plus the steering block and computed_with; "
                                   "a member's sign must equal the sign of its strength; the dial is refused outside "
                                   "intensity_range, not clamped; |strength| x intensity_range[1] <= 300."),
    "circuit-definition-v2.json": (CircuitDefinitionV2, "miWorkbench Circuit Definition v2",
                                   CIRCUIT_KIND + " version 2: v1's fields plus the steering block, computed_with "
                                   "and the faithfulness method fields; same sign, dial and range rules."),
    "steering-definition-v1.json": (SteeringDefinitionV1, "miWorkbench Steering Definition v1",
                                    STEERING_DEFINITION_KIND + " version 1: an envelope with exactly two top-level "
                                    "keys, schema {kind, schema_version} and definition. No top-level name, kind, "
                                    "version or features. No prompts, no outputs."),
}


def schema_document(filename: str) -> dict:
    model, title, desc = SCHEMA_FILES[filename]
    s = model.model_json_schema(ref_template="#/$defs/{model}", by_alias=True)
    defs = s.pop("$defs", {})
    defs[model.__name__] = s
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": BASE_ID + filename,
        "title": title,
        "description": desc + " Generated from backend/src/schemas/steering_documents.py (057, FTDD 4.2); published "
                              "in push 057-A with no writer (setting steering_v2_export_enabled off until 057-D).",
        "$ref": "#/$defs/" + model.__name__,
        "$defs": dict(sorted(defs.items())),
    }


STEERING = {"scope": "all", "strength_unit": "raw_decoder_absolute", "sign_rule": SIGN_RULE,
            "effective_bound": EFFECTIVE_BOUND, "bound_source": dict(BOUND_SOURCE),
            "activation_basis": "sae_training_normalised"}
SAE = {"mi" + "studio_sae_id": "sae_example", "layer": 6, "hook_type": "residual", "n_features": 16384,
       "d_model": 2304}
MODEL = {"hf_id": "google/gemma-2-2b"}


def _members(pairs):
    return [{"feature_idx": 100 + i, "strength": s, "sign": g} for i, (s, g) in enumerate(pairs)]


def cluster_v1(pairs, intensity_range=None):
    doc = {"kind": CLUSTER_KIND, "schema_version": "1", "name": "example cluster", "model": dict(MODEL),
           "sae": dict(SAE), "members": _members(pairs)}
    if intensity_range is not None:
        doc["budget"] = {"intensity": 1.0, "intensity_range": list(intensity_range)}
    return doc


def cluster_v2(pairs, intensity_range=None, **steering):
    doc = cluster_v1(pairs, intensity_range)
    doc["schema_version"] = "2"
    doc["steering"] = dict(STEERING, **steering)
    doc["computed_with"] = ["057.steering_sign", "057.steering_range"]
    return doc


def circuit_v2():
    return {
        "kind": CIRCUIT_KIND, "schema_version": "2", "name": "example circuit", "model": dict(MODEL),
        "saes": [dict(SAE, layer=6), dict(SAE, layer=8, **{"mi" + "studio_sae_id": "sae_example_l8"})],
        "members": [{"layer": 6, "member_kind": "feature_ref", "feature": _members([(40.0, 1)])[0]},
                    {"layer": 8, "member_kind": "feature_ref", "feature": _members([(-25.0, -1)])[0]}],
        "edges": [],
        "budget": {"intensity": 1.0, "intensity_range": [0.0, 2.0]},
        "faithfulness": {"necessity": 0.42, "sufficiency": 0.61, "method": "faithfulness/2", "complement": "full",
                         "ablation": {"baseline": "zero"},
                         "necessity_members": [{"layer": 6, "feature_idx": 100, "necessity": 0.3}]},
        "steering": dict(STEERING),
        "computed_with": ["057.faithfulness", "057.steering_sign"],
    }


def circuit_v1():
    doc = circuit_v2()
    doc["schema_version"] = "1"
    for k in ("steering", "computed_with"):
        doc.pop(k)
    doc["faithfulness"] = {"necessity": 0.42, "sufficiency": 0.61}
    return doc


def steering_definition():
    return {
        "schema": {"kind": STEERING_DEFINITION_KIND, "schema_version": "1"},
        "definition": {
            "name": "example steering", "model": dict(MODEL), "sae": dict(SAE),
            "features": [{"layer": 6, "feature_idx": 100, "strength": 60.0, "sign": 1},
                         {"layer": 6, "feature_idx": 101, "strength": -20.0, "sign": -1}],
            "steering": dict(STEERING, scope="generated"),
            "controls": ["random_direction_same_norm", "reversed_direction"],
            "relative_push": {"h_norm_mean": 48.5, "n_positions": 96, "scope": "generated", "layer": 6},
            "computed_with": ["057.steering_sign", "057.steering_range"],
        },
    }


def _ok(eff=None):
    out = {"outcome": "accepted"}
    if eff is not None:
        out["effective_strengths"] = eff
    return out


def _refused(mw, ms):
    return {"miworkbench": {"outcome": "refused", "code": mw}, "miserver": {"outcome": "refused", "code": ms}}


SIGN = ("steering_sign_conflict", "STEERING_SIGN_CONFLICT")
RANGE = ("steering_strength_out_of_range", "STEERING_STRENGTH_OUT_OF_RANGE")
SCOPE = ("steering_scope_not_supported", "STEERING_SCOPE_NOT_SUPPORTED")
UNIT = ("steering_unit_not_supported", "STEERING_UNIT_UNSUPPORTED")


def build_cases() -> dict:
    cases = []

    def add(cid, group, doc, expect, **extra):
        c = {"id": cid, "group": group}
        c.update(extra)
        c["document" if "document" not in extra else "input"] = doc
        c["expect"] = expect
        cases.append(c)

    for s, g, eff in ((50.0, 1, 50.0), (50.0, -1, -50.0), (-50.0, 1, -50.0), (-50.0, -1, -50.0)):
        add(f"sign_v1_{int(s)}_{g}", "sign", cluster_v1([(s, g)]), _ok([eff]), version="1",
            label="v1_directional")
    add("sign_v2_50_1", "sign", cluster_v2([(50.0, 1)]), _ok([50.0]), version="2")
    add("sign_v2_-50_-1", "sign", cluster_v2([(-50.0, -1)]), _ok([-50.0]), version="2")
    add("sign_v2_50_-1", "sign", cluster_v2([(50.0, -1)]), _refused(*SIGN), version="2")
    add("sign_v2_-50_1", "sign", cluster_v2([(-50.0, 1)]), _refused(*SIGN), version="2")

    add("range_151_at_0_2", "range", cluster_v2([(151.0, 1)], [0.0, 2.0]), _refused(*RANGE), version="2")
    add("range_150_at_0_2", "range", cluster_v2([(150.0, 1)], [0.0, 2.0]), _ok([150.0]), version="2",
        note="exactly 300 passes")
    add("range_300_no_range", "range", cluster_v2([(300.0, 1)]), _ok([300.0]), version="2")
    add("range_-301_no_range", "range", cluster_v2([(-301.0, -1)]), _refused(*RANGE), version="2")
    add("range_two_members_unchanged", "range", cluster_v2([(300.0, 1), (100.0, 1)], [0.0, 1.0]),
        _ok([300.0, 100.0]), version="2", note="no clamp, so no turned direction")

    add("scope_all", "scope", cluster_v2([(10.0, 1)]), _ok([10.0]), version="2")
    add("scope_generated", "scope", cluster_v2([(10.0, 1)], scope="generated"),
        {"miworkbench": _ok([10.0]), "miserver": {"outcome": "refused", "code": SCOPE[1]}}, version="2",
        note="miServer 049 does not serve the generated scope (049 FPRD Q3)")
    add("scope_image_token", "scope", cluster_v2([(10.0, 1)], scope="image_token"), _refused(*SCOPE), version="2",
        note="reserved for 065")
    add("scope_unknown", "scope", cluster_v2([(10.0, 1)], scope="sideways"), _refused(*SCOPE), version="2")

    add("unit_raw_decoder_absolute", "unit", cluster_v2([(10.0, 1)]), _ok([10.0]), version="2")
    add("unit_residual_norm_relative", "unit", cluster_v2([(10.0, 1)], strength_unit="residual_norm_relative"),
        _refused(*UNIT), version="2", note="reserved for 065")
    add("unit_unknown", "unit", cluster_v2([(10.0, 1)], strength_unit="furlongs"), _refused(*UNIT), version="2")

    old = {"outcome": "refused", "reader": "miserver@9077b6d2"}
    add("old_reader_cluster_v1", "old_reader", cluster_v2([(50.0, 1), (-20.0, -1)], [0.0, 2.0]), _ok([50.0, -20.0]),
        version="2", old_reader=dict(old, model="ClusterDefinitionV1"))
    add("old_reader_circuit_v1", "old_reader", circuit_v2(), _ok([40.0, -25.0]), version="2",
        old_reader=dict(old, model="CircuitDefinitionV1"))
    add("old_reader_profile", "old_reader", steering_definition(), _ok([60.0, -20.0]), version="1",
        old_reader=dict(old, model="ProfileImportRequest"),
        note="the envelope has no top-level name, so the flat profile import refuses it instead of importing an "
             "empty profile (coordinator D4; CROSS_CHAIN_LOG X58)")
    add("v1_circuit_reads_directionally", "sign", circuit_v1(), _ok([40.0, -25.0]), version="1",
        label="v1_directional")

    for cid, mx, expect in (
        ("sensing_max_1", 1.0, _ok() | {"theta": 0.1}),
        ("sensing_max_0_05", 0.05, _ok() | {"theta": 0.01}),
        ("sensing_max_missing", None, {"miworkbench": {"outcome": "refused", "code": "sensing_threshold_missing"},
                                       "miserver": {"outcome": "refused", "code": "SENSING_THRESHOLD_MISSING",
                                                    "circuit_edge_report": "no_activation_threshold"}}),
        ("sensing_max_0", 0.0, {"miworkbench": {"outcome": "refused", "code": "sensing_threshold_missing"},
                                "miserver": {"outcome": "refused", "code": "SENSING_THRESHOLD_MISSING",
                                             "circuit_edge_report": "no_activation_threshold"}}),
    ):
        c = {"id": cid, "group": "sensing",
             "input": {"max_activation": mx, "epsilon": SENSING_EPSILON, "floor": SENSING_FLOOR}, "expect": expect}
        cases.append(c)

    return {
        "version": 1,
        "about": ("Steering document cases (miWorkbench 057, FTDD 4.2). Owner miWorkbench; consumer miServer 049, "
                  "which vendors this file byte for byte. Each case: {id, group, version?, document | input, "
                  "expect}. expect is one outcome both apps share, or {miworkbench, miserver} where they differ; "
                  "an outcome is {outcome: accepted | refused, code?, effective_strengths?, theta?} with each app's "
                  "own code. old_reader cases also carry old_reader: the document must raise in miServer's readers "
                  "at 9077b6d2. Numbers compare with this file's tolerance. Generated by "
                  "backend/tests/support/make_steering_contracts.py."),
        "sign_rule": ("v2 (" + SIGN_RULE + "): the strength carries its own sign; a member's sign must equal the "
                      "sign of its strength (0 counts as +1), else refused. v1 (directional): sign -1 steers with "
                      "-|strength|, sign 1 with the strength as stored."),
        "range_rule": ("refused when any member's |strength| x intensity_range[1] (1.0 when absent) exceeds "
                       "effective_bound (300); exactly 300 passes; nothing is clamped"),
        "sensing": {"epsilon": SENSING_EPSILON, "floor": SENSING_FLOOR, "missing_max_activation": "refuse",
                    "rule": "theta = max(floor, epsilon * max_activation)", "source": dict(SENSING_SOURCE),
                    "owner": "miServer 049 (miServer F-11); this file carries the shared values"},
        "tolerance": dict(TOLERANCE),
        "groups": ["sign", "range", "scope", "unit", "old_reader", "sensing"],
        "cases": cases,
    }


def render(doc: dict) -> str:
    return json.dumps(doc, indent=2) + "\n"


def all_files() -> dict:
    out = {name: render(schema_document(name)) for name in SCHEMA_FILES}
    out[CASES_FILE] = render(build_cases())
    return out


__all__ = ["all_files", "build_cases", "schema_document", "circuit_v1", "cluster_v1", "copy"]
