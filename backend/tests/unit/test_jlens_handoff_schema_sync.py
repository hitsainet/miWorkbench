"""051 FR-051.1: `docs/schemas/miworkbench-jlens-handoff-v1.json` is what `jlens_handoff_contract.render()` generates.

Regenerate: `MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_jlens_handoff_schema_sync.py` from `backend/`.
Control M1 (0xcc/reviews/051_implementation_controls_2026-12-10.md): add a field to a model without regenerating → red.
"""
from __future__ import annotations

import json
import os

from src.api import jlens_handoff_contract as contract
from src.schemas import jlens_handoff as h
from src.services.jlens_handoff_validator import RULES

if os.environ.get("MIWORKBENCH_WRITE_CONTRACTS") == "1":
    contract.write()


def test_the_committed_schema_is_the_generated_one():
    assert contract.DEFAULT_PATH.read_text(encoding="utf-8") == contract.render(), (
        "regenerate: MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_jlens_handoff_schema_sync.py")


def test_it_publishes_both_kinds_the_rules_and_the_vocabularies():
    doc = json.loads(contract.DEFAULT_PATH.read_text(encoding="utf-8"))
    assert doc["$id"] == "https://hitsai.net/schemas/miworkbench-jlens-handoff-v1.json"
    assert {r["$ref"] for r in doc["anyOf"]} == {"#/$defs/JLensHandoff", "#/$defs/InterventionProfile"}
    assert doc["$defs"]["JLensHandoff"]["properties"]["kind"]["const"] == "miworkbench.jlens-handoff/v1"
    assert doc["$defs"]["InterventionProfile"]["properties"]["kind"]["const"] == \
        "miworkbench.jlens-intervention-profile/v1"
    assert sorted(doc["x-rules"]) == [f"R{i}" for i in range(1, 8)] and doc["x-rules"] == RULES
    assert list(doc["x-scoring-definitions"]) == ["jlens.concept_minus_mean_control_logit/1"]
    assert sorted(doc["x-window-aggregations"]) == ["max", "mean"]
    assert sorted(doc["x-direction-bases"]) == ["jacobian_pullback", "unembedding_row_mean_unit"]
    assert doc["x-calibration-scopes"] == ["all", "prompt", "response", "last_user"]
    assert doc["x-lens-gate-mapping"]["none"] == doc["x-lens-gate-mapping"]["stale"] == "ungated"
    direction = doc["$defs"]["Direction"]["properties"]
    assert direction["direction_basis"]["enum"] == list(h.DIRECTION_BASES)
    assert direction["positions"]["enum"] == ["all", "prompt", "generated"]
    assert doc["$defs"]["ScoringBlock"]["properties"]["window_aggregation"]["enum"] == ["mean", "max"]


def test_new_classes_forbid_extra_fields():
    doc = json.loads(contract.DEFAULT_PATH.read_text(encoding="utf-8"))
    shipped = {"JLensArtifactDocument", "WatchlistDocument", "RecipeProvenance", "TemplateLensSpec",
               "Calibration"}  # shipped kinds as shipped (D26); Calibration is 054's record
    for name, schema in doc["$defs"].items():
        if name in shipped or schema.get("type") != "object":
            continue
        assert schema.get("additionalProperties") is False, name
