"""051 FR-051.1 / TQ2: the handoff schema embeds the shipped kinds and 050's identity EXACTLY as published.

Each embedded `$def` equals the same `$def` of its own published file in canonical JSON: the four J-space kinds'
(`jspace-contracts-v1.json`) and the weights identity's (`model-weights-identity-cases.json`).
Control M17: change one embedded jspace `$def` (in the generated document) → red.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.api.jlens_handoff_contract import DEFAULT_PATH, canonical, generate

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "schemas"
JSPACE_DEFS = ("JLensArtifactDocument", "WatchlistDocument", "RecipeProvenance", "TemplateLensSpec")
IDENTITY_DEFS = ("WeightsIdentity", "BaseIdentity")


def _defs(name: str) -> dict:
    if name == "generated":
        return generate()["$defs"]
    return json.loads((SCHEMAS / name).read_text(encoding="utf-8"))["$defs"]


@pytest.mark.parametrize("source", ["committed", "generated"])
@pytest.mark.parametrize("name", JSPACE_DEFS)
def test_an_embedded_jspace_def_equals_the_published_one(name, source):
    assert canonical(_defs(DEFAULT_PATH.name if source == "committed" else source)[name]) == canonical(_defs("jspace-contracts-v1.json")[name])


@pytest.mark.parametrize("source", ["committed", "generated"])
@pytest.mark.parametrize("name", IDENTITY_DEFS)
def test_the_embedded_identity_def_equals_the_identity_cases_file(name, source):
    assert canonical(_defs(DEFAULT_PATH.name if source == "committed" else source)[name]) == canonical(_defs("model-weights-identity-cases.json")[name])
