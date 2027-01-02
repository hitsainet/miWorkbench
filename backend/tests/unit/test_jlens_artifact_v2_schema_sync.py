"""`docs/schemas/jlens-artifact-v2.json` (Part C gap 4) regenerated from `JLensArtifactDocumentV2`; fails on any
difference. Published on its own so `jspace-contracts-v1.json` (byte-pinned in miServer and miDataworks) is unchanged.

REGEN: python -m tests.unit.test_jlens_artifact_v2_schema_sync
"""
import json
from pathlib import Path

from src.schemas.jspace_contracts import JLensArtifactDocumentV2

PUBLISHED = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "jlens-artifact-v2.json"


def _generate() -> dict:
    schema = JLensArtifactDocumentV2.model_json_schema(ref_template="#/$defs/{model}")
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://hitsai.net/schemas/jlens-artifact-v2.json",
        "title": "miWorkbench J-lens artifact document v2",
        "description": (
            "mistudio.jlens-artifact/v2: a mounted lens directory whose source does not state every recipe fact "
            "(an acquired lens). Each unknown fact (corpus, n_prompts, seq_len) is null and named in "
            "recipe.unrecorded; acquired_from names the source. A lens that records every fact is answered as "
            "jlens-artifact/v1 (jspace-contracts-v1.json). Generated from src/schemas/jspace_contracts.py."
        ),
        **schema,
    }


def test_published_v2_schema_matches_the_pydantic_model():
    assert PUBLISHED.exists(), f"missing: {PUBLISHED}"
    assert json.loads(PUBLISHED.read_text()) == _generate(), "regenerate per the module docstring"


if __name__ == "__main__":
    PUBLISHED.write_text(json.dumps(_generate(), indent=2, sort_keys=True) + "\n")
    print(f"wrote {PUBLISHED}")
