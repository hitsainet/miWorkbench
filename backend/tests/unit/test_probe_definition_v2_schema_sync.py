"""`docs/schemas/probe-definition-v2.json` stays in lockstep with the pydantic contract (069 FTASKS 1.3).

REGENERATE: `python -m tests.unit.test_probe_definition_v2_schema_sync` from `backend/`, then READ THE DIFF. miServer
055 and miForge 034 vendor this file byte for byte; a regeneration nobody reviewed is a contract change nobody
reviewed. Published before any writer (FR-069.19, the IDL-73 precedent of the v2 steering documents).

`$id`: the file is NEW, so it takes the current repository name (`hitsainet/miWorkbench`); v1's `$id` keeps its
frozen pre-rebrand repository name (DR-04), which this file does not touch.
"""
import json
from pathlib import Path

from src.schemas.probe_definition_v2 import PROBE_DEFINITION_V2_KIND, ProbeDefinitionV2

PUBLISHED = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "probe-definition-v2.json"
SCHEMA_ID = "https://raw.githubusercontent.com/hitsainet/miWorkbench/main/docs/schemas/probe-definition-v2.json"


def _generate() -> dict:
    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": SCHEMA_ID,
        "title": "miWorkbench Probe Definition v2",
        "description": (
            "Portable probe monitor (mistudio.probe-definition/v2): one envelope with two axes, input.kind "
            "(text_sequence; ENH-007 adds image kinds) and architecture.type (absent = linear; mlp; barrier_mlp, whose "
            "decision is structural at 0.0 and which may carry a steering block with a steer-parity sidecar). The "
            "head is a "
            "safetensors weights file referenced by head.weights_file (no tensor data in the JSON); its tensors "
            "and byte window are fixed by the declared architecture. A linear text probe is v1 only. Rules the "
            "JSON Schema cannot express (derived capabilities, parameter_count, the tensor list, the byte window, "
            "v1_expresses_this, identity digests) are enforced by the pydantic contract in "
            "backend/src/schemas/probe_definition_v2.py and pinned by docs/schemas/probe-architecture-cases.json. "
            "Regenerate via backend/tests/unit/test_probe_definition_v2_schema_sync.py."
        ),
        "$ref": "#/$defs/ProbeDefinitionV2",
        "$defs": {},
    }
    definition = ProbeDefinitionV2.model_json_schema(ref_template="#/$defs/{model}")
    defs = definition.pop("$defs", {})
    schema["$defs"] = {**defs, "ProbeDefinitionV2": definition}
    return schema


def test_the_published_schema_matches_the_contract():
    assert PUBLISHED.exists(), f"published schema missing: {PUBLISHED}"
    assert json.loads(PUBLISHED.read_text()) == _generate(), (
        "docs/schemas/probe-definition-v2.json is out of sync with src/schemas/probe_definition_v2.py; regenerate "
        "per this module's docstring and REVIEW THE DIFF"
    )


def test_the_schema_id_points_at_the_public_mirror():
    published = json.loads(PUBLISHED.read_text())
    assert published["$id"] == SCHEMA_ID
    assert "Onegaishimas" not in published["$id"]


def test_the_kind_string_carries_the_major_version():
    kind = json.loads(PUBLISHED.read_text())["$defs"]["ProbeDefinitionV2"]["properties"]["kind"]
    assert kind["const"] == PROBE_DEFINITION_V2_KIND or PROBE_DEFINITION_V2_KIND in kind.get("enum", [])
    assert PROBE_DEFINITION_V2_KIND.endswith("/v2")


def test_every_model_forbids_extras():
    published = json.loads(PUBLISHED.read_text())
    permissive = [n for n, b in published["$defs"].items()
                  if b.get("type") == "object" and b.get("additionalProperties") is not False]
    assert not permissive, f"these models permit unknown properties: {permissive}"


def test_no_tensor_values_in_the_contract():
    """The head is a reference: nothing in the schema admits a list of numbers under `head`."""
    head = json.loads(PUBLISHED.read_text())["$defs"]["HeadV2"]
    assert set(head["properties"]) == {"weights_file"}


if __name__ == "__main__":
    PUBLISHED.write_text(json.dumps(_generate(), indent=2) + "\n")
    print(f"wrote {PUBLISHED}")
