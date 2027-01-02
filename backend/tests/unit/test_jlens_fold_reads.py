"""056 FR-4 (task 4.1): what a fold reads from miWorkbench, through the real app.

miForge folds a gated intervention into weights only on GO (D48, miForge's rule). It reads the decision and the lens it
binds from `GET /jlens/artifacts/{slug}/gate`, and each intervention's control, lens digest and 054 `direction_basis`
from `GET /jlens/artifacts/{slug}/interventions`. miWorkbench serves both unaltered; these tests fail when a field a
fold needs is missing.

Control 6 (0xcc/reviews/056_implementation_controls_2026-12-18.md): the interventions route stops serving the records
(or a record loses `direction_basis`) → `test_intervention_answer_carries_control_digest_and_basis` red.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from src.services.jlens_identity import clear_digest_cache, file_digest
from tests.support.jlens_gate_fixtures import loaded_weights, make_artifact, record_gate

REPO = "org/fold-model"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.core.config import Settings
    from src.services.jlens_artifact_service import JLensArtifactService

    clear_digest_cache()
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


@pytest.mark.parametrize("decision", ["go", "go_at_larger_scale", "no_go"])
async def test_gate_answer_carries_decision_and_digest(client, registry, decision):
    ref = make_artifact(registry, REPO)
    record_gate(ref, decision)
    response = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/gate")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["decision"] == decision
    assert body["blocking"] is (decision == "no_go")
    gate = body["gate"]
    assert gate["applies"] is True
    assert gate["slug"] == ref.slug
    assert gate["lens_sha256"] == file_digest(ref.lens_path)
    # F8 (miForge 026 reads it fail-closed): the RECORD's binding names the lens it judged.
    assert (body["bound"] or {}).get("lens_sha256") == file_digest(ref.lens_path), body["bound"]


def test_the_published_gate_answer_requires_the_bound_lens_digest():
    import json

    from src.api.answers_contract import DEFAULT_PATH

    bound = json.loads(DEFAULT_PATH.read_text())["$defs"]["GateResponse"]["properties"]["bound"]["anyOf"][0]
    assert "lens_sha256" in bound["required"]
    assert bound["properties"]["lens_sha256"]["type"] == "string"


async def test_intervention_answer_carries_control_digest_and_basis(client, registry):
    from src.services.jlens_artifact_service import JLensArtifactService

    ref = make_artifact(registry, REPO)
    record_gate(ref, "go")
    control = {"k": 8, "seed": 11, "construction": "random_unit", "norm_matched_to_intervention": True}
    JLensArtifactService(registry).record_intervention_result(REPO, {
        "steering_recipe": {"primitive": "additive", "direction_token": "x", "layers": [1], "strength": 2.0,
                            "direction_basis": "jacobian_pullback", "direction_sha256": None,
                            "prompts_sha256": "0" * 64},
        "control": control, "evidence_rung": 2, "n_trials": 4})
    response = await client.get(f"/api/v1/jlens/artifacts/{ref.slug}/interventions")
    assert response.status_code == 200, response.text
    body = response.json()
    digest = file_digest(ref.lens_path)
    assert body["lens_sha256"] == digest
    assert len(body["records"]) == 1
    record = body["records"][0]
    assert record["control"] == control
    assert record["lens_sha256"] == digest
    assert record["steering_recipe"]["direction_basis"] == "jacobian_pullback"


def test_the_live_gate_answer_schema_requires_the_bound_lens_digest():
    """F8 negative control target: the schema the route GENERATES, not the committed file."""
    from src.api.v1.endpoints.jlens import GateResponse

    bound = GateResponse.model_json_schema()["properties"]["bound"]["anyOf"][0]
    assert bound.get("required") == ["lens_sha256"]
    assert bound["properties"]["lens_sha256"]["type"] == "string"
