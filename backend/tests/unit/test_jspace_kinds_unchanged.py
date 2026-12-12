"""051 FR-051.1 (D26): the four shipped J-space kinds gain no field. The frozen field sets are those of the PUBLISHED
`docs/schemas/jspace-contracts-v1.json` as shipped (read 2026-12-10), compared with what the live models generate."""
from __future__ import annotations

from src.schemas.jspace_contracts import (
    JLensArtifactDocument,
    ReadoutRecordDocument,
    WatchlistDocument,
    WorkspaceAnnotationDocument,
)

FROZEN = {
    JLensArtifactDocument: {"d_model", "kind", "layers", "n_layers", "n_vocab", "recipe", "size_bytes", "slug",
                            "validation"},
    WorkspaceAnnotationDocument: {"features", "kind", "recipe", "sae_id"},
    ReadoutRecordDocument: {"evidence_rung", "kind", "meta", "model", "prompt", "tokens"},
    WatchlistDocument: {"concepts", "kind", "name", "recipe", "scoring_definition", "templates"},
}


def test_no_field_is_added_to_a_shipped_kind():
    for model, fields in FROZEN.items():
        assert set(model.model_json_schema()["properties"]) == fields, model.__name__
