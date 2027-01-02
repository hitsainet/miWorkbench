"""Export and import for the J-space kinds (027 task 4.1).

`schemas/jspace_contracts.py` had no production consumer. These tests drive the routes
that now produce and read the documents, and pin the two refusals that matter: an
unknown kind/version is never read as a known one, and a missing recipe fact is never
invented.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.schemas.jspace_contracts import (
    KIND_JLENS_ARTIFACT,
    KIND_READOUT_RECORD,
    KIND_WATCHLIST,
    KIND_WORKSPACE_ANNOTATION,
)
from src.services import jspace_documents as docs

CONFIG = """model: lfm2.5-1.2b
d_model: 2048
n_layers: 16
n_vocab: 65536
dtype: fp16
target_layer: penultimate
aggregation: mean
seq_len: 117.4
attention_gradients_requested: full
attention_gradients_applied_to_layers: [2, 5]
fitted_layers: [12, 13]
corpus: wikitext-103
n_prompts: 600
converged: true
target_position_scope: all_subsequent
source_position_aggregation: mean_over_valid_positions
position_aggregation: sum_tprime_mean_t
skip_first_positions: 16
skip_last_position: true
"""


def _artifact(root: Path, slug="lfm-lens", config=CONFIG, report=None):
    d = root / slug
    d.mkdir(parents=True)
    (d / "lfm_jacobian_lens.pt").write_bytes(b"x" * 64)
    if config is not None:
        (d / "config.yaml").write_text(config)
    return d


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_artifact_service import JLensArtifactService

    service = JLensArtifactService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: service)
    monkeypatch.setattr(service, "fitted_layers", lambda ref: [12, 13])
    return tmp_path, service


class TestImportRefusesWhatItDoesNotImplement:
    def test_every_kind_round_trips(self):
        recipe = {"model_id": "m", "corpus": "c", "n_prompts": 1, "seq_len": 8, "target_layer": "final",
                  "target_position_scope": "all_subsequent", "source_position_aggregation": "mean_over_valid_positions",
                  "skip_first_positions": 16, "skip_last_position": True, "position_aggregation": "sum_tprime_mean_t"}
        samples = [
            {"kind": KIND_JLENS_ARTIFACT, "slug": "s", "d_model": 8, "n_layers": 2,
             "n_vocab": 10, "layers": [1], "size_bytes": 9, "recipe": recipe},
            {"kind": KIND_WORKSPACE_ANNOTATION, "sae_id": "sae_1", "recipe": recipe,
             "features": [{"feature": 3, "lens_kurtosis": 2.5}]},
            {"kind": KIND_READOUT_RECORD, "model": "m", "prompt": "p", "meta": {"a": 1},
             "tokens": [{"t": "x"}]},
            {"kind": KIND_WATCHLIST, "name": "w", "recipe": recipe,
             "scoring_definition": "eval minus control", "concepts": [{"token": "x", "threshold": 1.0}]},
        ]
        client = TestClient(app)
        for sample in samples:
            parsed = docs.dump_document(docs.parse_document(sample))
            again = docs.dump_document(docs.parse_document(parsed))
            assert parsed == again
            resp = client.post("/api/v1/jlens/documents/validate", json=sample)
            assert resp.status_code == 200, resp.text
            assert resp.json()["kind"] == sample["kind"]
            assert resp.json()["document"] == parsed

    @pytest.mark.parametrize("kind", [
        "mistudio.jlens-artifact/v3", "mistudio.jspace-watchlist/v0", "nonsense", None,
    ])
    def test_an_unknown_kind_or_version_is_refused_not_downgraded(self, kind):
        resp = TestClient(app).post(
            "/api/v1/jlens/documents/validate",
            json={"kind": kind, "slug": "s", "d_model": 8, "n_layers": 2, "n_vocab": 10,
                  "layers": [], "size_bytes": 1,
                  "recipe": {"model_id": "m", "corpus": "c", "n_prompts": 1, "seq_len": 8}},
        )
        assert resp.status_code == 422
        assert "unknown kind" in json.dumps(resp.json())


class TestArtifactExport:
    def test_a_committed_artifact_exports_its_recorded_recipe(self, registry):
        root, _service = registry
        _artifact(root)
        resp = TestClient(app).get("/api/v1/jlens/artifacts/lfm-lens/document")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["kind"] == KIND_JLENS_ARTIFACT
        assert (body["d_model"], body["n_layers"], body["n_vocab"]) == (2048, 16, 65536)
        assert body["layers"] == [12, 13]
        assert body["recipe"]["corpus"] == "wikitext-103"
        assert body["recipe"]["n_prompts"] == 600
        assert body["recipe"]["seq_len"] == 117
        assert [e["layer"] for e in body["recipe"]["per_layer_applicability"]] == [2, 5]
        assert "J" not in body and "weights" not in body, "Track A carries no weights"
        # No stored report: nothing ran, so nothing is claimed.
        assert body["validation"] == {}

    def test_the_stored_verdicts_travel_as_recorded_including_deferred(self, registry, monkeypatch):
        root, service = registry
        _artifact(root)
        monkeypatch.setattr(service, "stored_report", lambda ref: {"results": [
            {"check": "structural", "status": "pass"},
            {"check": "round_trip", "status": "deferred"},
        ]})
        body = TestClient(app).get("/api/v1/jlens/artifacts/lfm-lens/document").json()
        assert body["validation"] == {"structural": "pass", "round_trip": "deferred"}

    @pytest.mark.parametrize("config, missing", [
        (CONFIG.replace("corpus: wikitext-103\n", ""), "corpus"),
        (CONFIG.replace("corpus: wikitext-103", "corpus: unspecified"), "unspecified"),
        (CONFIG.replace("d_model: 2048\n", ""), "dimensions"),
        (None, "model"),
    ])
    def test_a_missing_recipe_fact_is_refused_not_invented(self, registry, config, missing):
        root, _service = registry
        _artifact(root, config=config)
        resp = TestClient(app).get("/api/v1/jlens/artifacts/lfm-lens/document")
        assert resp.status_code == 409
        assert missing in resp.json()["detail"]

    def test_unknown_artifact_is_404(self, registry):
        assert TestClient(app).get("/api/v1/jlens/artifacts/nope/document").status_code == 404


class TestWatchlistExport:
    BODY = {
        "name": "eval-awareness",
        "artifact_ref": "lfm-lens",
        "scoring_definition": "mean logprob of evaluation tokens minus control mean",
        "concepts": [{"token": " evaluation", "threshold": 0.5}],
        "validate_only": True,  # 054: the document only (no database here); persistence is test_jlens_watchlists
    }

    def test_the_watchlist_route_returns_a_portable_document_with_the_recipe(self, registry):
        root, _service = registry
        _artifact(root)
        resp = TestClient(app).post("/api/v1/jlens/watchlists", json=self.BODY)
        assert resp.status_code == 200, resp.text
        document = resp.json()["document"]
        assert document["kind"] == KIND_WATCHLIST
        assert document["recipe"]["corpus"] == "wikitext-103"
        assert document["scoring_definition"] == self.BODY["scoring_definition"]
        assert document["concepts"] == [{"token": " evaluation", "threshold": 0.5}]
        # And it imports.
        back = TestClient(app).post("/api/v1/jlens/documents/validate", json=document)
        assert back.status_code == 200

    def test_no_artifact_no_document_and_the_reason(self, registry):
        resp = TestClient(app).post(
            "/api/v1/jlens/watchlists", json={**self.BODY, "artifact_ref": "missing"}
        )
        assert resp.status_code == 200
        assert resp.json()["document"] is None
        assert "missing" in resp.json()["document_unavailable_reason"]



# ── 057 FR-057.25 / FR-057.26 (N9, M12a): the recipe's five position fields, and no default target ─────────────

FITTED = CONFIG.replace("target_layer: penultimate\n", "target_layer: final\n")
POSITION_FIELDS = ("target_position_scope", "source_position_aggregation", "skip_first_positions",
                   "skip_last_position", "position_aggregation")


class TestTheRecipeCarriesItsPositionsAndTarget:
    def test_a_fitted_config_publishes_all_five_position_fields(self):
        recipe = docs.recipe_from_config(docs.read_config_text(FITTED)).model_dump()
        assert {k: recipe[k] for k in POSITION_FIELDS} == {
            "target_position_scope": "all_subsequent", "source_position_aggregation": "mean_over_valid_positions",
            "skip_first_positions": 16, "skip_last_position": True, "position_aggregation": "sum_tprime_mean_t"}
        assert recipe["target_layer"] == "final"

    def test_the_document_route_carries_them(self, registry):
        root, _ = registry
        _artifact(root, config=FITTED)
        doc = TestClient(app).get("/api/v1/jlens/artifacts/lfm-lens/document").json()
        assert all(k in doc["recipe"] for k in POSITION_FIELDS), doc

    def test_a_config_without_target_layer_refuses(self):
        """N9: it published `penultimate` (the schema default) for a config that never said so."""
        config = docs.read_config_text(FITTED.replace("target_layer: final\n", ""))
        with pytest.raises(docs.RecipeFieldMissing) as exc:
            docs.recipe_from_config(config)
        assert exc.value.field == "target_layer" and exc.value.code == "recipe_field_missing"

    def test_the_document_route_refuses_recipe_field_missing(self, registry):
        root, _ = registry
        _artifact(root, config=FITTED.replace("target_layer: final\n", ""))
        response = TestClient(app).get("/api/v1/jlens/artifacts/lfm-lens/document")
        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "recipe_field_missing"
        assert response.json()["detail"]["field"] == "target_layer"

    @pytest.mark.parametrize("field", ["target_position_scope", "source_position_aggregation",
                                       "skip_first_positions"])
    def test_a_config_without_a_position_field_refuses_naming_it(self, field):
        lines = [l for l in FITTED.splitlines() if not l.startswith(field + ":")]
        with pytest.raises(docs.RecipeFieldMissing) as exc:
            docs.recipe_from_config(docs.read_config_text("\n".join(lines) + "\n"))
        assert exc.value.field == field

    def test_the_schema_has_no_target_default(self):
        """Surviving mutation 11 (FTDD section 12): the document default. There is none now."""
        from src.schemas.jlens import JLensArtifactRecipe
        from src.schemas.jspace_contracts import RecipeProvenance

        # Operator, 2026-12-18: the document model keeps `target_layer`'s shipped default so answers v1 (which pins
        # jspace-contracts-v1.json) stays additive; the requirement lives in the producer, which refuses a config
        # without it (`test_a_config_without_target_layer_refuses`) and never passes the default on.
        assert RecipeProvenance.model_fields["target_layer"].default == "penultimate"
        assert JLensArtifactRecipe.model_fields["target_layer"].is_required()
        for name in POSITION_FIELDS:
            assert RecipeProvenance.model_fields[name].is_required(), name

    def test_an_operator_stated_target_is_recorded_as_such(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(FITTED.replace("target_layer: final\n", ""))
        docs.state_target_layer(path, "penultimate")
        recipe = docs.recipe_from_config(docs.read_config(path))
        assert recipe.target_layer == "penultimate" and recipe.target_layer_source == "stated_by_operator"

    def test_an_operator_cannot_overwrite_a_recorded_target(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(FITTED)
        with pytest.raises(docs.DocumentUnavailable):
            docs.state_target_layer(path, "penultimate")
        docs.state_target_layer(path, "final")  # agreeing is a no-op
        assert "target_layer_source" not in path.read_text()

    def test_aggregation_is_documented_as_over_prompts(self):
        from src.schemas.jspace_contracts import RecipeProvenance

        assert "over prompts" in (RecipeProvenance.model_fields["aggregation"].description or "")


# ── 057 FR-057.26 at publish, acquire and handoff (the operator path) ─────────────────────────────────────────


@pytest.fixture
def gate_registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.core.config import Settings
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_identity import clear_digest_cache
    from tests.support.jlens_gate_fixtures import loaded_weights

    clear_digest_cache()
    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(tmp_path)))
    loaded_weights(monkeypatch)
    yield tmp_path
    clear_digest_cache()


async def _publish(client, async_session, gate_registry, repo_id, body_extra, *, drop_target):
    from unittest.mock import MagicMock, patch

    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.support.jlens_gate_fixtures import record_gate
    from tests.unit.test_jlens_gate_routes import _lens, _model

    ref = _lens(gate_registry, repo_id, "go")
    if drop_target:
        ref.config_path.write_text("".join(l for l in ref.config_path.read_text().splitlines(True)
                                           if not l.startswith("target_layer")))
        record_gate(ref, "go")  # the gate stays bound: the config is not the lens file
    model_id = await _model(async_session, repo_id)
    queued = MagicMock(return_value=MagicMock(id="t1"))
    with patch("src.api.v1.endpoints.jlens.dispatch_gpu_task", queued), \
            patch.object(JLensArtifactService, "stored_report", lambda self, ref: {"passed": True}), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/publish", json={
            "model_id": model_id, "target_repo": "org/lens-out", "access_token": "hf_x", **body_extra})
    return response, queued, ref


@pytest.mark.asyncio
async def test_publish_refuses_a_config_without_target_layer(client, async_session, gate_registry):
    """N9: it published `penultimate` for a config that never stated a target. Nothing is queued."""
    response, queued, _ = await _publish(client, async_session, gate_registry, "org/notarget", {},
                                         drop_target=True)
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "recipe_field_missing"
    assert response.json()["detail"]["field"] == "target_layer"
    assert queued.call_count == 0


@pytest.mark.asyncio
async def test_publish_accepts_an_operator_stated_target_and_records_it(client, async_session, gate_registry):
    response, queued, ref = await _publish(client, async_session, gate_registry, "org/stated",
                                           {"target_layer": "penultimate"}, drop_target=True)
    assert response.status_code == 202, response.text
    assert queued.call_count == 1
    config = docs.read_config(ref.config_path)
    assert config["target_layer"] == "penultimate" and config["target_layer_source"] == "stated_by_operator"


def test_acquire_writes_an_operator_target_only_when_the_tensors_do_not_decide_it():
    from types import SimpleNamespace

    from src.services.jlens_acquire_service import config_yaml_for_acquired

    def config(target, stated):
        layers = SimpleNamespace(d_model=8, fitted=[0, 1], degenerate=[], target_layer=target)
        return docs.read_config_text(config_yaml_for_acquired(
            repo_id="org/m", layers=layers, n_vocab=10, n_layers=3, dtype="bfloat16", upstream_config=None,
            stated_target_layer=stated))

    assert config(None, "final")["target_layer_source"] == "stated_by_operator"
    assert "target_layer" not in config(None, None)
    assert "target_layer_source" not in config("final", "final")
    with pytest.raises(ValueError):
        config("final", "penultimate")


def test_the_handoff_task_refuses_recipe_field_missing():
    from src.workers.jlens_handoff_tasks import _artifact_document_or_refuse
    from src.services.jlens_gate import JLensRefusal

    def build(service, ref):
        raise docs.RecipeFieldMissing("target_layer")

    with pytest.raises(JLensRefusal) as exc:
        _artifact_document_or_refuse(build, None, None)
    assert exc.value.code == "recipe_field_missing"


@pytest.mark.asyncio
async def test_the_handoff_route_refuses_a_lens_without_target_layer(client, async_session, gate_registry):
    """Refused before anything is queued, naming the field (the route runs `_handoff_recipe_or_refuse`)."""
    from unittest.mock import MagicMock, patch

    from tests.unit.test_jlens_gate_routes import _lens, _model

    ref = _lens(gate_registry, "org/handoff-notarget", "go")
    ref.config_path.write_text("".join(l for l in ref.config_path.read_text().splitlines(True)
                                       if not l.startswith("target_layer")))
    model_id = await _model(async_session, "org/handoff-notarget")
    queued = MagicMock(return_value=MagicMock(id="t1"))
    with patch("src.api.v1.endpoints.jlens.gpu_delay", lambda task: queued), \
            patch("src.services.jlens_handoff_builder.current_publication", lambda *a, **kw: None), \
            patch("src.workers.jlens_progress.open_row"):
        response = await client.post("/api/v1/jlens/handoffs", json={"model_id": model_id})
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "recipe_field_missing"
    assert queued.call_count == 0
