"""At-a-glance SAE names (operator request 2026-12-14): services/sae_naming.py, its wiring into the
three writers (Hub download task, import_file, import_training), the rename route and MCP action,
and the backfill migration's filter.

Removal controls (run 2026-12-14, each restored from saved bytes):
  N1 sae_tasks: the ``name_source == "auto"`` rename block removed -> test_the_download_task_names_*
  N2 import_file: ``name = request.name`` with no default -> test_import_file_without_a_name_*
  N3 _import_single_sae: the default branch removed (name stays None) -> test_import_training_*
  N4 PATCH /saes/{id} route decorator removed -> test_the_rename_route_*
  N5 manage_sae rename branch removed -> test_pw3a_family_tools.py's two rename CASES
  N6 the migration's is_machine_generated_name filter removed -> test_the_backfill_*
  N7 _import_single_sae: the suffix always appended -> test_import_training_never_appends_the_suffix_twice
Review 2026-12-14 controls: test_sae_names_migration.py (DB-backed upgrade/rerun/downgrade).
"""

import importlib.util
from pathlib import Path

import pytest

from src.core.config import settings
from src.services.sae_naming import default_sae_name, is_machine_generated_name, repair_duplicated_suffix
from tests.unit.test_sae_hook_recorded_at_import import (
    _gemma_scope_dir, _pending_row, _run_download, _saelens_dir,
)

LFM = "LiquidAI/LFM2.5-1.2B-Instruct"
_HP = {"architecture_type": "jumprelu", "latent_dim": 16384}


def _trained(layer, l0, name):
    return dict(
        id=f"L{layer}", name=name, source="trained", training_id="train_b14d263e",
        hf_repo_id=f"mistudio/sae-lfm2p5-1p2b-instruct-l{layer}-jumprelu", hf_filepath=f"layer_{layer}",
        model_name=None, layer=layer, hook_type="residual", n_features=16384, architecture="jumprelu",
        sae_metadata={"final_l0_mean": l0, "training_hyperparameters": _HP}, model_repo_id=LFM,
    )


#: The six production rows of 2026-12-14 (list_saes), with the fields the name reads.
PRODUCTION = [
    dict(id="andyrdt", name="andyrdt llama-3.1-8b-instruct L19 BatchTopK k64", source="huggingface",
         hf_repo_id="andyrdt/saes-llama-3.1-8b-instruct", hf_filepath="resid_post_layer_19/trainer_1",
         model_name="meta-llama/Llama-3.1-8B-Instruct", layer=19, hook_type="blocks.19.hook_resid_post",
         n_features=131072, architecture="jumprelu",
         sae_metadata={"published_format": {"source_architecture": "BatchTopKSAE", "trainer_config": {"k": 64}}}),
    dict(id="gemma_base", name="gemma-scope-2b-pt-res/layer_20/width_16k/average_l0_71 (base)", source="huggingface",
         hf_repo_id="google/gemma-scope-2b-pt-res", hf_filepath="layer_20/width_16k/average_l0_71",
         model_name="google/gemma-2-2b", layer=20, hook_type="residual", n_features=16384, architecture="jumprelu",
         sae_metadata={}),
    dict(id="gemma", name="gemma-scope-2b-pt-res/layer_20/width_16k/average_l0_71", source="huggingface",
         hf_repo_id="google/gemma-scope-2b-pt-res", hf_filepath="layer_20/width_16k/average_l0_71",
         model_name="google/gemma-2-2b", layer=20, hook_type="residual", n_features=16384, architecture="jumprelu",
         sae_metadata={}),
    _trained(13, 46.908, "SAE from train_b14d263e (L13-residual)"),
    _trained(11, 51.36, "SAE from train_b14d263e (L11-residual)"),
    _trained(12, 49.456, "SAE 16k from LFM2.5-1.2B-Instruct (L12-residual) (L12-residual)"),
]


def test_the_production_rows_get_their_at_a_glance_names():
    names = {r["id"]: default_sae_name(r, r.get("model_repo_id")) for r in PRODUCTION}
    assert names == {
        "andyrdt": "Llama-3.1-8B-Instruct · L19 resid · BatchTopK k64 · 131k · andyrdt",
        "gemma_base": "gemma-2-2b · L20 resid · JumpReLU L0≈71 · 16k · Gemma Scope",
        "gemma": "gemma-2-2b · L20 resid · JumpReLU L0≈71 · 16k · Gemma Scope",
        "L13": "LFM2.5-1.2B-Instruct · L13 resid · JumpReLU L0≈47 · 16k · trained train_b14d263e",
        "L11": "LFM2.5-1.2B-Instruct · L11 resid · JumpReLU L0≈51 · 16k · trained train_b14d263e",
        "L12": "LFM2.5-1.2B-Instruct · L12 resid · JumpReLU L0≈49 · 16k · trained train_b14d263e",
    }


@pytest.mark.parametrize("fields, expected", [
    ({}, ""),
    ({"layer": 0}, "L0"),  # 0-based, as stored; layer 0 is not "absent"
    ({"hook_type": "blocks.5.hook_mlp_out", "layer": 5}, "L5 mlp"),
    ({"hook_type": "attention", "layer": 5}, "L5 attn"),
    ({"hook_type": "something_unknown", "layer": 5}, "L5"),
    ({"architecture": "standard", "source": "huggingface", "hf_repo_id": "Goodfire/Llama-3.1-8B-SAE"}, "ReLU · Goodfire"),
    ({"architecture": "topk", "sae_metadata": {"training_hyperparameters": {"architecture_type": "topk", "top_k": 32}}},
     "TopK k32"),
    ({"architecture": "jumprelu"}, "JumpReLU"),  # no L0 recorded: none guessed
    ({"n_features": 1048576}, "1m"),
    ({"n_features": 64}, "64"),
    ({"source": "local", "model_name": "org/m"}, "m"),  # a local import has no publisher
])
def test_absent_fields_are_omitted_never_guessed(fields, expected):
    assert default_sae_name(fields) == expected


def test_machine_generated_names_and_person_names():
    repo, path = "google/gemma-scope-2b-pt-res", "layer_20/width_16k/average_l0_71"
    assert is_machine_generated_name(path, repo, path)
    assert is_machine_generated_name(f"gemma-scope-2b-pt-res/{path}", repo, path)
    assert is_machine_generated_name("SAE from train_b14d263e (L13-residual)", None, None)
    # a doubled suffix: the words before it were typed by a person; only the extra suffix is the code's
    assert not is_machine_generated_name("SAE 16k from X (L12-residual) (L12-residual)", None, None)
    assert repair_duplicated_suffix("SAE 16k from X (L12-residual) (L12-residual)") == "SAE 16k from X (L12-residual)"
    assert repair_duplicated_suffix("my SAE (L12-residual) (L13-residual)") is None
    for person in (f"gemma-scope-2b-pt-res/{path} (base)", "andyrdt llama-3.1-8b-instruct L19 BatchTopK k64",
                   "SAE from model (L0-residual)", "my SAE (L12-residual)", ""):
        assert not is_machine_generated_name(person, repo, path), person


# ── the backfill ────────────────────────────────────────────────────────────


def _migration():
    path = Path(__file__).parents[2] / "alembic" / "versions" / "f1a2b3c4d5e6_sae_at_a_glance_names.py"
    spec = importlib.util.spec_from_file_location("sae_names_migration", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_backfill_renames_only_machine_made_names_and_keeps_the_old_one():
    plan = {sae_id: (old, new, meta) for sae_id, old, new, meta in _migration().planned_renames(PRODUCTION)}
    assert set(plan) == {"gemma", "L13", "L11", "L12"}  # andyrdt and "(base)" were set by a person
    old, new, meta = plan["L13"]
    assert new == "LFM2.5-1.2B-Instruct · L13 resid · JumpReLU L0≈47 · 16k · trained train_b14d263e"
    assert meta["previous_name"] == old and meta["name_source"] == "auto" and meta["backfilled_name"] == new
    assert meta["final_l0_mean"] == 46.908  # the rest of the metadata is kept
    # the doubled suffix keeps the person's words (review 2026-12-14), and stays the person's
    old, new, meta = plan["L12"]
    assert new == "SAE 16k from LFM2.5-1.2B-Instruct (L12-residual)"
    assert meta["previous_name"] == old and meta["name_source"] == "operator"


def test_the_backfill_is_idempotent_and_never_touches_an_operator_name():
    mig = _migration()
    renamed = [dict(r, name=new, sae_metadata=meta) for r in PRODUCTION
               for sae_id, _o, new, meta in mig.planned_renames([r])]
    assert renamed and mig.planned_renames(renamed) == []
    operator = dict(PRODUCTION[2], sae_metadata={"name_source": "operator"})
    assert mig.planned_renames([operator]) == []


# ── writer 1: the download task ─────────────────────────────────────────────


def test_the_download_task_names_an_unnamed_sae_from_its_own_files(monkeypatch, tmp_path):
    row = _pending_row()
    row.sae_metadata = {"name_source": "auto"}
    row.hf_repo_id, row.hf_filepath = "google/gemma-scope-2b-pt-mlp", "layer_3/width_16k/average_l0_71"
    _run_download(monkeypatch, tmp_path, row, row.hf_repo_id, row.hf_filepath, _gemma_scope_dir)
    assert row.name == "L3 mlp · JumpReLU L0≈71 · 16 · Gemma Scope", row.name


def test_the_download_task_keeps_a_callers_name(monkeypatch, tmp_path):
    row = _pending_row()
    row.sae_metadata = {"name_source": "operator"}
    _run_download(monkeypatch, tmp_path, row, "someone/saes", "layer_3",
                  lambda t: _saelens_dir(t, "blocks.3.hook_mlp_out"))
    assert row.name == "download"


@pytest.mark.asyncio
async def test_initiate_download_marks_a_default_name_as_replaceable(async_session, monkeypatch, tmp_path):
    from src.schemas.sae import SAEDownloadRequest
    from src.services.sae_manager_service import SAEManagerService

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    auto = await SAEManagerService.initiate_download(
        async_session, SAEDownloadRequest(repo_id="andyrdt/saes-x", filepath="resid_post_layer_19/trainer_1"))
    named = await SAEManagerService.initiate_download(
        async_session, SAEDownloadRequest(repo_id="andyrdt/saes-x", filepath="a", name="mine"))
    assert auto.sae_metadata["name_source"] == "auto" and auto.name == "andyrdt"
    assert (named.name, named.sae_metadata["name_source"]) == ("mine", "operator")


# ── writer 2: import_file ───────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_import_file_without_a_name_gets_the_default(async_session, monkeypatch, tmp_path):
    from src.schemas.sae import SAEImportFromFileRequest
    from src.services.sae_manager_service import SAEManagerService

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    _saelens_dir(tmp_path / "data" / "imports" / "s", "blocks.3.hook_resid_post")
    row = await SAEManagerService.import_from_file(
        async_session, SAEImportFromFileRequest(file_path="imports/s", model_name="org/tiny-model"))
    assert row.name == "tiny-model · L3 resid · ReLU · 16", row.name
    assert row.sae_metadata["name_source"] == "auto"


# ── writer 3: import_training ───────────────────────────────────────────────


async def _training(async_session, tmp_path, hooks):
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.models.training import Training, TrainingStatus

    async_session.add(Model(id="m_nm", name="tiny", repo_id="Org/Tiny-LM", architecture="llama", params_count=1_000,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.flush()
    async_session.add(Training(
        id="train_nm", model_id="m_nm", dataset_id="7c9e6679-7425-40de-944b-e07fc1f90ae7",
        dataset_ids=["7c9e6679-7425-40de-944b-e07fc1f90ae7"], status=TrainingStatus.COMPLETED.value,
        total_steps=10, hyperparameters=dict(latent_dim=16384, hidden_dim=8, architecture_type="topk", top_k=32)))
    await async_session.commit()
    community = tmp_path / "data" / "trainings" / "train_nm" / "community_format"
    for directory, hook in hooks:
        _saelens_dir(community / directory, hook)


@pytest.mark.asyncio
async def test_import_training_names_each_sae_by_default(async_session, monkeypatch, tmp_path):
    from src.schemas.sae import SAEImportFromTrainingRequest
    from src.services.sae_manager_service import SAEManagerService

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    await _training(async_session, tmp_path, [("layer_3_residual", "blocks.3.hook_resid_post")])
    response = await SAEManagerService.import_from_training(
        async_session, SAEImportFromTrainingRequest(training_id="train_nm"))
    assert [s.name for s in response.saes] == ["Tiny-LM · L3 resid · TopK k32 · 16k · trained train_nm"]


@pytest.mark.asyncio
async def test_import_training_never_appends_the_suffix_twice(async_session, monkeypatch, tmp_path):
    from src.schemas.sae import SAEImportFromTrainingRequest
    from src.services.sae_manager_service import SAEManagerService

    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    await _training(async_session, tmp_path, [("layer_3_residual", "blocks.3.hook_resid_post"),
                                              ("layer_3_mlp", "blocks.3.hook_mlp_out")])
    response = await SAEManagerService.import_from_training(
        async_session, SAEImportFromTrainingRequest(training_id="train_nm", name="Mine (L3-residual)"))
    assert sorted(s.name for s in response.saes) == ["Mine (L3-residual)", "Mine (L3-residual) (L3-mlp)"]


# ── renaming: route and MCP ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_rename_route_renames_applies_the_suggestion_and_keeps_the_old_name(client, async_session):
    from src.models.external_sae import ExternalSAE

    async_session.add(ExternalSAE(
        id="sae_rn", name="layer_3", source="huggingface", status="ready", hf_repo_id="someone/saes",
        hf_filepath="layer_3", layer=3, hook_type="residual", n_features=16384, sae_metadata={}))
    await async_session.commit()

    got = (await client.get("/api/v1/saes/sae_rn")).json()
    assert got["suggested_name"] == "L3 resid · 16k · someone"

    r = await client.patch("/api/v1/saes/sae_rn", json={"name": "my name", "description": "d"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["name"], body["description"]) == ("my name", "d")
    assert body["sae_metadata"]["previous_name"] == "layer_3" and body["sae_metadata"]["name_source"] == "operator"

    r = await client.patch("/api/v1/saes/sae_rn", json={"use_suggested_name": True})
    assert r.json()["name"] == "L3 resid · 16k · someone"
    assert (await client.patch("/api/v1/saes/sae_rn", json={"name": "x", "use_suggested_name": True})).status_code == 422
    assert (await client.patch("/api/v1/saes/sae_missing", json={"name": "x"})).status_code == 404
    # a blank name is refused, a padded one trimmed (review 2026-12-14)
    assert (await client.patch("/api/v1/saes/sae_rn", json={"name": "   "})).status_code == 422
    assert (await client.patch("/api/v1/saes/sae_rn", json={"name": "  mine  "})).json()["name"] == "mine"


def test_the_rename_route_is_in_the_live_app():
    from src.main import app

    assert "patch" in app.openapi()["paths"]["/api/v1/saes/{sae_id}"]
