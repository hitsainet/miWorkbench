"""Revision f1a2b3c4d5e6 (at-a-glance SAE names) run for real on Postgres: upgrade, a second upgrade, downgrade.

Replayed by the revision's OWN functions on a scratch database named after this run's test database (the
pattern of test_legacy_names_migration.py), with the columns the backfill reads, seeded with the seven
production shapes of 2026-12-14 plus a row an operator already named. The JSONB cast, the LEFT JOIN to the
model's repo id and the UPDATE are what a pure test of ``planned_renames`` never runs.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, text

from tests.support.test_databases import sync_test_url

FILE = pathlib.Path(__file__).resolve().parents[2] / "alembic" / "versions" / "f1a2b3c4d5e6_sae_at_a_glance_names.py"

G = dict(source="huggingface", hf_repo_id="google/gemma-scope-2b-pt-res", hf_filepath="layer_20/width_16k/average_l0_71",
         model_name="google/gemma-2-2b", layer=20, hook_type="residual", n_features=16384, architecture="jumprelu")
T = dict(source="trained", training_id="train_b14d263e", model_id="m_lfm", hook_type="residual",
         n_features=16384, architecture="jumprelu")
ROWS = {
    "gemma": dict(G, name="gemma-scope-2b-pt-res/layer_20/width_16k/average_l0_71", meta={}),
    "gemma_base": dict(G, name="gemma-scope-2b-pt-res/layer_20/width_16k/average_l0_71 (base)", meta={}),
    "l13": dict(T, name="SAE from train_b14d263e (L13-residual)", layer=13, meta={"final_l0_mean": 46.908}),
    "l11": dict(T, name="SAE from train_b14d263e (L11-residual)", layer=11, meta={"final_l0_mean": 51.36}),
    "l12": dict(T, name="SAE 16k from LFM2.5-1.2B-Instruct (L12-residual) (L12-residual)", layer=12,
                meta={"final_l0_mean": 49.46}),
    "andyrdt": dict(source="huggingface", name="andyrdt llama-3.1-8b-instruct L19 BatchTopK k64",
                    hf_repo_id="andyrdt/saes-llama-3.1-8b-instruct", hf_filepath="resid_post_layer_19/trainer_1",
                    model_name="meta-llama/Llama-3.1-8B-Instruct", layer=19, hook_type="blocks.19.hook_resid_post",
                    n_features=131072, architecture="batchtopk",
                    meta={"published_format": {"source_architecture": "BatchTopKSAE", "trainer_config": {"k": 64}}}),
    "op": dict(G, name="layer_20/width_16k/average_l0_71", meta={"name_source": "operator"}),
}
COLS = ("source", "hf_repo_id", "hf_filepath", "training_id", "model_name", "model_id", "layer", "hook_type",
        "n_features", "architecture")


def _load():
    spec = importlib.util.spec_from_file_location("rev_f1a2b3c4d5e6", FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def engine():
    url = sync_test_url().replace("+psycopg2", "")
    server, name = url.rsplit("/", 1)
    name = name.split("?")[0] + "_sae_names_migration"
    admin = create_engine(server + "/postgres", isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            if not conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar():
                conn.execute(text('CREATE DATABASE "' + name + '"'))
    finally:
        admin.dispose()
    eng = create_engine(server + "/" + name)
    drop = "DROP TABLE IF EXISTS external_saes, models CASCADE"
    with eng.begin() as c:
        c.execute(text(drop))
        c.execute(text("CREATE TABLE models (id varchar(255) PRIMARY KEY, repo_id varchar(500))"))
        c.execute(text(
            "CREATE TABLE external_saes (id varchar(255) PRIMARY KEY, name varchar(255) NOT NULL, source varchar(50),"
            " hf_repo_id varchar(500), hf_filepath varchar(1000), training_id varchar(255), model_name varchar(255),"
            " model_id varchar(255) REFERENCES models(id), layer int, hook_type varchar(100), n_features int,"
            " architecture varchar(100), sae_metadata jsonb NOT NULL DEFAULT '{}'::jsonb)"))
        c.execute(text("INSERT INTO models VALUES ('m_lfm', 'LiquidAI/LFM2.5-1.2B-Instruct')"))
        for sae_id, r in ROWS.items():
            c.execute(text(
                "INSERT INTO external_saes (id, name, " + ", ".join(COLS) + ", sae_metadata) VALUES (:id, :name, "
                + ", ".join(":" + k for k in COLS) + ", CAST(:meta AS JSONB))"),
                {"id": sae_id, "name": r["name"], "meta": json.dumps(r["meta"]), **{k: r.get(k) for k in COLS}})
    try:
        yield eng
    finally:
        with eng.begin() as c:
            c.execute(text(drop))
        eng.dispose()


def _run(engine, step):
    with engine.begin() as conn:
        with Operations.context(MigrationContext.configure(conn)):
            step()


def _state(engine):
    with engine.connect() as c:
        return {r.id: (r.name, dict(r.sae_metadata)) for r in c.execute(text("SELECT id, name, sae_metadata FROM external_saes"))}


def test_upgrade_renames_machine_names_reruns_clean_and_downgrades(engine):
    mod = _load()
    before = _state(engine)

    _run(engine, mod.upgrade)
    after = _state(engine)
    assert {k: v[0] for k, v in after.items()} == {
        "gemma": "gemma-2-2b · L20 resid · JumpReLU L0≈71 · 16k · Gemma Scope",
        "gemma_base": ROWS["gemma_base"]["name"],  # a person added "(base)"
        "l13": "LFM2.5-1.2B-Instruct · L13 resid · JumpReLU L0≈47 · 16k · trained train_b14d263e",  # model via JOIN
        "l11": "LFM2.5-1.2B-Instruct · L11 resid · JumpReLU L0≈51 · 16k · trained train_b14d263e",
        "l12": "SAE 16k from LFM2.5-1.2B-Instruct (L12-residual)",  # the person's words, one suffix
        "andyrdt": ROWS["andyrdt"]["name"],
        "op": ROWS["op"]["name"],  # name_source operator: never touched, even on a machine-shaped name
    }
    for sae_id in ("gemma", "l13", "l11"):
        assert after[sae_id][1]["previous_name"] == ROWS[sae_id]["name"]
        assert after[sae_id][1]["name_source"] == "auto"
    assert after["l12"][1]["name_source"] == "operator"
    assert after["l13"][1]["final_l0_mean"] == 46.908
    for sae_id in ("gemma_base", "andyrdt", "op"):
        assert after[sae_id] == before[sae_id]

    _run(engine, mod.upgrade)  # a second run changes nothing
    assert _state(engine) == after

    # an operator renames one after the backfill: downgrade keeps that rename
    with engine.begin() as c:
        c.execute(text("UPDATE external_saes SET name = 'mine', sae_metadata = sae_metadata || "
                       "jsonb_build_object('previous_name', name, 'name_source', 'operator') WHERE id = 'l11'"))
    _run(engine, mod.downgrade)
    restored = _state(engine)
    assert restored["l11"][0] == "mine"
    assert {k: v for k, v in restored.items() if k != "l11"} == {k: v for k, v in before.items() if k != "l11"}
