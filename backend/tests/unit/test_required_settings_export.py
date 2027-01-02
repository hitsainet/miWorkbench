"""Debt 2026-12-26: a workstation holds the required Settings values only in `backend/.env` while CI exports them, so
~30 tests that build `Settings(_env_file=None)` (or start a child Python in `tmp_path`) failed locally only.
`conftest.py` exports the missing ones from the dotenv before `src` is imported (`apply_required_settings_from_dotenv`).

Control (record 0xcc/reviews/debt_2026-12-26.md): the conftest call replaced by `pass` → 20 failures across
test_legacy_env_names / test_environment_shared_env / test_contract_fakes_wiring on a workstation."""
from tests.support.test_databases import (REQUIRED_SETTINGS, apply_required_settings_from_dotenv,
                                          required_settings_from_dotenv)


def test_the_environment_always_wins_and_only_missing_names_are_taken():
    env = {"redis_url": "redis://env"}   # Settings matches names case-insensitively
    dotenv = {"REDIS_URL": "redis://dot", "SECRET_KEY": "s" * 32, "CELERY_BROKER_URL": "", "UNRELATED": "x"}
    assert required_settings_from_dotenv(env, dotenv) == {"SECRET_KEY": "s" * 32}


def test_every_settings_field_without_a_default_is_exported():
    from src.core.config import Settings

    required = {name.upper() for name, field in Settings.model_fields.items() if field.is_required()}
    assert required - {"DATABASE_URL"} <= set(REQUIRED_SETTINGS)   # DATABASE_URL: apply_dev_database_redirect


def test_the_export_writes_only_into_the_given_environment(tmp_path):
    dotenv = tmp_path / ".env"
    dotenv.write_text("SECRET_KEY=from-dotenv\nDATA_DIR=/tmp/x\n", encoding="utf-8")
    env = {"DATA_DIR": "/tmp/env"}
    assert apply_required_settings_from_dotenv(env, dotenv) == {"SECRET_KEY": "from-dotenv"}
    assert env == {"DATA_DIR": "/tmp/env", "SECRET_KEY": "from-dotenv"}
    assert apply_required_settings_from_dotenv({}, tmp_path / "absent") == {}
