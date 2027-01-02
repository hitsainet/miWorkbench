"""Debt 6 (HANDOFF_2026-12-13): miWorkbench and miForge in one `.env`.

Both read ENVIRONMENT; miForge's words (dev/ci/prod) refused this backend's start. MIWORKBENCH_ENVIRONMENT wins,
the plain name is the fallback, and the sibling's words map onto ours.
"""

import pytest
from pydantic import ValidationError

from src.core.config import Settings

_REQUIRED = {
    "database_url": "postgresql+asyncpg://u:p@localhost:5432/x",
    "redis_url": "redis://localhost:6379/0",
}


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):
    for name in ("ENVIRONMENT", "MIWORKBENCH_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)  # no stray .env


def _settings(**kw):
    return Settings(**_REQUIRED, **kw)


@pytest.mark.parametrize(("value", "expected"), [
    ("dev", "development"), ("prod", "production"), ("ci", "test"), ("production", "production"), ("test", "test"),
])
def test_a_shared_environment_value_does_not_refuse_the_start(monkeypatch, value, expected):
    monkeypatch.setenv("ENVIRONMENT", value)
    assert _settings().environment == expected


def test_the_prefixed_name_outranks_the_shared_one(monkeypatch):
    monkeypatch.setenv("ENVIRONMENT", "prod")
    monkeypatch.setenv("MIWORKBENCH_ENVIRONMENT", "test")
    assert _settings().environment == "test"


def test_a_shared_dotenv_file_works(tmp_path):
    (tmp_path / ".env").write_text("ENVIRONMENT=ci\nMIWORKBENCH_ENVIRONMENT=production\n")
    assert _settings().environment == "production"
    (tmp_path / ".env").write_text("ENVIRONMENT=dev\n")
    assert _settings().environment == "development"


def test_the_field_name_still_initialises_and_unknown_words_refuse():
    assert _settings(environment="test").environment == "test"
    with pytest.raises(ValidationError):
        _settings(environment="staging")
