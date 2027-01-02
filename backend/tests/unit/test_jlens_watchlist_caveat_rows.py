"""`caveats_for_lens` tries every model row of the lens's model (CI shard 2, 2026-12-20).

Several rows can name one repo (a re-download, a row whose files are gone). The first row the query returned used to
decide alone, so a row without files hid the multi-piece caveat that the row on disk would give, depending on table
order. Control: with the first-row-only lookup restored, `test_a_row_without_files_first_does_not_hide_the_caveat`
fails.
"""
from __future__ import annotations

from types import SimpleNamespace

from src.services import jlens_model_registry, jlens_watchlist_store


class _Query:
    def __init__(self, rows):
        self.rows = rows

    def filter(self, *_a):
        return self

    def all(self):
        return list(self.rows)


class _Db:
    def __init__(self, rows):
        self.rows = rows

    def query(self, _model):
        return _Query(self.rows)


class _TwoPieces:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def _tokenizer_for(row):
    if row.id == "gone":
        raise jlens_model_registry.ModelNotAvailable("fixture-org/fixture-model is not downloaded locally")
    return _TwoPieces()


def _rows(order):
    rows = {"gone": SimpleNamespace(id="gone", repo_id="fixture-org/fixture-model", created_at="2026-12-01"),
            "here": SimpleNamespace(id="here", repo_id="fixture-org/fixture-model", created_at="2026-11-01")}
    return [rows[i] for i in order]


def test_a_row_without_files_first_does_not_hide_the_caveat(monkeypatch):
    monkeypatch.setattr(jlens_model_registry, "tokenizer_for", _tokenizer_for)
    ref = SimpleNamespace(model_slug="fixture-model", slug="fixture-model")
    for order in (("gone", "here"), ("here", "gone")):
        caveats = jlens_watchlist_store.caveats_for_lens(_Db(_rows(order)), ref, ["hello world", "Paris"])
        assert [c["concept"] for c in caveats] == ["hello world"], order


def test_no_row_that_reads_gives_no_caveat(monkeypatch):
    monkeypatch.setattr(jlens_model_registry, "tokenizer_for", _tokenizer_for)
    ref = SimpleNamespace(model_slug="fixture-model", slug="fixture-model")
    assert jlens_watchlist_store.caveats_for_lens(_Db(_rows(("gone",))), ref, ["hello world"]) == []
