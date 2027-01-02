"""057 FR-057.31 (M12e, Q11): a watchlist concept of more than one piece is stored with a caveat naming it and its
piece count (scoring is unchanged: the first piece), at create, at a new version and at calibration; every version
answer states that thresholds scale with the residual norm. MCP answers carry the same fields (relayed).

Mutation control: drop `warnings=caveats` from the create route; the "Washington" test fails.
"""
from __future__ import annotations

import pytest

from src.services import jlens_watchlist_store as store
from tests.unit.test_jlens_watchlists import BODY, lens  # noqa: F401 (fixture)


class PieceTokenizer:
    """' Washington' splits into two pieces; every other string is one."""

    def encode(self, text, add_special_tokens=False):
        return [1, 2] if text.strip() == "Washington" else [1]


async def _model(async_session, repo_id="org/org--tiny"):  # slug_for gives the fixture lens slug
    from tests.unit.test_jlens_gate_routes import _model as make

    return await make(async_session, repo_id)


def test_multi_piece_caveats_name_each_concept_and_count():
    out = store.multi_piece_caveats(PieceTokenizer(), [" Washington", " Paris"])
    assert [(c["code"], c["concept"], c["n_pieces"]) for c in out] == [("multi_piece_concept", " Washington", 2)]
    assert store.multi_piece_caveats(None, [" Washington"]) == []


@pytest.mark.asyncio
async def test_create_with_washington_stores_the_caveat(client, async_session, lens, monkeypatch):  # noqa: F811
    from src.services import jlens_model_registry

    monkeypatch.setattr(jlens_model_registry, "tokenizer_for", lambda record: PieceTokenizer())
    await _model(async_session)
    body = {**BODY, "concepts": [{"token": " Washington", "threshold": 1.0}, {"token": " Paris", "threshold": 1.0}]}
    created = await client.post("/api/v1/jlens/watchlists", json=body)
    assert created.status_code in (200, 201), created.text
    latest = created.json()["watchlist"]["latest"]
    assert [(c["concept"], c["n_pieces"]) for c in latest["caveats"]] == [(" Washington", 2)]
    assert "residual norm" in latest["threshold_note"]

    wid = created.json()["watchlist"]["id"]
    new = await client.post(f"/api/v1/jlens/watchlists/{wid}/versions",
                            json={"concepts": [{"token": " Paris", "threshold": 2.0}]})
    assert new.status_code == 201, new.text
    got = (await client.get(f"/api/v1/jlens/watchlists/{wid}")).json()
    assert got["versions"][1]["caveats"] == [], "a version without the concept drops its caveat"


@pytest.mark.asyncio
async def test_the_calibration_stores_the_caveat_on_the_new_version(async_session):
    """`run_calibration` reads the loaded model's tokenizer and stores each multi-piece concept's caveat on the
    version it creates; the record carries the family false-alarm rate (FR-057.30) and the stamp."""
    from types import SimpleNamespace

    from src.core.database import get_sync_db
    from src.services.math_fix_stamps import stamps_for_sync
    from src.workers.jlens_watchlist_tasks import run_calibration
    from tests.unit.test_jlens_watchlist_calibration import CONCEPT, _calibration, fixture_rows, scorer_for

    class Splits:
        def encode(self, text, add_special_tokens=False):
            return [1, 2, 3] if text == CONCEPT else [1]

    rows = fixture_rows()
    wid, cid = await _calibration(rows)
    task = SimpleNamespace(update_state=lambda **k: None, request=SimpleNamespace(id="t"))
    answer = run_calibration(task, loaded=SimpleNamespace(tokenizer=Splits()), calibration_id=cid, rows=rows,
                             scorer=scorer_for(rows))
    with get_sync_db() as s:
        new = store.versions_of(s, wid)[-1]
        stamped = stamps_for_sync(s, "watchlist_calibration", cid)
    assert [(c["concept"], c["n_pieces"]) for c in store.caveats_of(new.warnings)] == [(CONCEPT, 3)]
    assert answer["family_false_alarm"]["measured"] is True
    assert "family_false_alarm" not in (answer["check4"] or {})
    assert stamped == ["057.watchlist_family"]
