"""Every covered route of `src/main.py` (`GET /api/health`, the route miAssist calls) answers over HTTP, on its contract (046 FTASKS 9.2; FR-046.17 as amended by WT8).

The cases are the committed contract's keys whose endpoint this router defines (`covered_route_cases`), never
written by hand: one per route as the operator, and a gated route's agent call (202, nothing queued) beside it. Each
runs on its own world through the live app, so the answer middleware checks the served bytes.
"""
from __future__ import annotations

import pytest

from tests.support import covered_route_cases as crc

ROUTER = "main.py"
CASES = crc.cases(crc.covered_for_router(ROUTER))


def test_the_cases_are_this_routers_covered_subset():
    crc.assert_router_set(ROUTER, CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
async def test_the_route_answers_on_its_contract(case, async_session, monkeypatch, tmp_path):
    await crc.assert_case(case, async_session, monkeypatch, tmp_path)


async def test_the_health_case_does_not_read_an_earlier_tests_legacy_names(async_session, monkeypatch, tmp_path):
    """ENH-014 train review (a T1 red by file order alone): `GET /api/health` answers the process-wide legacy-names
    registry, and a test earlier in the same xdist worker that read a retired name left `retired_but_set` filled, so
    the empty-list ratchet failed. `run_cases` now starts from a fresh process's registry. Control: that line removed
    → red (the ratchet names `legacy_names.retired_but_set`)."""
    from src.core import legacy_names

    monkeypatch.setattr(legacy_names, "_R", legacy_names._Registry())  # noqa: SLF001  (this test's own, restored)
    legacy_names.mark_retired_but_set("MILLM_API_URL")  # what an earlier test in the worker leaves behind
    [case] = [c for c in CASES if c.id.startswith("GET /api/health") and not c.world]
    await crc.assert_case(case, async_session, monkeypatch, tmp_path)
