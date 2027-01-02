"""Every covered route of `src/api/v1/endpoints/probe_monitors.py` answers over HTTP, on its contract (046 FTASKS 9.2; FR-046.17 as amended by WT8).

The cases are the committed contract's keys whose endpoint this router defines (`covered_route_cases`), never
written by hand: one per route as the operator, and a gated route's agent call (202, nothing queued) beside it. Each
runs on its own world through the live app, so the answer middleware checks the served bytes.
"""
from __future__ import annotations

import json

import pytest

from tests.support import covered_route_cases as crc

ROUTER = "probe_monitors.py"
CASES = crc.cases(crc.covered_for_router(ROUTER))


def test_the_cases_are_this_routers_covered_subset():
    crc.assert_router_set(ROUTER, CASES)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
async def test_the_route_answers_on_its_contract(case, async_session, monkeypatch, tmp_path):
    await crc.assert_case(case, async_session, monkeypatch, tmp_path)


@pytest.mark.parametrize("key", ["GET /api/v1/probe-monitors/probes", "GET /api/v1/probe-monitors/probes/{probe_id}"])
async def test_an_mlp_summary_serves_its_stored_heads_parameter_count(key, async_session, monkeypatch, tmp_path):
    """069 FTASKS 8.4: on the MLP-head value world (the world's probe stored as an MLP head), the list and the report
    answer on their contract and serve the head's `parameter_count` read from its stored file, not null:
    16·4 + 4 weights and biases in, 4 + 1 out."""
    from src.ml import probe_architectures as arch
    from tests.support.covered_route_worlds import probes as worlds

    assert set(worlds.MLP_HEAD_WORLD) == {key for key in worlds.MLP_HEAD_KEYS} and key in worlds.MLP_HEAD_KEYS
    monkeypatch.setitem(crc.WORLDS[key], "mlp_head", worlds.MLP_HEAD_WORLD[key])  # this test's case only
    case = crc.Case(key, "operator", crc.own_status(key), world="mlp_head")
    [result] = await crc.run_cases([case], async_session, monkeypatch, tmp_path)
    assert result.ok, result.describe()
    assert result.checked >= 1, f"{case.id}: the answer middleware checked no answer of this route"
    body = json.loads(result.body)
    summaries = body if isinstance(body, list) else [body["probe"]]
    [mlp] = [s for s in summaries if s.get("architecture") == "mlp"]
    expected = arch.parameter_count("mlp", worlds.MLP_HEAD_PARAMS, worlds.MLP_HEAD_D)
    assert expected == 16 * 4 + 4 + 4 + 1
    assert mlp["parameter_count"] == expected, mlp.get("parameter_count")
