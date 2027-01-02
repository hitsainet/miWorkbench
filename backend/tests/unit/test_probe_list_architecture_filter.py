"""Operator request 2026-12-29: every list mixing probe heads filters by architecture, and every row names its head.

`architecture` = all (the default) | linear | nonlinear | one registered type, on `GET /probe-monitors/probes`, `/runs`,
`/runs-page` and `/behaviours/{key}` (adopted runs and probes). "nonlinear" is every REGISTERED type other than
`linear`, read from the live registry at call time; any other value is refused 422 `architecture_filter_unknown` with
the accepted values. The probe list also filters by `variant`, `rule`, `layer` and `min_rung`. Each run, probe,
adopted row and family member carries a top-level `architecture` (`linear` for a run stored before 069: its config has
no `architecture` key).

Through the real routes over the real database; the MCP tools' payloads are pinned in `test_reachability.EXPECTED_CALLS`.
"""
from __future__ import annotations

import pytest

from src.ml import probe_architectures as pa
from tests.support import family_fixtures as ff
from tests.support.random_behaviour import rng_for

pytestmark = pytest.mark.asyncio

API = "/api/v1/probe-monitors"
MLP_PARAMS = {"hidden_widths": [8]}


@pytest.fixture
def rng(request):
    return rng_for(request.node.nodeid)


async def _world(client, session, rng):
    """One behaviour on one model: a pre-069 linear member (no `architecture` in its run config), an mlp member at
    layer 2 rung 1, and a barrier member (rule max) at layer 3 rung 3."""
    key = await ff.catalogue(client, rng)
    model = await ff.model(session)
    ds = await ff.source(session)
    linear = await ff.member(session, model, ds, key=key, layer=1, rung=2)
    mlp = await ff.member(session, model, ds, key=key, layer=2, rung=1)
    barrier = await ff.member(session, model, ds, key=key, layer=3, rung=3, rule="max")
    from src.models.probe_monitor import ProbeMonitorRun

    for probe, type_ in ((mlp, "mlp"), (barrier, "barrier_mlp")):
        probe.architecture = type_
        run = await session.get(ProbeMonitorRun, probe.run_id)
        run.config = {**run.config, "architecture": {"type": type_, "params": {}}}
    await session.commit()
    return {"key": key, "model": model.id, "linear": linear, "mlp": mlp, "barrier": barrier}


def _ids(rows, field="id"):
    return {row[field] for row in rows}


async def _get(client, path, **params):
    response = await client.get(f"{API}{path}", params=params)
    assert response.status_code == 200, response.text
    return response.json()


class TestRegistry:
    def test_nonlinear_is_every_registered_type_but_linear(self):
        assert pa.architecture_filter_types("nonlinear") == sorted(set(pa.PROBE_ARCHITECTURES) - {"linear"})
        assert pa.architecture_filter_values() == ["all", "linear", "nonlinear", *pa.nonlinear_types()]
        assert pa.architecture_filter_types("all") is None and pa.architecture_filter_types(None) is None

    def test_a_newly_registered_type_joins_nonlinear(self, monkeypatch):
        monkeypatch.setitem(pa.PROBE_ARCHITECTURES, "zz_future", pa.PROBE_ARCHITECTURES["mlp"])
        assert "zz_future" in pa.architecture_filter_types("nonlinear")
        assert pa.architecture_filter_types("zz_future") == ["zz_future"]
        assert "zz_future" in pa.architecture_filter_values()

    def test_a_run_without_an_architecture_is_linear(self):
        assert pa.run_architecture({}) == "linear" and pa.run_architecture(None) == "linear"
        assert pa.run_architecture({"architecture": {"type": "mlp"}}) == "mlp"

    async def test_the_architectures_route_publishes_the_filter_values(self, client):
        answer = await _get(client, "/architectures")
        assert answer["filters"] == pa.architecture_filter_values()


class TestProbes:
    async def test_architecture_filter_and_field(self, client, async_session, rng):
        w = await _world(client, async_session, rng)
        mine = {w["linear"].id, w["mlp"].id, w["barrier"].id}

        def pick(rows):
            return _ids(rows) & mine

        every = await _get(client, "/probes")
        assert {r["id"]: r["architecture"] for r in every if r["id"] in mine} == {
            w["linear"].id: "linear", w["mlp"].id: "mlp", w["barrier"].id: "barrier_mlp"}
        assert pick(await _get(client, "/probes", architecture="all")) == mine
        assert pick(await _get(client, "/probes", architecture="linear")) == {w["linear"].id}
        assert pick(await _get(client, "/probes", architecture="nonlinear")) == {w["mlp"].id, w["barrier"].id}
        assert pick(await _get(client, "/probes", architecture="mlp")) == {w["mlp"].id}
        assert pick(await _get(client, "/probes", architecture="barrier_mlp")) == {w["barrier"].id}

    async def test_row_filters(self, client, async_session, rng):
        w = await _world(client, async_session, rng)
        mine = {w["linear"].id, w["mlp"].id, w["barrier"].id}
        assert _ids(await _get(client, "/probes", layer=2)) & mine == {w["mlp"].id}
        assert _ids(await _get(client, "/probes", rule="max")) & mine == {w["barrier"].id}
        assert _ids(await _get(client, "/probes", min_rung=2)) & mine == {w["linear"].id, w["barrier"].id}
        assert _ids(await _get(client, "/probes", variant="sae")) & mine == set()
        assert _ids(await _get(client, "/probes", variant="dense", architecture="nonlinear", min_rung=3)) & mine == {
            w["barrier"].id}


class TestRuns:
    async def test_list_and_page_filter_by_the_runs_head(self, client, async_session, rng):
        w = await _world(client, async_session, rng)
        runs = {w["linear"].run_id: "linear", w["mlp"].run_id: "mlp", w["barrier"].run_id: "barrier_mlp"}
        listed = await _get(client, "/runs", model_id=w["model"])
        assert {r["id"]: r["architecture"] for r in listed} == runs
        page = await _get(client, "/runs-page", model_id=w["model"])
        assert {r["id"]: r["architecture"] for r in page["items"]} == runs
        for value, expected in (("linear", {w["linear"].run_id}),
                                ("nonlinear", {w["mlp"].run_id, w["barrier"].run_id}),
                                ("barrier_mlp", {w["barrier"].run_id}), ("all", set(runs))):
            assert _ids(await _get(client, "/runs", model_id=w["model"], architecture=value)) == expected, value
            paged = await _get(client, "/runs-page", model_id=w["model"], architecture=value)
            assert _ids(paged["items"]) == expected and paged["total"] == len(expected), value
        full = await _get(client, "/runs-page", model_id=w["model"], architecture="mlp", detail="full")
        assert [r["architecture"] for r in full["items"]] == ["mlp"]


class TestBehaviourAndFamily:
    async def test_adopted_rows_name_their_head_and_filter(self, client, async_session, rng):
        w = await _world(client, async_session, rng)
        whole = await _get(client, f"/behaviours/{w['key']}")
        assert {p["id"]: p["architecture"] for p in whole["adopted"]["probes"]} == {
            w["linear"].id: "linear", w["mlp"].id: "mlp", w["barrier"].id: "barrier_mlp"}
        assert {r["architecture"] for r in whole["adopted"]["runs"]} == {"linear", "mlp", "barrier_mlp"}
        narrowed = await _get(client, f"/behaviours/{w['key']}", architecture="nonlinear")
        assert _ids(narrowed["adopted"]["probes"]) == {w["mlp"].id, w["barrier"].id}
        assert _ids(narrowed["adopted"]["runs"]) == {w["mlp"].run_id, w["barrier"].run_id}
        assert narrowed["counts"] == whole["counts"], "counts stay the whole behaviour's"

    async def test_family_members_name_their_head(self, client, async_session, rng):
        w = await _world(client, async_session, rng)
        family = await _get(client, f"/behaviours/{w['key']}/family")
        assert {m["probe_id"]: m["architecture"] for m in family["members"]} == {
            w["linear"].id: "linear", w["mlp"].id: "mlp", w["barrier"].id: "barrier_mlp"}


@pytest.mark.parametrize("path", ["/probes", "/runs", "/runs-page", "/behaviours/{key}"])
@pytest.mark.parametrize("value", ["kernel", "Linear", "non-linear", "bogus"])
async def test_an_unknown_value_is_refused_with_the_accepted_values(client, async_session, rng, path, value):
    key = await ff.catalogue(client, rng) if "{key}" in path else ""
    response = await client.get(f"{API}{path.format(key=key)}", params={"architecture": value})
    assert response.status_code == 422, response.text
    detail = response.json()["detail"]
    assert detail["code"] == "architecture_filter_unknown" and detail["value"] == value
    assert detail["accepted"] == pa.architecture_filter_values()
