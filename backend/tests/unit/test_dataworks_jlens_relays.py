"""052 FR-052.13 (FTASKS 4.2, 4.3): the miDataworks J-Lens relays in the `dataworks` category.

* **Live registry** (4.2/4.3, M13): the deployed server registers every existing-tool relay and exactly the 026 relays
  whose route is in the vendored answers contract; a relay to an unpublished route is absent.
* **Payload and count:** each relay makes ONE miDataworks call, to its route, with the arguments as given.
* **Unavailable:** a closed gate answers `{"unavailable": "dataworks", ...}` and calls nothing.
* **Parity with the two exemptions:** every 026 J-Lens route in the vendored contract is relayed or is one of the two
  routes that would loop (`NOT_RELAYED`).

Controls recorded in `0xcc/reviews/052_implementation_controls_2026-12-12.md`.
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.support import live_registry as lr
from tests.support.external_ctx import make_ctx


def _Dw():  # noqa: N802 - the name the tests already use
    """A REAL `DataworksClient` whose transport records each request (method, path, JSON body, query) and answers
    from miDataworks' contract: the relay's call goes through the client it uses in production (train 2: this file
    used to hand `register()` a plain-object fake, which `test_mcp_fakes_go_through_transports` refuses)."""

    import json

    import httpx

    from src.mcp_server.dataworks_client import DataworksClient

    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        params = {}
        for key, value in request.url.params.multi_items():
            params.setdefault(key, []).append(value)
        calls.append((request.method, request.url.path, body,
                      {k: v[0] if len(v) == 1 else v for k, v in params.items()}))
        # miDataworks' own answer for the route: its declared status, a body sampled from its vendored contract
        # (the contract checker judges every fake answer).
        from tests.support.answer_samples import sample
        from tests.support.contract_fakes import _contract, _key_for, own_status

        status = own_status("dataworks", request.method, request.url.path)
        found = _key_for("dataworks", request.method, request.url.path)
        contract = _contract("dataworks") or {}
        schema = (contract.get("responses", {}).get(found[1], {}).get(str(status)) if found else None)
        value = sample(schema, contract) if schema else {}
        return httpx.Response(status, json=value)

    base = "http://dataworks.invalid"
    client = DataworksClient(base)
    client._http = httpx.AsyncClient(base_url=base, transport=httpx.MockTransport(handle))  # noqa: SLF001
    client.calls = calls
    return client


def _query(sent):
    """The query as the wire carries it: every scalar as text, a list as its repeated values."""
    return {k: ([str(x) for x in v] if isinstance(v, list) else str(v).lower() if isinstance(v, bool) else str(v))
            for k, v in sent.items() if v is not None}


def _tools(dw, gate_open=True):
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.tools import dataworks_jlens

    gate = MagicMock()
    gate.check = AsyncMock(return_value=(True, "ok") if gate_open else (False, "refused"))
    gate.invalidate = MagicMock()
    mcp = MCPServer("t")
    dataworks_jlens.register(mcp, dw, gate, make_ctx())
    return mcp._tool_manager._tools  # noqa: SLF001


IN = [{"kind": "version", "version_id": "dv1"}]
FIT = "meta-llama/Llama-3.1-8B-Instruct"

#: tool -> (arguments, method, path, body or params)
CASES = {
    "dataworks_plan_minimal_pairs": (
        dict(input_version_id="v1", text_column="text", seed_splits=["train"], sample_size=10,
             respond_template_id="t1", rubric_id="r1", flip_from="yes", flip_to="no", seed=3),
        "POST", "/api/v1/minimal-pair-chains/plan",
        {"input_version_id": "v1", "text_column": "text", "seed_splits": ["train"], "sample_size": 10,
         "respond_template_id": "t1", "rubric_id": "r1", "flip_from": "yes", "flip_to": "no", "seed": 3}),
    "dataworks_start_minimal_pairs": (
        dict(input_version_id="v1", text_column="text", seed_splits=["train"], sample_size=10,
             respond_template_id="t1", rubric_id="r1", flip_from="yes", flip_to="no"),
        "POST", "/api/v1/minimal-pair-chains",
        {"input_version_id": "v1", "text_column": "text", "seed_splits": ["train"], "sample_size": 10,
         "respond_template_id": "t1", "rubric_id": "r1", "flip_from": "yes", "flip_to": "no"}),
    "dataworks_get_minimal_pair_chain": (dict(chain_id="mpc_1"), "GET", "/api/v1/minimal-pair-chains/mpc_1", {}),
    "dataworks_list_calibration_sets": (dict(version_id="v1", page=2, limit=5), "GET", "/api/v1/calibration-sets",
                                        {"version_id": "v1", "page": 2, "limit": 5}),
    "dataworks_get_calibration_set": (dict(set_id="cs_1"), "GET", "/api/v1/calibration-sets/cs_1", {}),
    "dataworks_compute_calibration": (dict(label_run_id="lr1", calibration_set_id="cs_1"), "POST",
                                      "/api/v1/calibration-records",
                                      {"label_run_id": "lr1", "calibration_set_id": "cs_1"}),
    "dataworks_run_leakage_check": (dict(version_id="v1", against_version_ids=["v2"]), "POST",
                                    "/api/v1/versions/v1/leakage",
                                    {"group_column": None, "threshold": None, "against_version_ids": ["v2"]}),
    "dataworks_get_leakage_report": (dict(version_id="v1"), "GET", "/api/v1/versions/v1/leakage", {}),
    "dataworks_get_leakage_pairs": (dict(version_id="v1", page=1, limit=7), "GET",
                                    "/api/v1/versions/v1/leakage/pairs", {"page": 1, "limit": 7}),
    "dataworks_create_review_queue": (dict(kind="label_review", label_run_id="lr1"), "POST", "/api/v1/review-queues",
                                      {"kind": "label_review", "label_run_id": "lr1"}),
    "dataworks_get_review_decisions": (dict(item_id="ri_1"), "GET", "/api/v1/review-items/ri_1/decisions", {}),
    "dataworks_aggregate_judges": (dict(run_ids=["a", "b"]), "POST", "/api/v1/label-runs/aggregate",
                                   {"run_ids": ["a", "b"]}),
    "dataworks_check_judge_independence": (dict(mode="standard"), "POST",
                                           "/api/v1/generation-runs/independence-check",
                                           {"mode": "standard", "role": "judge"}),
    "dataworks_plan_fit_corpus": (dict(model_id=FIT, inputs=IN, n=200), "POST", "/api/v1/jlens/fit-corpus/plan",
                                  {"model_id": FIT, "inputs": IN, "n": 200}),
    "dataworks_build_fit_corpus": (dict(model_id=FIT, inputs=IN, dataset_id="ds1"), "POST",
                                   "/api/v1/jlens/fit-corpus", {"model_id": FIT, "inputs": IN, "dataset_id": "ds1"}),
    "dataworks_run_jlens_overlap": (dict(fit_version_id="v1", eval_version_ids=["v2"]), "POST",
                                    "/api/v1/jlens/overlap",
                                    {"fit_version_id": "v1", "eval_version_ids": ["v2"], "near_threshold": None,
                                     "n": None, "n_min": None}),
    "dataworks_get_jlens_overlap": (dict(fit_version_id="v1"), "GET", "/api/v1/jlens/overlap",
                                    {"fit_version_id": "v1", "eval_version_ids": None}),
    "dataworks_list_jlens_sets": (dict(set_kind="fit_corpus"), "GET", "/api/v1/jlens/sets",
                                  {"model_id": None, "set_kind": "fit_corpus", "page": 1, "limit": 50}),
    "dataworks_get_jlens_set": (dict(version_id="v1"), "GET", "/api/v1/jlens/sets/v1", {}),
    # answers contract revision 15 (miDataworks 026 phases 3-5)
    "dataworks_get_jlens_token_check": (dict(version_id="v1"), "GET", "/api/v1/jlens/sets/v1/token-check", {}),
    "dataworks_build_watchlist_calibration_set": (
        dict(dataset_id="ds1", input_version_id="v1", model_id=FIT, watchlist_name="w", held_out_fraction=0.25),
        "POST", "/api/v1/jlens/watchlist-calibration-sets",
        {"dataset_id": "ds1", "input_version_id": "v1", "model_id": FIT, "watchlist_name": "w",
         "held_out_fraction": 0.25}),
    "dataworks_build_control_vocabulary": (dict(dataset_id="ds1", model_id=FIT, strings=["a", "b"]), "POST",
                                           "/api/v1/jlens/control-vocabularies",
                                           {"dataset_id": "ds1", "model_id": FIT, "strings": ["a", "b"]}),
    "dataworks_import_annotation_features": (dict(dataset_id="ds1", sae_id="sae_1", model_id=FIT), "POST",
                                             "/api/v1/jlens/annotation-features",
                                             {"dataset_id": "ds1", "sae_id": "sae_1", "model_id": FIT}),
    "dataworks_start_annotation_judging": (
        dict(features_version_id="v1", judge_label_run_ids=["a", "b"], families=["qwen", "llama"]), "POST",
        "/api/v1/jlens/annotation-runs",
        {"features_version_id": "v1", "judge_label_run_ids": ["a", "b"], "families": ["qwen", "llama"]}),
    "dataworks_create_annotation_queues": (dict(labels_version_id="v2", label_run_id="lr1", sample=10), "POST",
                                           "/api/v1/jlens/annotation-queues",
                                           {"labels_version_id": "v2", "label_run_id": "lr1", "sample": 10}),
    "dataworks_build_annotation_labels": (
        dict(dataset_id="ds1", features_version_id="v1", judge_label_run_ids=["a"], aggregate_run_id="agg1"), "POST",
        "/api/v1/jlens/annotation-labels",
        {"dataset_id": "ds1", "features_version_id": "v1", "judge_label_run_ids": ["a"], "aggregate_run_id": "agg1"}),
}


def _expected_registered() -> set[str]:
    from src.mcp_server.tools.dataworks_jlens import EXISTING_RELAYS, published_026

    return set(EXISTING_RELAYS) | set(published_026())


def test_every_published_relay_has_a_payload_case():
    assert _expected_registered() == set(CASES)


@pytest.mark.parametrize("name", sorted(CASES))
def test_one_call_with_the_arguments_as_given(name):
    args, method, path, sent = CASES[name]
    dw = _Dw()
    answer = asyncio.run(_tools(dw)[name].fn(**args))
    assert len(dw.calls) == 1, dw.calls
    got_method, got_path, body, params = dw.calls[0]
    assert (got_method, got_path) == (method, path)
    assert (body if method == "POST" else params) == (sent if method == "POST" else _query(sent))
    assert isinstance(answer, (dict, list)) and not (isinstance(answer, dict) and "unavailable" in answer), answer


#: debt2 review: every optional argument of the 052 4.4 relays, sent through. The cases above give only some of them,
#: and dropping `seed` (watchlist calibration), `label_set` (annotation queues) or `source_id` (control vocabulary)
#: from the body survived mutation. Each body here must equal the arguments, key for key.
FULL_CASES = {
    "dataworks_build_watchlist_calibration_set": dict(
        dataset_id="ds1", input_version_id="v1", model_id=FIT, watchlist={"kind": "w"}, watchlist_name="w",
        scoring_definition="sd", subject_model="sm", judge_label_run_ids=["j1"], held_out_fraction=0.25, seed=7),
    "dataworks_build_control_vocabulary": dict(dataset_id="ds1", model_id=FIT, strings=["a"], source_id="src1",
                                               watchlist={"kind": "w"}),
    "dataworks_import_annotation_features": dict(dataset_id="ds1", rows=[{"a": 1}], sae_id="sae1", model_id="m",
                                                 subject_model="sm"),
    "dataworks_create_annotation_queues": dict(labels_version_id="v2", label_run_id="lr1", sample=10, seed=3,
                                               question="q?", label_set=["x", "y"]),
}


@pytest.mark.parametrize("name", sorted(FULL_CASES))
def test_every_optional_argument_reaches_the_body(name):
    if name not in _expected_registered():
        pytest.skip(f"{name} is not published in the vendored contract")
    dw = _Dw()
    asyncio.run(_tools(dw)[name].fn(**FULL_CASES[name]))
    assert len(dw.calls) == 1, dw.calls
    assert dw.calls[0][2] == FULL_CASES[name]


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_closed_gate_answers_unavailable_and_calls_nothing(name):
    args = CASES[name][0]
    dw = _Dw()
    answer = asyncio.run(_tools(dw, gate_open=False)[name].fn(**args))
    assert answer.get("unavailable") == "dataworks", answer
    assert dw.calls == []


def test_the_live_registry_has_exactly_the_published_relays(monkeypatch):
    """FTASKS 4.3 (and M13): the deployed server registers the 13 existing relays and exactly the 026 relays whose
    route is in the vendored contract; an unpublished 026 relay is absent."""
    from src.mcp_server.tools.dataworks_jlens import EXISTING_RELAYS, RELAYS_026, published_026

    registered = lr.every_category_tools(monkeypatch)
    assert set(EXISTING_RELAYS) <= registered
    published = set(published_026())
    assert published, "no 026 relay is published: the vendored contract lost the J-Lens routes"
    assert {n for n in RELAYS_026 if n in registered} == published
    # Since answers revision 15 every 026 relay is published; the unpublished case is
    # test_an_unpublished_route_is_not_registered (an empty contract registers none of them).


def test_an_unpublished_route_is_not_registered(monkeypatch):
    from src.mcp_server.tools import dataworks_jlens

    monkeypatch.setattr(dataworks_jlens, "contract_routes", lambda: frozenset())
    assert set(_tools(_Dw())) == set(dataworks_jlens.EXISTING_RELAYS)


def test_every_026_jlens_route_is_relayed_or_exempt():
    """Parity with the two exemptions (FPRD Q9): each J-Lens route of miDataworks' vendored contract is a relay's
    route, or the send / token-check route a relay from miWorkbench would loop through."""
    from src.mcp_server.tools.dataworks_jlens import NOT_RELAYED, RELAYS_026, contract_routes

    exempt_routes = {"POST /api/v1/jlens/sets/{version_id}/send", "POST /api/v1/jlens/sets/{version_id}/token-check"}
    assert set(NOT_RELAYED) == {"dataworks_send_fit_corpus", "dataworks_run_jlens_token_check"}
    jlens = {r for r in contract_routes() if r.split(" ", 1)[1].startswith("/api/v1/jlens/")}
    unrelayed = jlens - set(RELAYS_026.values()) - exempt_routes
    assert not unrelayed, f"miDataworks J-Lens routes with neither a relay nor an exemption: {sorted(unrelayed)}"
