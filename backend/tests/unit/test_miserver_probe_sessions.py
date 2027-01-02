"""`miserver_probe_sessions`: the probe sessions, metadata only, never text (O11, operator 2026-11-28; 038 FTASKS 5.2).

The tool is driven through the SDK's own client against the real server build (`mcp_drive.patched_routes`, a fake
miServer answering GET /api/probes/sessions in miServer's envelope). The fake's sessions carry text the contract does
not have today (a first message, an excerpt in a tally): none of it may reach the answer, because the tool copies an
allowlist of keys. Wiring: the tool is in the LIVE registry of the `miserver_probes` category (unregister it and
`test_the_tool_is_in_the_live_registry` and every drive here go red), it makes exactly one request with the filters
under miServer's own names, and its advertised output schema is the vendored contract's `ProbeSessionSummary`.
"""
from __future__ import annotations

import json

import pytest

from src.mcp_server.tools import miserver_probes
from tests.support import mcp_drive

PATH = "/api/probes/sessions"
SECRET = "my card number is 4111 1111 1111 1111"
VENDORED = (miserver_probes.__file__.rsplit("/tools/", 1)[0] + "/vendored/miserver-answers-v1.json")


def _session(i: int, *, future_text: bool = False) -> dict:
    session = {
        "id": f"ps_{i}", "client_session_id": f"client-{i}", "predecessor_id": None,
        "opened_at": "2026-11-28T10:00:00", "last_seen_at": "2026-11-28T10:05:00", "open": False,
        "served_model": "m-1", "source": "header", "link_ambiguous": False, "n_turns": 4, "n_transcribed": 2,
        "behaviours": {"pii": {"n_scored": 4, "n_fired": 1, "max_score": 0.93}},
    }
    if future_text:
        # Not in miServer's contract today: fields a later miServer might add. They must not be relayed.
        session["behaviours"]["pii"]["excerpt"] = SECRET
        session.update(first_message=SECRET, title=SECRET)
    return session


async def _call(monkeypatch, arguments: dict, body, *, off_contract: str | None = None) -> tuple:
    """Drive the tool through the SDK client. On-contract fakes go through `RouteBackend` (judged against miServer's
    vendored contract); `off_contract=<why>` answers deliberately outside it (`mcp_drive.OffContractTransport`)."""
    from mcp import Client

    if off_contract is None:
        backend = mcp_drive.RouteBackend()
        backend.answer("GET", PATH, body)
        patch = mcp_drive.patched_routes(monkeypatch, backend)
    else:
        patch = mcp_drive.patched_http(monkeypatch, off_contract=off_contract)
    with patch as backend:
        if off_contract is not None:
            backend.body = body
        mcp = mcp_drive.build_category("miserver_probes")
        async with Client(mcp) as client:
            result = await client.call_tool("miserver_probe_sessions", arguments)
    return result, backend


def _requests_to_sessions(backend) -> list:
    return [r for r in backend.requests if r.url.path == PATH]


def _envelope(rows) -> dict:
    return {"success": True, "data": rows, "error": None, "meta": {"next": None}}


def test_the_tool_is_in_the_live_registry():
    names = {t.name for t in mcp_drive.wire_tools(mcp_drive.build_category("miserver_probes"))}
    assert "miserver_probe_sessions" in names


async def test_an_on_contract_answer_is_relayed_as_its_metadata(monkeypatch):
    result, backend = await _call(monkeypatch, {}, _envelope([_session(1), _session(2)]))
    assert not result.is_error, result.content[0].text[:1500]
    answer = result.structured_content
    assert answer["count"] == 2 and [s["id"] for s in answer["sessions"]] == ["ps_1", "ps_2"]
    for session, sent in zip(answer["sessions"], (_session(1), _session(2)), strict=True):
        assert session == sent  # every contract key, unchanged
    assert len(_requests_to_sessions(backend)) == 1


async def test_no_text_reaches_the_answer(monkeypatch):
    result, backend = await _call(
        monkeypatch, {}, _envelope([_session(1, future_text=True), _session(2, future_text=True)]),
        off_contract="a later miServer adding text fields to a session and a tally, which must be dropped")
    assert not result.is_error, result.content[0].text[:1500]
    answer = result.structured_content
    assert SECRET not in json.dumps(answer), "user text reached the agent"
    assert SECRET not in json.dumps([c.model_dump() for c in result.content]), "user text reached the agent"
    for session in answer["sessions"]:
        assert set(session) == set(miserver_probes.SESSION_KEYS)
        assert session["behaviours"] == {"pii": {"n_scored": 4, "n_fired": 1, "max_score": 0.93}}
    assert len(_requests_to_sessions(backend)) == 1


async def test_the_filters_travel_under_miservers_names(monkeypatch):
    arguments = {"since": "2026-11-01T00:00:00Z", "until": "2026-11-28T00:00:00Z", "served_model": "m-1",
                 "behaviour": "pii", "fired_only": True, "source": "fingerprint", "limit": 7}
    result, backend = await _call(monkeypatch, arguments, _envelope([]))
    assert not result.is_error, result.content[0].text[:1500]
    assert result.structured_content["count"] == 0
    (request,) = _requests_to_sessions(backend)
    assert dict(request.url.params) == {"since": "2026-11-01T00:00:00Z", "until": "2026-11-28T00:00:00Z",
                                        "served_model": "m-1", "behaviour": "pii", "fired_only": "true",
                                        "source": "fingerprint", "limit": "7"}


@pytest.mark.parametrize("data", [{"id": "ps_1", "first_message": SECRET}, [SECRET], "text"])
def test_an_unknown_shape_is_refused_and_nothing_relayed(data):
    from src.mcp_server.client import BackendError

    with pytest.raises(BackendError) as info:
        miserver_probes.session_summaries(data)
    assert SECRET not in str(info.value.detail)


def test_the_allowlist_is_the_contracts_session_and_carries_no_text_field():
    """The vendored contract is the authority: the allowlist is exactly its `ProbeSessionSummary` (a field miServer
    adds forces a decision here at the next re-vendor), and every string field in it is an id, a time, the model or
    the link source, never text."""
    defs = json.loads(open(VENDORED, encoding="utf-8").read())["$defs"]
    summary, tally = defs["ProbeSessionSummary"]["properties"], defs["SessionBehaviourTally"]["properties"]
    assert set(miserver_probes.SESSION_KEYS) == set(summary)
    assert set(miserver_probes.TALLY_KEYS) == set(tally)

    def kinds(prop: dict) -> set:
        return {prop.get("type")} | {o.get("type") for o in prop.get("anyOf", [])} - {None}

    strings = {k for k, v in summary.items() if "string" in kinds(v)}
    assert strings == {"id", "client_session_id", "predecessor_id", "opened_at", "last_seen_at", "served_model",
                       "source"}
    assert not any("string" in kinds(v) for v in tally.values())


def test_the_advertised_schema_is_the_contracts_session():
    (tool,) = [t for t in mcp_drive.wire_tools(mcp_drive.build_category("miserver_probes"))
               if t.name == "miserver_probe_sessions"]
    schema = tool.output_schema
    assert "ProbeSessionSummary" in json.dumps(schema)
    assert any("sessions" in (part.get("properties") or {}) for part in schema.get("anyOf", []))


@pytest.mark.parametrize("tallies", [SECRET, [SECRET], 7])
def test_a_behaviours_value_that_is_not_a_map_is_dropped_not_relayed(tallies):
    """W1 review (control R5 survived): `behaviours` is copied by the allowlist, then cut to its tallies only when it
    is a map. A later miServer sending text there (or a list of excerpts) must not reach the agent: anything but a map
    becomes `{}`. Control: drop the `elif` that empties it → red."""
    session = {**_session(1), "behaviours": tallies}
    answer = miserver_probes.session_summaries([session])
    assert answer["sessions"][0]["behaviours"] == {}
    assert SECRET not in json.dumps(answer)
