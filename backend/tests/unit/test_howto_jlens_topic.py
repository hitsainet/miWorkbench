"""050 FR-050.33 (FTASKS 8.2): `miworkbench_howto` has topic `jlens`; every tool it names is LIVE, and it teaches the
gate chain (fit, validate, band report, replication, gate, use) and every gate refusal with its `next`.

Read from the live registry (`live_input_schemas`, the built server) and the live error-code table, never from a
hand-kept list of tool names. Negative controls (050 controls file, P8): the topic's `TOPICS` row removed -> the
lookup test red; a tool's registration line removed -> the live test red.
"""
from __future__ import annotations

import re

from src.core.error_codes import CODES
from src.mcp_server.tools import howto
from src.services.jlens_next import JLENS_NEXT
from tests.support import mcp_drive
from tests.support.next_calls import live_input_schemas

#: What the topic must teach: the chain's tools, by step, and the 050 tools.
TAUGHT = {"fit_jlens_artifact", "validate_jlens_artifact", "compute_jlens_band_report", "start_jlens_replication_run",
          "list_jlens_replication_reports", "get_jlens_replication_report", "record_jlens_gate", "get_jlens_gate",
          "request_jlens_override", "revoke_jlens_override", "list_jlens_overrides"}

#: Back-quoted words that are arguments or values, not tools or codes.
FIELDS = {"artifact_construction", "control_seed", "reference_commit", "approval_request_id", "replication_report_id",
          "legacy-unbound", "gate", "next", "reason"}


def _named(text: str) -> set:
    return set(re.findall(r"`([a-z][a-z0-9_-]+)`", text))


def test_the_topic_resolves_through_the_tool():
    from tests.unit.test_howto_topics import _jobs_server

    result = mcp_drive.call(_jobs_server(), "miworkbench_howto", {"topic": "jlens"})
    assert not result.is_error
    body = result.structured_content
    assert body["topic"] == "jlens" and body["guidance"] == howto.TOPICS["jlens"]


def test_every_named_tool_is_live_and_the_chain_is_taught():
    text = howto.TOPICS["jlens"]
    names = _named(text)
    assert TAUGHT <= names, sorted(TAUGHT - names)
    live = set(live_input_schemas())
    unknown = names - live - set(CODES) - FIELDS
    assert not unknown, sorted(unknown)
    assert TAUGHT <= live, sorted(TAUGHT - live)


def test_every_gate_refusal_is_taught_with_a_live_next():
    text = howto.TOPICS["jlens"]
    # A RESERVED code is sent by no path yet (051-A's six handoff codes wait for 051-B's routes), so the topic does not
    # teach it; it must once its route lands and the reservation is dropped (050-2 review R-2).
    jlens_codes = {c for c, e in CODES.items() if c.startswith("jlens_") and not e.reserved}
    assert jlens_codes, "the error-code table has no jlens_ codes: the guard would check nothing"
    missing = sorted(c for c in jlens_codes if f"`{c}`" not in text)
    assert not missing, missing
    live = set(live_input_schemas())
    for made in JLENS_NEXT.values():  # every tool a refusal's `next` can name is in the topic, and live
        assert f"`{made.tool}`" in text and made.tool in live, made.tool
