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
          "request_jlens_override", "revoke_jlens_override", "list_jlens_overrides",
          "start_jlens_pass_at_k", "get_jlens_pass_at_k",
          "publish_jlens_artifact", "export_jlens_handoff", "list_jlens_handoffs", "get_jlens_handoff",
          # ENH-016 055 (FTASKS 6.1): the price check, the corpus band and the steering comparison.
          "jlens_price_check", "measure_jlens_corpus_band", "list_jlens_corpus_bands", "run_jlens_steering_comparison",
          "get_jlens_steering_comparison", "list_jlens_steering_comparisons", "propose_jlens_steering_concepts"}

#: Back-quoted words that are arguments or values, not tools or codes.
FIELDS = {"artifact_construction", "corpus_construction", "stop_rule", "control_seed", "reference_commit", "approval_request_id", "replication_report_id",
          "legacy-unbound", "gate", "next", "reason", "slug", "allow_quality_regression",
          "record_key", "readiness", "document", "handoff", "stale", "acknowledge_unvalidated", "field", "rule",
          # 053: answer and argument fields the topic names (the plan, the band report's two sets, the chunk pin)
          "plan", "chunk_n_inputs",
          # 053 D-053-A: the automatic grouped fit's answer fields
          "task_id", "groups", "coincide", "prompts_source", "disjoint_from_fit_corpus", "comparison",
          # jlens_document_wrong_route names the right route in its answer
          "route",
          # debt A: the merge's fitter-code digest, and the live writers a jlens_part_being_written refusal names
          "fitter_code", "task_ids",
          # 2026-12-15: a continuation across a fitter change records the chain; the parts listing flags it
          "fitter_code_chain", "spans_fitter_versions",
          # 2026-12-15: a publishing fit keeps its state as the part pub-<lens id> (answer and listing fields)
          "state_part", "published_lens_id",
          # 2026-12-15: a running fit's convergence reading on its task record
          "progress_detail", "prompts_seen", "total_prompts", "last_delta", "convergence_delta", "delta_ratio",
          "converged", "projected_converged_at_prompt",
          # 055 route A: the sweep's lens selector and override arguments, its answer fields, the proposer's reason
          "artifact_id", "acknowledge_ungated", "override_reason", "lens_id", "has_bands", "items",
          "workspace_class", "unknown", "logit_lens_only",
          # 055 ranking (2026-12-17): the proposer's ranked answer, its evidence components and its filters
          "ranking.method", "jlens_readout_evidence_v1", "score", "rank", "evidence", "concentration",
          "lens_agreement", "label_agreement", "ranking.uses_bands", "min_score", "limit", "below_min_score"}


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
    from src.core.config import RUNTIME_KEYS

    unknown = names - live - set(CODES) - FIELDS - set(RUNTIME_KEYS)  # a runtime setting is named by its live key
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
