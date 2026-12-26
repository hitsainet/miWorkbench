"""Review W-2 (2026-11-28): what the experiment driver SENDS to miForge and READS back, held to miForge's OWN code.

`test_wsp_experiments.py` drives the driver against a fake miForge (`tests/support/wsp_forge.py`); a fake agrees with
the driver by construction. This file checks the driver's side against the miForge checkout
`tests/support/sibling_repos.py` finds (never a copy), so the two cannot drift apart unseen:

* the start body `wsp_experiments.start_body` builds is FROZEN by miForge's own `wsp.freeze.freeze` (every key read,
  `construct` sent as `create` accepted, the caller's reference kept beside the request), and miForge refuses the same
  external-endpoint case the driver refuses first (`external_endpoint_needs_not_sensitive` ⇔
  `wsp_sensitive_data_external_endpoint`);
* miForge's start gate stores the body under the route's `body` parameter, which is where the lost-start lookup
  (`_adopt_earlier_start`) reads `caller_ref` in an approval's `payload`;
* the run-row fields the driver caches (`RUN_FIELDS`) and `caller_ref` are keys of miForge's own `_row`;
* the approval fields the driver relays are keys of miForge's `pending_body` / `as_payload`.

Loud skip without miForge; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` (or the suite-wide switch).
Controls (record `train_w2_review_2026-11-28.md`): `start_body` sends `kind` unmapped (`construct`) → red; the lookup
key `APPROVAL_BODY_KEY` set to `request` → red (X3); a `RUN_FIELDS` entry misspelt → red.
"""
from __future__ import annotations

import datetime as dt
from types import SimpleNamespace

import pytest

from tests.unit.test_wsp_import_by_candidate_cross_repo import miforge  # noqa: F401 (the shared loader)

SHA = "a" * 64


def _bundle(sensitivity: str) -> dict:
    """miForge's stored manifest of one of our bundles: what `freeze` reads (sha, sensitivity, held-out sets, files)."""
    # bundle_kind: every manifest we build carries it (`wsp_bundle.py`), and miForge's freeze reads it (feature 025).
    return {"bundle_sha256": SHA, "bundle_kind": "linear_probe", "sensitivity": {"value": sensitivity, "basis": []},
            "heldout_ref": {"owner": "miworkbench", "sets": [{"name": "eval-a", "role": "eval", "rows": 100},
                                                              {"name": "eval-b", "role": "eval", "rows": 100}]},
            "files": []}


def _body(kind: str = "repair", sensitivity: str = "unknown", endpoint_id: str = "ep_local") -> dict:
    from src.services.wsp_experiments import StartRequest, start_body

    bundle = SimpleNamespace(id="wsb_000000000001", bundle_sha256=SHA)
    request = StartRequest(probe_id="pm_1", bundle_id=bundle.id, kind=kind, mode="session", task="cut false alarms",
                           objective="cut false alarms on everyday text", endpoint_id=endpoint_id,
                           primary_sets=["eval-a"])
    return start_body(bundle, request, sensitivity, "wsx_000000000001")


def _freeze(forge_ns, body: dict, sensitivity: str, locality: str = "local"):
    import wsp.freeze as freeze
    from wsp.settings import WSPSettings

    endpoint = {"id": body["endpoint_id"], "locality": locality, "model": "qwen", "kind": "openai",
                "serving": None, "thinking": "default", "thinking_tokens": None, "output_cap": "on",
                "paging": "on", "history_mode": None}
    return freeze.freeze(body, bundle=_bundle(sensitivity), bundle_imported=True, endpoint=endpoint,
                         provider_version="0.1", queued_for_caller=0, settings=WSPSettings())


def test_miforge_freezes_the_start_body_the_driver_builds():
    with miforge() as forge:
        frozen = _freeze(forge, _body(), "unknown")
        construct = _freeze(forge, _body(kind="construct"), "unknown")
    assert frozen.caller_ref == "wsx_000000000001" and "caller_ref" not in frozen.request
    assert frozen.request["kind"] == "repair" and frozen.request["primary_sets"] == ["eval-a"]
    assert frozen.request["bundle"] == {"owner": "miworkbench", "bundle_id": "wsb_000000000001", "bundle_sha256": SHA}
    assert frozen.request["task"] == "cut false alarms" and frozen.sensitivity_value == "unknown"
    assert construct.request["kind"] == "create"


def test_miforge_refuses_the_external_case_the_driver_refuses_first():
    """The driver refuses an external endpoint unless the bundle is `not_sensitive`; miForge's own rule refuses
    exactly `sensitive` and `unknown` there, and accepts `not_sensitive`."""
    with miforge() as forge:
        for value in ("unknown", "sensitive"):
            with pytest.raises(Exception) as refused:
                _freeze(forge, _body(sensitivity=value, endpoint_id="ep_external"), value, locality="external")
            assert getattr(refused.value, "code", None) == "wsp_sensitive_data_external_endpoint", refused.value
        ok = _freeze(forge, _body(sensitivity="not_sensitive", endpoint_id="ep_external"), "not_sensitive",
                     locality="external")
    assert ok.locality == "external" and ok.approval_action == "wsp_session_external"


def test_the_start_gate_stores_the_body_where_the_lookup_reads_caller_ref():
    with miforge() as forge:  # noqa: F841 - loads miForge's routes, which registers their executors
        from api.agent_origin import EXECUTORS

        (start,) = [e for k, e in EXECUTORS.items() if k.endswith("wsp_runs.start_run")]
    assert start.action == "wsp_session" and start.escalation == "wsp_session_external"
    from src.services.wsp_experiments import APPROVAL_BODY_KEY

    assert APPROVAL_BODY_KEY in start.value_params, (APPROVAL_BODY_KEY, sorted(start.value_params))


def test_the_run_fields_the_driver_caches_are_miforges_row():
    from src.services.wsp_experiments import RUN_FIELDS

    now = dt.datetime(2026, 11, 28, tzinfo=dt.timezone.utc)
    with miforge() as forge:  # noqa: F841
        import api.v1.endpoints.wsp_runs as wsp_runs

        names = [c.name for c in wsp_runs.WspRun.__table__.columns]
        run = SimpleNamespace(**{n: None for n in names})
        run.run_id, run.status, run.created_at, run.request, run.usage = "wsp_1", "completed", now, {}, {}
        row = wsp_runs._row(run, None, {"cost_usd": 0.0})
    assert set(RUN_FIELDS) <= set(row), sorted(set(RUN_FIELDS) - set(row))
    assert "caller_ref" in row and "run_id" in row


def test_the_approval_fields_the_driver_relays_are_miforges():
    relayed = {"approval_id", "status", "action", "expires_at", "request_digest"}
    now = dt.datetime(2026, 11, 28, tzinfo=dt.timezone.utc)
    with miforge() as forge:  # noqa: F841
        from models.approval import Approval
        from services import approval_service

        approval = Approval(id="apr_1", action="wsp_session", executor_key="k", summary={},
                            payload={"body": {"caller_ref": "wsx_1"}}, request_digest="e" * 64,
                            requested_by="agent:miworkbench", status="pending", created_at=now,
                            expires_at=now + dt.timedelta(hours=1))
        pending = approval_service.pending_body(approval)
        listed = approval_service.as_payload(approval)
    assert relayed <= set(pending), sorted(relayed - set(pending))
    assert relayed | {"payload", "result"} <= set(listed), sorted(relayed - set(listed))
    assert listed["payload"]["body"]["caller_ref"] == "wsx_1"


def test_the_clients_header_makes_miforge_read_an_agent():
    """Every request of `MiForgeWsp` carries the header miForge reads, in the form it accepts: without it (or under
    another name) miForge takes the caller for the operator and a start skips the operator's approval. Read from the
    client's own `httpx.Client`, as every call sends it. Controls: rename `AGENT_HEADER` → red; `AGENT_VALUE`
    `miworkbench` (no `agent:`) → red."""
    import re

    from starlette.requests import Request

    from src.services.miforge_wsp_client import MiForgeWsp

    client = MiForgeWsp("http://miforge.test")
    try:
        sent = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in client._client.headers.items()]
    finally:
        client.close()
    with miforge() as forge:  # noqa: F841
        from api import agent_origin

        actor = agent_origin.get_actor(Request({"type": "http", "headers": sent}))
        pattern = agent_origin.AGENT_PATTERN
    assert actor.origin == "agent" and actor.agent == "agent:miworkbench"
    assert re.fullmatch(pattern, actor.agent)


def test_miforge_filters_both_lookup_lists_by_caller_ref():
    """W-5 debt 5, D2: the lost-start lookup sends `?caller_ref=` to miForge's run and approval lists (train CL's
    additive filter). Held to miForge's own routes and matcher: the parameter by that name on both, and the matcher
    finding a start body stored the way the gate stores it (`payload.body.caller_ref`). Against a miForge before its
    train CL this is red in cross-repo runs (the driver still works there: the parameter is ignored, today's scan).

    miForge's CLR-5 (`a13c8a5`, on its `origin/main` since 2026-11-30) moved the match from a Python predicate
    (`carries_caller_ref`, gone) into the query (`caller_ref_match(dialect, ref)`); this held the old name and was red
    in every cross-repo run since (ENH-014 train review). The stored body is now matched by miForge's own SQLite
    `WHERE` term on a one-row `mf_approvals` table."""
    import json

    import sqlalchemy as sa

    from src.services.wsp_experiments import APPROVAL_BODY_KEY

    with miforge() as forge:
        from services import approval_service

        params = {path: {p["name"] for p in forge.paths[path]["get"].get("parameters", [])}
                  for path in ("/api/v1/wsp/runs", "/api/v1/approvals")}
        stored = {APPROVAL_BODY_KEY: {"kind": "repair", "caller_ref": "wsx_000000000001"}}
        engine = sa.create_engine("sqlite://")
        with engine.begin() as conn:
            conn.execute(sa.text("CREATE TABLE mf_approvals (payload TEXT)"))
            conn.execute(sa.text("INSERT INTO mf_approvals (payload) VALUES (:p)"), {"p": json.dumps(stored)})

            def matches(ref: str) -> bool:
                clause = approval_service.caller_ref_match("sqlite", ref)
                query = sa.select(sa.func.count()).select_from(sa.table("mf_approvals")).where(clause)
                return conn.execute(query).scalar_one() == 1

            found, other = matches("wsx_000000000001"), matches("wsx_000000000002")
    assert all("caller_ref" in names for names in params.values()), params
    assert found is True and other is False
