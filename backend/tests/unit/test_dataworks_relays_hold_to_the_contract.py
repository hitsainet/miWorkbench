"""The `dataworks_*` relays against miDataworks' vendored answer contract (046-3, FTASKS 11.2 and 11.3; FR-046.29).

Every miDataworks route a tool reads (the 19 relays and `register_probe_dataset`'s manifest read), as the one route
walker records it (`route_map.tool_routes`), is an entry of the vendored contract, so the typed schema, the fake
check and the overlays all judge the route miDataworks really serves. And the approval rows of `TOOL_CLASSES` are
derived from the authority: a relay claims an approval (`server_runs`, decided in miDataworks) exactly when its
route's entry carries `x-approval-action` and declares the pending `202`. A row that claimed one with no gate behind
it (`dataworks_resume_detector_send` until 046-3) told an agent to wait for a decision miDataworks never asks for.

Controls (0xcc/reviews/train_w1_2026-11-28.md, part 2):
  give `dataworks_resume_detector_send` its approval row back        → test_a_relay_claims_an_approval_exactly_when_miDataworks_gates_it red
  a relay reads a path miDataworks does not serve                    → test_every_dataworks_read_is_a_contract_route red
"""
from __future__ import annotations

import json
from pathlib import Path

from src.mcp_server.route_map import normalise, tool_routes

CONTRACT = Path(__file__).resolve().parents[2] / "src" / "mcp_server" / "vendored" / "midataworks-answers-v1.json"


def _entries() -> dict[tuple[str, str], dict]:
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    return {(k.split(" ", 1)[0], normalise(k.split(" ", 1)[1])): v for k, v in contract["responses"].items()}


def _reads() -> dict[str, set[tuple[str, str]]]:
    """`{tool: {(METHOD, normalised path)}}` of every miDataworks call a tool makes."""
    out: dict[str, set[tuple[str, str]]] = {}
    for name, routes in tool_routes().items():
        for product, method, path in routes:
            if product == "dataworks":
                out.setdefault(name, set()).add((method, normalise(path)))
    return out


def test_every_dataworks_read_is_a_contract_route():
    reads = _reads()
    relays = sorted(n for n in reads if n.startswith("dataworks_"))
    # 19 (046-3) + 052's 13 existing-tool J-Lens relays + the 6 026 relays published on miDataworks origin/main.
    assert len(relays) == 45, relays  # 38 + 052 4.4 (answers revision 15)
    assert set(reads) == {*relays, "register_probe_dataset"}, sorted(reads)
    entries = _entries()
    missing = {name: sorted(f"{m} {p}" for m, p in found - set(entries)) for name, found in reads.items()
               if found - set(entries)}
    assert not missing, missing


def test_a_relay_claims_an_approval_exactly_when_miDataworks_gates_it():
    from src.mcp_server.tool_classes import TOOL_CLASSES

    entries = _entries()
    for name, found in sorted(_reads().items()):
        if not name.startswith("dataworks_"):
            continue
        gated = any(entries[r].get("x-approval-action") and "202" in entries[r] for r in found)
        row = TOOL_CLASSES[name]
        assert bool(row.approval) == gated, (name, row.approval, sorted(found))
        if gated:
            assert (row.approval, row.decide_in) == ("server_runs", "midataworks"), name
    gated = sorted(n for n, r in TOOL_CLASSES.items() if n.startswith("dataworks_") and r.approval)
    assert gated == ["dataworks_delete_version", "dataworks_publish_version", "dataworks_send_detector_set",
                     "dataworks_start_label_run"], gated
