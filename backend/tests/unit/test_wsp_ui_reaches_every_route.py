"""ENH-010 044 FR-16, FR-21 (train W-2): every `/wsp` route the LIVE app serves is called by the operator's page client
(`frontend/src/api/wsp.ts`, with its method), or is named here with the reason the page never calls it.

The route set is read from `app.openapi()["paths"]` (never a list kept here: memory `derive-from-the-registry`); the
client's calls are read from its source, and the read is checked to have found every client method, so a client the
pattern stops matching fails instead of passing. The other link (client ← store ← component) is the frontend's
`api/__tests__/probeClientIsReachable.test.ts`, which derives the `wsp` pair.

Control (record `0xcc/reviews/train_w2_wsp_ui_2026-11-28.md`): delete `listExperiments` from the client → red.
"""
from __future__ import annotations

import re
from pathlib import Path

CLIENT = Path(__file__).resolve().parents[3] / "frontend" / "src" / "api" / "wsp.ts"

#: Routes the page never calls, each with its reason (a decision, not an omission).
NOT_THE_PAGES: dict[tuple[str, str], str] = {
    ("GET", "/api/v1/wsp/bundles/{}"): "the manifest with its file names: miForge's read (agents and the page read "
                                       "the summary)",
    ("GET", "/api/v1/wsp/bundles/{}/summary"): "one bundle's summary; the page lists the probe's bundles, which "
                                               "answers the same view for each",
    ("GET", "/api/v1/wsp/bundles/{}/sensitivity"): "the bundle's live sensitivity: miForge's read at push time; the "
                                                   "page reads each dataset's (`GET /wsp/sensitivity`)",
    ("GET", "/api/v1/wsp/bundles/{}/files/{}"): "the bundle's files: miForge's backend downloads them",
    ("GET", "/api/v1/wsp/experiments/{}"): "one experiment, refreshed: the page lists the probe's experiments, each "
                                           "refreshed the same way (the single read is for an agent following one)",
    ("POST", "/api/v1/wsp/score"): "the scorer: miForge's evaluate calls it; never the page",
}


def _norm(path: str) -> str:
    return re.sub(r"\{[^}]*\}", "{}", path)


def _served() -> set[tuple[str, str]]:
    from src.main import app

    return {(method.upper(), _norm(path)) for path, item in app.openapi()["paths"].items()
            if path.startswith("/api/v1/wsp/") for method in item if method in ("get", "post", "put", "patch", "delete")}


def _client_calls() -> dict[str, tuple[str, str]]:
    text = CLIENT.read_text()
    body = text[text.index("export const wspApi"):]
    entries = re.split(r"\n  (?=[a-zA-Z]+: \()", body)[1:]
    calls = {}
    for entry in entries:
        name = entry.split(":", 1)[0]
        template = re.search(r"`\$\{BASE\}([^`?]*)", entry)
        assert template, f"{name}: no `${{BASE}}…` path found"
        path = "/api/v1/wsp" + re.sub(r"\$\{[^}]*\}", "{}", template.group(1))
        method = re.search(r"method: '([A-Z]+)'", entry)
        calls[name] = (method.group(1) if method else "GET", path)
    return calls


def test_the_client_read_finds_every_method():
    calls = _client_calls()
    assert len(calls) == CLIENT.read_text().count("fetchAPI<") == 13, sorted(calls)  # + importCandidate (ENH-014 PW3a FR-3a.21)


def test_every_client_call_is_a_served_route():
    served = _served()
    stale = {name: call for name, call in _client_calls().items() if call not in served}
    assert stale == {}, stale


def test_every_served_route_is_the_pages_or_named_with_its_reason():
    served = _served()
    called = set(_client_calls().values())
    unreached = sorted(served - called - set(NOT_THE_PAGES))
    assert unreached == [], f"a /wsp route nothing on the page calls, with no reason here: {unreached}"
    assert set(NOT_THE_PAGES) <= served, sorted(set(NOT_THE_PAGES) - served)
    assert not (set(NOT_THE_PAGES) & called), "a route the page calls is also listed as not the page's"
