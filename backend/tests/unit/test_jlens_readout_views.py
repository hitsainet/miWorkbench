"""Part C gap 8 (2026-12-13): readout results were 300-750 KB, too large for MCP. `GET /jlens/readout/{id}` takes
`detail=summary` (per layer the top-k tokens and the requested tokens' ranks, last position by default) and pages the
full readout; with no parameters it answers the whole readout as the panel reads it. `get_jlens_readout` defaults to
summary.

Controls: route ignoring `detail` -> red; tool sending no `detail` -> red.
"""
from __future__ import annotations

import asyncio
import json

import pytest

LAYERS = list(range(32))
TOP_N = 20


def _readout(n_positions=30):
    tokens = []
    for p in range(n_positions):
        rows = [[f" tok{p}_{l}_{k}" for k in range(TOP_N)] for l in LAYERS]
        rows[21][3] = " Kansas"
        probs = [[round(1.0 / (k + 2), 6) for k in range(TOP_N)] for _ in LAYERS]
        tokens.append({"kind": "token", "position": p, "token": f"w{p}", "id": p, "is_generated": False,
                       "results": [{"type": "JACOBIAN_LENS", "top_tokens": rows, "top_probs": probs}]})
    meta = {"kind": "meta", "model": "org/m", "types": ["JACOBIAN_LENS"], "layers_by_type": {"JACOBIAN_LENS": LAYERS},
            "top_n": TOP_N, "prompt_len": n_positions}
    return {"meta": meta, "tokens": tokens}


@pytest.fixture
def finished(monkeypatch):
    from src.core.celery_app import celery_app

    info = _readout()

    class _R:
        state = "SUCCESS"

        def __init__(self, *_a, **_k):
            self.info = info

    monkeypatch.setattr(celery_app, "AsyncResult", _R)
    return info


def _call(**kw):
    from src.api.v1.endpoints.jlens import readout_result

    defaults = dict(detail="full", top_k=5, tokens=None, positions=None, position_offset=0, position_limit=None)
    return asyncio.run(readout_result("t-1", **{**defaults, **kw}))


def test_full_is_the_whole_readout_as_before(finished):
    out = _call()
    assert out.summary is None and out.page is None and len(out.readout.tokens) == 30
    assert len(out.model_dump_json()) > 300_000  # the size that was too large for MCP


def test_summary_is_small_and_carries_ranks(finished):
    out = _call(detail="summary", tokens=["Kansas", "absent"])
    assert out.readout is None
    body = out.summary
    assert len(json.dumps(body)) < 20_000
    (pos,) = body["positions"]
    assert pos["position"] == 29  # the last by default
    jl = pos["by_type"]["JACOBIAN_LENS"]
    assert [x["layer"] for x in jl["layers"]] == LAYERS and all(len(x["top"]) == 5 for x in jl["layers"])
    assert jl["ranks"]["Kansas"][21] == 3 and jl["ranks"]["Kansas"][0] is None
    assert set(jl["ranks"]["absent"]) == {None}
    assert body["rank_depth"] == TOP_N and body["total_positions"] == 30


def test_full_pages(finished):
    out = _call(position_offset=10, position_limit=5)
    assert [t.position for t in out.readout.tokens] == [10, 11, 12, 13, 14]
    assert out.page == {"offset": 10, "limit": 5, "returned": 5, "total_positions": 30}
    out = _call(positions=[-1])
    assert [t.position for t in out.readout.tokens] == [29]


def test_the_tool_defaults_to_summary_and_sends_its_arguments():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as tools
    from tests.support.fake_clients import workbench_over
    from tests.unit.test_mcp_gpu_ops import Recorder, _call as call_tool

    rec = Recorder({"/jlens/readout/t-1": {"task_id": "t-1", "status": "PENDING", "stage": None, "readout": None,
                                           "error": None, "summary": None, "page": None}})
    mcp = MCPServer("t")
    tools.register(mcp, workbench_over(rec), MCPSettings(auth_token="x" * 32, _env_file=None))
    call_tool(mcp._tool_manager, "get_jlens_readout", task_id="t-1", tokens=["Kansas"])  # noqa: SLF001
    call_tool(mcp._tool_manager, "get_jlens_readout", task_id="t-1", detail="full", position_limit=4)  # noqa: SLF001
    assert rec.calls == [
        ("GET", "/jlens/readout/t-1", {"detail": "summary", "top_k": 5, "tokens": ["Kansas"]}),
        ("GET", "/jlens/readout/t-1", {"detail": "full", "position_limit": 4}),
    ]


@pytest.mark.parametrize("kw", [{}, {"detail": "summary"}, {"position_limit": 3}],
                         ids=["full", "summary", "full_paged"])
def test_every_success_answer_validates_against_the_advertised_output_schema(finished, kw):
    """Live 2026-12-13: `get_jlens_readout` failed client-side with "data/summary must be string,object" because the
    route's SUCCESS answer carries `summary: null` (and `page`/`stage: null`) while the advertised schema typed
    `summary` from the generator's SHARED fallback. The real route's body, as JSON, must validate against the tool's
    advertised `outputSchema` (the one the SDK client checks) for every SUCCESS shape.

    Control: drop `summary` from `ReadoutResult` (or put the SHARED `summary` type back in output_schemas.json) -> red.
    """
    import jsonschema

    from src.mcp_server.tool_classes import output_schema

    body = json.loads(_call(**kw).model_dump_json())
    assert body["status"] == "SUCCESS" and body["stage"] is None
    assert (body["summary"] is None) == (kw.get("detail") != "summary")
    schema = output_schema("get_jlens_readout")
    errors = [e.message[:200] for e in jsonschema.Draft202012Validator(schema).iter_errors(body)]
    assert errors == []
