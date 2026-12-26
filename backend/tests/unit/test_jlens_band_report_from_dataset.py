"""Part C gap 6 (2026-12-13): `compute_jlens_band_report` took only pasted prompts. It now takes a miWorkbench dataset
(`dataset_id`, with split/column) or a miDataworks version (`dataset_version`), sampled by the fit's own samplers
(`_sample_dataset_prompts`, `_sample_version_prompts`), with a count and a seed.

The route is called as FastAPI calls it; the sampler is replaced by a recorder (it reads the database) so the test
asserts WHICH sampler is called, with what, how often, and that its prompts and name reach the task.
Controls: route not calling the sampler -> red; tool not sending dataset_id -> red.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.unit.test_jlens_mcp_gaps_readout_gate import REPO, _Db, _dispatch, two_lenses  # noqa: F401


@pytest.mark.parametrize("source, sampler", [
    ({"dataset_id": "ds_1", "n_prompts": 60, "sample_seed": 7, "min_chars": 600}, "_sample_dataset_prompts"),
    ({"dataset_version": {"version_id": "v_1"}}, "_sample_version_prompts"),
])
def test_a_dataset_is_sampled_and_its_prompts_reach_the_task(two_lenses, monkeypatch, source, sampler):  # noqa: F811
    from src.api.v1.endpoints import jlens as routes

    calls = _dispatch(monkeypatch, routes)
    sampled = []

    async def fake(db, request):
        sampled.append(request)
        return ["p1", "p2"], "owt-2docs-2000chars-seed7", {"kind": "dataset"}

    monkeypatch.setattr(routes, sampler, fake)
    db = _Db(SimpleNamespace(id="m_1", repo_id=REPO, name=REPO))
    req = routes.BandReportRequest(model_id="m_1", control_seed=1, **source)
    asyncio.run(routes.compute_band_report(req, db))
    assert len(sampled) == 1 and sampled[0] is req
    assert len(calls) == 1
    assert calls[0]["prompts"] == ["p1", "p2"]
    assert calls[0]["prompts_source"] == "owt-2docs-2000chars-seed7"


def test_inline_prompts_still_work_and_two_sources_are_refused():
    from pydantic import ValidationError

    from src.api.v1.endpoints.jlens import BandReportRequest

    assert BandReportRequest(model_id="m", control_seed=1, prompts=["x"]).prompts == ["x"]
    with pytest.raises(ValidationError):
        BandReportRequest(model_id="m", control_seed=1, prompts=["x"], dataset_id="ds")
    with pytest.raises(ValidationError):
        BandReportRequest(model_id="m", control_seed=1)


def test_the_tool_sends_the_dataset():
    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as tools
    from tests.support.fake_clients import workbench_over

    class Rec:
        def __init__(self):
            self.calls = []

        async def post(self, path, json_body=None, **kw):
            self.calls.append((path, json_body))
            return {"task_id": "t", "model_id": "m_1", "queue": "extraction", "lens_id": None}

    rec = Rec()
    mcp = MCPServer("t")
    tools.register(mcp, workbench_over(rec), MCPSettings(auth_token="x" * 32, _env_file=None))
    asyncio.run(mcp._tool_manager.call_tool("compute_jlens_band_report", {  # noqa: SLF001
        "model_id": "m_1", "control_seed": 3, "dataset_id": "ds_1", "n_prompts": 60, "sample_seed": 7,
        "lens_id": "x@neuronpedia"}, context=None))
    assert rec.calls == [("/jlens/band-report", {
        "model_id": "m_1", "control_seed": 3, "use_artifact": True, "gpu": "auto", "disjoint_from_fit_corpus": "unknown",
        "dataset_id": "ds_1", "n_prompts": 60, "sample_seed": 7, "lens_id": "x@neuronpedia"})]
