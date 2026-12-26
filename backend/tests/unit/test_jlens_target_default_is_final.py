"""The J-Lens fit's default target layer is `final` at every public entry point.

Operator decision 2026-12-13, superseding D57's default clause: a final-target Llama-3.1-8B fit matched the
Neuronpedia public lens built with the reference fitter (anthropics/jacobian-lens 581d398, default final), top-64
overlap 0.91-0.99, where the penultimate refit reached 0.020 at L30. `penultimate` stays selectable.

Read from the LIVE registries (the FastAPI app's routes and `build_server()`'s tools), not the modules' source.
"""
from __future__ import annotations

import inspect

import pytest

from src.core import legacy_names
from src.mcp_server.config import MCPSettings
from src.mcp_server.server import build_server


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setenv("MISERVER_API_URL", "http://miserver.test")
    legacy_names.reset()
    yield
    legacy_names.reset()


def _openapi():
    from src.main import app

    return app.openapi()


def test_fit_route_body_defaults_to_final():
    o = _openapi()
    ref = o["paths"]["/api/v1/jlens/fit"]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
    body = o["components"]["schemas"][ref.rsplit("/", 1)[1]]
    assert body["properties"]["target_layer"]["default"] == "final"
    assert set(body["properties"]["target_layer"]["enum"]) == {"final", "penultimate"}


def test_cost_estimate_route_defaults_to_final():
    params = {p["name"]: p for p in _openapi()["paths"]["/api/v1/jlens/cost-estimate"]["get"]["parameters"]}
    assert params["target_layer"]["schema"]["default"] == "final"


@pytest.mark.parametrize("tool", ["fit_jlens_artifact", "jlens_cost_estimate"])
def test_mcp_tool_defaults_to_final(tool):
    settings = MCPSettings(tool_categories="jlens", allow_anonymous=True, _env_file=None)
    mcp, _ = build_server(settings, stdio=True)
    tools = {t.name: t for t in mcp._tool_manager.list_tools()}  # noqa: SLF001
    prop = tools[tool].parameters["properties"]["target_layer"]
    assert prop["default"] == "final"


def test_fitter_and_task_chain_default_to_final():
    from src.ml.jlens_fitter import JacobianFitter
    from src.services.jlens_fit_plan import resolve_all_layers
    from src.services.jlens_model_registry import estimate_fit_working_mb
    from src.workers import jlens_fit_tasks

    for fn in (JacobianFitter.__init__, resolve_all_layers, estimate_fit_working_mb, jlens_fit_tasks._config_yaml):
        assert inspect.signature(fn).parameters["target_layer"].default == "final", fn.__qualname__
    task = getattr(jlens_fit_tasks.fit_jlens_artifact, "run", jlens_fit_tasks.fit_jlens_artifact)
    assert inspect.signature(task).parameters["target_layer"].default == "final"
    # Behaviour, not only the signature: omitted target covers every layer (the final block is fittable).
    assert resolve_all_layers(4) == [0, 1, 2, 3]
    assert resolve_all_layers(4, "penultimate") == [0, 1, 2]
