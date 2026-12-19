"""Part C gap 4 (2026-12-13): `get_jlens_artifact_document` refused an ACQUIRED lens (409) because its publisher
recorded no corpus or sequence length. It now answers `mistudio.jlens-artifact/v2`: what the source states, each
unknown fact null and named in `recipe.unrecorded`, and the acquisition's source. A fully recorded lens still answers
v1, unchanged (D26).

Control: make `artifact_document` re-raise instead of building v2 -> red.
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

REPO = "meta-llama/Llama-3.1-8B-Instruct"
V2_DOC = {"kind": "mistudio.jlens-artifact/v2", "slug": "x@y", "d_model": 8, "n_layers": 2, "n_vocab": 16,
          "layers": [0], "size_bytes": 64, "validation": {}, "acquired_from": None,
          "recipe": {"model_id": REPO, "target_layer": "penultimate", "attention_gradients": "full",
                     "aggregation": "mean", "corpus": None, "n_prompts": None, "seq_len": None, "dtype": "fp16",
                     "library_versions": {}, "per_layer_applicability": [],
                     "unrecorded": ["corpus", "n_prompts", "seq_len"]}}


def _lens(root: Path, name: str, extra: str = "", upstream=None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "lens_jacobian_lens.pt").write_bytes(b"\0" * 64)
    (d / "config.yaml").write_text(
        f"model: {REPO}\nd_model: 4096\nn_layers: 32\nn_vocab: 128256\ndtype: fp16\n"
        f"fitted_layers: [0, 1, 2]\n{extra}")
    if upstream is not None:
        (d / "acquisition.json").write_text(json.dumps({
            "source": {"repo": "neuronpedia/jacobian-lens", "path": "llama3.1-8b-it/x_jacobian_lens.pt",
                       "revision": "2ae64b40af44"},
            "upstream_config": upstream}))
    return d


def _route(monkeypatch, root, slug):
    from src.api.v1.endpoints import jlens as routes
    from src.services.jlens_artifact_service import JLensArtifactService

    service = JLensArtifactService(root)
    monkeypatch.setattr(routes, "_service", lambda: service)
    return asyncio.run(routes.artifact_document_v2_route(slug))


def test_an_acquired_lens_yields_v2_with_unknowns_named(tmp_path, monkeypatch):
    from src.schemas.jspace_contracts import JLensArtifactDocumentV2

    _lens(tmp_path, "llama-3.1-8b-instruct@neuronpedia", upstream={"model": REPO, "dataset": "Salesforce/wikitext"})
    doc = _route(monkeypatch, tmp_path, "llama-3.1-8b-instruct@neuronpedia")
    assert doc["kind"] == "mistudio.jlens-artifact/v2"
    assert doc["recipe"]["corpus"] == "Salesforce/wikitext"  # stated by the publisher
    assert doc["recipe"]["seq_len"] is None and doc["recipe"]["n_prompts"] is None
    # FR-057.25/.26: an acquired lens whose publisher states no target or positions names them unknown, never a default.
    assert doc["recipe"]["unrecorded"] == ["n_prompts", "seq_len", "target_position_scope",
                                           "source_position_aggregation", "skip_first_positions",
                                           "skip_last_position", "position_aggregation", "target_layer"]
    assert doc["recipe"]["target_layer"] is None
    assert doc["acquired_from"]["repo"] == "neuronpedia/jacobian-lens"
    assert JLensArtifactDocumentV2.model_validate(doc).kind == "mistudio.jlens-artifact/v2"


def test_a_fully_recorded_lens_is_still_v1(tmp_path, monkeypatch):
    _lens(tmp_path, "llama-3.1-8b-instruct", extra="corpus: wikitext\nn_prompts: 200\nseq_len: 128\n"
          "target_layer: final\ntarget_position_scope: all_subsequent\n"
          "source_position_aggregation: mean_over_valid_positions\nskip_first_positions: 16\n"
          "skip_last_position: true\n")
    doc = _route(monkeypatch, tmp_path, "llama-3.1-8b-instruct")
    assert doc["kind"] == "mistudio.jlens-artifact/v1" and "unrecorded" not in doc["recipe"]


def test_missing_dimensions_are_still_refused(tmp_path, monkeypatch):
    from fastapi import HTTPException

    d = _lens(tmp_path, "llama-3.1-8b-instruct@neuronpedia", upstream={})
    (d / "config.yaml").write_text(f"model: {REPO}\nfitted_layers: [0]\n")
    with pytest.raises(HTTPException) as err:
        _route(monkeypatch, tmp_path, "llama-3.1-8b-instruct@neuronpedia")
    assert err.value.status_code == 409


def test_the_v1_route_still_refuses_and_the_tool_reads_v2(tmp_path, monkeypatch):
    from fastapi import HTTPException

    from src.api.v1.endpoints import jlens as routes
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.unit.test_mcp_gpu_ops import Recorder, _call

    _lens(tmp_path, "llama-3.1-8b-instruct@neuronpedia", upstream={})
    service = JLensArtifactService(tmp_path)
    monkeypatch.setattr(routes, "_service", lambda: service)
    with pytest.raises(HTTPException) as err:  # v1 unchanged (D26)
        asyncio.run(routes.artifact_document_route("llama-3.1-8b-instruct@neuronpedia"))
    assert err.value.status_code == 409

    from mcp.server.mcpserver import MCPServer

    from src.mcp_server.config import MCPSettings
    from src.mcp_server.tools import jlens as tools
    from tests.support.fake_clients import workbench_over

    from src.mcp_server.client import BackendError

    rec = Recorder({"/jlens/artifacts/x@y/document": BackendError(409, "the artifact's recipe does not record seq_len"),
                    "/jlens/artifacts/x@y/document-v2": V2_DOC})
    mcp = MCPServer("t")
    tools.register(mcp, workbench_over(rec), MCPSettings(auth_token="x" * 32, _env_file=None))
    _call(mcp._tool_manager, "get_jlens_artifact_document", slug="x@y")  # noqa: SLF001
    assert rec.calls == [("GET", "/jlens/artifacts/x@y/document", {}), ("GET", "/jlens/artifacts/x@y/document-v2", {})]
