"""The two miForge readers, typed from the vendored contracts and driven through the SDK client (046 MF6, FR-046.33).

`gpu_preflight`'s three blocks are typed from their producers' contracts (operator decision Q2): miWorkbench's card
and jobs from its own `/operations/*` entries, miServer's from `/api/health/detailed` and `/api/health/gpus`, and
miForge's run rows as miForge's `RunRow`, through `ContractRef` (`scripts/output_overlays.py`). Here the REAL tool runs
over whole fake answers of every route it reads (each judged by the fake check), the SDK client validates the answer
against the advertised schema, and each block's keys must be its variant's fields exactly: a block that gains a key
the overlay does not declare, or loses one it requires, is red.

Controls (0xcc/reviews/train_w1_2026-11-28.md, part 2):
  set `miforge` back to `dict[str, Any]` in `GpuPreflight`                → test_gpu_preflight_miforge_block_is_typed red
  project the run rows (`{"run_id": r["run_id"]}`) in `miforge_block`       → test_every_block_is_its_variant red
  drop `candidate` from `ImportPendingByCandidate`                          → test_the_import_by_candidate_answer_is_typed red
"""
from __future__ import annotations

import pytest

from tests.support import mcp_drive

GPU = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57"


def _server():
    from src.mcp_server.config import MCPSettings
    from src.mcp_server.server import build_server

    mcp, _ = build_server(MCPSettings(tool_categories="jobs,wsp", allow_anonymous=True, _env_file=None,
                                      miforge_api_url_override="http://miforge.invalid",
                                      **mcp_drive.placeholder_overrides()), stdio=True)
    return mcp


def _routes(backend, *, forge_total=None):
    from tests.support.answer_samples import sample
    from tests.support.fake_clients import workbench_answer
    from tests.support.miforge_fakes import run_row, runs_answer
    from tests.support.miserver_fakes import _contract as miserver_contract

    status = workbench_answer("GET", "/api/v1/operations/gpu-status", {"cards": [], "reason": None})
    jobs = workbench_answer("GET", "/api/v1/operations/active-jobs", {"jobs": [], "errors": []})
    backend.answer("GET", "/api/v1/operations/gpu-status", status)
    backend.answer("GET", "/api/v1/operations/active-jobs", jobs)
    contract = miserver_contract()
    detailed = sample({"$ref": "#/$defs/DetailedHealthResponse"}, contract)
    card = {**sample({"$ref": "#/$defs/GpuCardMemory"}, contract), "uuid": GPU.lower()}
    gpus = {**sample({"$ref": "#/$defs/GpuMemoryResponse"}, contract), "cards": [card]}
    backend.answer("GET", "/api/health/detailed", detailed)
    backend.answer("GET", "/api/health/gpus", gpus)
    rows = [run_row("run_a", "running"), run_row("run_b", "running")]
    backend.answer("GET", "/api/v1/runs", runs_answer(rows, "running", total=forge_total))


def _variant_fields(model) -> tuple[set, set]:
    return set(model.model_fields), {k for k, f in model.model_fields.items() if f.is_required()}


@pytest.fixture
def preflight(monkeypatch):
    with mcp_drive.patched_routes(monkeypatch) as backend:
        _routes(backend)
        result = mcp_drive.call(_server(), "gpu_preflight", {"gpu": GPU})  # the SDK client validates the answer
    assert not result.is_error, result.content[0].text[:500]
    return result.structured_content


def test_every_block_is_its_variant(preflight):
    from scripts.output_overlays import PreflightMiForge, PreflightMiServer, PreflightWorkbench

    for key, model in (("miforge", PreflightMiForge), ("millm", PreflightMiServer),
                       ("mistudio", PreflightWorkbench)):
        fields, required = _variant_fields(model)
        block = preflight[key]
        assert required <= set(block) <= fields, (key, sorted(set(block) ^ fields))
    assert preflight["miforge"]["active_runs"][0]["run_type"] == "lora_sft"  # miForge's rows verbatim
    assert preflight["millm"]["card"]["uuid"] == GPU.lower()


def test_gpu_preflight_miforge_block_is_typed():
    """The advertised schema types the block from miForge's contract: each run row is `miforge.RunRow`, whose
    required keys miForge always sends."""
    from src.mcp_server.tool_classes import load_output_schemas

    schema = load_output_schemas()["gpu_preflight"]
    reachable = schema["$defs"]["PreflightMiForge"]
    assert reachable["properties"]["active_runs"]["items"] == {"$ref": "#/$defs/miforge.RunRow"}
    assert set(schema["$defs"]["miforge.RunRow"]["required"]) >= {"run_id", "status", "run_type"}
    assert {"active_run_count", "truncated"} <= set(reachable["required"])


def test_a_run_row_missing_a_required_field_is_refused():
    """FR-046.33 AC: one required `RunRow` field removed from the answer is refused by the schema."""
    from src.mcp_server.tool_classes import load_output_schemas
    from tests.unit.test_mcp_typed_output_schemas import _validator

    schema = load_output_schemas()["gpu_preflight"]
    from tests.support.miforge_fakes import run_row

    block = {"configured": True, "reachable": True, "active_runs": [run_row("r", "running")],
             "active_run_count": 1, "truncated": False}
    part = {"$defs": schema["$defs"], "$ref": "#/$defs/PreflightMiForge"}
    assert not list(_validator(part).iter_errors(block))
    cut = {**block, "active_runs": [{k: v for k, v in run_row("r", "running").items() if k != "run_type"}]}
    assert list(_validator(part).iter_errors(cut))


def test_the_import_by_candidate_answer_is_typed():
    """`import_wsp_candidate`'s pending answer by candidate id carries `candidate`, typed field by field from miForge's
    candidate summary; the refusal before filing and the `unavailable` answer validate too."""
    from src.mcp_server.tool_classes import load_output_schemas
    from tests.unit.test_mcp_typed_output_schemas import _validator

    schema = load_output_schemas()["import_wsp_candidate"]
    pending = {"approval_request_id": "apr_1", "status": "pending_approval", "hint": "h",
               "candidate": {"candidate_id": "wspc_31853e0db322", "run_id": "wsp_c142ae55c756",
                             "bundle_base_sha256": "b" * 64, "patch_sha256": "c" * 64, "verdict": "regressed"}}
    refused = {"refused": "contract_mismatch", "reason": "r", "filed": False, "note": "n", "tool": "import_wsp_candidate",
               "miforge_route": "GET /api/v1/wsp/candidates/{candidate_id}", "contract": "miforge-answers-v1.json",
               "contract_revision": 5, "pointer": "/"}
    for answer in (pending, refused, {"unavailable": "miforge", "reason": "r", "filed": False}):
        assert not list(_validator(schema).iter_errors(answer)), answer
    [variant] = [part for part in schema["anyOf"] if "candidate" in part.get("properties", {})]
    assert "candidate" in variant["required"] and variant["properties"]["candidate"] == {
        "$ref": "#/$defs/ResolvedCandidate"}
    # ENH-014 PW3a FR-3a.0 (Q-A1 (a)): output schemas carry no `description` (train review: this pin still expected
    # one, so it was red in every run of this file since the integration; no T0 set held it).
    assert schema["$defs"]["ResolvedCandidate"]["properties"]["verdict"] == {"type": "string"}
