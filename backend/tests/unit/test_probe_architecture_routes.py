"""`GET /probe-monitors/architectures` and the architecture refusals of forecast and submit (069 FR-069.2, FR-069.4,
D069-6, D069-14; FTID §4). Every refusal is asserted with ZERO dispatch and ZERO run rows."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from sqlalchemy import select

from src.core import runtime_settings
from src.core.config import settings
from src.ml import probe_architectures as arch
from src.models.probe_monitor import ProbeMonitorRun
from src.services import probe_size
from tests.support.detector_fixtures import dataset_row, model_row, write_split

API = "/api/v1/probe-monitors"
D_MODEL = 8
RESERVED = sorted(arch.RESERVED_ARCHITECTURES)


@pytest.fixture(autouse=True)
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path, raising=False)
    runtime_settings.reset()
    probe_size._MEMO.clear()
    yield tmp_path
    runtime_settings.reset()
    probe_size._MEMO.clear()


@pytest.fixture
def queued(monkeypatch):
    from src.api.v1.endpoints import probe_monitors as ep

    calls = []
    monkeypatch.setattr(ep, "gpu_delay", lambda task, gpu_request=None: (
        lambda **kw: calls.append(kw) or SimpleNamespace(id=f"t_{len(calls)}")))
    return calls


async def _model(session, tmp_path, *, weight_floats=None):
    """A model row whose checkpoint (when `weight_floats` is given) holds exactly that many float32 numbers."""
    row = await model_row(session)
    row.architecture_config = {"hidden_size": D_MODEL, "num_hidden_layers": 2}
    if weight_floats is not None:
        root = tmp_path / "models" / row.id
        root.mkdir(parents=True)
        save_file({"w": torch.zeros(weight_floats)}, str(root / "model.safetensors"))
        row.file_path = str(root)
    else:
        row.file_path = str(tmp_path / "no-such-checkpoint")
    await session.commit()
    return row


async def _view(client, session, tmp_path):
    rows = {"text": [f"row {i} " + "w " * (i % 5) for i in range(40)], "label": [i % 2 for i in range(40)]}
    ds = await dataset_row(session, write_split(tmp_path, rows))
    await session.commit()
    made = await client.post(f"{API}/datasets", json={
        "name": f"view-{ds.id.hex[:6]}", "dataset_id": str(ds.id), "input_column": "text", "label_column": "label",
        "label_mapping": {"1": "positive", "0": "negative"}, "role": "train"})
    assert made.status_code in (200, 201), made.text
    return made.json()


async def _runs(session):
    return (await session.execute(select(ProbeMonitorRun))).scalars().all()


def _mlp_bytes(params=None):
    return arch.definition_bytes_estimate("mlp", params or {}, D_MODEL)


# ── the list ────────────────────────────────────────────────────────────────────────────────────────────────────────


async def test_list_is_the_live_registry(client):
    r = await client.get(f"{API}/architectures")
    assert r.status_code == 200, r.text
    body = r.json()
    entries = {e["type"]: e for e in body["architectures"]}
    assert body["default"] == "linear"
    assert {t for t, e in entries.items() if e["available"]} == set(arch.PROBE_ARCHITECTURES)
    assert {t for t, e in entries.items() if not e["available"]} == set(arch.RESERVED_ARCHITECTURES)
    mlp = entries["mlp"]
    assert mlp["capabilities"] == arch.capabilities_of("mlp").as_dict()
    assert mlp["allowed_rules"] == sorted(arch.PROBE_ARCHITECTURES["mlp"].allowed_rules)
    assert mlp["defaults"] == arch.MlpParams().model_dump()
    assert entries["kernel"]["capabilities"] is None and entries["kernel"]["description"]


# ── refusals, each before any row or dispatch ───────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("name", RESERVED)
async def test_reserved_type_is_refused(client, async_session, data_dir, queued, name):
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent", "config": {"architecture": {"type": name}}}
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, (route, r.text)
        detail = r.json()["detail"]
        assert (detail["code"], detail["type"]) == ("architecture_not_available", name)
    assert queued == [] and await _runs(async_session) == []


async def test_mlp_attention_refused(client, async_session, data_dir, queued):
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent",
            "config": {"architecture": {"type": "mlp"}, "rules": ["mean", "attention"]}}
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, r.text
        assert r.json()["detail"]["code"] == "architecture_rule_unsupported"
        assert r.json()["detail"]["rules"] == ["attention"]
    assert queued == [] and await _runs(async_session) == []


async def test_mlp_sae_variant_refused(client, async_session, data_dir, queued):
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent",
            "config": {"architecture": {"type": "mlp"}, "sae_variant": True}}
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, r.text
        assert r.json()["detail"]["code"] == "architecture_basis_unsupported"
    assert queued == [] and await _runs(async_session) == []


async def test_head_too_large(client, async_session, data_dir, queued):
    """A head whose declared definition exceeds the model's own weight bytes."""
    model = await _model(async_session, data_dir, weight_floats=1_000)
    params = {"hidden_widths": [4096, 4096]}
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent",
            "config": {"architecture": {"type": "mlp", "params": params}}}
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, r.text
        detail = r.json()["detail"]
        assert detail["code"] == "head_too_large"
        assert detail["bytes"] == _mlp_bytes(params) and detail["ceiling"] == 4_000
    assert queued == [] and await _runs(async_session) == []


async def test_ceiling_defaults_to_model_weight_bytes(client, async_session, data_dir, queued):
    """Setting empty, a small model → 422 basis `checkpoint_headers` (the model's tensor bytes, not a constant)."""
    floats = 100_000
    model = await _model(async_session, data_dir, weight_floats=floats)
    assert _mlp_bytes() > floats * 4
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent", "config": {"architecture": {"type": "mlp"}}}
    r = await client.post(f"{API}/runs", json=body)
    assert r.status_code == 422, r.text
    detail = r.json()["detail"]
    assert (detail["code"], detail["basis"], detail["ceiling"], detail["model_weight_bytes"]) == (
        "head_too_large", "checkpoint_headers", floats * 4, floats * 4)
    assert queued == [] and await _runs(async_session) == []


async def test_ceiling_setting_overrides(client, async_session, data_dir, queued):
    small = await _model(async_session, data_dir, weight_floats=100_000)
    view = await _view(client, async_session, data_dir)
    body = {"model_id": small.id, "train_dataset_id": view["id"], "config": {"architecture": {"type": "mlp"}}}
    runtime_settings.apply({"probe_definition_max_bytes": _mlp_bytes() + 1})          # raised → admitted
    r = await client.post(f"{API}/runs", json=body)
    assert r.status_code == 202, r.text
    assert len(queued) == 1
    (run,) = await _runs(async_session)
    assert run.config["architecture"] == {"type": "mlp", "params": arch.MlpParams().model_dump()}
    assert run.config["rules"] == ["mean", "max"]

    large = await _model(async_session, data_dir, weight_floats=10_000_000)
    runtime_settings.apply({"probe_definition_max_bytes": 1_048_576})                  # lowered on a large model
    r = await client.post(f"{API}/runs", json={**body, "model_id": large.id})
    assert r.status_code == 422, r.text
    assert (r.json()["detail"]["code"], r.json()["detail"]["basis"]) == ("head_too_large", "override")
    assert len(queued) == 1 and len(await _runs(async_session)) == 1


async def test_ceiling_unknown_refused(client, async_session, data_dir, queued):
    model = await _model(async_session, data_dir, weight_floats=None)
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent", "config": {"architecture": {"type": "mlp"}}}
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, r.text
        detail = r.json()["detail"]
        assert (detail["code"], detail["basis"]) == ("head_ceiling_unknown", "unknown")
        assert any(step.get("setting") == "probe_definition_max_bytes" for step in detail["next"])
    assert queued == [] and await _runs(async_session) == []


async def test_linear_is_never_ceiling_checked(client, async_session, data_dir, queued):
    """Linear builds v1 with its frozen 2 MiB: no ceiling read, so an unreadable checkpoint changes nothing."""
    model = await _model(async_session, data_dir, weight_floats=None)
    view = await _view(client, async_session, data_dir)
    r = await client.post(f"{API}/runs", json={"model_id": model.id, "train_dataset_id": view["id"],
                                               "config": {"rules": ["mean"]}})
    assert r.status_code == 202, r.text
    assert len(queued) == 1


# ── 069 review: an agent's refused architecture never files (or spends) an approval ─────────────────────────────────


@pytest.mark.gpu_start_preflight
@pytest.mark.parametrize("config, code", [
    ({"architecture": {"type": "mlp"}, "rules": ["mean", "attention"]}, "architecture_rule_unsupported"),
    ({"architecture": {"type": RESERVED[0]}}, "architecture_not_available"),
])
async def test_agent_submit_refused_before_an_approval_is_filed(client, async_session, data_dir, queued,
                                                                 config, code):
    """Review 069-BC (builder's debt): the submit route's architecture refusal ran AFTER `require_consumed_approval`, so
    an agent's refused run filed an approval the operator could approve for nothing, and a re-call spent it. The
    refusal now runs in the start's preflight, inside the gate: the same 422, and no approval row."""
    from sqlalchemy import func

    from src.models.agent_approval import AgentApprovalRequest

    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent", "config": config}
    r = await client.post(f"{API}/runs", json=body, headers={"X-MiStudio-Agent": "miassist"})
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == code
    filed = (await async_session.execute(select(func.count()).select_from(AgentApprovalRequest))).scalar_one()
    assert filed == 0
    assert queued == [] and await _runs(async_session) == []


# ── 070: barrier run requests (FR-070.2; FTID §4) ───────────────────────────────────────────────────────────────────

SMALL_BARRIER = {"per_barrier": {"hidden_widths": [4], "activation": "gelu", "norm": "layernorm"}}


async def _concept_view(client, session, tmp_path, kinds):
    """A train view whose `kind` column is snapshotted; row i is positive when i is odd."""
    n = len(kinds)
    rows = {"text": [f"row {i} " + "w " * (i % 5) for i in range(n)], "label": [i % 2 for i in range(n)],
            "kind": list(kinds)}
    ds = await dataset_row(session, write_split(tmp_path, rows))
    await session.commit()
    made = await client.post(f"{API}/datasets", json={
        "name": f"view-{ds.id.hex[:6]}", "dataset_id": str(ds.id), "input_column": "text", "label_column": "label",
        "label_mapping": {"1": "positive", "0": "negative"}, "role": "train", "group_columns": ["kind"]})
    assert made.status_code in (200, 201), made.text
    return made.json()


def _barrier_body(model, view_id, **params):
    return {"model_id": model.id, "train_dataset_id": view_id,
            "config": {"architecture": {"type": "barrier_mlp", "params": {**SMALL_BARRIER, **params}}}}


async def test_barrier_concept_column_unknown(client, async_session, data_dir, queued):
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    view = await _view(client, async_session, data_dir)
    body = _barrier_body(model, view["id"], concept_column="kind")
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, (route, r.text)
        detail = r.json()["detail"]
        assert (detail["code"], detail["column"]) == ("barrier_concept_column_unknown", "kind")
    assert queued == [] and await _runs(async_session) == []


async def test_barrier_concept_without_rows(client, async_session, data_dir, queued):
    """`c` sits only on negative (even) rows: its barrier would never see an unsafe token."""
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    kinds = ["a", "a", "b", "b", "c", "b"] * 7
    view = await _concept_view(client, async_session, data_dir, kinds)
    body = _barrier_body(model, view["id"], concept_column="kind", training_mode="independent")
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, (route, r.text)
        detail = r.json()["detail"]
        assert (detail["code"], detail["concepts"]) == ("barrier_concept_without_rows", ["c"])
        census = {e["concept"]: (e["rows"], e["unsafe_rows"]) for e in detail["census"]}
        assert census == {"a": (14, 7), "b": (21, 14), "c": (7, 0)}
    assert queued == [] and await _runs(async_session) == []


async def test_barrier_concept_column_sets_k_and_names(client, async_session, data_dir, queued):
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    kinds = ["a", "a", "b", "b"] * 10
    view = await _concept_view(client, async_session, data_dir, kinds)
    body = _barrier_body(model, view["id"], concept_column="kind", training_mode="independent")
    r = await client.post(f"{API}/runs/forecast", json=body)
    assert r.status_code == 200, r.text
    concepts = r.json()["barrier_concepts"]
    assert concepts["concept_column"] == "kind"
    assert [(e["concept"], e["rows"], e["unsafe_rows"]) for e in concepts["census"]] == [("a", 20, 10),
                                                                                        ("b", 20, 10)]
    assert queued == []
    r = await client.post(f"{API}/runs", json=body)
    assert r.status_code == 202, r.text
    (run,) = await _runs(async_session)
    params = run.config["architecture"]["params"]
    assert (params["k"], params["concepts"], params["concept_column"]) == (2, ["a", "b"], "kind")
    assert len(queued) == 1


@pytest.mark.parametrize("config, code", [
    ({"rules": ["mean"]}, "architecture_rule_unsupported"),
    ({"rules": ["max", "attention"]}, "architecture_rule_unsupported"),
    ({"sae_variant": True}, "architecture_basis_unsupported"),
])
async def test_barrier_rule_and_basis_refused(client, async_session, data_dir, queued, config, code):
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    body = {"model_id": model.id, "train_dataset_id": "pmd_absent",
            "config": {"architecture": {"type": "barrier_mlp", "params": SMALL_BARRIER}, **config}}
    for route in ("/runs/forecast", "/runs"):
        r = await client.post(f"{API}{route}", json=body)
        assert r.status_code == 422, (route, r.text)
        assert r.json()["detail"]["code"] == code
    assert queued == [] and await _runs(async_session) == []


async def test_barrier_scope_defaults_to_response(client, async_session, data_dir, queued):
    """D070-6: a barrier run with no scope trains on the model's final reply (`last_assistant`, suite D44: the
    contract's `response` window); a set scope is kept; the
    default rule list is `max` alone."""
    from src.schemas.probe_monitor import BARRIER_DEFAULT_SCOPE, ProbeRunConfig

    from src.services.probe_monitor_render import CONTRACT_WINDOW_SCOPES

    assert BARRIER_DEFAULT_SCOPE == "last_assistant" == CONTRACT_WINDOW_SCOPES["response"]
    barrier = {"type": "barrier_mlp", "params": SMALL_BARRIER}
    assert ProbeRunConfig(architecture=barrier).scope == "last_assistant"
    assert ProbeRunConfig(architecture=barrier, scope="all").scope == "all"
    assert ProbeRunConfig(architecture={"type": "mlp"}).scope == "all"
    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    view = await _view(client, async_session, data_dir)
    r = await client.post(f"{API}/runs", json=_barrier_body(model, view["id"]))
    assert r.status_code == 202, r.text
    (run,) = await _runs(async_session)
    assert run.config["scope"] == "last_assistant" and run.config["rules"] == ["max"]
    assert run.config["architecture"]["params"]["k"] == 4 and run.config["architecture"]["params"]["concepts"] is None


@pytest.mark.gpu_start_preflight
async def test_agent_barrier_concept_refused_before_an_approval_is_filed(client, async_session, data_dir, queued):
    """070: an agent's barrier run naming an unknown concept column is refused inside the approval gate's preflight,
    so no approval is filed for a run that would be refused."""
    from sqlalchemy import func

    from src.models.agent_approval import AgentApprovalRequest

    model = await _model(async_session, data_dir, weight_floats=10_000_000)
    view = await _view(client, async_session, data_dir)
    r = await client.post(f"{API}/runs", json=_barrier_body(model, view["id"], concept_column="kind"),
                          headers={"X-MiStudio-Agent": "miassist"})
    assert r.status_code == 422, r.text
    assert r.json()["detail"]["code"] == "barrier_concept_column_unknown"
    filed = (await async_session.execute(select(func.count()).select_from(AgentApprovalRequest))).scalar_one()
    assert filed == 0
    assert queued == [] and await _runs(async_session) == []
