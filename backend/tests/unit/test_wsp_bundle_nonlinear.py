"""ENH-019 071 FTASKS 1.1 – 1.5: the bundle kind of a probe, its tensor layout and the settings gates.

* `wsp_tensor_layout` per architecture: the linear tuples unchanged, every non-linear tensor in the stored file's order,
  `mean`/`std` never editable (FR-071.3);
* `bundle_kind_for`: `linear` → `linear_probe`, `mlp` → `mlp_probe`, `barrier_mlp` → `barrier_probe` (built on
  `feat/071-barrier` against miForge 034-B; `tests/unit/test_wsp_bundle_barrier.py`), a reserved type → 422
  `bundle_kind_unsupported`, an `attention`-rule MLP → 422 (FR-071.1, FR-071.2);
* the gates (FR-071.9): `wsp_mlp_enabled` / `wsp_barrier_enabled` off → 409 `wsp_phase_not_enabled` naming the key,
  before any row or task; on → one task with the bundle id; turned off between the queue and the run → the build
  refuses; read through `runtime_settings.effective()` at every call; both keys in the settings answer;
* a REAL `mlp_probe` bundle (`tests.support.wsp_nonlinear_world`): `bundle_kind`, the `mlp_probe/v1` function block,
  the tensor table in the file's order, validated against the vendored miForge schema (FR-071.1, FR-071.3).

Controls (`0xcc/reviews/071_implementation_controls_2026-12-28.md`): delete the `mlp` entry of `BUNDLE_KIND_OF` → the
MLP route test red; delete the gate call in `bundle_kind_for` → the off tests red; read the key from the import-time
`settings` → the turn-off test red; make `wsp_editable` return True for `mean` → the layout test red.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.core import runtime_settings
from tests.support.wsp_world import FakeForgeUses, add_view, seed_probe, sync_db  # noqa: F401 (fixture)


@pytest.fixture(autouse=True)
def _fresh_overrides():
    runtime_settings.reset()
    yield
    runtime_settings.reset()


def _probe(architecture, rule="mean", **params):
    return SimpleNamespace(id="pm_x", architecture=architecture, architecture_params=params or None, rule=rule,
                           variant="dense", weights_path=None, run_id="r")


# ── the layout (1.1) ──────────────────────────────────────────────────────────


def test_linear_layout_is_the_044_tuples():
    from src.ml.probe_architectures import LINEAR_WSP_EDITABLE, LINEAR_WSP_ORDER, wsp_tensor_layout
    from src.services import wsp_bundle

    assert wsp_bundle.TENSOR_ORDER == ("weight", "bias", "mean", "std", "attention_query") == LINEAR_WSP_ORDER
    assert wsp_bundle.EDITABLE == LINEAR_WSP_EDITABLE
    layout = wsp_tensor_layout("linear", None, 16, present={"weight", "bias", "mean", "std"})
    assert [(t.name, t.editable) for t in layout] == [("weight", True), ("bias", True), ("mean", False),
                                                      ("std", False)]


def test_mlp_layout_is_the_file_order_and_never_edits_normalisation():
    from src.ml.probe_architectures import wsp_tensor_layout

    layout = wsp_tensor_layout("mlp", {"hidden_widths": [8, 4], "norm": "layernorm"}, 16)
    names = [t.name for t in layout]
    assert names[:2] == ["mean", "std"]
    assert {"layers.0.weight", "layers.0.bias", "layers.2.weight", "layers.2.bias",
            "layers.0.norm.weight", "layers.0.norm.bias"} <= set(names)
    editable = {t.name: t.editable for t in layout}
    assert editable["mean"] is False and editable["std"] is False
    assert all(editable[n] for n in names if n not in ("mean", "std"))


def test_tensor_entries_never_mark_mean_or_std_editable():
    from src.services.wsp_bundle import tensor_entries

    arrays = {"mean": np.zeros(4, np.float32), "std": np.ones(4, np.float32),
              "layers.0.weight": np.zeros((2, 4), np.float32), "layers.0.bias": np.zeros(2, np.float32)}
    entries = {e["name"]: e["editable"] for e in tensor_entries(arrays)}
    assert entries == {"mean": False, "std": False, "layers.0.weight": True, "layers.0.bias": True}


# ── the kind map (1.3) ────────────────────────────────────────────────────────


@pytest.mark.parametrize("architecture, kind", [("linear", "linear_probe"), (None, "linear_probe"),
                                                ("mlp", "mlp_probe")])
def test_kind_map_per_architecture(architecture, kind):
    from src.services.wsp_bundle import bundle_kind_for

    runtime_settings.apply({"wsp_mlp_enabled": True})
    assert bundle_kind_for(_probe(architecture)) == kind


def test_barrier_is_built_on_the_barrier_branch_when_on():
    """feat/071-barrier (D45a): `barrier_probe` is a supported kind here, behind `wsp_barrier_enabled` (feat/071 itself
    refuses it 422 `bundle_kind_unsupported`)."""
    from src.services.wsp_bundle import BUNDLE_KIND_OF, SUPPORTED_KINDS, bundle_kind_for

    assert BUNDLE_KIND_OF["barrier_mlp"] == "barrier_probe" and "barrier_probe" in SUPPORTED_KINDS
    runtime_settings.apply({"wsp_barrier_enabled": True})
    assert bundle_kind_for(_probe("barrier_mlp")) == "barrier_probe"


def test_reserved_and_attention_mlp_are_unsupported():
    from src.services.wsp_bundle import BundleRefused, bundle_kind_for

    runtime_settings.apply({"wsp_mlp_enabled": True})
    for probe in (_probe("kan"), _probe("mlp", rule="attention")):
        with pytest.raises(BundleRefused) as refused:
            bundle_kind_for(probe)
        assert (refused.value.code, refused.value.status) == ("bundle_kind_unsupported", 422)


# ── the gates (1.4) ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("architecture, key", [("mlp", "wsp_mlp_enabled"), ("barrier_mlp", "wsp_barrier_enabled")])
def test_gate_off_refuses_409_naming_the_key(architecture, key):
    from src.services.wsp_bundle import BundleRefused, bundle_kind_for

    with pytest.raises(BundleRefused) as refused:
        bundle_kind_for(_probe(architecture))
    detail = refused.value.detail()
    assert (refused.value.code, refused.value.status, detail["setting"]) == ("wsp_phase_not_enabled", 409, key)
    assert key in detail["message"]
    # R1 (071 review): the key is operator-only (no agent write path); the refusal must not send an agent to a tool
    # that cannot write it (`manage_setting` writes the Settings page's stored keys only).
    assert "manage_setting" not in detail["message"] and "Settings -> Environment" in detail["message"]


def test_the_gate_reads_the_runtime_overlay_at_every_call():
    from src.services.wsp_bundle import BundleRefused, bundle_kind_for

    runtime_settings.apply({"wsp_mlp_enabled": True})
    assert bundle_kind_for(_probe("mlp")) == "mlp_probe"
    runtime_settings.apply({"wsp_mlp_enabled": False})
    with pytest.raises(BundleRefused):
        bundle_kind_for(_probe("mlp"))


def test_capture_is_not_gated():
    """A held-out capture of an MLP or barrier probe may be taken with its key off (only bundles and scoring are
    gated); on the barrier branch a barrier probe's capture is no longer refused."""
    from src.services.wsp_capture import non_linear_refusal

    assert non_linear_refusal(_probe("mlp")) is None
    assert non_linear_refusal(_probe("linear")) is None
    assert non_linear_refusal(_probe("barrier_mlp")) is None


def test_both_keys_are_runtime_settings_in_the_probes_group():
    from src.core import config

    for key in ("wsp_mlp_enabled", "wsp_barrier_enabled"):
        assert key in config.RUNTIME_KEYS
        assert getattr(config.settings, key) is False


@pytest.mark.asyncio
async def test_both_keys_are_in_the_settings_answer(client):
    response = await client.get("/api/v1/environment")
    assert response.status_code == 200, response.text
    text = response.text
    assert "wsp_mlp_enabled" in text and "wsp_barrier_enabled" in text


# ── the route (1.3, 1.4): nothing written or queued when refused; one task when on ─────────────────────────────


@pytest.fixture
def queue(monkeypatch):
    from src.workers import wsp_tasks

    sent = []
    monkeypatch.setattr(wsp_tasks.build_wsp_bundle, "apply_async",
                        lambda kwargs, task_id: sent.append(kwargs) or SimpleNamespace(id=task_id))
    return sent


def _ready_mlp_probe(db):
    from src.models.wsp import WspActivationCapture
    from src.services.wsp_capture import calibration_arrays_sha256

    world = seed_probe(db, architecture="mlp", architecture_params={"hidden_widths": [8]})
    for role, digit in (("eval", "1"), ("calibration", "3")):
        view = add_view(db, world, role=role)
        parity = {"passed": True}
        if role == "calibration":
            parity.update(threshold_served=None, calibration_arrays_sha256=calibration_arrays_sha256(None, None, None))
        db.add(WspActivationCapture(probe_id=world.probe_id, dataset_id=view, role=role, layer=1, scope="all",
                                    status="ready", row_ids_sha256=digit * 64, rows=40, parity=parity))
    db.commit()
    return world


def _bundles(db, world):
    from src.models.wsp import WspBundle

    db.expire_all()
    return db.query(WspBundle).filter(WspBundle.probe_id == world.probe_id).all()


@pytest.mark.asyncio
async def test_route_off_refuses_before_any_row_or_task(client, sync_db, queue, monkeypatch):
    world = _ready_mlp_probe(sync_db)
    forge = FakeForgeUses([]).install(monkeypatch)
    response = await client.post("/api/v1/wsp/bundles", json={"probe_id": world.probe_id})
    assert response.status_code == 409, response.text
    detail = response.json()["detail"]
    assert (detail["code"], detail["setting"]) == ("wsp_phase_not_enabled", "wsp_mlp_enabled")
    assert queue == [] and _bundles(sync_db, world) == [] and forge.requests == []


@pytest.mark.asyncio
async def test_route_on_queues_one_mlp_build(client, sync_db, queue, monkeypatch):
    world = _ready_mlp_probe(sync_db)
    FakeForgeUses([]).install(monkeypatch)
    runtime_settings.apply({"wsp_mlp_enabled": True})
    response = await client.post("/api/v1/wsp/bundles", json={"probe_id": world.probe_id})
    assert response.status_code == 202, response.text
    rows = _bundles(sync_db, world)
    assert len(rows) == 1 and rows[0].bundle_kind == "mlp_probe" and rows[0].status == "building"
    assert len(queue) == 1 and queue[0]["bundle_id"] == response.json()["bundle_id"] == rows[0].id


def test_build_refuses_when_the_key_is_turned_off_after_the_queue(sync_db):
    """The task re-reads the gate: a row queued while on, built after the key went off, fails with the code."""
    from src.models.wsp import WspBundle
    from src.services.wsp_bundle import build_bundle_row

    world = _ready_mlp_probe(sync_db)
    row = WspBundle(probe_id=world.probe_id, status="building", bundle_kind="mlp_probe")
    sync_db.add(row)
    sync_db.commit()
    result = build_bundle_row(sync_db, row.id)
    assert result["status"] == "failed" and result["refused"]["code"] == "wsp_phase_not_enabled"
    assert result["refused"]["setting"] == "wsp_mlp_enabled"
    sync_db.refresh(row)
    assert row.status == "failed" and row.error.startswith("wsp_phase_not_enabled:")
