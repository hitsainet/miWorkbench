"""050 P2 (2.5, 2.6): the weights identity is checked wherever a lens is USED.

FR-050.21: a lens fitted on other weights than the ones loaded refuses `jlens_stale_lens` on every use, naming each
changed field with both values. FR-050.22: a lens that records no identity is used on readouts and the band report
with `identity_check: "not_checked"` and the warning `identity_unrecorded`, never `match`; it is refused for both
exports (publish here; the miServer handoff is 051's).

The transport tests call the real `_jacobian_transport` with the lens's real `config.yaml` and only the matrix load
replaced; the identity of the loaded weights is `LoadedModel.identity`, set here as the loader sets it.

Controls (050_implementation_controls): delete the transport's check (`refuse_stale`) and the stale readout test goes
red; drop `use=` from one call site and the AST walk goes red.
"""
from __future__ import annotations

import ast
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from src.services.jlens_identity import clear_digest_cache
from tests.support.jlens_gate_fixtures import hub_identity, loaded_weights, make_artifact

BACKEND = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _fresh_digests():
    clear_digest_cache()
    yield
    clear_digest_cache()


@pytest.fixture
def registry(tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.services.jlens_artifact_service import JLensArtifactService

    monkeypatch.setattr(endpoint, "_service", lambda: JLensArtifactService(tmp_path))
    monkeypatch.setattr(endpoint, "_validated_report", lambda loaded, artifact_id: {"fixture": True})
    monkeypatch.setattr(JLensArtifactService, "load_for_readout",
                        lambda self, name, report=None: {0: torch.eye(2)})
    monkeypatch.setattr(JLensArtifactService, "layer_scales", lambda self, ref: {})
    return tmp_path


def _loaded(repo_id, identity):
    return SimpleNamespace(name=repo_id, identity=identity, model_id="m_1")


# ── the Jacobian transport (2.6) ────────────────────────────────────────────────────────────────────────────────


def test_a_stale_lens_refuses_the_readout_naming_both_values(registry):
    from src.api.v1.endpoints.jlens import _jacobian_transport
    from src.services.jlens_gate import JLensRefusal

    make_artifact(registry, "org/readout")
    with pytest.raises(JLensRefusal) as refused:
        _jacobian_transport(_loaded("org/readout", hub_identity(repo_id="org/readout", revision="c" * 40)),
                            use="readout")
    assert refused.value.code == "jlens_stale_lens"
    assert refused.value.details["changed"] == ["revision"]
    assert refused.value.details["lens"] == {"revision": "a" * 40}
    assert refused.value.details["current"] == {"revision": "c" * 40}


def test_a_matching_lens_carries_match_and_no_warning(registry):
    from src.api.v1.endpoints.jlens import _jacobian_transport

    make_artifact(registry, "org/match")
    transport = _jacobian_transport(_loaded("org/match", hub_identity(repo_id="org/match")), use="readout")
    assert transport.identity_check == "match" and transport.identity_warning is None


@pytest.mark.parametrize("lens_identity, current", [
    (None, "recorded"),           # every lens fitted before 050
    ("recorded", None),           # the loaded weights' identity could not be read
])
def test_an_unchecked_identity_is_used_with_the_warning_never_match(registry, lens_identity, current):
    from src.api.v1.endpoints.jlens import _jacobian_transport

    identity = hub_identity(repo_id="org/unchecked")
    make_artifact(registry, "org/unchecked", identity=identity if lens_identity else None)
    transport = _jacobian_transport(_loaded("org/unchecked", identity if current else None), use="readout")
    assert transport.identity_check == "not_checked"
    assert transport.identity_warning == "identity_unrecorded"


def test_identity_fields_reports_the_lens_that_was_not_matched():
    from src.services.jlens_gate import identity_fields

    logit = SimpleNamespace(lens_type="LOGIT_LENS")
    matched = SimpleNamespace(identity_check="match", identity_warning=None)
    unchecked = SimpleNamespace(identity_check="not_checked", identity_warning="identity_unrecorded")
    assert identity_fields(logit) == {"identity_check": None, "identity_warning": None}
    assert identity_fields([logit, matched]) == {"identity_check": "match", "identity_warning": None}
    assert identity_fields([matched, unchecked]) == {"identity_check": "not_checked",
                                                     "identity_warning": "identity_unrecorded"}


def _transport_calls():
    """Every call of `_jacobian_transport` under `src/`, by AST (not by text: a comment naming it is not a call)."""
    calls = []
    for path in (BACKEND / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = getattr(node.func, "id", None) or getattr(node.func, "attr", None)
                if name == "_jacobian_transport":
                    calls.append((path.relative_to(BACKEND), node.lineno, node))
    return calls


def test_every_transport_call_names_its_use():
    calls = _transport_calls()
    # The sites of FTID 3.8: readout, probe, decomposition, intervention (the band report profiles through the lens
    # dictionary directly and is checked in `_band_identity`). At least these four; a new one must pass `use=` too.
    assert len(calls) >= 4, calls
    missing = [f"{p}:{line}" for p, line, node in calls if "use" not in {k.arg for k in node.keywords}]
    assert missing == []


def test_the_use_keyword_is_required():
    import inspect

    from src.api.v1.endpoints.jlens import _jacobian_transport

    param = inspect.signature(_jacobian_transport).parameters["use"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY and param.default is inspect.Parameter.empty


def test_the_loader_records_the_identity_of_what_it_loaded():
    """`load_for_readout` builds `LoadedModel(identity=..., model_id=...)`: read from the live dataclass and the
    loader's own source tree by AST, so a loader that stops passing it goes red."""
    from src.services import jlens_model_registry

    fields = {f for f in jlens_model_registry.LoadedModel.__dataclass_fields__}
    assert {"identity", "model_id"} <= fields
    tree = ast.parse(Path(jlens_model_registry.__file__).read_text())
    builds = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "LoadedModel"]
    assert builds and all({"identity", "model_id"} <= {k.arg for k in b.keywords} for b in builds)


# ── the band report (2.5) ───────────────────────────────────────────────────────────────────────────────────────


def test_the_band_report_stores_not_checked_for_an_unrecorded_lens(registry):
    from src.workers.jlens_band_tasks import _band_identity

    ref = make_artifact(registry, "org/band", identity=None)
    fields = _band_identity(_loaded("org/band", hub_identity(repo_id="org/band")), ref)
    assert fields == {"identity_check": "not_checked", "identity_warning": "identity_unrecorded"}


def test_the_band_report_refuses_a_stale_lens(registry):
    from src.services.jlens_gate import JLensRefusal
    from src.workers.jlens_band_tasks import _band_identity

    ref = make_artifact(registry, "org/bandstale")
    with pytest.raises(JLensRefusal) as refused:
        _band_identity(_loaded("org/bandstale", hub_identity(repo_id="org/bandstale", quantization="Q8")), ref)
    assert refused.value.code == "jlens_stale_lens" and refused.value.details["changed"] == ["quantization"]


def test_save_band_report_writes_the_identity_fields(tmp_path):
    from src.services.jlens_band_report import build_band_report
    from src.services.jlens_band_service import load_band_report, save_band_report

    report = build_band_report("m1", [], control_seed=3)
    save_band_report(tmp_path, report, identity={"identity_check": "not_checked",
                                                 "identity_warning": "identity_unrecorded"})
    stored = load_band_report(tmp_path)
    assert stored["identity_check"] == "not_checked" and stored["identity_warning"] == "identity_unrecorded"
    save_band_report(tmp_path, report)
    stored = load_band_report(tmp_path)
    assert stored["identity_check"] is None and stored["identity_warning"] is None


async def _model(async_session, repo_id: str) -> str:
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name=repo_id, repo_id=repo_id, architecture="llama", params_count=1,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.commit()
    return model_id


@pytest.mark.asyncio
async def test_the_band_route_refuses_a_stale_lens_before_the_queue(client, async_session, registry, monkeypatch):
    from src.workers import jlens_band_tasks

    make_artifact(registry, "org/bandroute")
    model_id = await _model(async_session, "org/bandroute")
    loaded_weights(monkeypatch, revision="d" * 40)
    with patch("src.api.v1.endpoints.jlens.gpu_delay") as gpu_delay, \
            patch("src.api.v1.endpoints.jlens.resolve_gpu_request", return_value="auto"):
        response = await client.post("/api/v1/jlens/band-report", json={
            "model_id": model_id, "prompts": ["p"], "control_seed": 1})
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "jlens_stale_lens"
    assert gpu_delay.call_count == 0
    assert jlens_band_tasks  # the task module imports cleanly


def _artifacts_at(monkeypatch, root):
    from src.core.config import Settings

    monkeypatch.setattr(Settings, "jlens_artifacts_dir", property(lambda self: Path(root)))


# ── publish (export_hf, 2.5) ────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("lens, over, code", [
    ("recorded", {"dtype": "float32"}, "jlens_stale_lens"),
    (None, {}, "jlens_identity_unrecorded"),
])
async def test_publish_refuses_before_the_queue(client, async_session, registry, monkeypatch, lens, over, code):
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.workers import jlens_acquire_tasks

    make_artifact(registry, "org/pub", identity=... if lens else None)
    model_id = await _model(async_session, "org/pub")
    loaded_weights(monkeypatch, **over)
    _artifacts_at(monkeypatch, registry)
    monkeypatch.setattr(JLensArtifactService, "stored_report", lambda self, ref: {"passed": True})
    with patch.object(jlens_acquire_tasks.publish_jlens_artifact_task, "delay") as delay, \
            patch.object(jlens_acquire_tasks.publish_jlens_artifact_task, "apply_async") as apply_async:
        response = await client.post("/api/v1/jlens/publish", json={
            "model_id": model_id, "target_repo": "org/pub-lens", "access_token": "hf_x"})
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == code
    assert delay.call_count == 0 and apply_async.call_count == 0


@pytest.mark.parametrize("lens, over, code", [
    ("recorded", {"revision": "e" * 40}, "jlens_stale_lens"),
    (None, {}, "jlens_identity_unrecorded"),
])
def test_the_publish_task_refuses_too(registry, monkeypatch, lens, over, code):
    from contextlib import contextmanager

    from src.services.jlens_gate import JLensRefusal
    from src.workers import jlens_acquire_tasks

    make_artifact(registry, "org/pubtask", identity=... if lens else None)
    loaded_weights(monkeypatch, **over)
    _artifacts_at(monkeypatch, registry)
    db = MagicMock()
    db.query.return_value.filter.return_value.first.return_value = SimpleNamespace(repo_id="org/pubtask")

    @contextmanager
    def fake_db():
        yield db

    publish = MagicMock()
    with patch("src.core.database.get_sync_db", fake_db), \
            patch("src.workers.jlens_progress.mark_running", MagicMock()), \
            patch("src.services.jlens_acquire_service.publish_artifact", publish), \
            patch("src.services.jlens_artifact_service.JLensArtifactService.stored_report",
                  lambda self, ref: {"passed": True}):
        with pytest.raises(JLensRefusal) as refused:
            jlens_acquire_tasks.publish_jlens_artifact_task.run(model_id="m1", target_repo="org/x",
                                                                access_token="hf_x")
    assert refused.value.code == code
    assert publish.call_count == 0


# ── the callers: the result carries what the transport found (mutation survivors cluster on callers) ─────────


def test_a_readout_result_carries_the_identity_check(registry):
    """`_read_out` copies the transport's identity fields onto its result: `not_checked` with the warning for a lens
    recording no identity, and both null for the logit lens alone."""
    from src.schemas.jlens import LensMetaMessage
    from src.workers import jlens_readout_tasks

    make_artifact(registry, "org/readres", identity=None)
    meta = LensMetaMessage(model="org/readres", types=["LOGIT_LENS"], layers_by_type={"LOGIT_LENS": [0]},
                           top_n=1, prompt_len=1)

    class FakeService:
        def __init__(self, **kwargs):
            pass

        def stream(self, prompt, transports, layers=None, top_n=None):
            yield meta

    task = SimpleNamespace(update_state=lambda **kw: None)
    loaded = SimpleNamespace(name="org/readres", identity=hub_identity(repo_id="org/readres"), model_id="m_1",
                             model=None, tokenizer=None, structure=None, unembedding=None)
    with patch("src.services.jlens_readout_service.ReadoutService", FakeService):
        both = jlens_readout_tasks._read_out(task, loaded, "p", ["LOGIT_LENS", "JACOBIAN_LENS"], None, 1, None)
        logit = jlens_readout_tasks._read_out(task, loaded, "p", ["LOGIT_LENS"], None, 1, None)
    assert both["identity_check"] == "not_checked" and both["identity_warning"] == "identity_unrecorded"
    assert logit["identity_check"] is None and logit["identity_warning"] is None


def _profile(registry, repo_id, identity):
    from src.services.jlens_band_report import build_band_report
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.workers import jlens_band_tasks

    task = SimpleNamespace(update_state=lambda **kw: None, request=SimpleNamespace(id="t1"))
    loaded = SimpleNamespace(name=repo_id, identity=identity, model_id="m_1", structure=SimpleNamespace(num_layers=2),
                             model=None, tokenizer=None, unembedding=None)
    with patch.object(JLensArtifactService, "_load_payload", lambda self, ref: {0: torch.eye(2)}), \
            patch("src.services.jlens_readout_service.ReadoutService", MagicMock()), \
            patch("src.services.jlens_band_service.compute_band_report",
                  lambda **kw: build_band_report(repo_id, [], control_seed=1)), \
            patch("src.workers.jlens_progress.update_row", MagicMock()):
        return jlens_band_tasks._profile_and_save(task, loaded=loaded, prompts=["p"], control_seed=1, layers=None,
                                                  use_artifact=True)


def test_the_band_task_stores_not_checked_beside_the_report(registry):
    from src.services.jlens_band_service import load_band_report

    ref = make_artifact(registry, "org/bandsave", identity=None, band_report=False)
    result = _profile(registry, "org/bandsave", hub_identity(repo_id="org/bandsave"))
    assert result["identity_check"] == "not_checked" and result["identity_warning"] == "identity_unrecorded"
    assert load_band_report(ref.directory)["identity_check"] == "not_checked"


def test_the_band_task_refuses_a_stale_lens_and_stores_nothing(registry):
    from src.services.jlens_band_service import load_band_report
    from src.services.jlens_gate import JLensRefusal

    ref = make_artifact(registry, "org/bandsavestale", band_report=False)
    with pytest.raises(JLensRefusal):
        _profile(registry, "org/bandsavestale", hub_identity(repo_id="org/bandsavestale", dtype="float32"))
    assert load_band_report(ref.directory) is None
