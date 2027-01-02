"""ENH-016 055 FR-4 (BR-125; PD-055-5 to PD-055-8; I55-D2): the J-lens against SAE steering comparison.

Fixture (I55-D2): a TINY REAL model (a random `LlamaConfig`, no download), a stub SAE whose decoder and encoder rows
differ, and a fixture lens whose J is NOT the identity, so the three arms' directions differ and an arm built from the
wrong source cannot pass by coincidence.

MUTATION CONTROLS (0xcc/reviews/055_implementation_controls_2026-12-12.md):
  5. skip the control for one arm            -> `test_every_arm_has_its_control` red;
  6. let a missing arm produce a comparison  -> `test_missing_arm_refuses_to_state_a_comparison` red;
  7. use the encoder surface                 -> `test_sae_arm_uses_the_decoder_row` red;
  arms on another layer or grid              -> `test_arms_share_hook_layer_and_grid` red.
"""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
import torch

from src.services import jlens_steering_comparison as C

D, VOCAB, N_LAYERS, D_SAE = 16, 40, 4, 8
LAYER = 2
GRID = [0.5, 4.0]
PROMPTS = ["abc", "bcd", "cde", "def"]
NEUTRAL = ["abcdefg", "gfedcba"]


class CharTok:
    """Each character is one token (ids 1..VOCAB-1); deterministic and dependency-free."""

    def _ids(self, text):
        return [1 + (ord(ch) % (VOCAB - 1)) for ch in text]

    def __call__(self, text, return_tensors=None, **_):
        return {"input_ids": torch.tensor([self._ids(text)])}

    def encode(self, text, add_special_tokens=False):
        return self._ids(text)


class Lens:
    """A fixture Jacobian transport: J_L fixed, random, far from the identity."""

    lens_type = "JACOBIAN_LENS"

    def __init__(self, layers):
        g = torch.Generator().manual_seed(7)
        self.J = {L: torch.randn(D, D, generator=g) for L in layers}

    def covers(self, layers):
        return [L for L in layers if L in self.J]

    def pullback(self, u, layer):
        return self.J[layer].T @ u


class StubSAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(3)
        self.encoder = torch.nn.Linear(D, D_SAE)
        self.decoder = torch.nn.Linear(D_SAE, D)  # weight [d_model, d_sae]


@pytest.fixture(scope="module")
def loaded():
    from transformers import AutoModelForCausalLM, LlamaConfig

    from src.ml.layer_discovery import discover_transformer_structure

    config = LlamaConfig(hidden_size=D, intermediate_size=32, num_hidden_layers=N_LAYERS, num_attention_heads=2,
                         num_key_value_heads=2, vocab_size=VOCAB, tie_word_embeddings=False)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config).eval()
    return SimpleNamespace(model=model, structure=discover_transformer_structure(model), tokenizer=CharTok(),
                           unembedding=model.get_output_embeddings().weight.detach().clone(), name="tiny")


def _run(loaded, *, transport="lens", sae="stub", concepts=None, trace=None):
    sae_obj = StubSAE() if sae == "stub" else sae
    return C.run_comparison(
        model=loaded.model, layers_module=loaded.structure.layers_module, tokenizer=loaded.tokenizer,
        W_U=loaded.unembedding, transport=Lens([LAYER]) if transport == "lens" else transport,
        sae_decoder=C.sae_decoder_of(sae_obj) if sae_obj is not None else None, layer=LAYER, prompts=PROMPTS,
        neutral=NEUTRAL, concepts=concepts or [C.Concept(token="q", feature_index=5)], grid=GRID, seed=11,
        trace=trace)


def test_the_three_directions_differ(loaded):
    """The fixture is informative: no two arms share a direction (I55-D2 (a))."""
    dirs = C.arm_directions(W_U=loaded.unembedding, token_ids=loaded.tokenizer.encode("q"), layer=LAYER,
                            transport=Lens([LAYER]), sae_decoder=C.sae_decoder_of(StubSAE()), feature_index=5)
    vs = [dirs[a]["direction"] for a in C.ARMS]
    for i in range(3):
        for j in range(i + 1, 3):
            assert abs(float(vs[i] @ vs[j])) < 0.95


def test_every_arm_has_its_control(loaded):
    trace: list = []
    record = _run(loaded, trace=trace)
    [concept] = record["concepts"]
    for arm in C.ARMS:
        a = concept["arms"][arm]
        assert a["status"] == "ran" and [r["strength"] for r in a["per_strength"]] == GRID
        for row in a["per_strength"]:
            for side in ("effect", "control"):
                for k in ("top1", "top5"):
                    assert {"hits", "n", "rate", "ci95_low", "ci95_high"} <= set(row[side][k])
                    assert row[side][k]["n"] == len(PROMPTS)
            assert isinstance(row["control_ce_increase"], float)
            # The control was really run at this arm and strength, at the arm's norm, in another direction.
            arm_v = [t["vector"] for t in trace if (t["arm"], t["strength"], t["role"]) == (arm, row["strength"], "arm")]
            ctl_v = [t["vector"] for t in trace
                     if (t["arm"], t["strength"], t["role"]) == (arm, row["strength"], "control")]
            assert len(arm_v) == len(ctl_v) == len(PROMPTS)
            assert torch.linalg.norm(ctl_v[0]) == pytest.approx(float(torch.linalg.norm(arm_v[0])), rel=1e-5)
            assert abs(float(torch.nn.functional.cosine_similarity(ctl_v[0], arm_v[0], dim=0))) < 0.99
    assert concept["comparison"] is not None and concept["reason"] is None


def test_missing_arm_refuses_to_state_a_comparison(loaded):
    no_lens = _run(loaded, transport=None)["concepts"][0]
    assert no_lens["comparison"] is None and no_lens["reason"] == "arm_missing:jlens"
    assert no_lens["arms"]["jlens"]["status"] == "missing" and no_lens["arms"]["sae"]["status"] == "ran"
    no_feature = _run(loaded, concepts=[C.Concept(token="q", feature_index=D_SAE + 3)])["concepts"][0]
    assert no_feature["comparison"] is None and no_feature["reason"] == "arm_missing:sae"
    assert C.compare({"jlens": {"status": "ran"}, "sae": {"status": "missing"},
                      "unembedding": {"status": "ran"}}) == {"comparison": None, "reason": "arm_missing:sae"}


def test_arms_share_hook_layer_and_grid(loaded, monkeypatch):
    """Payload per arm: every steered pass of every arm is at one layer, over one grid, with equal added norms; the
    hook is registered on `layers_module[L]` only."""
    registered = {i: 0 for i in range(N_LAYERS)}
    for i, module in enumerate(loaded.structure.layers_module):
        original = module.register_forward_hook

        def counting(hook, *a, _i=i, _orig=original, **k):
            registered[_i] += 1
            return _orig(hook, *a, **k)

        monkeypatch.setattr(module, "register_forward_hook", counting)
    trace: list = []
    _run(loaded, trace=trace)
    assert {t["layer"] for t in trace} == {LAYER}
    for arm in C.ARMS:
        assert sorted({t["strength"] for t in trace if t["arm"] == arm}) == GRID
    for s in GRID:
        norms = {round(float(torch.linalg.norm(t["vector"])), 4) for t in trace if t["strength"] == s}
        assert len(norms) == 1  # every arm and every control adds the same norm at one strength
    assert registered[LAYER] > 0 and all(n == 0 for i, n in registered.items() if i != LAYER)


def test_sae_arm_uses_the_decoder_row(loaded):
    sae = StubSAE()
    trace: list = []
    _run(loaded, sae=sae, trace=trace)
    v = next(t["vector"] for t in trace if t["arm"] == "sae" and t["role"] == "arm")
    decoder_row = sae.decoder.weight.detach()[:, 5]  # [d_model] column of [d_model, d_sae]
    encoder_row = sae.encoder.weight.detach()[5]
    cos = torch.nn.functional.cosine_similarity
    assert float(cos(v, decoder_row, dim=0)) == pytest.approx(1.0, abs=1e-5)
    assert float(cos(v, encoder_row, dim=0)) < 0.99


def test_the_jlens_arm_is_the_lens_pullback(loaded):
    lens = Lens([LAYER])
    trace: list = []
    C.run_comparison(model=loaded.model, layers_module=loaded.structure.layers_module, tokenizer=loaded.tokenizer,
                     W_U=loaded.unembedding, transport=lens, sae_decoder=None, layer=LAYER, prompts=PROMPTS,
                     neutral=NEUTRAL, concepts=[C.Concept("q", 0)], grid=[1.0], seed=1, trace=trace)
    v = next(t["vector"] for t in trace if t["arm"] == "jlens" and t["role"] == "arm")
    u = loaded.unembedding[loaded.tokenizer.encode("q")].float().mean(0)
    assert float(torch.nn.functional.cosine_similarity(v, lens.pullback(u, LAYER), dim=0)) == pytest.approx(1.0,
                                                                                                          abs=1e-5)


def test_a_request_with_nothing_to_compare_is_refused(loaded):
    with pytest.raises(C.ComparisonRefused):
        C.run_comparison(
            model=loaded.model, layers_module=loaded.structure.layers_module, tokenizer=loaded.tokenizer,
            W_U=loaded.unembedding, transport=None, sae_decoder=None, layer=LAYER, prompts=PROMPTS, neutral=NEUTRAL,
            concepts=[], grid=GRID, seed=0)


def test_the_task_body_passes_the_lens_and_the_decoder(loaded, monkeypatch):
    """The worker's wiring: `comparison_run` hands run_comparison the lens's own transport and the DECODER surface."""
    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_comparison_tasks as W
    from src.workers import jlens_progress

    lens = Lens([LAYER])
    monkeypatch.setattr(endpoint, "_jacobian_transport", lambda loaded_, slug, use: lens)
    monkeypatch.setattr(jlens_progress, "update_row", lambda *a, **k: None)
    seen = {}
    real = C.run_comparison

    def spy(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(C, "run_comparison", spy)
    sae = StubSAE()
    task = SimpleNamespace(request=SimpleNamespace(id="t1"), update_state=lambda **k: None)
    out = W.comparison_run(task, loaded=loaded, sae=sae, artifact_id="org--tiny", layer=LAYER, prompts=PROMPTS,
                           neutral=NEUTRAL, concepts=[{"token": "q", "feature_index": 5}], grid=GRID, control_seed=2)
    assert seen["transport"] is lens and seen["layer"] == LAYER and seen["grid"] == GRID
    assert torch.equal(seen["sae_decoder"], sae.decoder.weight.detach().T.float())
    assert out["concepts"][0]["comparison"] is not None


def test_the_task_is_registered_and_routed_to_the_gpu_queue():
    import fnmatch

    from src.core.celery_app import celery_app
    from src.workers import jlens_comparison_tasks as W

    name = "src.workers.jlens_comparison_tasks.run_jlens_steering_comparison"
    assert celery_app.tasks[name].name == W.run_jlens_steering_comparison_task.name
    queues = [config.get("queue") for pattern, config in (celery_app.conf.task_routes or {}).items()
              if fnmatch.fnmatch(name, pattern)]
    assert queues == ["extraction"]


# ── the routes ─────────────────────────────────────────────────────────────────────────────────────────────────


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


async def _model_and_sae(async_session, layer=LAYER):
    from src.models.external_sae import ExternalSAE
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_id = f"m_{uuid.uuid4().hex[:12]}"
    async_session.add(Model(id=model_id, name="org/cmp", repo_id="org/cmp", architecture="llama", params_count=1,
                            quantization=QuantizationFormat.FP16, status=ModelStatus.READY))
    await async_session.flush()
    sae_id = f"sae_{uuid.uuid4().hex[:10]}"
    async_session.add(ExternalSAE(id=sae_id, name="fixture sae", source="local", model_id=model_id, layer=layer,
                                  d_model=D, n_features=D_SAE, status="ready", local_path="/nowhere"))
    await async_session.commit()
    return model_id, sae_id


def _body(model_id, sae_id, **over):
    body = {"model_id": model_id, "sae_id": sae_id, "prompts": PROMPTS, "neutral_dataset_id": "ds1",
            "concepts": [{"token": "q", "feature_index": 5}], "grid": GRID, "control_seed": 4}
    return {**body, **over}


@pytest.mark.asyncio
async def test_the_operators_run_queues_once_with_the_payload(async_session, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_comparison_tasks as W
    from src.workers import jlens_progress

    async def texts(db, dataset_id, column, n, seed):
        return list(NEUTRAL), {"dataset_id": dataset_id, "column": "text", "n": n, "sample_seed": seed, "sha256": "n"}

    monkeypatch.setattr(endpoint, "_dataset_texts", texts)
    model_id, sae_id = await _model_and_sae(async_session)
    with patch.object(W.run_jlens_steering_comparison_task, "delay", return_value=MagicMock(id="t-cmp")) as delay, \
            patch.object(jlens_progress, "open_row") as open_row:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            ok = await client.post("/api/v1/jlens/steering-comparisons", json=_body(model_id, sae_id))
            wrong_layer = await client.post("/api/v1/jlens/steering-comparisons",
                                            json=_body(model_id, sae_id, layer=LAYER + 1))
            bad_grid = await client.post("/api/v1/jlens/steering-comparisons", json=_body(model_id, sae_id, grid=[0.0]))
            got = await client.get(f"/api/v1/jlens/steering-comparisons/{ok.json()['id']}")
            listed = await client.get("/api/v1/jlens/steering-comparisons", params={"model_id": model_id})
    assert ok.status_code == 202, ok.text
    assert delay.call_count == 1
    kw = delay.call_args.kwargs
    assert (kw["model_id"], kw["sae_id"], kw["layer"], kw["grid"], kw["control_seed"]) == (model_id, sae_id, LAYER,
                                                                                           GRID, 4)
    assert kw["prompts"] == PROMPTS and kw["neutral"] == NEUTRAL and kw["artifact_id"] is None
    assert kw["concepts"] == [{"token": "q", "feature_index": 5}] and kw["gate_ticket"] == {"applies": False}
    assert open_row.call_count == 1 and open_row.call_args.args[:3] == ("jlens_steering_comparison", model_id, "t-cmp")
    assert wrong_layer.status_code == 409
    assert bad_grid.status_code == 422 and bad_grid.json()["detail"]["code"] == "jlens_comparison_no_concepts"
    assert got.status_code == 200 and got.json()["status"] == "queued" and got.json()["task_id"] == "t-cmp"
    # The record carries the gate it was queued under, as the accepted answer showed it (FR-050.10).
    assert ok.json()["gate"] is not None and got.json()["gate"] == ok.json()["gate"]
    assert [i["id"] for i in listed.json()["items"]] == [ok.json()["id"]]


@pytest.mark.asyncio
async def test_the_proposals_read_decoder_jacobian_annotations(async_session):
    from src.models.jlens_feature_annotation import JLensFeatureAnnotation

    model_id, sae_id = await _model_and_sae(async_session)
    for idx, surface, lens in ((3, "decoder", "JACOBIAN_LENS"), (4, "encoder", "JACOBIAN_LENS"),
                               (5, "decoder", "LOGIT_LENS")):
        async_session.add(JLensFeatureAnnotation(sae_id=sae_id, feature_index=idx, surface=surface, lens_type=lens,
                                                 layer=LAYER, workspace_class="unknown", top_tokens=[" Paris", "x"]))
    await async_session.commit()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        r = await client.get("/api/v1/jlens/steering-comparisons/proposals", params={"sae_id": sae_id})
    assert r.status_code == 200, r.text
    assert [(i["token"], i["feature_index"]) for i in r.json()["items"]] == [(" Paris", 3)]


def test_the_live_run_route_spends_its_approval_and_checks_the_gate():
    from src.api.v1.endpoints.mcp_approvals import REST_GATED_ACTIONS
    from src.core.approval_gate import _flat_dependencies, iter_routes
    from src.main import app

    deps = [dep.call for path, route in iter_routes(app)
            if path == "/api/v1/jlens/steering-comparisons" and "POST" in route.methods
            for dep in _flat_dependencies(route.dependant)]
    assert [d.approval_action for d in deps if getattr(d, "is_require_consumed_approval", False)] == [
        "run_jlens_steering_comparison"]
    assert [d.jlens_path_class for d in deps if getattr(d, "is_require_jlens_gate", False)] == ["intervention"]
    assert "run_jlens_steering_comparison" in REST_GATED_ACTIONS


def test_the_tools_are_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert {"run_jlens_steering_comparison", "get_jlens_steering_comparison", "list_jlens_steering_comparisons",
            "propose_jlens_steering_concepts"} <= deployed_tools(monkeypatch)


RECORD = {"id": "jsc_1", "status": "queued", "task_id": "t", "model_id": "m1", "lens_id": "org--x", "lens_sha256": None,
          "gate": None, "gate_decision": None, "override": None, "sae_id": "s1", "layer": 2, "grid": [1.0],
          "prompts_sha256": "0" * 64, "neutral_sha256": "1" * 64, "neutral_source": None, "control_seed": 4,
          "concepts": [], "results": None, "error": None, "created_at": None, "completed_at": None}


def test_the_live_tools_send_the_routes_payloads(monkeypatch):
    from tests.support import result_language_drive as drive

    accepted = {"id": "jsc_1", "task_id": "t", "status": "queued", "model_id": "m1", "lens_id": "org--x",
                "sae_id": "s1", "layer": 2, "grid": GRID, "control_seed": 4, "gate": None}
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/steering-comparisons$", status=202, body=accepted)
        router.on("GET", r"/api/v1/jlens/steering-comparisons/proposals$", status=200,
                  body={"sae_id": "s1", "layer": None, "items": []})
        router.on("GET", r"/api/v1/jlens/steering-comparisons$", status=200, body={"items": []})
        router.on("GET", r"/api/v1/jlens/steering-comparisons/jsc_1$", status=200, body=RECORD)
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "run_jlens_steering_comparison", {
                "model_id": "m1", "sae_id": "s1", "prompts": PROMPTS, "neutral_dataset_id": "ds1",
                "concepts": [{"token": "q", "feature_index": 5}], "grid": GRID, "control_seed": 4,
                "artifact_id": "org--x"}),
            drive.call(mcp, "propose_jlens_steering_concepts", {"sae_id": "s1"}),
            drive.call(mcp, "list_jlens_steering_comparisons", {}),
            drive.call(mcp, "get_jlens_steering_comparison", {"comparison_id": "jsc_1"}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    [run] = router.calls("POST", r"/jlens/")
    assert router.body(run) == {"model_id": "m1", "sae_id": "s1", "prompts": PROMPTS, "neutral_dataset_id": "ds1",
                                "concepts": [{"token": "q", "feature_index": 5}], "grid": GRID, "control_seed": 4,
                                "n_neutral": 64, "gpu": "auto", "artifact_id": "org--x"}
    gets = router.calls("GET", r"/jlens/")
    assert [g.url.path for g in gets] == ["/api/v1/jlens/steering-comparisons/proposals",
                                          "/api/v1/jlens/steering-comparisons",
                                          "/api/v1/jlens/steering-comparisons/jsc_1"]
    assert dict(gets[0].url.params) == {"sae_id": "s1", "limit": "20"}


def test_the_tool_forwards_neutral_seed_once(monkeypatch):
    """Train 2 (055 review item a): the route takes `neutral_seed`; the tool sends it as given, in one POST, and omits
    it when not given (the route's default 0)."""
    from tests.support import result_language_drive as drive

    accepted = {"id": "jsc_1", "task_id": "t", "status": "queued", "model_id": "m1", "lens_id": None,
                "sae_id": "s1", "layer": 2, "grid": GRID, "control_seed": 4, "gate": None}
    args = {"model_id": "m1", "sae_id": "s1", "prompts": PROMPTS, "neutral_dataset_id": "ds1",
            "concepts": [{"token": "q", "feature_index": 5}], "grid": GRID, "control_seed": 4}
    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/steering-comparisons$", status=202, body=accepted)
        mcp = drive.build("read,jlens")
        seeded = drive.call(mcp, "run_jlens_steering_comparison", {**args, "neutral_seed": 9})
        plain = drive.call(mcp, "run_jlens_steering_comparison", args)
    assert not seeded.is_error and not plain.is_error
    posts = router.calls("POST", r"/jlens/")
    assert len(posts) == 2
    assert router.body(posts[0]) == {**args, "n_neutral": 64, "gpu": "auto", "neutral_seed": 9}
    assert "neutral_seed" not in router.body(posts[1])


# ── Review 055 (2026-12-12): regression tests for mutations no test above caught ─────────────────────────────────


def test_the_control_seed_is_used_and_the_control_ce_is_the_controls(loaded):
    """M2 (seed ignored) and M24 (control CE read with the arm's vector) survived the builder's suite."""
    def controls(seed):
        trace: list = []
        C.run_comparison(
            model=loaded.model, layers_module=loaded.structure.layers_module, tokenizer=loaded.tokenizer,
            W_U=loaded.unembedding, transport=Lens([LAYER]), sae_decoder=C.sae_decoder_of(StubSAE()), layer=LAYER,
            prompts=PROMPTS, neutral=NEUTRAL, concepts=[C.Concept(token="q", feature_index=5)], grid=[1.0], seed=seed,
            trace=trace)
        return trace

    a, b = controls(11), controls(12)
    ctl = lambda tr, role="control": [t["vector"] for t in tr if t["role"] == role and t["arm"] == "sae"][0]
    arm = lambda tr, role: [t["vector"] for t in tr if t["role"] == role and t["arm"] == "sae"][0]
    assert not torch.allclose(ctl(a), ctl(b))  # another seed, another control direction
    assert torch.equal(ctl(a), ctl(controls(11)))  # the same seed, the same control
    assert torch.equal(ctl(a, "control_ce"), ctl(a)) and not torch.equal(arm(a, "control_ce"), arm(a, "arm_ce"))


def _arm(*rows):
    return {"status": "ran", "per_strength": [
        {"strength": s, "separated_from_control": sep, "ce_increase": s, "control_ce_increase": 0.0}
        for s, sep in rows]}


def test_first_separation_is_the_smallest_strength_and_a_tie_names_no_winner():
    """M6 (first separation read from the top of the grid) and M5 (a tie named a winner) survived."""
    per = _arm((4.0, True), (0.5, False), (1.0, True))["per_strength"]
    assert C.first_separating(per)["strength"] == 1.0
    arms = {n: {"status": "ran", "first_separating": {"strength": s, "ce_increase": 0.1, "control_ce_increase": 0.0}}
            for n, s in (("jlens", 1.0), ("sae", 1.0), ("unembedding", 2.0))}
    assert C.compare(arms)["comparison"]["lowest_separating_arm"] is None
    arms["sae"]["first_separating"]["strength"] = 0.5
    assert C.compare(arms)["comparison"]["lowest_separating_arm"] == "sae"


def test_a_lens_not_fitted_at_the_layer_is_a_missing_arm(loaded):
    """M7 (the lens's layer coverage unchecked) survived: a lens fitted elsewhere must not steer at this layer."""
    dirs = C.arm_directions(W_U=loaded.unembedding, token_ids=[3], layer=LAYER, transport=Lens([LAYER + 1]),
                            sae_decoder=None, feature_index=0)
    assert dirs["jlens"]["direction"] is None and "not fitted at layer" in dirs["jlens"]["missing"]


@pytest.mark.asyncio
async def test_an_sae_of_another_model_is_refused(async_session, monkeypatch):
    """M22 (the SAE/model mismatch check) survived."""
    from src.api.v1.endpoints import jlens as endpoint
    from src.workers import jlens_comparison_tasks as W

    async def texts(db, dataset_id, column, n, seed):
        return list(NEUTRAL), {"dataset_id": dataset_id, "column": "text", "n": n, "sample_seed": seed, "sha256": "n"}

    monkeypatch.setattr(endpoint, "_dataset_texts", texts)
    model_a, sae_a = await _model_and_sae(async_session)
    model_b, _ = await _model_and_sae(async_session)
    with patch.object(W.run_jlens_steering_comparison_task, "delay", return_value=MagicMock(id="t")) as delay:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            r = await client.post("/api/v1/jlens/steering-comparisons", json=_body(model_b, sae_a))
    assert r.status_code == 409 and "belongs to model" in r.text and delay.call_count == 0


def test_the_task_rechecks_the_gate_and_stores_it_on_the_record():
    """M11 (the worker's gate recheck bypassed), M12 (gate decision not written) and M13 (result without its gate)
    survived. The task must recheck the ROUTE'S ticket with the lens it uses, and write the decision onto the row."""
    from contextlib import contextmanager

    from src.services.jlens_gate import GateBlock
    from src.workers import jlens_comparison_tasks as W

    block = GateBlock(applies=True, slug="org--cmp", decision="go", state="go", identity_check="match",
                      lens_sha256="b" * 64)
    record = SimpleNamespace(id="m1", repo_id="org/cmp", name="org/cmp")

    class _Q:
        def __init__(self, obj):
            self.obj = obj

        def filter(self, *a):
            return self

        def first(self):
            return self.obj

    class _DB:
        def query(self, cls):
            return _Q(record if cls.__name__ == "Model" else SimpleNamespace(id="s1"))

    @contextmanager
    def fake_db():
        yield _DB()

    writes = []
    loaded = SimpleNamespace(model=None)
    with patch("src.core.database.get_sync_db", fake_db), \
            patch.object(W, "_write", lambda cid, **f: writes.append(f)), \
            patch("src.services.jlens_gate.worker_recheck", return_value=block) as recheck, \
            patch("src.services.circuit_capture_service._load_sae_sync", return_value="sae"), \
            patch("src.services.jlens_model_registry.load_for_readout", return_value=loaded), \
            patch("src.services.jlens_model_registry.estimate_weights_mb", return_value=1), \
            patch.object(W.jlens_progress, "place_on_card", return_value=None), \
            patch.object(W.jlens_progress, "release_card"), patch.object(W.jlens_progress, "update_row"), \
            patch.object(W, "comparison_run", return_value={"concepts": []}):
        W.run_jlens_steering_comparison_task.push_request(id="t-cmp")
        try:
            W.run_jlens_steering_comparison_task.run(
                comparison_id="jsc_1", model_id="m1", sae_id="s1", layer=LAYER, prompts=PROMPTS, neutral=NEUTRAL,
                concepts=[{"token": "q", "feature_index": 5}], grid=GRID, control_seed=4, artifact_id="org--cmp",
                gate_ticket={"applies": True, "ticket": "x"})
        finally:
            W.run_jlens_steering_comparison_task.pop_request()
    assert recheck.call_count == 1
    assert recheck.call_args.args[0] == {"applies": True, "ticket": "x"} and recheck.call_args.kwargs["uses_lens"]
    final = [w for w in writes if w.get("status") == "complete"]
    assert len(final) == 1
    assert final[0]["gate_decision"] == "go" and final[0]["lens_sha256"] == "b" * 64
    assert final[0]["results"]["gate"] == block.to_dict()


@pytest.mark.asyncio
async def test_an_unreadable_neutral_dataset_neither_files_nor_spends_an_approval(async_session, monkeypatch):
    """055 debt: the neutral dataset is read BEFORE the approval gate. An agent's first call naming an unreadable one is
    refused without filing an approval; an approved re-call whose dataset has since become unreadable is refused and
    its approval stays `approved`. (Control: drop the pre-gate dependency and this goes red.)"""
    from fastapi import HTTPException
    from sqlalchemy import select

    from src.api.v1.endpoints import jlens as endpoint
    from src.core.approval_payload import APPROVAL_REQUEST_HEADER
    from src.core.database import AsyncSessionLocal
    from src.models.agent_approval import AgentApprovalRequest
    from src.workers import jlens_comparison_tasks as W
    from src.workers import jlens_progress

    agent = {"X-MiStudio-Agent": "claude-desktop"}
    readable = {"yes": True}

    async def texts(db, dataset_id, column, n, seed):
        if not readable["yes"]:
            raise HTTPException(status_code=409, detail=f"Could not read dataset {dataset_id!r}: gone")
        return list(NEUTRAL), {"dataset_id": dataset_id, "column": "text", "n": n, "sample_seed": seed, "sha256": "n"}

    async def approvals():
        async with AsyncSessionLocal() as fresh:
            return (await fresh.execute(select(AgentApprovalRequest))).scalars().all()

    monkeypatch.setattr(endpoint, "_dataset_texts", texts)
    model_id, sae_id = await _model_and_sae(async_session)
    url = "/api/v1/jlens/steering-comparisons"
    with patch.object(W.run_jlens_steering_comparison_task, "delay", return_value=MagicMock(id="t")) as delay, \
            patch.object(jlens_progress, "open_row"):
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            readable["yes"] = False
            first = await client.post(url, json=_body(model_id, sae_id), headers=agent)
            assert first.status_code == 409, first.text
            assert await approvals() == []
            readable["yes"] = True
            filed = await client.post(url, json=_body(model_id, sae_id), headers=agent)
            rid = filed.json()["approval_request_id"]
            assert (await client.post(f"/api/v1/mcp/approvals/{rid}/approve")).status_code == 200
            readable["yes"] = False
            again = await client.post(url, json=_body(model_id, sae_id), headers={**agent, APPROVAL_REQUEST_HEADER: rid})
    assert again.status_code == 409, again.text
    assert delay.call_count == 0
    (row,) = await approvals()
    assert row.status == "approved"
