"""Second worlds (debt 7); see the package docstring."""
from __future__ import annotations

from tests.support import covered_route_cases as crc
from tests.support.covered_route_cases import Override

W = crc.WORLDS


# ── a lens whose weights identity is not recorded (every lens fitted before 050, and an acquired one) ────────────────
# The world's default lens is committed once more WITHOUT the identity line a fit writes (`_jlens_artifact`, as
# `test_jlens_artifact_service.py` commits one). `jlens_gate.assess` then stamps `identity_unrecorded` on the gate block
# every rung-0 answer carries (FR-050.22), and the gate route shows it; a governed use of that lens refuses instead.
async def _identity_unrecorded(ctx) -> None:
    crc._jlens_artifact()  # noqa: SLF001


_UNRECORDED_KEYS = (
    "GET /api/v1/jlens/artifacts/{slug}/gate", "POST /api/v1/jlens/readout", "POST /api/v1/jlens/probe",
    "POST /api/v1/jlens/template-lens", "POST /api/v1/jlens/attention-readout",
)
# Not here: the governed uses (annotate, overrides, swap-demo runs, watchlist calibration). A lens with no recorded
# identity can carry no bound gate (`bind_gate` requires the identity), so such a use is refused `jlens_ungated`
# (seen: annotate answers 409) unless an operator override stands on that lens file.


def _with_own(key: str, setup) -> Override:
    """The key's own override with `setup` run after the key's own setup."""
    own = crc.OVERRIDES.get(key, Override())
    steps = [s for s in (own.setup, setup) if s is not None]  # the world's step after the key's own
    return Override(path=dict(own.path), body=own.body, replace_body=own.replace_body, query=own.query,
                    expect=own.expect, setup=crc._chain(*steps))  # noqa: SLF001


for _key in _UNRECORDED_KEYS:
    W.setdefault(_key, {})["identity_unrecorded"] = _with_own(_key, _identity_unrecorded)


# ── the default lens as a fit writes it: its per-layer lines (`jlens_fit_tasks`' recipe writer) ─────────────────────
# The world's lens recipe was written by hand without the lines a fit adds about its layers; a fit states the layers it
# covers, where J is the identity (the last layer: nothing after it), where the attention treatment applied, the scale
# per layer and the per-layer applicability. Identity Jacobians at layers 0 to 2, as the world's own.
FIT_LINES = ("attention_gradients_requested: full\n"
             "attention_gradients_applied_to_layers: [0, 1, 2]\n"
             "fitted_layers: [0, 1, 2]\n"
             "degenerate_layers: [2]\n"
             "layer_scales:\n  0: 1.0\n  1: 1.0\n  2: 1.0\n"
             "per_layer_applicability:\n"
             "  - layer: 0\n    has_attention: true\n    frozen_qk_applicable: true\n"
             "  - layer: 1\n    has_attention: true\n    frozen_qk_applicable: true\n"
             "  - layer: 2\n    has_attention: true\n    frozen_qk_applicable: true\n")


async def _as_fitted(ctx) -> None:
    from src.core.config import settings  # noqa: F401  (the caller pointed data_dir at the test root)
    from src.models.model import Model
    from src.services import jlens_identity

    row = await ctx.session.get(Model, ctx.world["model"])
    crc._jlens_artifact(identity=jlens_identity.current_identity(row), extra=FIT_LINES)  # noqa: SLF001


for _key in ("GET /api/v1/jlens/artifacts", "GET /api/v1/jlens/artifacts/{slug}/document",
             "GET /api/v1/jlens/artifacts/{slug}/document-v2", "POST /api/v1/jlens/documents/validate",
             "POST /api/v1/jlens/watchlists"):
    W.setdefault(_key, {})["as_fitted"] = Override(**{**_with_own(_key, None).__dict__,
                                                       "setup": crc._chain(_as_fitted, *([crc.OVERRIDES[_key].setup]  # noqa: SLF001
                                                                           if _key in crc.OVERRIDES and crc.OVERRIDES[_key].setup else []))})
# validate-v2's own case posts an acquired lens's v2 document that states no per-layer facts; this world posts the
# same document from a source that states where the attention treatment applied (the entries `jspace_documents`
# writes: one per layer the recipe's `attention_gradients_applied_to_layers` names).
W.setdefault("POST /api/v1/jlens/documents/validate-v2", {})["states_layers"] = Override(
    body=lambda w: {**crc._JLENS_V2_DOCUMENT, "recipe": {  # noqa: SLF001
        **crc._JLENS_V2_DOCUMENT["recipe"],  # noqa: SLF001
        "per_layer_applicability": [{"layer": 0, "attention_gradients": "full"},
                                    {"layer": 1, "attention_gradients": "full"}]}},
    replace_body=True)


# ── a finished fit's measurement row (`record_measurement`, as `fit_jlens_artifact` writes it at a fit's end) ───────
async def _fit_measured(ctx) -> None:
    from types import SimpleNamespace

    from starlette.concurrency import run_in_threadpool

    from src.services.jlens_fit_measure import Measured, record_measurement

    result = SimpleNamespace(jacobians={0: None, 1: None, 2: None}, prompts_seen=4, d_model=crc.TINY_D_MODEL,
                             max_seq_len=16)
    await run_in_threadpool(lambda: record_measurement(
        kind="fit", task_id="task-fit-1", model_id=ctx.world["model"], repo_id="fixture-org/fixture-model",
        result=result, measured=Measured(seconds_total=12.5, host_peak_rss_bytes=1 << 30),
        recipe={"chunk_n_inputs": 4, "corpus_name": "fixture-corpus", "corpus_construction": "prompts"},
        quoted={"seconds": 10.0}))


W.setdefault("GET /api/v1/jlens/fit-measurements", {})["one_fit"] = _with_own(
    "GET /api/v1/jlens/fit-measurements", _fit_measured)

# ── the disagreement queue after one annotation: the live `POST /jlens/annotate` on the world's feature, its direction
# resolved from the SAE's weights (when the route persists the row; a caller's own direction is not persisted). The
# world SAE's files are the fake Hub's placeholders, which no loader reads, so they are replaced first by a real
# Community Standard SAE (`save_sae_community_format`, the format an export and a Hub download leave) over the world
# model's width (the row's 768 is a placeholder the world's other reads never check) ──────────────────────────────
async def _world_sae_on_disk(ctx) -> None:
    import shutil

    from src.core.config import settings
    from src.ml.community_format import CommunityStandardConfig, save_sae_community_format
    from src.ml.sparse_autoencoder import create_sae

    sae_dir = settings.resolve_data_path(f"{crc.backstop_world_prefix()}/sae")
    shutil.rmtree(sae_dir, ignore_errors=True)
    sae = create_sae("standard", hidden_dim=crc.TINY_D_MODEL, latent_dim=16)
    save_sae_community_format(sae, CommunityStandardConfig(model_name="fixture-model",
                                                           hook_point="blocks.0.hook_resid_post", hook_point_layer=0,
                                                           d_in=crc.TINY_D_MODEL, d_sae=16), sae_dir)


W.setdefault("GET /api/v1/jlens/annotations", {})["annotated"] = _with_own(
    "GET /api/v1/jlens/annotations", crc._chain(  # noqa: SLF001
        _world_sae_on_disk, crc._set("external_sae.ExternalSAE", "sae", d_model=crc.TINY_D_MODEL),  # its true width
        crc._call(  # noqa: SLF001
        "POST /api/v1/jlens/annotate", body=lambda w: {"model_id": w["model"], "feature_id": w["feature"], "layer": 0}),
        # a reviewer's verdict on that row, imported as miDataworks' label run sends it
        crc._call("POST /api/v1/jlens/annotations/import-labels", body=lambda w: {  # noqa: SLF001
            "source": {"kind": "inline", "rows": [{
                "sae_id": w["sae"], "feature_index": 0, "surface": "decoder", "lens_type": "JACOBIAN_LENS",
                "verdict": "label_wrong", "reviewed_label": "Italian capitals", "lexical_disagreement": 0.7}]},
            "manifest": {"dataset_version": "dsv_labels_3", "run_id": "lr_9", "rubric": "jlens-label/1",
                         "judges": ["judge-a", "judge-b"],
                         "warnings": [{"code": "judge_is_labeler",
                                       "message": "a judge also wrote the existing label"}]}})))


# ── a measured band report: one profile per fitted layer, as `POST /jlens/band-report`'s task saves it ────────────
# (`build_band_report` + `save_band_report`, the task's own calls; the world's report was built with no profiles, the
# least a gate weighs). The profiles are a structured three-layer curve, as `test_jlens_band_service.structured`.
async def _band_measured(ctx) -> None:
    from src.core.config import settings
    from src.ml.jlens_metrics import LayerProfile
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_band_report import build_band_report
    from src.services.jlens_band_service import save_band_report

    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()
               if a.slug == ctx.world["jlens_slug"])
    profiles = [LayerProfile(layer=i, kurtosis=k, autocorrelation=0.9, autocorrelation_null=0.85)
                for i, k in enumerate((0.2, 2.4, 6.0))]
    save_band_report(ref.directory, build_band_report(ctx.world["model"], profiles, control_seed=7))


W.setdefault("GET /api/v1/jlens/artifacts/{slug}/band-report", {})["measured"] = _with_own(
    "GET /api/v1/jlens/artifacts/{slug}/band-report", _band_measured)

# ── export readiness with a profile candidate: one rung-2 intervention record of the lens (the worker's write) ─────
W.setdefault("GET /api/v1/jlens/artifacts/{slug}/handoffs", {})["with_record"] = _with_own(
    "GET /api/v1/jlens/artifacts/{slug}/handoffs", crc._jlens_intervention_record)  # noqa: SLF001


# ── a watchlist with a concept the model's tokenizer splits (`multi_piece_caveats`: the score reads the first piece
# only, so create records the caveat on the version, in `warnings` and `caveats`) ─────────────────────────────────
_SPLIT = "hello world"  # two words of the world tokenizer's vocabulary: two pieces


def _split_watchlist(w) -> dict:
    return {"artifact_ref": w["jlens_slug"], "concepts": [{"token": " Paris", "threshold": 0.5},
                                                         {"token": _SPLIT, "threshold": 0.5}],
            "control_set": [" the"]}


W.setdefault("POST /api/v1/jlens/watchlists", {})["multi_piece"] = Override(body=_split_watchlist)


async def _split_created(ctx) -> None:
    """That watchlist created through the live route, as its case sends it; `world["watchlist_split"]` is its id."""
    from src.main import app

    req = crc.request_for(app, crc.Case("POST /api/v1/jlens/watchlists", "operator", 200, world="multi_piece"),
                          ctx.world)
    response = await ctx.client.post(req["path"], json=req["body"])
    assert response.status_code in (200, 201), response.text[:400]
    answer = response.json()
    ctx.world.ids["watchlist_split"] = answer["watchlist"]["id"]


W.setdefault("GET /api/v1/jlens/watchlists", {})["multi_piece"] = Override(setup=_split_created)
for _key in ("GET /api/v1/jlens/watchlists/{watchlist_id}", "POST /api/v1/jlens/watchlists/{watchlist_id}/versions"):
    W.setdefault(_key, {})["multi_piece"] = Override(path={"watchlist_id": "watchlist_split"}, setup=_split_created)


# ── consumer checks while miServer holds the lens's bytes but has not mounted them: `not_run`, naming the mount ─────
# (miServer's read answers in its own wire shape, as `backstop_world.stub_siblings` installs it for every world, with
# `mounted` false: the lens was imported and not mounted yet.)
async def _held_not_mounted(ctx) -> None:
    from src.services import miserver_jlens_readout

    ctx.monkeypatch.setattr(miserver_jlens_readout, "find_lens",
                            lambda sha: {"id": "ml_bkst", "lens_sha256": sha, "mounted": False})


W.setdefault("POST /api/v1/jlens/artifacts/{slug}/consumer-checks", {})["not_mounted"] = _with_own(
    "POST /api/v1/jlens/artifacts/{slug}/consumer-checks", _held_not_mounted)
