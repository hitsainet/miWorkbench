"""Second worlds (debt 7); see the package docstring."""
from __future__ import annotations

from tests.support import covered_route_cases as crc
from tests.support.covered_route_cases import Override

W = crc.WORLDS


# ── circuits: a circuit built from the world's discovery run, so it carries that run's candidate edge ──────────────
# The world's own circuit was written with no edges; `POST /circuit-discovery/{run_id}/build-circuit` (the producer
# the UI and `build_circuit_from_discovery` call) builds one with the completed run's candidate as its edge.
_BUILD_EDGED = crc._call("POST /api/v1/circuit-discovery/{run_id}/build-circuit",  # noqa: SLF001
                         body=lambda w: {"name": "crc edged circuit"}, keep={"circuit_edged": "id"}, status=(201,),
                         once="circuit_edged")


async def _edge_failed_validation(ctx: crc.Context) -> None:
    """The edge's rung-2 intervention ran and failed: 017's writer (`CircuitService.write_edge_validation`, the only
    path validation results take onto a circuit's edges) records rung 2 in `tested_and_failed`, citing the world's
    edge-batch manifest, so the edge's history list is served filled."""
    if ctx.world.ids.get("circuit_edged_failed"):
        return
    from src.models.circuit import Circuit
    from src.services.circuit_service import CircuitService

    circuit = await ctx.session.get(Circuit, ctx.world["circuit_edged"])
    updates = {(e["up"]["layer"], e["up"]["feature_idx"], e["down"]["layer"], e["down"]["feature_idx"]):
               {"tested_and_failed": [2], "validation_manifest_ref": ctx.world["edge_manifest"]}
               for e in circuit.edges}
    assert updates, "the built circuit carries no edge"
    await CircuitService.write_edge_validation(ctx.session, circuit, updates)
    ctx.world.ids["circuit_edged_failed"] = True


_EDGED = crc._chain(_BUILD_EDGED, _edge_failed_validation)  # noqa: SLF001
_ON_EDGED = {"circuit_id": "circuit_edged"}
for _key in ("GET /api/v1/circuits/{circuit_id}", "GET /api/v1/circuits/{circuit_id}/export",
             "PATCH /api/v1/circuits/{circuit_id}", "POST /api/v1/circuits/{circuit_id}/promote"):
    W.setdefault(_key, {})["with_edges"] = Override(path=_ON_EDGED, setup=_EDGED)
# A circuit created and imported with an edge between its two members.
_TWO = [{"layer": 0, "member_kind": "feature_ref", "feature": {"feature_idx": 0, "strength": 1.0}},
        {"layer": 1, "member_kind": "feature_ref", "feature": {"feature_idx": 1, "strength": 1.0}}]
W.setdefault("POST /api/v1/circuits", {})["with_edges"] = Override(
    body=lambda w: {"name": "crc circuit with an edge", "saes": [{"layer": 0, "sae_id": w["sae"]},
                                                                  {"layer": 1, "sae_id": w["sae"]}],
                    "members": _TWO, "edges": [{"up": {"layer": 0, "feature_idx": 0},
                                                "down": {"layer": 1, "feature_idx": 1},
                                                "tested_and_failed": [2]}]}, replace_body=True)
W.setdefault("POST /api/v1/circuits/import", {})["with_edges"] = Override(
    setup=crc._chain(_EDGED, crc._call("GET /api/v1/circuits/{circuit_id}/export", path=_ON_EDGED,  # noqa: SLF001
                                       keep={"circuit_doc": "*"})),
    body=lambda w: w["circuit_doc"], replace_body=True)


# ── health: a deployment still carrying an old name ──────────────────────────────────────────────────────────────
# One retired variable set beside its new name with a different value (the environment the operator left behind at
# the rebrand: `also_set`, `conflicts`, `retired_but_set`), and one request that arrived on an old host name (the host
# middleware records it: `in_use`). Names come from `core/legacy_names`' own tables.
async def _old_names_in_force(ctx: crc.Context) -> None:
    from src.core import legacy_names

    row = legacy_names.ENV[0]
    ctx.monkeypatch.setenv(row.new, "http://new.example")
    ctx.monkeypatch.setenv(row.old, "http://old.example")
    host = legacy_names.HOSTS[0].old
    response = await ctx.client.get("/api/v1/environment", headers={"host": host})
    assert response.status_code == 200, response.text[:300]


W.setdefault("GET /api/health", {})["old_names"] = Override(setup=_old_names_in_force)


# ── datasets: a whole-repo download (several splits) holding one long document ───────────────────────────────────
# `download_dataset_task` with no split saves `load_dataset`'s DatasetDict as is (`save_to_disk(raw_path)`), so the
# download has split names; a document over `MAX_CELL_CHARS` is cut and named in its row's `truncated`.
async def _split_download(ctx: crc.Context) -> None:
    import uuid

    from datasets import Dataset as HFDataset, DatasetDict

    from src.models.dataset import Dataset, DatasetStatus
    from src.services.probe_dataset_rows import MAX_CELL_CHARS

    raw = ctx.data_dir / "datasets" / "raw" / "fixture-org__long-docs"
    long_doc = "word " * (MAX_CELL_CHARS // 5 + 10)
    DatasetDict({"train": HFDataset.from_dict({"text": [long_doc, "a short one"]}),
                 "test": HFDataset.from_dict({"text": ["held out"]})}).save_to_disk(str(raw))
    row = Dataset(id=uuid.uuid4(), name="crc long docs", source="HuggingFace", hf_repo_id="fixture-org/long-docs",
                  status=DatasetStatus.READY, num_samples=3, raw_path=str(raw), extra_metadata={})
    ctx.session.add(row)
    await ctx.session.commit()
    ctx.world.ids["dataset_splits"] = str(row.id)


W.setdefault("GET /api/v1/datasets/{dataset_id}/rows", {})["split_download"] = Override(
    path={"dataset_id": "dataset_splits"}, query=lambda w: {"split": "train"}, setup=_split_download)


# ── features: an SAE whose decoder is on disk, over the world's downloaded model ─────────────────────────────────
# The world SAE's files are placeholders (no loader recognises them), so its logit lens answers "unavailable"; and the
# world model's vocabulary (8 tokens) is smaller than the lens's top 10. This world downloads a second tiny Llama with
# a 16-word vocabulary (the Hub cache layout `write_snapshot` writes) and registers a real Community Standard SAE over
# it (`save_sae_community_format`, the format an export and a Hub download leave), with one extracted feature: the lens
# decodes that feature's direction through the model's real unembedding.
_LENS_WORDS = ["[UNK]", "[PAD]", "<eos>", "hello", "world", "the", "cat", "sat", "on", "a", "mat", "dog", "ran",
               "far", "away", "home"]


def _lens_model_snapshot(model_dir) -> None:
    import json
    import tempfile
    from pathlib import Path

    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import LlamaConfig, LlamaForCausalLM

    snap = Path(model_dir) / "models--fixture-org--lens-model" / "snapshots" / crc.SNAPSHOT_REVISION
    snap.mkdir(parents=True, exist_ok=True)
    config = LlamaConfig(hidden_size=crc.TINY_D_MODEL, intermediate_size=16, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, vocab_size=len(_LENS_WORDS),
                         max_position_embeddings=64)
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        LlamaForCausalLM(config).save_pretrained(tmp, safe_serialization=True)
        for path in Path(tmp).iterdir():
            (snap / path.name).write_bytes(path.read_bytes())
    tok = Tokenizer(WordLevel({w: i for i, w in enumerate(_LENS_WORDS)}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    (snap / "tokenizer.json").write_text(tok.to_str())
    special = {"unk_token": "[UNK]", "pad_token": "[PAD]", "eos_token": "<eos>"}
    (snap / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "PreTrainedTokenizerFast",
                                                            "model_max_length": 64, **special}))
    (snap / "special_tokens_map.json").write_text(json.dumps(special))
    (snap.parents[1] / "refs").mkdir(parents=True, exist_ok=True)
    (snap.parents[1] / "refs" / "main").write_text(crc.SNAPSHOT_REVISION)
async def _lens_sae(ctx: crc.Context) -> None:
    if "feature_lens" in ctx.world.ids:
        return
    from src.core.config import settings
    from src.ml.community_format import CommunityStandardConfig, save_sae_community_format
    from src.ml.sparse_autoencoder import create_sae
    from src.models.external_sae import ExternalSAE, SAEStatus
    from src.models.feature import Feature
    from src.models.model import Model, ModelStatus, QuantizationFormat

    model_local = "models/raw/m_crc_lens"
    _lens_model_snapshot(settings.resolve_data_path(model_local))
    ctx.session.add(Model(id="m_crc_lens", name="crc lens model", repo_id="fixture-org/lens-model",
                          architecture="llama", params_count=1, quantization=QuantizationFormat.FP16,
                          status=ModelStatus.READY, file_path=model_local,
                          architecture_config={"num_hidden_layers": 2, "hidden_size": crc.TINY_D_MODEL,
                                               "vocab_size": len(_LENS_WORDS), "model_type": "llama"}))
    await ctx.session.flush()
    d_model, d_sae = crc.TINY_D_MODEL, 16
    local = "crc_lens_sae"
    sae = create_sae("standard", hidden_dim=d_model, latent_dim=d_sae)
    save_sae_community_format(sae, CommunityStandardConfig(model_name="lens-model",
                                                           hook_point="blocks.0.hook_resid_post",
                                                           hook_point_layer=0, d_in=d_model, d_sae=d_sae),
                              settings.resolve_data_path(local))
    ctx.session.add(ExternalSAE(id="sae_crc_lens", name="crc lens sae", source="local", status=SAEStatus.READY.value,
                                local_path=local, model_id="m_crc_lens", model_name="lens-model", layer=0,
                                hook_type="hook_resid_post", n_features=d_sae, d_model=d_model))
    await ctx.session.flush()
    ctx.session.add(Feature(id="feat_crc_lens_0", external_sae_id="sae_crc_lens",
                            extraction_job_id=ctx.world["extraction"], neuron_index=0, name="lens feature",
                            activation_frequency=0.1, interpretability_score=0.5, max_activation=1.0))
    await ctx.session.commit()
    ctx.world.ids.update(feature_lens="feat_crc_lens_0", sae_lens="sae_crc_lens")


W.setdefault("GET /api/v1/features/{feature_id}/logit-lens", {})["decoder_on_disk"] = Override(
    path={"feature_id": "feature_lens"}, setup=_lens_sae)


# ── features, feature groups: the extraction grouped by the real service ─────────────────────────────────────────
# `crc._grouping` stores real top examples on two features ("the cat sat", prime token "cat") and runs
# `FeatureGroupingService.compute` as the worker does: one group forms, and the token index links the two features.
async def _grouped(ctx: crc.Context) -> None:
    await crc._once("group", crc._grouping)(ctx)  # noqa: SLF001
    ctx.world.ids["feature_grouped"] = "feat_bkst_1"


W.setdefault("GET /api/v1/extractions/{extraction_id}/feature-groups", {})["grouped"] = Override(setup=_grouped)
W.setdefault("GET /api/v1/features/{feature_id}/related", {})["grouped"] = Override(
    path={"feature_id": "feature_grouped"}, setup=_grouped)
W.setdefault("GET /api/v1/features/{feature_id}/token-analysis", {})["grouped"] = Override(
    path={"feature_id": "feature_grouped"}, setup=_grouped)


# ── labeling: a finished labeling job whose judge gave one feature no label ─────────────────────────────────────────
# `LabelingService._persist_label_outcome` (the only place a labeling outcome reaches `features`) records the failure
# with its reason, so the coverage breakdown has a reason to report.
async def _one_label_failed(ctx: crc.Context) -> None:
    from datetime import datetime, timezone

    from src.models.feature import Feature
    from src.models.labeling_job import LabelingJob
    from src.services.labeling_service import LabelingService

    job = await ctx.session.get(LabelingJob, ctx.world["labeling_failed_job"])
    feature = await ctx.session.get(Feature, "feat_bkst_2")
    status = LabelingService(ctx.session)._persist_label_outcome(  # noqa: SLF001
        feature, {"specific": ""}, [], labeling_job=job, labeled_at=datetime.now(timezone.utc),
        label_source_value="llm", prompt_fingerprint=None, judge_model="fixture-judge")
    assert status == LabelingService.LABEL_STATUS_FAILED, status
    await ctx.session.commit()


W.setdefault("GET /api/v1/labeling/{extraction_job_id}/coverage", {})["one_failed"] = Override(setup=crc._chain(  # noqa: SLF001
    crc._row("labeling_job.LabelingJob", "labeling_failed_job", ident="label_crc_failed",  # noqa: SLF001
             extraction_job_id=lambda w: w["extraction"], labeling_method="local",
             status=lambda w: crc._status("labeling_job.LabelingStatus", "COMPLETED")()),  # noqa: SLF001
    _one_label_failed))
# Two completed trials over one panel (`crc._trials`, as `label_features_trial_task` stores them).
W.setdefault("GET /api/v1/labeling/trials", {})["two_trials"] = Override(setup=crc._once("trial_a", crc._trials))  # noqa: SLF001


# ── math fixes: a probe run evaluated on a held-out set; a discovery run validated after a fix ────────────────────
# A completed probe run trained on the world's train view and evaluated on its out-of-distribution view
# (`detector_fixtures.run_and_probe`, as the detector tests write one): its re-run arguments name that eval view.
async def _evaluated_probe_run(ctx: crc.Context) -> None:
    from src.models.model import Model
    from src.models.probe_monitor import ProbeMonitorDataset
    from tests.support import detector_fixtures as dfx

    model = await ctx.session.get(Model, ctx.world["model"])
    train = await ctx.session.get(ProbeMonitorDataset, ctx.world["train_view"])
    evaluation = await ctx.session.get(ProbeMonitorDataset, ctx.world["eval_view"])
    calibration = await ctx.session.get(ProbeMonitorDataset, ctx.world["calibration_view"])
    await dfx.run_and_probe(ctx.session, model, train, eval_views=[evaluation], calibration_view=calibration,
                            behaviour=ctx.world["behaviour"])
    await ctx.session.commit()


W.setdefault("GET /api/v1/math-fixes/rerun-list", {})["evaluated_probe_run"] = Override(setup=_evaluated_probe_run)


# The world's discovery run had its edges validated with the rung-2 fix in force: the validation stamps the run
# (`math_fix_stamps.stamp`, what `CircuitInterventionService` does after a validation), so the run holds one stamp and
# misses the fixes it predates.
async def _validated_run_stamped(ctx: crc.Context) -> None:
    from src.services import math_fix_stamps

    await math_fix_stamps.stamp(ctx.session, "circuit_run", ctx.world["discovery"], ["057.rung2"])
    await ctx.session.commit()


W.setdefault("GET /api/v1/math-fixes/stamps", {})["stamped_run"] = Override(
    query=lambda w: {"kind": "circuit_run", "artifact_id": w["discovery"]}, setup=_validated_run_stamped)


def _own_plus(key: str, setup, **changes) -> Override:
    """The key's own case (`crc.OVERRIDES[key]`: its path, body, query and setup) with `setup` run after its own."""
    import dataclasses

    own = crc.OVERRIDES.get(key) or Override()
    return dataclasses.replace(own, setup=crc._chain(own.setup, setup) if own.setup else setup,  # noqa: SLF001
                               **changes)


# ── GPU cards: a host whose driver answers ─────────────────────────────────────────────────────────────────────────
# The test host has no NVIDIA driver, so every NVML read answers "no GPU". Two cards answer here (1+n), through the
# `pynvml` interface `gpu_status.read_cards` and `gpu_placement.list_cards` import: the hardware boundary, the way
# `crc.environment` answers the GPU monitor with two cards and `test_operations_api` drives `read_cards`.
_CARD_UUIDS = ["GPU-00000000-0000-0000-0000-000000000000", "GPU-00000001-0000-0000-0000-000000000001"]


def _two_cards(ctx: crc.Context) -> None:
    import sys
    import types

    mib = 1024 * 1024

    def memory(handle):
        return types.SimpleNamespace(total=24576 * mib, used=(512 + 1024 * handle) * mib,
                                     free=(24576 - 512 - 1024 * handle) * mib)

    nvml = types.ModuleType("pynvml")
    nvml.nvmlInit = lambda: None
    nvml.nvmlShutdown = lambda: None
    nvml.nvmlDeviceGetCount = lambda: 2
    nvml.nvmlDeviceGetHandleByIndex = lambda i: i
    nvml.nvmlDeviceGetMemoryInfo = memory
    nvml.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=7 * h, memory=3)
    nvml.nvmlDeviceGetComputeRunningProcesses = lambda h: [types.SimpleNamespace(pid=4100 + h,
                                                                                 usedGpuMemory=512 * mib)]
    nvml.nvmlDeviceGetUUID = lambda h: _CARD_UUIDS[h].encode()
    nvml.nvmlDeviceGetName = lambda h: b"Card"
    ctx.monkeypatch.setitem(sys.modules, "pynvml", nvml)


async def _two_cards_step(ctx: crc.Context) -> None:
    _two_cards(ctx)


# ── the worker watch: a GPU worker that finished a task and never acked it, with work waiting ─────────────────────
# Real broker structure, as `test_gpu_worker_watch` builds it: Celery publishes to a Redis database of this xdist
# worker's own (`real_broker.broker_database`), kombu's `basic_get` moves the message to `unacked` as a worker's
# prefetch does, and the task's SUCCESS result is ten minutes old; an evaluation of the world probe, pinned to the
# first card (its `gpu.<uuid>` queue), waits behind it.
_HELD: list = []  # the open channels holding the delivered message (a collected channel would restore it)


def _real_send_task():
    """Celery's own `send_task`, read before any case patches it (`crc.patch_dispatch` stubs it for the app's
    dispatches; this world is the producer, publishing to its own broker)."""
    from celery import Celery

    return _SEND_TASK or Celery.send_task


def _capture_send_task():
    from celery import Celery

    return Celery.send_task


_SEND_TASK = _capture_send_task()


async def _wedged_worker(ctx: crc.Context) -> None:
    import json
    import os
    import uuid
    from datetime import datetime, timedelta, timezone

    import redis
    from celery import Celery

    from src.services import gpu_queue_state as state
    from src.services.gpu_claim import queue_for as card_queue
    from src.workers import task_completion, task_liveness
    from tests.support.real_broker import broker_database

    base = os.environ.get("REDIS_URL", "redis://localhost:6379/0").rsplit("/", 1)[0]
    url = f"{base}/{broker_database(os.environ.get('PYTEST_XDIST_WORKER'))}"
    client = redis.Redis.from_url(url, socket_connect_timeout=1.0, socket_timeout=5.0)
    client.flushdb()
    ctx.monkeypatch.setenv("CELERY_BROKER_URL", url)
    ctx.monkeypatch.setenv("CELERY_RESULT_BACKEND", url)
    for module in (state, task_completion, task_liveness):
        ctx.monkeypatch.setattr(module, "_client", lambda: client)
    app = Celery("crc-wedged", broker=url, backend=url)
    finished = str(uuid.uuid4())
    send = _real_send_task()
    send(app, "src.workers.probe_monitor_tasks.run_probe_monitor", kwargs={"run_id": ctx.world["probe_run"]},
                  task_id=finished, queue="gpu.auto")
    connection = app.connection_for_read()
    channel = connection.channel()
    channel.do_restore = False
    message = channel.basic_get("gpu.auto", no_ack=False)
    assert message is not None, "the worker's prefetch took nothing"
    _HELD.append((connection, channel, message))
    done = (datetime.now(timezone.utc) - timedelta(seconds=600)).isoformat()
    client.set(f"celery-task-meta-{finished}", json.dumps({"status": "SUCCESS", "date_done": done, "result": {}}))
    send(app, "src.workers.probe_monitor_tasks.evaluate_probe_monitor",
                  kwargs={"probe_id": ctx.world["probe"], "dataset_ids": [ctx.world["eval_view"]]},
                  task_id=str(uuid.uuid4()), queue=card_queue(_CARD_UUIDS[0]))
    ctx.world.ids["wedged_task"] = finished


# ── the broker is down: no GPU queue can be read ──────────────────────────────────────────────────────────────────
# Redis refuses the connection (nothing listens on the port), so the queue source is named in `errors`, never read as
# "nothing queued".
async def _broker_down(ctx: crc.Context) -> None:
    import redis

    from src.services import gpu_queue_state as state

    down = redis.Redis(host="127.0.0.1", port=1, socket_connect_timeout=0.5, socket_timeout=0.5)
    ctx.monkeypatch.setattr(state, "_client", lambda: down)


for _key in ("GET /api/v1/operations/active-jobs", "GET /api/v1/operations/gpu-status"):
    W.setdefault(_key, {})["wedged_worker"] = _own_plus(_key, crc._chain(_two_cards_step, _wedged_worker))  # noqa: SLF001
    W.setdefault(_key, {})["broker_down"] = _own_plus(_key, _broker_down)
for _key in ("GET /api/v1/wsp/captures/preflight", "POST /api/v1/wsp/captures"):
    W.setdefault(_key, {})["two_cards"] = _own_plus(_key, _two_cards_step)


# ── steering: a saved comparison with the control arms on ────────────────────────────────────────────────────────
# The result a single-strength `generate_comparison` returns (`SteeringComparisonResponse`, built here through the
# schema the service builds it with): one feature steered with both control arms (`steering_scope.arms_for(True)`),
# its relative push measured on the unsteered arm with an off-unit decoder column flagged. The operator saves it with
# tags (`POST /steering/experiments`, the UI's save), so the experiment carries its features and tags.
def _comparison(world, comparison_id: str) -> dict:
    from datetime import datetime, timezone

    from src.schemas.steering import SteeringComparisonResponse
    from src.services import steering_scope

    feature = {"instance_id": "inst-1", "comparison_id": comparison_id, "feature_idx": 0, "layer": 0,
               "sae_id": world["sae"], "strength": 8.0, "label": "feature 0", "color": "teal"}
    metrics = {"perplexity": 12.5, "reply_perplexity_unsteered": 11.9, "coherence": None, "behavioral_score": None,
               "token_count": 6, "generation_time_ms": 40}
    arms = [{"arm": arm, "seed": seed, "text": f"The cat ({arm})", "vector_norm": 1.3}
            for arm, seed in steering_scope.arms_for(True)]
    push = [{"layer": 0, "scope": "all", "h_norm_mean": 4.2, "n_positions": 3, "delta_norm": 1.3,
             "relative_push": 0.31, "features": [{"feature_idx": 0, "coefficient": 7.0, "decoder_norm": 1.3,
                                                  "delta_norm": 9.1, "nonunit_decoder": True}],
             "flags": [steering_scope.NONUNIT_FLAG], "source": "unsteered_arm"}]
    result = SteeringComparisonResponse(
        comparison_id=comparison_id, sae_id=world["sae"], model_id=world["model"], prompt="The cat",
        unsteered={"text": "The cat sat on the mat", "metrics": metrics},
        steered=[{"text": "The cat cat cat", "feature_config": feature, "metrics": metrics, "relative_push": push,
                  "arms": arms, "flags": [steering_scope.NONUNIT_FLAG]}],
        metrics_summary={"features": 1}, total_time_ms=120, created_at=datetime.now(timezone.utc),
        gpu_uuid=_CARD_UUIDS[0], gpu_uuids=[_CARD_UUIDS[0]], scope="all",
        controls=sorted({a for a, _ in steering_scope.arms_for(True)}), controls_off=False)
    return result.model_dump(mode="json")


def _save_body(world, comparison_id: str) -> dict:
    return {"name": "crc saved comparison", "description": "feature 0 at strength 8, controls on",
            "comparison_id": comparison_id, "tags": ["cats", "controls-on"],
            "result": _comparison(world, comparison_id)}


_SAVED = crc._call("POST /api/v1/steering/experiments", body=lambda w: _save_body(w, "cmp_crc_saved"),  # noqa: SLF001
                   keep={"experiment_saved": "id"}, status=(200, 201), once="experiment_saved")
# The key's own case saves this seeded comparison (one steered output, its feature, both control arms, tags), so its
# answer serves `selected_features`, `tags` and `results.steered` filled. It was a placeholder `{"outputs": []}`,
# a list the schema does not have, which left the answer's lists empty in the key's own world.
crc.OVERRIDES["POST /api/v1/steering/experiments"] = Override(
    body=lambda w: _save_body(w, "cmp_crc_posted"), replace_body=True)
W.setdefault("GET /api/v1/steering/experiments", {})["saved_comparison"] = Override(setup=_SAVED)
W.setdefault("GET /api/v1/steering/experiments/{experiment_id}", {})["saved_comparison"] = Override(
    path={"experiment_id": "experiment_saved"}, setup=_SAVED)


# ── task queue: the operator queued a feature grouping ──────────────────────────────────────────────────────────────
# `POST /extractions/{id}/feature-groups/compute` dispatches the task and writes its queued task-queue row
# (`TaskQueueService.create_task_entry`, the task id beside it), so the active list holds it and a lookup of that
# task id finds the row.
_QUEUED = crc._once("queued_task", crc._via(  # noqa: SLF001
    "POST", "/api/v1/extractions/{extraction_id}/feature-groups/compute", body=lambda w: {},
    keep={"queued_task": "task_id"}, status=(202,)))
W.setdefault("GET /api/v1/task-queue/active", {})["grouping_queued"] = Override(setup=_QUEUED)
W.setdefault("GET /api/v1/task-queue/lookup/{task_id}", {})["grouping_queued"] = Override(
    path={"task_id": "queued_task"}, setup=_QUEUED)


# ── trainings: a training over cached activations ──────────────────────────────────────────────────────────────────
# A completed activation extraction of the world model (the row the extraction task leaves), and the operator's
# `POST /trainings` over it (`extraction_ids`): the training records the extractions it reads.
_FROM_CACHE = crc._once("training_cached", crc._chain(  # noqa: SLF001
    crc._row("activation_extraction.ActivationExtraction", "activation_done", ident="ext_m_crc_done",  # noqa: SLF001
             model_id=lambda w: w["model"], dataset_id=lambda w: w["dataset"], layer_indices=[0],
             hook_types=["residual"], max_samples=10, batch_size=8,
             status=lambda w: crc._status("activation_extraction.ExtractionStatus", "COMPLETED")()),  # noqa: SLF001
    crc._call("POST /api/v1/trainings", body=lambda w: {  # noqa: SLF001
        "model_id": w["model"], "dataset_ids": [w["dataset"]], "extraction_ids": [w["activation_done"]],
        "hyperparameters": {"hidden_dim": 768, "latent_dim": 1024, "training_layers": [0], "learning_rate": 3e-4,
                            "batch_size": 64, "total_steps": 1000}},
        keep={"training_cached": "id"}, status=(200, 201, 202))))
W.setdefault("GET /api/v1/trainings", {})["from_cache"] = Override(setup=_FROM_CACHE)
W.setdefault("GET /api/v1/trainings/{training_id}", {})["from_cache"] = Override(
    path={"training_id": "training_cached"}, setup=_FROM_CACHE)


# ── cluster profiles: a profile bound, on import, to another model's SAE ──────────────────────────────────────────
# The world profile's own export (the UI's round trip), imported with the operator's explicit binding to the lens
# world's SAE (same width, a different model): the import binds it and says why it warns.
W.setdefault("POST /api/v1/cluster-profiles/import", {})["warn_bind"] = Override(
    body=lambda w: {"payload": w["crc_profile_doc"], "bind_sae_id": w["sae_lens"]}, replace_body=True,
    setup=crc._chain(_lens_sae, crc.OVERRIDES["POST /api/v1/cluster-profiles/import"].setup))  # noqa: SLF001


# ── extraction templates: an exported file with one entry hand-edited out of shape ────────────────────────────────
# The family's own export of its template (the UI's round trip), plus one entry an operator edited by hand and left
# without `layer_indices`: the import takes the good entry and reports the broken one by name, per item.
def _with_broken_entry(w) -> dict:
    doc = dict(w["crc_extraction_template_doc"])
    doc["templates"] = list(doc["templates"]) + [{"name": "crc hand-edited template", "hook_types": ["residual"]}]
    return {**doc, "overwrite_duplicates": True}


W.setdefault("POST /api/v1/extraction-templates/import", {})["one_broken"] = Override(
    body=_with_broken_entry, replace_body=True,
    setup=crc.OVERRIDES["POST /api/v1/extraction-templates/import"].setup)


# ── enhanced labeling: a batch over a feature already in flight and one from another extraction ───────────────────
# One feature's enhanced labeling is running (the row `_queue_job` leaves once its worker started), and the operator's
# selection also names a feature of another extraction: the batch queues the free one, reports the running one as
# already active and the stranger as skipped.
W.setdefault("POST /api/v1/extractions/{extraction_id}/label/enhanced/batch", {})["mixed_selection"] = Override(
    body=lambda w: {"feature_ids": [w["feature"], "feat_bkst_1", w["feature_nofiles"]]}, replace_body=True,
    setup=crc._row("enhanced_labeling_job.EnhancedLabelingJob", "enhanced_in_flight",  # noqa: SLF001
                   ident="elj_crc_in_flight", feature_id="feat_bkst_1", endpoint="http://127.0.0.1:9/v1",
                   model="fixture-judge", status="running"))


# ── models: the estimate of a whole-model extraction ──────────────────────────────────────────────────────────────
# Every layer of the world model (its architecture config: 12), three hooks, 200,000 samples: the estimate warns of
# the disk and the time such a run takes.
W.setdefault("POST /api/v1/models/{model_id}/estimate-extraction", {})["whole_model"] = Override(
    body=lambda w: {"layer_indices": list(range(12)), "hook_types": ["residual", "mlp", "attention"],
                    "batch_size": 64, "max_samples": 200_000})


# ── SAEs: a batch extraction naming an SAE still downloading ──────────────────────────────────────────────────────
# A second SAE whose Hub download is under way (the row the download route leaves until its task finishes), selected
# with the world's ready SAE: the batch runs the ready one and skips the other with its reason.
W.setdefault("POST /api/v1/saes/batch-extract-features", {})["one_downloading"] = Override(
    body=lambda w: {"sae_ids": [w["sae"], w["sae_downloading"]]},
    setup=crc._row("external_sae.ExternalSAE", "sae_downloading", ident="sae_crc_downloading",  # noqa: SLF001
                   name="crc downloading sae", source="huggingface", hf_repo_id="fixture-org/fixture-sae",
                   status=lambda w: crc._status("external_sae.SAEStatus", "DOWNLOADING")().value,  # noqa: SLF001
                   model_id=lambda w: w["model"], layer=0, hook_type="hook_resid_post", n_features=16))


# ── models: a delete selection holding another model's extraction ─────────────────────────────────────────────────
# A completed activation extraction of a second model (the row the extraction task leaves) named in a delete under
# the world model: the world model's own extraction is deleted, the other is refused per id ("not found for this
# model") and nothing of it is touched.
W.setdefault("DELETE /api/v1/models/{model_id}/extractions", {})["other_models_id"] = Override(
    body=lambda w: {"extraction_ids": [w["activation"], w["activation_other_model"]]}, replace_body=True,
    setup=crc._row("activation_extraction.ActivationExtraction", "activation_other_model",  # noqa: SLF001
                   ident="ext_m_crc_other", model_id=lambda w: w["model_nofiles"], dataset_id=lambda w: w["dataset"],
                   layer_indices=[0], hook_types=["residual"], max_samples=10, batch_size=8,
                   status=lambda w: crc._status("activation_extraction.ExtractionStatus", "COMPLETED")()))  # noqa: SLF001
