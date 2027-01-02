"""An HTTP case for every covered route (046 P8, FTASKS 9.1; FTID §8.4; WT8).

A covered route is a key of the committed answer contract's `responses` or `excluded`
(`docs/schemas/miworkbench-answers-v1.json`): the routes an MCP tool or a sibling app calls. Each gets one case, or two
when the route is gated (an agent call outside `MCP_POD_AGENTS` answers 202 and files an approval, IC-4; the operator's
call answers the route's own status). A case drives the LIVE app, so the answer middleware
(`tests/support/answer_middleware.py`) checks the real served bytes against the contract.

- **Rows.** `backstop_world.build_world` writes one world of rows (a ready model, dataset, extraction, SAE, features,
  circuits, probe-monitor rows, a behaviour, a judge prompt); a case names them through `backstop_world.world_request`
  (path parameters by name, the body the route's own schema admits, merged with `backstop_world.BODIES`). `OVERRIDES`
  below holds what a covered route needs beyond the gated set the world was built for.
- **Dispatch.** GPU and worker dispatch is patched at the primitives `tests/support/route_walk.py` names
  (`GPU_PRIMITIVES`, `ENQUEUE_METHODS`): nothing is queued for real, and each reach is recorded.
- **The router map.** `covered_for_router("<file>.py")` gives the keys whose endpoint is defined in that file (the
  endpoint map is the live app's, through `answers_contract.operations`), for the per-router modules of 9.2.
"""
from __future__ import annotations

import functools
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

AGENT_HEADERS = {"X-MiStudio-Agent": "miassist"}  # an agent outside MCP_POD_AGENTS: a gated route files an approval


@dataclass(frozen=True)
class Case:
    key: str                 # "<METHOD> <path template>", the contract key
    caller: str              # "operator" or "agent"
    expect: int              # the status the case requires
    world: str = ""          # "" the key's own world; else a SECOND world's name (`WORLDS`, debt 7)

    @property
    def id(self) -> str:
        return f"{self.key} [{self.caller}]" + (f" @{self.world}" if self.world else "")

    @property
    def ratchet_key(self) -> str:
        """The case's entry in the empty-list ratchet (`EMPTY_LISTS_PATH`): its key, or `<key> @<world>`."""
        return f"{self.key} @{self.world}" if self.world else self.key


@dataclass
class Override:
    """What one key needs beyond `world_request`: path-parameter world keys, a body patch or a whole body, query
    values, a status other than the contract's lone 2xx, and a setup run against the world before the call."""
    path: dict[str, str] = field(default_factory=dict)
    body: Optional[Callable[[Any], Any]] = None
    replace_body: bool = False
    query: Optional[Callable[[Any], dict]] = None
    expect: Optional[int] = None
    setup: Optional[Callable[..., Any]] = None  # async (Context) -> None, after the family's setup


async def extend_world(session: Any, world: Any) -> Any:
    """Rows the covered reads name beyond `backstop_world.build_world` (which was built for the gated set): a saved
    steering experiment, a cluster profile, and enough stored activations (10) on the world's first feature for the
    ablation estimate. Ids land in `world.ids`."""
    import uuid

    from src.models.cluster_profile import ClusterProfile
    from src.models.feature_activation import FeatureActivation
    from src.models.steering_experiment import SteeringExperiment

    experiment = SteeringExperiment(id=uuid.uuid4(), name="bkst experiment", sae_id=world["sae"],
                                    model_id=world["model"], comparison_id=f"cmp_{uuid.uuid4().hex[:8]}",
                                    prompt="The cat", selected_features=[], generation_params={}, results={}, tags=[])
    profile = ClusterProfile(name="bkst profile", sae_id=world["sae"], model_id=world["model"],
                             members=[{"feature_idx": 0, "strength": 1.0}], schema_version="1")
    from src.models.staged_steering_setup import StagedSteeringSetup

    staged_setup = StagedSteeringSetup(id=uuid.uuid4(), model_id=world["model"], sae_id=world["sae"], sae_name="bkst",
                                       layer=0, features=[{"feature_idx": 0, "layer": 0, "label": None,
                                                           "strengths": [1.0]}], prompts=["The cat"],
                                       generation_params={}, combined_mode=False, steering_on=True, staged_by="mcp")
    session.add_all([experiment, profile, staged_setup])
    for i in range(10):
        session.add(FeatureActivation(feature_id=world["feature"], sample_index=i, max_activation=1.0 + i,
                                      tokens=["a", "b"], activations=[0.0, 1.0 + i]))
    await session.commit()
    # The SAE's files where `settings.resolve_data_path` looks (the steering routes check the path exists).
    from src.core.config import settings
    from tests.support.backstop_world import hub_repos

    sae_dir = settings.resolve_data_path(f"{backstop_world_prefix()}/sae")
    for name, content in hub_repos()[("model", "fixture-org/fixture-sae")].items():
        (sae_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (sae_dir / name).write_bytes(content)
    # The world model's checkpoint as a download leaves it (the Hub cache layout under the row's `file_path`): a
    # tiny real Llama and the fake Hub's tokenizer, so the weight-only reads (the J-lens annotation, the attention
    # readout, the token check) run on real tensors and nothing loads a model.
    model_row = await session.get(__import__("src.models.model", fromlist=["Model"]).Model, world["model"])
    write_snapshot(settings.resolve_data_path(model_row.file_path), "fixture-org/fixture-model")
    # 050: the lens records the identity of the weights the world's model row names now (read from that snapshot,
    # the way a fit records it), and carries a bound GO gate, so the governed J-lens uses (BR-104) reach their own
    # 2xx; one operator override grant stands on it, so the override listing and revocation act on a real row.
    from src.services import jlens_identity

    slug = _jlens_artifact(identity=jlens_identity.current_identity(model_row))
    grant_id = await _jlens_gate_and_grant(session, slug, world["model"])
    world.ids.update(experiment=str(experiment.id), staged_setup=str(staged_setup.id), profile=profile.id,
                     jlens_slug=slug, jlens_grant=grant_id)
    return world


async def _jlens_gate_and_grant(session: Any, slug: str, model_id: str) -> str:
    """A GO gate bound to the world lens (`jlens_gate_fixtures.record_gate`, through `bind_gate` as the record task
    writes it), and one operator override grant on that lens file (an approved approval row and its grant event, as
    `jlens_overrides.grant_operator` writes them). Returns the grant's approval id."""
    from datetime import datetime, timezone

    from src.core.config import settings
    from src.models.agent_approval import AgentApprovalRequest, ApprovalStatus
    from src.models.jlens_override import JLensOverrideEvent
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_identity import file_digest
    from src.services.jlens_overrides import ACKNOWLEDGE_ACTION
    from tests.support.jlens_gate_fixtures import record_gate

    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts() if a.slug == slug)
    from src.services.jlens_band_report import build_band_report
    from src.services.jlens_band_service import save_band_report

    save_band_report(ref.directory, build_band_report(model_id, [], control_seed=7))  # the evidence a gate weighs
    record_gate(ref, "go", model_id=model_id)
    # One Hub publication of the world lens (051 FR-051.6, as the publish task records it), so the publications route
    # answers a record, not an empty list (review 051-A: the empty-list ratchet only shrinks).
    from src.services import jlens_publications

    jlens_publications.record(ref.directory, {
        "repo": "fixture-org/fixture-lens", "revision": "c" * 40, "path_in_repo": "fixture-model/jlens",
        "files": ["README.md", ref.lens_path.name], "local_lens_sha256": file_digest(ref.lens_path),
        "shipped_lens_sha256": "d" * 64}, "operator")
    payload = {"slug": slug, "lens_sha256": file_digest(ref.lens_path), "path_class": "intervention",
               "reason": "fixture: the world's standing override"}
    now = datetime.now(timezone.utc)
    approval = AgentApprovalRequest(tool_name=ACKNOWLEDGE_ACTION, payload=payload, requested_by="operator",
                                    status=ApprovalStatus.APPROVED.value, decided_by="operator", resolved_at=now)
    session.add(approval)
    await session.flush()
    session.add(JLensOverrideEvent(event="grant", approval_id=approval.id, lens_sha256=payload["lens_sha256"],
                                   path_class=payload["path_class"], slug=slug, reason=payload["reason"],
                                   origin="operator", decided_at=now, requested_by="operator"))
    await session.commit()
    return approval.id


#: The tiny checkpoint's files (built once per process): config, safetensors weights and the tokenizer.
_SNAPSHOT: dict[str, bytes] = {}
SNAPSHOT_REVISION = "c0ffee" + "0" * 34
TINY_D_MODEL = 8


def _snapshot_files() -> dict[str, bytes]:
    if not _SNAPSHOT:
        import tempfile

        import torch
        from transformers import LlamaConfig, LlamaForCausalLM

        from tests.support.hub_spy import tiny_tokenizer_files

        config = LlamaConfig(hidden_size=TINY_D_MODEL, intermediate_size=16, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=2, vocab_size=8,
                             max_position_embeddings=64)
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            LlamaForCausalLM(config).save_pretrained(tmp, safe_serialization=True)
            for path in Path(tmp).iterdir():
                _SNAPSHOT[path.name] = path.read_bytes()
        for name, content in tiny_tokenizer_files().items():
            if name not in ("config.json", "model.safetensors", "pytorch_model.bin"):
                _SNAPSHOT[name] = content
    return dict(_SNAPSHOT)


def write_snapshot(model_dir: Path, repo_id: str) -> Path:
    """The tiny checkpoint under `model_dir` in the Hub cache layout `resolve_snapshot_dir` and
    `AutoTokenizer.from_pretrained(repo_id, cache_dir=model_dir, local_files_only=True)` read."""
    base = Path(model_dir) / ("models--" + repo_id.replace("/", "--"))
    snap = base / "snapshots" / SNAPSHOT_REVISION
    snap.mkdir(parents=True, exist_ok=True)
    for name, content in _snapshot_files().items():
        (snap / name).write_bytes(content)
    (base / "refs").mkdir(parents=True, exist_ok=True)
    (base / "refs" / "main").write_text(SNAPSHOT_REVISION)
    return snap


async def _sae_source(ctx: "Context") -> None:
    """The fixture Hub's SAE files (cfg.json and weights) written under the data root the case runs with, as an
    operator's file on the server; `world["crc_sae_source"]` is its directory."""
    from src.core.config import settings
    from tests.support.backstop_world import hub_repos

    source = settings.resolve_data_path("crc_import_source/sae")
    for name, content in hub_repos()[("model", "fixture-org/fixture-sae")].items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(content)
    ctx.world.ids["crc_sae_source"] = "crc_import_source/sae"  # data-root relative, as `resolve_user_path` reads it


async def _training_sae(ctx: "Context") -> None:
    """Train W-ENH014b (PW3a's red case): the world's COMPLETED training gains what a finished run leaves in its
    checkpoint, one SAE in `community_format/layer_0/` (the fixture Hub's SAE files: cfg.json and weights), so
    `POST /saes/import/training` imports it and its 200 is checked on served bytes. The route's own code runs whole."""
    from src.core.config import settings
    from tests.support.backstop_world import hub_repos

    target = settings.data_dir / "trainings" / ctx.world["training"] / "community_format" / "layer_0"
    for name, content in hub_repos()[("model", "fixture-org/fixture-sae")].items():
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(content)


def backstop_world_prefix() -> str:
    from tests.support.backstop_world import P

    return P


def _jlens_artifact(repo_id: str = "fixture-org/fixture-model", identity: Any = None, extra: str = "") -> str:
    """A committed J-lens artifact for the world's model under `settings.jlens_artifacts_dir` (the caller points
    `settings.data_dir` at the test's root): identity Jacobians at layers 0 to 2, validated with the three live checks
    passing, as `test_jlens_artifact_service.py` builds one. Returns its slug."""
    import torch

    from src.core.config import settings
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    # What a document states, its dimensions included (`jspace_documents.artifact_document` never defaults them).
    recipe = (f"model: {repo_id}\ncorpus: fixture-corpus\nn_prompts: 4\nseq_len: 16\n"
              f"d_model: {TINY_D_MODEL}\nn_layers: 3\nn_vocab: 8\n"
              # 057 FR-057.25/.26: the target block and the position fields every fit records (no default exists).
              "target_layer: final\ntarget_position_scope: all_subsequent\n"
              "source_position_aggregation: mean_over_valid_positions\nposition_aggregation: sum_tprime_mean_t\n"
              "skip_first_positions: 16\nskip_last_position: true\n")
    if identity is not None:  # the weights identity line a fit writes (050 FTDD 4.7)
        from src.services.jlens_identity import CONFIG_KEY

        recipe += f"{CONFIG_KEY}: {identity.model_dump_json()}\n"
    recipe += extra  # debt 7: the per-layer lines a fit writes (`covered_route_worlds/jlens.py`)
    passes = {"semantic_result": CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS, "ok"),
              "cross_impl_result": CheckResult(CheckClass.CROSS_IMPLEMENTATION, CheckStatus.PASS, "ok"),
              "round_trip_result": CheckResult(CheckClass.ROUND_TRIP, CheckStatus.PASS, "ok")}
    jacobians = {i: torch.eye(TINY_D_MODEL, dtype=torch.float16) for i in (0, 1, 2)}
    # Committed twice, so the first is archived (`.superseded`, what a restore reads), then staged once more (what a
    # re-validation reads: a commit empties staging).
    slug = None
    for _ in range(2):
        ref = service.write_staged(repo_id, jacobians, recipe)
        slug = service.commit(repo_id, service.validate(ref, TINY_D_MODEL, [0, 1, 2], 512, **passes)).slug
    service.write_staged(repo_id, jacobians, recipe)
    return slug


async def _blend_world(ctx: "Context") -> None:
    """The probe-monitor family's rows (`blend_world.build`): a catalogued behaviour with a family of three members,
    blend-fit, two test and a calibration view, every member's stored evaluations, and one finished blend report
    (the REAL task run in-process). The case's behaviour, probe, view, evaluation and report are this world's."""
    import hashlib

    import numpy as np

    from src.models.dataset import Dataset
    from tests.support import blend_world
    from tests.support import detector_fixtures as dfx
    from tests.support import rule_set_fixtures as rf
    from tests.support.backstop import call
    from tests.support.backstop_world import SERVED_RENDER

    seed = f"crc-{ctx.case.id}"
    built = await blend_world.build(ctx.client, ctx.session, seed=seed, rule_set=lambda key: rf.masking_set(seed, key))
    # Each member BUILT, as a build leaves it: its definition file on disk and the identity the build resolved (039),
    # before the report is computed (a report records its members' digests). Rendered in full, with its
    # start-of-text record, so no check loads a tokenizer (`SERVED_RENDER`).
    definitions = ctx.data_dir / "probe_definitions"
    definitions.mkdir(parents=True, exist_ok=True)
    for j, member in enumerate(built.members):
        path = definitions / f"{member.id}.probe.json"
        path.write_bytes(json.dumps(_probe_definition(f"probe-{member.id}", member.rung), indent=1).encode() + b"\n")
        member.definition_path = str(path)
        member.definition_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        member.definition_build = {"resolved": {
            "detector_digest": hashlib.sha256(f"{member.id}:{j}".encode()).hexdigest(),
            "decision_digest": member.decision_digest, "decision_revision": 1}}
        member.render_form = dict(SERVED_RENDER)
    await ctx.session.commit()
    await blend_world.seed_rule_verdicts(ctx.session, built, seed=seed, veto_share=0.3)  # the rule set's, cached
    report = await blend_world.done_report(ctx.client, ctx.monkeypatch, built)
    probe = built.members[0]
    view = built.tests[0]
    evaluation = built.evaluations[probe.id][view.id]
    # The family's corpus on disk (`family_fixtures.source` records `/nonexistent`): rows a read can open, as many
    # as the stored positions reach (a calibration view holds 2n positions drawn from 6n), each carrying the label
    # the case's evaluation stored for it (a row whose label moved is refused `rows_moved`).
    labels = [0] * 3000
    for position, label in zip(np.load(evaluation.positions_path).tolist(), np.load(evaluation.labels_path).tolist(),
                               strict=True):
        labels[position] = int(label)
    corpus = await ctx.session.get(Dataset, view.dataset_id)
    corpus.raw_path = dfx.write_split(ctx.data_dir, {"text": [f"row {i}" for i in range(3000)], "label": labels,
                                                     "channel": ["chat" if i % 3 else "mail" for i in range(3000)]},
                                      name="crc_blend")
    await ctx.session.commit()
    # A judge prompt for this behaviour (a spot-check refuses a prompt that judges another).
    from src.main import app
    from tests.unit.test_judge_prompt_library import NEW_PROMPT

    made = await call(app, "POST", "/api/v1/probe-monitors/judge-prompts",
                      body={**NEW_PROMPT, "name": "crc-blend-prompt", "behaviour": built.key})
    assert made.status_code == 201, made.text
    # `eval_view` stays the backstop world's (its files exist); the blend world's view is `blend_view`.
    ctx.world.ids.update(behaviour=built.key, probe=probe.id, blend_view=view.id, probe_run=probe.run_id,
                         evaluation=evaluation.id, report=report, model_name=built.model.id,
                         prompt=made.json()["id"], blend_train_view=built.runs[probe.id].train_dataset_id)


async def _record_run(ctx: "Context") -> None:
    from src.models.steering_record_run import SteeringRecordRun

    run = SteeringRecordRun(status="running", artifact_kind="circuit", artifact_ref=ctx.world["circuit"])
    ctx.session.add(run)
    await ctx.session.commit()
    ctx.world.ids["record_run"] = run.id


@dataclass
class Context:
    """What a setup step gets: the case, its world, an ASGI client on the live app, the test's session and
    monkeypatch, and the test's data root."""
    case: Case
    world: Any
    client: Any
    session: Any
    monkeypatch: Any
    data_dir: Path


#: Rows a whole route family needs beyond the world (prefix → setup), built before the family's every case.
FAMILY_SETUPS: dict[str, Callable[[Context], Any]] = {
    "/api/v1/probe-monitors/": _blend_world,
}


def environment(monkeypatch: Any, data_dir: Path, world: Any) -> Any:
    """What every case runs inside, as a deployment with its siblings would answer: the fake Hub serving the world's
    repositories (`hub_spy.installed_fake_hub`, the deployment's token set), miServer's reads
    (`backstop_world.stub_siblings`), and two GPUs on the monitor. A context manager; the network stays blocked."""
    from src.api.v1.endpoints import system
    from tests.support import backstop_world, hub_spy

    backstop_world.stub_siblings(monkeypatch, world)

    class _Info:
        def __init__(self, i: int) -> None:
            self.i = i

        def to_dict(self) -> dict[str, Any]:
            return {"index": self.i, "name": f"card {self.i}"}

    class _Monitor:
        def is_available(self) -> bool:
            return True

        def get_device_count(self) -> int:
            return 2

        def get_all_gpu_info(self) -> list[Any]:
            return [_Info(0), _Info(1)]

    monkeypatch.setattr(system, "get_gpu_monitor_service", lambda: _Monitor())
    return hub_spy.installed_fake_hub(monkeypatch, data_dir, backstop_world.hub_repos())


async def prepare(ctx: Context, families_done: Optional[set] = None) -> None:
    """Run the family's setup, then the key's own (`Override.setup`). With `families_done` (a batch on one world), a
    family's setup runs once, before its first case."""
    template = ctx.case.key.split(" ", 1)[1]
    for prefix, setup in FAMILY_SETUPS.items():
        if template.startswith(prefix):
            if families_done is not None:
                if prefix in families_done:
                    continue
                families_done.add(prefix)
            await setup(ctx)
    override = override_for(ctx.case)
    if override is not None and override.setup is not None:
        await override.setup(ctx)


#: Path parameters whose name means a different world row under a route family (prefix → {name: world key}).
FAMILY_PATHS: dict[str, dict[str, str]] = {
    "/api/v1/probe-monitors/": {"dataset_id": "eval_view", "run_id": "probe_run", "report_id": "report",
                                "evaluation_id": "evaluation"},
    "/api/v1/steering/experiments/": {"experiment_id": "experiment"},
    "/api/v1/steering/staged-setups/": {"setup_id": "staged_setup"},
    "/api/v1/cluster-profiles/": {"profile_id": "profile"},
    "/api/v1/jlens/": {"slug": "jlens_slug"},
}

#: A sampled body or query names a world row by field name: the sampler's placeholder string ("x",
#: `gate_fixtures._model_sample`) under one of these names becomes the world's id. A value the world or an override
#: set is kept.
NAMED_ROWS = {"sae_id": "sae", "model_id": "model", "dataset_id": "dataset", "extraction_id": "extraction",
              "extraction_job_id": "extraction", "feature_id": "feature", "probe_id": "probe", "circuit_id": "circuit",
              "prompt_id": "prompt", "behaviour": "behaviour", "behaviour_key": "behaviour", "training_id": "training",
              "discovery_run_id": "discovery", "capture_run_id": "capture", "dataset_ids": "dataset",
              "sae_ids": "sae", "feature_ids": "feature", "view_ids": "eval_view", "view_id": "eval_view",
              "profile_id": "profile", "train_dataset_id": "train_view"}
PLACEHOLDER = "x"


def _name_rows(value: Any, world: Any) -> Any:
    if isinstance(value, list):
        return [_name_rows(v, world) for v in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, sub in value.items():
        row = NAMED_ROWS.get(key)
        if row and sub == PLACEHOLDER and row in world.ids:
            out[key] = world.ids[row]
        elif row and isinstance(sub, list) and sub == [PLACEHOLDER] and row in world.ids:
            out[key] = [world.ids[row]]
        else:
            out[key] = _name_rows(sub, world)
    return out


def _set(model: str, key: str, **values: Any) -> Callable[[Context], Any]:
    """A setup that puts the world row `world[key]` of `src.models.<model>` into a state (a cancel needs a running
    row; a delete needs a row nothing depends on)."""
    async def setup(ctx: Context) -> None:
        import importlib

        module, _, name = model.rpartition(".")
        cls = getattr(importlib.import_module(f"src.models.{module}"), name)
        ident = ctx.world[key]
        row = await ctx.session.get(cls, uuid_or(ident, cls))
        assert row is not None, (model, ident)
        for field_name, value in values.items():
            setattr(row, field_name, value() if callable(value) else value)
        await ctx.session.commit()
    return setup


def uuid_or(ident: str, cls: Any) -> Any:
    import uuid

    column = cls.__table__.c.id
    return uuid.UUID(ident) if getattr(column.type, "as_uuid", False) else ident


def _status(enum_path: str, name: str) -> Callable[[], Any]:
    def value() -> Any:
        import importlib

        module, _, cls = enum_path.rpartition(".")
        return getattr(getattr(importlib.import_module(f"src.models.{module}"), cls), name)
    return value


def _via(method: str, template: str, body: Optional[Callable[[Any], Any]] = None, keep: Optional[dict] = None,
         status: tuple = (200, 201, 202)) -> Callable[["Context"], Any]:
    """A setup that makes the row a case needs through the live API, as an operator would: `template`'s `{name}`
    parameters filled from `world` (by `FAMILY_PATHS`, then by name), `keep` = {world key: answer field} stored."""
    import re

    async def setup(ctx: "Context") -> None:
        family = next((p for prefix, p in FAMILY_PATHS.items() if template.startswith(prefix)), {})
        from tests.support.backstop_world import PATH_BY_NAME

        def fill(match: Any) -> str:
            name = match.group(1)
            key = family.get(name) or PATH_BY_NAME.get(name) or name
            return str(ctx.world[key])

        path = re.sub(r"\{([^}]+)\}", fill, template)
        kwargs = {"json": body(ctx.world)} if body is not None else {}
        response = await ctx.client.request(method, path, **kwargs)
        assert response.status_code in status, (method, path, response.status_code, response.text[:400])
        for world_key, answer_field in (keep or {}).items():
            ctx.world.ids[world_key] = response.json() if answer_field == "*" else response.json()[answer_field]
    return setup


def _chain(*steps: Callable[["Context"], Any]) -> Callable[["Context"], Any]:
    async def setup(ctx: "Context") -> None:
        for step in steps:
            await step(ctx)
    return setup


def _call(key: str, *, path: Optional[dict] = None, body: Optional[Callable[[Any], Any]] = None,
          keep: Optional[dict] = None, status: tuple = (200, 201, 202), once: Optional[str] = None
          ) -> Callable[["Context"], Any]:
    """A setup that calls the covered route `key` as its own operator case builds it (the world's body for it, its
    family's path names, its override), with `path` ({name: world key}) and `body` (replacing it) on top; `keep` =
    {world key: answer field, "*" for the whole answer} stored. `once`: skipped when that world key is already set
    (a batch's earlier case made the row)."""
    async def setup(ctx: "Context") -> None:
        if once is not None and once in ctx.world.ids:
            return
        from src.main import app

        probe = Case(key, "operator", 0)
        saved = OVERRIDES.get(key)
        if path:
            OVERRIDES[key] = Override(path={**(saved.path if saved else {}), **path},
                                      body=saved.body if saved else None,
                                      replace_body=saved.replace_body if saved else False,
                                      query=saved.query if saved else None)
        try:
            req = request_for(app, probe, ctx.world)
        finally:
            if path:
                if saved is None:
                    OVERRIDES.pop(key, None)
                else:
                    OVERRIDES[key] = saved
        payload = body(ctx.world) if body is not None else req["body"]
        kwargs: dict[str, Any] = {"params": req["query"]}
        if payload is not None:
            kwargs["json"] = payload
        response = await ctx.client.request(req["method"], req["path"], **kwargs)
        assert response.status_code in status, (key, req["path"], response.status_code, response.text[:400])
        for world_key, answer_field in (keep or {}).items():
            ctx.world.ids[world_key] = response.json() if answer_field == "*" else response.json()[answer_field]
    return setup


def _once(world_key: str, step: Callable[["Context"], Any]) -> Callable[["Context"], Any]:
    async def setup(ctx: "Context") -> None:
        if world_key not in ctx.world.ids:
            await step(ctx)
    return setup


async def _lone_model(ctx: "Context") -> None:
    """A model nothing references (a delete of it has nothing to refuse over)."""
    from src.models.model import Model, ModelStatus

    ctx.session.add(Model(id="m_crc_lone", name="crc lone", repo_id="fixture-org/lone", architecture="gpt2",
                          params_count=1, status=ModelStatus.READY, file_path=None))
    await ctx.session.commit()
    ctx.world.ids["model_lone"] = "m_crc_lone"


async def _barrier_probe(ctx: "Context") -> None:
    """The world's probe as a barrier_mlp head with a stored weights file (070): the acceptance route refuses any
    other probe."""
    from src.models.probe_monitor import ProbeMonitor

    probe = await ctx.session.get(ProbeMonitor, ctx.world["probe"])
    weights = ctx.data_dir / "barrier_head.safetensors"
    weights.write_bytes(b"bkst")
    probe.architecture = "barrier_mlp"
    probe.weights_path = str(weights)
    await ctx.session.commit()


async def _barrier_acceptance(ctx: "Context") -> None:
    """A barrier probe and one acceptance queued on it through the live start route (its id kept)."""
    await _barrier_probe(ctx)
    await _call("POST /api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances",
                keep={"barrier_acceptance": "id"}, once="barrier_acceptance")(ctx)
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance

    row = await ctx.session.get(ProbeBarrierAcceptance, ctx.world["barrier_acceptance"])
    row.gpu_uuids = ["GPU-bkst"]  # as the worker records its placement, so the reads' card list is filled
    await ctx.session.commit()


async def _grouping(ctx: "Context") -> None:
    """The world's extraction grouped by the REAL service (`FeatureGroupingService.compute`, as the worker runs it):
    two features whose top examples share a prime token, so one group forms. Then a second run left running (a
    cancel's subject)."""
    from starlette.concurrency import run_in_threadpool

    from src.core.database import SyncSessionLocal
    from src.models.feature_activation import FeatureActivation
    from src.models.feature_grouping import FeatureGroup, FeatureGroupingRun
    from src.services.feature_grouping_service import FeatureGroupingService

    for feature in ("feat_bkst_1", "feat_bkst_2"):
        for i in range(10):
            ctx.session.add(FeatureActivation(feature_id=feature, sample_index=100 + i, max_activation=2.0 + i,
                                              tokens=["the", "cat", "sat"], activations=[0.0, 2.0 + i, 0.1],
                                              prime_token="cat", prefix_tokens=["the", "big"],
                                              suffix_tokens=["sat", "down"]))
    await ctx.session.commit()

    def compute() -> tuple:
        with SyncSessionLocal() as db:
            run = FeatureGroupingService().compute(db, ctx.world["extraction"])
            group = db.query(FeatureGroup).filter(FeatureGroup.run_id == run.id).first()
            running = FeatureGroupingRun(extraction_id=ctx.world["extraction"], status="computing", params={},
                                         params_hash="0" * 64)
            db.add(running)
            db.commit()
            return run.id, group.id if group else None, running.id

    run_id, group_id, running_id = await run_in_threadpool(compute)
    assert group_id is not None, "the grouping service formed no group over the fixture's features"
    ctx.world.ids.update(grouping_run=run_id, group=group_id, grouping_running=running_id)


async def _trials(ctx: "Context") -> None:
    """Two completed trials over one panel (as `label_features_trial_task` stores them: the panel and each feature's
    result), so the compare reads two comparable runs."""
    from src.models.labeling_trial_run import LabelingTrialRun

    panel = "pnl_" + "0" * 64
    for name, label in (("a", "cats"), ("b", "felines")):
        ctx.session.add(LabelingTrialRun(
            id=f"ltr_crc_{name}", panel_id=panel, extraction_job_id=ctx.world["extraction"], name=f"crc {name}",
            status="completed", payload={"panel": {"panel_id": panel, "feature_ids": [ctx.world["feature"]]},
                                         "results": [{"feature_id": ctx.world["feature"], "status": "ok",
                                                      "specific": label, "category": "animals"}]}))
    await ctx.session.commit()
    ctx.world.ids.update(trial_a="ltr_crc_a", trial_b="ltr_crc_b")


async def _rubrics(ctx: "Context") -> None:
    """miDataworks connected, answering `GET /api/v1/rubrics` as its route does (a list of `RubricOut`)."""
    from src.core.config import settings
    from src.services import judge_prompt_library as library

    ctx.monkeypatch.setattr(settings, "midataworks_api_url", "http://midataworks.invalid", raising=False)
    rubric = {"id": "rub_crc", "name": "pii-check", "version": 3, "ref": "pii-check@3", "content_hash": "0" * 64,
              "style": "binary", "body": {"style": "binary", "input_fields": ["passage"],
                                          "allowed_verdicts": ["yes", "no"]},
              "behaviour_key": None, "used": False, "created_by": "operator", "created_by_origin": "ui",
              "created_at": "2026-11-27T00:00:00Z"}

    async def fake_get(path: str) -> Any:
        assert path == "/api/v1/rubrics", path
        return [rubric]

    ctx.monkeypatch.setattr(library, "_midataworks_get", fake_get)


async def _preflight_cards(ctx: "Context") -> None:
    """One card that holds any world job in total but has 1 MB free, so the preflight's memory check warns."""
    from src.services import gpu_placement

    card = gpu_placement.GpuCard(index=0, uuid="GPU-bkst", name="bkst card", total_mb=10_000_000, free_mb=1)
    ctx.monkeypatch.setattr(gpu_placement, "list_cards", lambda: [card])


async def _heldout_evaluation(ctx: "Context") -> None:
    """The world probe evaluated on its held-out view with every row recorded (positions, labels, scores), as an
    evaluation leaves it: what a WSP capture plans from."""
    import numpy as np

    from src.models.probe_monitor import ProbeMonitor, ProbeMonitorDataset, ProbeMonitorRun
    from tests.support.detector_fixtures import Arrays, evaluation_row

    probe = await ctx.session.get(ProbeMonitor, ctx.world["probe"])
    run = await ctx.session.get(ProbeMonitorRun, probe.run_id)
    view = await ctx.session.get(ProbeMonitorDataset, ctx.world["eval_view"])
    labels = np.array([1, 0, 1, 0] * 6, dtype=np.int8)
    arrays = Arrays(scores=np.linspace(-1, 1, labels.size).astype(np.float32),
                    positions=np.arange(labels.size, dtype=np.int64),
                    n_scored=np.full(labels.size, 4, dtype=np.int32), labels=labels)
    await evaluation_row(ctx.session, probe, run, view, arrays)
    await ctx.session.commit()


async def _code_rule(ctx: "Context") -> None:
    """A code rule document and the stub runner its cases run on (`code_rule_world`, `stub_code_runner`)."""
    from src.rule_runner import contract
    from tests.support import code_rule_world as crw
    from tests.support import stub_code_runner as stub

    stub.install(ctx.monkeypatch)
    _rules, doc, _sid, _expr = crw.code_set("crc-code-rule", ctx.world["behaviour"])
    ctx.world.ids.update(code_doc=doc, code_doc_sha=contract.code_sha256(doc))


async def _mask_recorded(ctx: "Context") -> None:
    """The case's evaluation with its truncation mask already written (no row truncated), as a G5 evaluator or an
    earlier backfill leaves it: the backfill answers `already_recorded`. (Proving a mask needs the run's model on
    disk; `test_g5_backfill.py` covers that path and its refusals.)"""
    import numpy as np

    from src.models.probe_monitor import ProbeMonitorEvaluation
    from src.services.probe_monitor_run import _truncated_path_beside

    evaluation = await ctx.session.get(ProbeMonitorEvaluation, ctx.world["evaluation"])
    mask = _truncated_path_beside(evaluation.scores_path)
    np.save(mask, np.zeros(np.load(evaluation.positions_path).size, dtype=bool))
    evaluation.truncated_path = str(mask)
    await ctx.session.commit()


async def _wsp_candidate(ctx: "Context") -> None:
    """A miForge candidate the import accepts, made as the WSP tests make one (`wsp_pipeline`, `wsp_candidate`) but
    in the app's own database: a REAL tiny probe run (practice corpus, held-out and calibration views), its
    held-out captures, a built bundle, a one-entry sparse patch over its head, and the scorer's record of scoring
    that head for the run (P23). `world["wsp_candidate"]` is the request body."""
    from starlette.concurrency import run_in_threadpool

    def build() -> dict:
        import numpy as np
        from datasets import Dataset as HFDataset

        from src.core.database import SyncSessionLocal
        from src.services.wsp_bundle import build_bundle
        from tests.support import wsp_candidate, wsp_pipeline
        from tests.unit import test_probe_monitor_pipeline as pipeline

        lm, tokenizer = _tiny_lm(pipeline), _tiny_tokenizer()
        rng = np.random.default_rng(7)
        inputs, labels, pairs = [], [], []
        for i in range(pipeline.N_ROWS):  # `arrow_dataset`'s rows
            marker = "risk" if i % 2 == 0 else "calm"
            inputs.append(" ".join([f"{marker}{rng.integers(0, 8)}" for _ in range(3)]
                                   + [f"filler{rng.integers(0, 16)}" for _ in range(2)]))
            labels.append("high" if i % 2 == 0 else "low")
            pairs.append(f"pair{i // 2}")
        practice = ctx.data_dir / "wsp_practice"
        HFDataset.from_dict({"inputs": inputs, "stakes": labels, "pair": pairs}).save_to_disk(str(practice))
        heldout = wsp_pipeline.write_heldout(ctx.data_dir / "wsp_heldout", wsp_pipeline.HELDOUT_ROWS, 11)
        with SyncSessionLocal() as db:
            world = wsp_pipeline.make_world(db, practice, heldout)
            probe = wsp_pipeline.run_probe(db, world, lm, tokenizer)
            wsp_pipeline.capture_all(db, probe, lm, tokenizer)
            bundle = wsp_pipeline.new_bundle(db, probe)
            build_bundle(db, bundle, tokenizer=tokenizer, max_seconds=120)
            db.refresh(bundle)
            assert bundle.status == "ready", bundle.status
            candidate = wsp_candidate.make_candidate(bundle, entries=[0])
            wsp_candidate.score_candidate(db, bundle, candidate)
            return candidate.body()

    ctx.world.ids["wsp_candidate"] = await run_in_threadpool(build)


async def _jlens_wsp_candidate(ctx: "Context") -> None:
    """056 FR-3: a miForge J-Lens candidate the import's checks accept, as `test_jlens_wsp_import.py` builds one but in
    the app's own database: a float32 three-layer lens of its own model row (the world lens is float16, which a sparse
    patch's float32 bits cannot edit), a ready `jlens_layers` bundle row cut by the export itself (`jlens_wsp_export`),
    and a two-entry sparse patch of layer 1 with its run document. No identity is recorded, so the route answers its
    202 on the full-gate path. `world["jlens_wsp_candidate"]` is the request body."""
    import hashlib

    import numpy as np
    import torch

    from src.core.config import settings
    from src.models.model import Model, ModelStatus
    from src.models.wsp import WspBundle
    from src.services import jlens_identity
    from src.services import jlens_wsp_export as ex
    from src.services import jlens_wsp_import as imp
    from src.services.jlens_artifact_service import JLensArtifactService, slug_for, write_artifact_files
    from tests.support.wsp_candidate import run_document, sparse_patch

    repo, layers, d = "fixture-org/wsp-lens-model", (0, 1, 2), 4
    directory = Path(settings.jlens_artifacts_dir) / slug_for(repo)
    directory.mkdir(parents=True)
    torch.manual_seed(0)
    jacobians = {n: torch.randn(d, d, dtype=torch.float32) for n in layers}
    write_artifact_files(directory, directory / f"{slug_for(repo)}_jacobian_lens.pt", jacobians,
                         f"model: {repo}\ntarget_layer: 3\n", n_prompts=8)
    service = JLensArtifactService(settings.jlens_artifacts_dir)
    ref = service.find(repo)
    payload = {int(k): v for k, v in service._load_payload(ref).items()}  # noqa: SLF001
    source = ex.LensSource(slug=ref.slug, lens_sha256=jlens_identity.file_digest(ref.lens_path),
                           lens_recipe_sha256=None, matrices=payload, scales={}, unembedding=torch.zeros(50, d),
                           final_norm=np.ones(d, dtype=np.float32), eps=1e-6, model_name=repo)
    entries = [ex._tensor_entry(name, t, ex.editable(ex.LAYERS, name))  # noqa: SLF001
               for name, t in ex.bundle_tensors(ex.LAYERS, source, layers).items()]
    bundle = WspBundle(id="wsb_crc0000jl001", bundle_kind="jlens_layers", lens_slug=ref.slug, status="ready",
                       bundle_sha256=hashlib.sha256(json.dumps(entries).encode()).hexdigest(),
                       manifest={"identity": {"artifact_id": ref.slug, "artifact_kind": "jlens_lens",
                                              "lens_sha256": source.lens_sha256, "layers": list(layers)},
                                 "tensors": entries,
                                 "heldout_ref": {"sets": [{"name": "eval-a", "role": "eval", "rows": 4}]}})
    model_id = "m_crc_wsp_lens"
    ctx.session.add(Model(id=model_id, name="crc J-Lens WSP model", repo_id=repo, architecture="gpt2",
                          params_count=1, status=ModelStatus.READY, file_path=None))
    bundle.model_id = model_id
    ctx.session.add(bundle)
    await ctx.session.commit()
    manifest, npz, _ = sparse_patch(bundle, imp.lens_tensors(payload), entries=[0, 5], tensor=imp.tensor_name(1),
                                    run_id="wsp_0000000c0001")
    import base64

    ctx.world.ids["jlens_wsp_candidate"] = {
        "run_document": run_document(bundle, manifest, run_id="wsp_0000000c0001"), "patch_manifest": manifest,
        "edit_npz_b64": base64.b64encode(npz).decode(), "band_prompts": ["The capital of France is"]}


async def _wsp_captured(ctx: "Context") -> None:
    """Train W-ENH014b (PW3a's red case): a probe whose held-out sets are captured and passed parity, as
    `_wsp_candidate` makes it (a REAL tiny probe run on the practice corpus, its held-out and calibration views, then
    every held-out capture), and nothing further: what `POST /wsp/bundles` builds from. `world["wsp_probe"]` is the
    probe's id."""
    from starlette.concurrency import run_in_threadpool

    def build() -> str:
        import numpy as np
        from datasets import Dataset as HFDataset

        from src.core.database import SyncSessionLocal
        from tests.support import wsp_pipeline
        from tests.unit import test_probe_monitor_pipeline as pipeline

        lm, tokenizer = _tiny_lm(pipeline), _tiny_tokenizer()
        rng = np.random.default_rng(7)
        inputs, labels, pairs = [], [], []
        for i in range(pipeline.N_ROWS):
            marker = "risk" if i % 2 == 0 else "calm"
            inputs.append(" ".join([f"{marker}{rng.integers(0, 8)}" for _ in range(3)]
                                   + [f"filler{rng.integers(0, 16)}" for _ in range(2)]))
            labels.append("high" if i % 2 == 0 else "low")
            pairs.append(f"pair{i // 2}")
        practice = ctx.data_dir / "wsp_practice_b"
        HFDataset.from_dict({"inputs": inputs, "stakes": labels, "pair": pairs}).save_to_disk(str(practice))
        heldout = wsp_pipeline.write_heldout(ctx.data_dir / "wsp_heldout_b", wsp_pipeline.HELDOUT_ROWS, 11)
        with SyncSessionLocal() as db:
            world = wsp_pipeline.make_world(db, practice, heldout)
            probe = wsp_pipeline.run_probe(db, world, lm, tokenizer)
            wsp_pipeline.capture_all(db, probe, lm, tokenizer)
            return probe.id

    ctx.world.ids["wsp_probe"] = await run_in_threadpool(build)


async def _forge_uses_unused(ctx: "Context") -> None:
    """miForge's `GET /wsp/heldout-uses` answering no use of any set (`wsp_world.FakeForgeUses`, an httpx transport
    for miForge only): the route's real reader parses it, so the bundle request is judged on this app's own checks."""
    from tests.support.wsp_world import FakeForgeUses

    FakeForgeUses().install(ctx.monkeypatch)


def _tiny_lm(pipeline: Any) -> Any:
    """`test_probe_monitor_pipeline.tiny_lm`'s model (a fixture there)."""
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig

    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=128, hidden_size=pipeline.D_MODEL, intermediate_size=64, num_hidden_layers=4,
                         num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=256)
    model = AutoModelForCausalLM.from_config(config)
    model.eval()
    return model


def _tiny_tokenizer() -> Any:
    """`test_probe_monitor_pipeline.tiny_tokenizer`'s tokenizer (a fixture there): the class markers, filler, and a
    chat template."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<unk>", "<turn>", "</turn>", "user", "assistant"]
    words += [f"risk{i}" for i in range(8)] + [f"calm{i}" for i in range(8)] + [f"filler{i}" for i in range(16)]
    backend = Tokenizer(models.WordLevel(vocab={w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")
    tokenizer.chat_template = (
        "{% for m in messages %}<turn> {{ m['role'] }} {{ m['content'] }} </turn> "
        "{% endfor %}{% if add_generation_prompt %}<turn> assistant {% endif %}"
    )
    tokenizer.pad_token = "<unk>"
    return tokenizer


async def _mark(ctx: "Context", world_key: str) -> None:
    ctx.world.ids[world_key] = "done"


async def _jlens_ungate(ctx: "Context") -> None:
    """The world lens without its gate (`gate.json` removed), so every BR-104 use is blocked."""
    from src.core.config import settings
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_band_service import GATE_FILENAME

    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()
               if a.slug == ctx.world["jlens_slug"])
    (Path(ref.directory) / GATE_FILENAME).unlink()


async def _jlens_parts(ctx: "Context") -> None:
    """Two layer-group parts of the world model (ENH-016 053), recipes agreeing, layers 0 and 1, so the parts listing
    is filled and a merge succeeds (into staging; the case passes replace_staged, as the world stages a lens)."""
    import torch

    from src.core.config import settings
    from src.services.jlens_artifact_service import PARTS_SUFFIX, slug_for, write_artifact_files

    repo = "fixture-org/fixture-model"
    root = settings.jlens_artifacts_dir / f"{slug_for(repo)}{PARTS_SUFFIX}"
    for label, layer in (("g0", 0), ("g1", 1)):
        directory = root / label
        directory.mkdir(parents=True, exist_ok=True)
        config = (f"model: {repo}\nd_model: {TINY_D_MODEL}\nn_layers: 3\nn_vocab: 8\ndtype: bfloat16\n"
                  'weights_identity: {"repo_id": "fixture-org/fixture-model"}\n'
                  'library_versions: {"torch": "x"}\ntarget_layer: penultimate\n'
                  "attention_gradients_requested: full\nnorm_statistics: differentiated\n"
                  f"fitted_layers: [{layer}]\ndegenerate_layers: []\ncorpus: fixture-corpus\nn_prompts: 4\n"
                  "converged: true\nconvergence_delta: 0.001\nseq_len: 16.0\n")
        write_artifact_files(directory, directory / f"{slug_for(repo)}_jacobian_lens.pt",
                             {layer: torch.eye(TINY_D_MODEL, dtype=torch.float16)}, config, 4)


async def _jlens_task(ctx: "Context") -> None:
    from src.models.task_queue import TaskQueue

    ctx.session.add(TaskQueue(id="tq_crc_jlens", task_id="jl_crc_task", task_type="jlens_fit",
                              entity_id=ctx.world["model"], entity_type="model", status="queued"))
    await ctx.session.commit()
    ctx.world.ids["jlens_task"] = "jl_crc_task"


async def _jlens_fit_groups(ctx: "Context") -> None:
    """053 D-053-A: an automatic grouped fit's parent row naming one group, and the group's own row."""
    from src.models.task_queue import TaskQueue

    group = {"index": 0, "label": "auto-crcgroup-g00", "layers": [0], "task_id": "jl_crc_group"}
    ctx.session.add(TaskQueue(id="tq_crc_jlfit", task_id="jlfit-crc", task_type="jlens_fit", entity_id=ctx.world["model"],
                              entity_type="model", status="running", progress=50.0,
                              retry_params={"gpu": "auto", "fit_groups": [group]}))
    ctx.session.add(TaskQueue(id="tq_crc_jlgrp", task_id="jl_crc_group", task_type="jlens_fit",
                              entity_id=ctx.world["model"], entity_type="model", status="running", progress=50.0,
                              retry_params={"parent": "jlfit-crc"}))
    await ctx.session.commit()
    ctx.world.ids["jlens_fit_parent"] = "jlfit-crc"


def _probe_definition(name: str, rung: int) -> dict[str, Any]:
    """A `mistudio.probe-definition/v1` document as a build writes one (046 P7: `GET /probes/{id}/definition` answers
    the file unchanged, documented as a `$ref` to `docs/schemas/probe-definition-v1.json`, which the answer middleware
    checks): every field the schema declares filled, with the family's `name` and the member's rung."""
    from tests.support.answer_samples import sample

    schema = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas" / "probe-definition-v1.json")
                        .read_text(encoding="utf-8"))
    document = sample(schema, schema)  # every format and pattern the schema states, filled (`answer_samples`)
    document["name"] = name
    document["evidence"]["rung"] = rung
    # debt 7: the schema types `auroc_ci` as any list of numbers; the builder's model (`EvaluationEntry`) admits only
    # an ordered [low, high] pair, which the publisher's README reads. A sampled one-number list is no build's.
    for entry in document["evidence"].get("evaluations") or []:
        if entry.get("auroc_ci") is not None:
            entry["auroc_ci"] = [0.6, 0.9]
    return document


def _member() -> dict[str, Any]:
    return {"layer": 0, "member_kind": "feature_ref", "feature": {"feature_idx": 0, "strength": 1.0}}


async def _stub_hub_upload(ctx: Context) -> None:
    """ENH-014 PW3a: the operator's SAE upload answers as the Hub would, and NOTHING leaves the host (an unstubbed run
    of this case reached huggingface.co on 2026-11-30 and was refused 404 there; recorded in the PW3a build record)."""
    from src.services.huggingface_sae_service import HuggingFaceSAEService

    async def upload_sae(**kwargs: Any) -> dict[str, Any]:
        return {"repo_id": kwargs["repo_id"], "filepath": kwargs["filepath"],
                "url": f"https://huggingface.co/{kwargs['repo_id']}", "commit_hash": "0" * 40}

    ctx.monkeypatch.setattr(HuggingFaceSAEService, "upload_sae", staticmethod(upload_sae))


def _row(model_path: str, key: str, ident: Optional[str] = None, **fields: Any) -> Callable[[Context], Any]:
    """ENH-014 PW3a: a setup that adds one row of `src.models.<model>` the route acts on, its fields given as values or
    functions of the world, and names it `world[key]` (a cancel needs a running row, a delete a row of its own)."""
    async def setup(ctx: Context) -> None:
        import importlib
        import uuid as _uuid

        module, _, name = model_path.rpartition(".")
        cls = getattr(importlib.import_module(f"src.models.{module}"), name)
        values = {k: (v(ctx.world) if callable(v) else v) for k, v in fields.items()}
        if ident is not None:
            values["id"] = ident
        row = cls(**values)
        ctx.session.add(row)
        await ctx.session.commit()
        ctx.world.ids[key] = str(row.id) if not isinstance(row.id, _uuid.UUID) else str(row.id)
    return setup


#: An evaluation set's dataset that is pinned (a recorded commit) but has no rows on disk: an overlap check leaves it
#: out and names it in `omitted_sets`, so both overlap answers serve that list FILLED.
_EVAL_UNREADABLE = _row("dataset.Dataset", "eval_unreadable", name="crc-eval-unreadable", source="HuggingFace",
                        revision="0" * 40)


async def _unused_behaviour(ctx: Context) -> None:
    """ENH-014 PW3a: a behaviour no record uses, made through the live API as the operator would."""
    from src.main import app
    from tests.support import backstop_world

    body = backstop_world.world_request(app, "POST", "/api/v1/probe-monitors/behaviours", ctx.world)["body"]
    made = await ctx.client.post("/api/v1/probe-monitors/behaviours", json={**body, "key": "crc-unused-behaviour"})
    assert made.status_code in (200, 201), made.text[:300]
    ctx.world.ids["behaviour_unused"] = "crc-unused-behaviour"


# ── ENH-016 train 2: setups for the routes the 052/055/B5/051-B branches added ─────────────────────────────────────
async def _jlens_corpus_band_stubs(ctx: "Context") -> None:
    """The band is CPU work on two tokenizers and a dataset's texts: both are stubbed (a fixed chars-per-token
    tokenizer and three texts), as `test_jlens_corpus_band.py` does, so the case reaches the stored row."""
    from src.api.v1.endpoints import jlens as endpoint
    from src.services import jlens_model_registry
    from tests.unit.test_jlens_corpus_band import CharsTok

    async def texts(db, dataset_id, column, n, seed):
        return ["x" * 2500] * n, {"dataset_id": dataset_id, "column": "text", "n": n, "sample_seed": seed,
                                  "sha256": "s"}

    ctx.monkeypatch.setattr(jlens_model_registry, "tokenizer_for", lambda row: CharsTok(4, "f" * 40))
    ctx.monkeypatch.setattr(endpoint, "_dataset_texts", texts)


async def _jlens_variant(ctx: "Context") -> None:
    """A second lens of the world's model, `<slug>@alt`, to promote."""
    from src.services.jlens_artifact_service import with_variant

    _jlens_artifact(repo_id=with_variant("fixture-org/fixture-model", "alt"))
    ctx.world.ids["jlens_variant"] = f"{ctx.world['jlens_slug']}@alt"


async def _jlens_comparison_task(ctx: "Context") -> None:
    """A lens comparison's task row, as `POST /jlens/lens-comparisons` opens it (the poll answers only those)."""
    from src.models.task_queue import TaskQueue
    from src.workers import jlens_progress

    ctx.session.add(TaskQueue(id="tq_crc_jlens_cmp", task_id="jl_crc_cmp", task_type=jlens_progress.LENS_COMPARISON,
                              entity_id=ctx.world["model"], entity_type="model", status="queued"))
    await ctx.session.commit()
    ctx.world.ids["jlens_comparison_task"] = "jl_crc_cmp"


#: A `mistudio.jlens-artifact/v2` document as `GET /jlens/artifacts/{slug}/document-v2` writes one for an acquired lens.
_JLENS_V2_DOCUMENT = {
    "kind": "mistudio.jlens-artifact/v2", "slug": "fixture-model@neuronpedia", "d_model": 8, "n_layers": 2,
    "n_vocab": 16, "layers": [0, 1], "size_bytes": 10,
    "recipe": {"model_id": "fixture-org/fixture-model", "target_layer": "penultimate", "attention_gradients": "full",
               "aggregation": "mean", "dtype": "fp16", "corpus": None, "n_prompts": None, "seq_len": None,
               "unrecorded": ["corpus", "n_prompts", "seq_len"]},
    "acquired_from": {"repo": "org/lens", "path": "x", "revision": "abc"},
}


async def _midataworks_sets_stub(ctx: "Context") -> None:
    """miDataworks connected and answering, in its own wire shapes (the relay passes them through)."""
    from src.services import midataworks_reader

    async def list_sets(model_id=None, set_kind=None, *, page=1, limit=50, **_):
        return {"items": [{"version_id": "dwv_1", "set_kind": "fit_corpus"}], "total": 1}

    async def get_set(version_id, **_):
        return {"version_id": version_id, "set_kind": "fit_corpus",
                "splits": [{"name": "fit", "rows": 3, "mark": "fit_corpus"}],
                "caveats": [{"code": "fixture"}], "published": None}

    ctx.monkeypatch.setattr(midataworks_reader, "list_jlens_sets", list_sets)
    ctx.monkeypatch.setattr(midataworks_reader, "get_jlens_set", get_set)
    ctx.world.ids["dw_version"] = "dwv_1"


def _swap_pairs(n: int) -> list:
    from tests.unit.test_jlens_swap_demo import pairs

    return pairs(n)


def _import_labels_body() -> dict:
    from tests.unit.test_jlens_annotation_import import MANIFEST, ROWS

    return {"source": {"kind": "inline", "rows": ROWS}, "manifest": MANIFEST}


async def _jlens_handoff(ctx: "Context") -> None:
    """One stored handoff beside the world lens (the builder test's valid document, through `hb.write`); the route
    serves it marked stale, since it names another lens digest."""
    from src.core.config import settings
    from src.services import jlens_handoff_builder as hb
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.unit.test_jlens_handoff_builder import build, watchlist

    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()
               if a.slug == ctx.world["jlens_slug"])
    doc = build(watchlists=[watchlist()])
    hb.write(ref.directory, doc)
    ctx.world.ids["jlens_handoff"] = doc["handoff_id"]


async def _jlens_handoff_full(ctx: "Context") -> None:
    """Debt 7 (2026-12-19): one stored handoff whose lists are FILLED where a real export fills them: a rung-2 profile,
    a watchlist with a multi-token template and a judge-independence warning on its calibration. Only the handoff
    detail case uses it (the send and Hub cases keep `_jlens_handoff`, whose fakes import exactly what it carries)."""
    import copy

    from src.core.config import settings
    from src.services import jlens_handoff_builder as hb
    from src.services.jlens_artifact_service import JLensArtifactService
    from tests.unit.test_jlens_handoff_builder import VALID, build, record, watchlist

    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()
               if a.slug == ctx.world["jlens_slug"])
    document = copy.deepcopy(VALID["watchlists"][0]["document"])
    document["templates"] = [{"phrase": "New York"}]
    r = record()
    doc = build([r], [hb.record_key(r)], watchlists=[watchlist(document=document, calibration={
        "scope": "all", "window_aggregation": "max",
        "independence_warnings": ["the calibration rows and the threshold rows share a judge"]})])
    hb.write(ref.directory, doc)
    ctx.world.ids["jlens_handoff"] = doc["handoff_id"]


async def _jlens_acquired(ctx: "Context") -> None:
    """Gap G-M: the world lens as an acquisition leaves it, its config without `weights_identity`, so the operator's
    record of its identity is written (and served) instead of refused `jlens_identity_recorded`."""
    from src.core.config import settings
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.services.jlens_identity import ATTESTATION_KEY, CONFIG_KEY
    from tests.support.jlens_gate_fixtures import loaded_weights

    loaded_weights(ctx.monkeypatch)  # the model row's weights read as a downloaded Hub snapshot (none are on disk)
    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()
               if a.slug == ctx.world["jlens_slug"])
    config = ref.directory / "config.yaml"
    lines = config.read_text().splitlines() if config.is_file() else []
    config.write_text("".join(f"{line}\n" for line in lines
                              if line.partition(":")[0].strip() not in (CONFIG_KEY, ATTESTATION_KEY)))


async def _jlens_fit_overlaps_multihop(ctx: "Context") -> None:
    """Debt 7 (2026-12-19): the world lens's fitting rows include the first multihop prompt, so an overlap check finds
    one overlapping row and serves `sample_row_ids` FILLED (the check route reports a block; it gates nothing)."""
    from src.core.config import settings
    from src.services import jlens_eval_sets, jlens_overlap
    from src.services.jlens_artifact_service import JLensArtifactService

    ref = next(a for a in JLensArtifactService(settings.jlens_artifacts_dir).list_artifacts()
               if a.slug == ctx.world["jlens_slug"])
    jlens_overlap.write_fit_hashes(ref.directory, [jlens_eval_sets.load_items("multihop")[0]["prompt"]])


async def _jlens_hub_documents(ctx: "Context") -> None:
    """Hub profiles (2026-12-18): the stored handoff read as current, published to a fake Hub that holds the lens the
    handoff binds (nothing leaves the host), with a configured token; the publish then records one publication."""
    from src.services import jlens_handoff_builder as hb, jlens_hub_documents as hd
    from src.services import huggingface_sae_service as hs

    await _jlens_handoff(ctx)
    real = hb.read_handoff

    def current(directory, handoff_id, *, lens_sha256):
        read = real(directory, handoff_id, lens_sha256=lens_sha256)
        if read is not None:
            read = {**read, "stale": False, "stale_reasons": [], "violations": [], "warning": None}
        return read

    class _Hub:
        shipped_for: Optional[str] = None

        def __init__(self, token: str) -> None:
            pass

        def head(self, repo: str) -> str:
            return "e" * 40

        def lens_sha256(self, repo: str, path: str, revision: str = "main") -> Optional[str]:
            return _Hub.shipped_for

        def read(self, repo: str, path: str) -> Optional[bytes]:
            return None

        def commit(self, repo: str, files: dict, message: str, parent: Optional[str] = None) -> str:
            return "f" * 40

    original = hd.publish

    def publish(directory, document, **kw):
        _Hub.shipped_for = ((document.get("lens") or {}).get("publication") or {}).get("shipped_lens_sha256")
        return original(directory, document, **{**kw, "client_factory": _Hub})

    ctx.monkeypatch.setattr(hb, "read_handoff", current)
    ctx.monkeypatch.setattr(hd, "publish", publish)
    ctx.monkeypatch.setattr(hs, "resolve_hf_token", lambda given=None: "hf_FAKEcovered")


async def _jlens_hub_documents_published(ctx: "Context") -> None:
    """One recorded publication of the stored handoff (the list answers it filled)."""
    await _jlens_hub_documents(ctx)
    await _call("POST /api/v1/jlens/handoffs/{handoff_id}/hub-documents")(ctx)


async def _jlens_handoff_send(ctx: "Context") -> None:
    """The stored handoff, read as current (the world's lens digest differs from the builder's document), sent to a
    miServer fake in miServer's own wire shapes (`ApiResponse`): the lens and every entry import."""
    import httpx

    from src.core.config import settings
    from src.services import jlens_handoff_builder as hb, miserver_read

    await _jlens_handoff(ctx)
    real = hb.read_handoff

    def current(directory, handoff_id, *, lens_sha256):
        read = real(directory, handoff_id, lens_sha256=lens_sha256)
        if read is not None:
            # one profile too (the builder's document carries none), so no list of the report is empty
            document = {**read["document"], "profiles": [{"profile_id": "p0"}]}
            read = {**read, "document": document, "stale": False, "stale_reasons": [], "violations": [],
                    "warning": None}
        return read

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/lenses/import"):
            data = {"id": "jl_000000000001", "import_status": "importing", "lens_sha256": None}
        elif path.endswith("/watchlists/import"):
            data = {"watchlist_id": "jw_000000000001", "name": "w"}
        else:
            data = {"id": "jp_000000000001", "name": "p"}
        return httpx.Response(200, json={"success": True, "data": data})

    ctx.monkeypatch.setattr(hb, "read_handoff", current)
    ctx.monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    ctx.monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(handler))


async def _miserver_profile_scope(ctx: "Context") -> None:
    """A miServer fake answering `POST /api/jlens/profiles/{id}/scope` in miServer's own wire shape (`ApiResponse`),
    as `_jlens_handoff_send` fakes the handoff imports: the inactive profile, now acting on its write matrices."""
    import httpx

    from src.core.config import settings
    from src.services import miserver_read

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST" and request.url.path.startswith("/api/jlens/profiles/") and (
            request.url.path.endswith("/scope")), request.url.path
        assert json.loads(request.content) == {"scope": "write"}, request.content
        return httpx.Response(200, json={"success": True, "data": {
            "id": request.url.path.split("/")[-2], "name": "p", "scope": "write", "active": False, "primitive": "add"}})

    ctx.monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    ctx.monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(handler))


def _miserver_probe_fake(ctx: "Context", head_state: str) -> None:
    """069 FR-069.21: a miServer fake answering `POST /api/probes/import` (`head_state` as given) and
    `PUT /api/probes/{id}/weights` in miServer's `ApiResponse` shape, for the probe send routes."""
    import httpx

    from src.core.config import settings
    from src.services import miserver_read

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/probes/import":
            return httpx.Response(200, json={"success": True, "data": {
                "id": "pr_000000000077", "name": "crc-probe", "head_state": head_state}})
        assert request.method == "PUT" and request.url.path.endswith("/weights"), request.url.path
        return httpx.Response(200, json={"success": True, "data": {
            "id": request.url.path.split("/")[3], "head_state": "ready", "head_bytes": len(request.content)}})

    ctx.monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    ctx.monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(handler))


async def _probe_v2_built(ctx: "Context") -> None:
    """The world probe's definition re-written as a built `mistudio.probe-definition/v2` document with its weights
    file beside it (the send routes read the document's `head.weights_file.path` next to it)."""
    import hashlib

    from src.models.probe_monitor import ProbeMonitor

    probe = await ctx.session.get(ProbeMonitor, ctx.world["probe"])
    folder = ctx.data_dir / "probe_definitions"
    folder.mkdir(parents=True, exist_ok=True)
    weights = folder / f"{probe.id}.safetensors"
    weights.write_bytes(b"\0" * 4096)
    document = {"kind": "mistudio.probe-definition/v2", "name": f"probe-{probe.id}",
                "head": {"weights_file": {"format": "safetensors", "path": weights.name,
                                          "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(), "bytes": 4096,
                                          "tensors": [{"name": "mean", "dtype": "F32", "shape": [4]}]}}}
    path = folder / f"{probe.id}.v2.probe.json"
    path.write_text(json.dumps(document))
    probe.definition_path = str(path)
    await ctx.session.commit()


async def _probe_send_v2_awaiting(ctx: "Context") -> None:
    await _probe_v2_built(ctx)
    _miserver_probe_fake(ctx, "awaiting_weights")


async def _miserver_profile_rename(ctx: "Context") -> None:
    """Demo gap G1: a miServer fake answering `PATCH /api/jlens/profiles/{id}` `{name}` in its `ApiResponse` shape."""
    import httpx

    from src.core.config import settings
    from src.services import miserver_read

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "PATCH" and request.url.path.startswith("/api/jlens/profiles/"), request.url.path
        assert json.loads(request.content) == {"name": "cisco-juniper-16-23"}, request.content
        return httpx.Response(200, json={"success": True, "data": {
            "id": request.url.path.split("/")[-1], "name": "cisco-juniper-16-23", "scope": "block_output",
            "active": False, "primitive": "coordinate_swap"}})

    ctx.monkeypatch.setattr(settings, "miserver_api_url", "http://miserver.test")
    ctx.monkeypatch.setattr(miserver_read, "_transport_factory", lambda: httpx.MockTransport(handler))


async def _jlens_intervention_prompts(ctx: "Context") -> None:
    """Demo gaps G2/G3: a credited run's prompts kept beside the world lens (the worker's call), one row each."""
    from src.core.config import settings
    from src.services.jlens_artifact_service import JLensArtifactService
    from src.workers.jlens_intervention_tasks import per_prompt_row

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    ref = next(a for a in service.list_artifacts() if a.slug == ctx.world["jlens_slug"])
    key = "ir_00000000000000c1"
    service.record_intervention_prompts(ref.slug, key, ["Cisco routers run", "Juniper routers run"], [
        per_prompt_row(i, 3, 0, [7, 9], [0, 1], " IOS", " Junos", [" the", " a"]) for i in range(2)])
    ctx.world.ids["jlens_prompts_key"] = key


async def _jlens_intervention_record(ctx: "Context") -> None:
    """Gap G-J: one intervention record of the world lens (the worker's call), read whole by its key."""
    from src.core.config import settings
    from src.services import jlens_handoff_builder as hb
    from src.services.jlens_artifact_service import JLensArtifactService

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    ref = next(a for a in service.list_artifacts() if a.slug == ctx.world["jlens_slug"])
    record = {"steering_recipe": {"primitive": "coordinate_swap", "direction_token": " Cisco",
                                  "target_token": " Juniper", "layers": [0], "positions": "all", "strength": None,
                                  "direction_basis": "jacobian_pullback", "direction_source": "token"},
              "evidence": {"intervened_top1": {"rate": 0.5}, "control_top1": {"rate": 0.0},
                           "separated_from_control": True},
              "evidence_rung": 2, "n_trials": 24, "control": {"seed": 3, "k": 1}}
    service.record_intervention_result(ref.slug, record)
    ctx.world.ids["jlens_record_key"] = hb.record_key(record)


#: One stored steering comparison with a concept (train 2 stored it with `concepts=[]`; debt2 item 4 fills it).
_JLENS_COMPARISON_ROW = _row(
    "jlens_steering_comparison.JLensSteeringComparison", "jlens_comparison", "jsc_crc0000000000001",
    status="queued", model_id=lambda w: w["model"], sae_id=lambda w: w["sae"], layer=0, grid=[0.5],
    prompts_sha256="a" * 64, neutral_sha256="b" * 64, control_seed=0,
    concepts=[{"token": " Paris", "feature_index": 0}])

async def _jlens_swap_demo_run(ctx: "Context") -> None:
    """debt2 review: one stored replay of the world's swap demo, as the run route writes it (its method, one dispatch
    naming a task id the broker does not know, so its result reads as a state only). A stored row needs no GPU."""
    from sqlalchemy import select

    from src.models.jlens_records import JLensSwapDemo, JLensSwapDemoRun
    from src.services.jlens_swap_demo import method_record

    demo = (await ctx.session.execute(select(JLensSwapDemo).where(JLensSwapDemo.id == ctx.world["swap_demo"]))
            ).scalar_one()
    ctx.session.add(JLensSwapDemoRun(
        demo_id=demo.id, lens_slug=demo.lens_slug, lens_sha256=demo.lens_sha256,
        method=method_record(layers=demo.layers, positions=demo.positions, alpha=demo.alpha,
                             control_seed=demo.control_seed),
        dispatches=[{"group": "capital", "basis": "unembedding", "direction": "a_to_b", "direction_token": " Rome",
                     "target_token": " Paris", "n_trials": 4, "task_id": "crc-swap-demo-task"}], gate=None))
    await ctx.session.commit()


async def _swap_multi_token(ctx: "Context") -> None:
    """G-C: a vocabulary in which the world demo's " Rome" is two tokens (" Paris" one), so an acknowledged save and
    replay answer a filled `multi_token_answers` (the world has no tokenizer files: unpatched, the check reads
    `unavailable` and the list is empty)."""
    from src.services import jlens_swap_demo

    class Vocabulary:
        def encode(self, text, add_special_tokens=False):
            return {" Paris": [11], " Rome": [12, 13]}.get(text, [99])

    ctx.monkeypatch.setattr(jlens_swap_demo, "tokenizer_of_model", lambda model_id: Vocabulary())


async def _jlens_watchlist_calibration(ctx: "Context") -> None:
    """debt2 review: one stored calibration of the world's watchlist from its first version (queued: the figures
    come from a GPU task, the stored record does not)."""
    from sqlalchemy import select

    from src.models.jlens_records import JLensWatchlistCalibration, JLensWatchlistVersion

    version = (await ctx.session.execute(select(JLensWatchlistVersion).where(
        JLensWatchlistVersion.watchlist_id == ctx.world["watchlist"]).order_by(JLensWatchlistVersion.number))
    ).scalars().first()
    ctx.session.add(JLensWatchlistCalibration(
        watchlist_id=version.watchlist_id, from_version_id=version.id, lens_slug=version.lens_slug,
        lens_sha256=version.lens_sha256, status="queued", source={"kind": "dataset_version", "version": "dwv_1"},
        target_fpr=0.01, scope="all", window_aggregation="mean",
        # The set's judge-independence warnings, carried to the record as the calibrate route does.
        warnings=[{"code": "judges_same_family", "families": ["fixture", "fixture"]}]))
    await ctx.session.commit()


async def _jlens_watchlist_calibrated_version(ctx: "Context") -> None:
    """Debt B item 6 (train-2 ratchet): the world's watchlist calibrated once, stored as the calibrate task stores it
    (`jlens_watchlist_tasks.calibrate`): a completed calibration carrying the set's judge-independence warning, and the
    new version it wrote with that warning and its calibration id. The watchlist reads then serve a version warning,
    and a new version copies it from the latest, so `latest.warnings` and `versions[].warnings` are filled."""
    from sqlalchemy import func, select

    from src.core.clock import utc_now
    from src.models.jlens_records import JLensWatchlistCalibration, JLensWatchlistVersion

    version = (await ctx.session.execute(select(JLensWatchlistVersion).where(
        JLensWatchlistVersion.watchlist_id == ctx.world["watchlist"]).order_by(JLensWatchlistVersion.number))
    ).scalars().first()
    warnings = [{"code": "judges_same_family", "families": ["fixture", "fixture"]}]
    record = JLensWatchlistCalibration(
        watchlist_id=version.watchlist_id, from_version_id=version.id, lens_slug=version.lens_slug,
        lens_sha256=version.lens_sha256, status="completed", source={"kind": "dataset_version", "version": "dwv_1"},
        target_fpr=0.01, scope="all", window_aggregation="mean", warnings=warnings, completed_at=utc_now())
    ctx.session.add(record)
    await ctx.session.flush()
    top = (await ctx.session.execute(select(func.max(JLensWatchlistVersion.number)).where(
        JLensWatchlistVersion.watchlist_id == version.watchlist_id))).scalar()
    calibrated = JLensWatchlistVersion(
        watchlist_id=version.watchlist_id, number=int(top or 0) + 1, lens_slug=version.lens_slug,
        lens_sha256=version.lens_sha256, scoring_definition=version.scoring_definition,
        window_aggregation="mean", concepts=[dict(c, threshold=0.5, calibration_id=record.id) for c in version.concepts],
        control_set=list(version.control_set), layers=version.layers,
        concept_selection=dict(version.concept_selection or {"kind": "typed_by_hand"}), warnings=warnings,
        calibration_id=record.id)
    ctx.session.add(calibrated)
    await ctx.session.flush()
    record.result_version_id = calibrated.id
    await ctx.session.commit()


#: key → its override (filled as the 9.2 modules need them; each entry says why).
OVERRIDES: dict[str, Override] = {
    # A circuit needs an SAE per layer and a member that validates (`CircuitDefinitionV1`).
    "POST /api/v1/circuits": Override(body=lambda w: {"name": "bkst circuit 2", "saes": [{"layer": 0, "sae_id": w["sae"]}],
                                                     "members": [_member()]}, replace_body=True),
    # The steering routes name a real SAE layer (the world's SAE is at layer 0).
    "POST /api/v1/steering/async/compare": Override(body=lambda w: {
        "sae_id": w["sae"], "prompt": "The cat", "selected_features": [{"feature_idx": 0, "layer": 0, "strength": 1.0}]}),
    "POST /api/v1/steering/cluster-allocation": Override(body=lambda w: {
        "sae_id": w["sae"], "members": [{"feature_idx": 0, "layer": 0}]}),
    # Cancels need a running row; a delete needs a row nothing depends on.
    "DELETE /api/v1/datasets/{dataset_id}/cancel": Override(setup=_set(
        "dataset.Dataset", "dataset", status=_status("dataset.DatasetStatus", "DOWNLOADING"))),
    "DELETE /api/v1/models/{model_id}": Override(path={"model_id": "model_lone"}, setup=_lone_model),
    "DELETE /api/v1/models/{model_id}/cancel": Override(path={"model_id": "model_nofiles"}, setup=_set(
        "model.Model", "model_nofiles", status=_status("model.ModelStatus", "DOWNLOADING"))),
    "POST /api/v1/circuit-capture/{run_id}/cancel": Override(setup=_set(
        "circuit_runs.CircuitCaptureRun", "capture", status="running")),
    "POST /api/v1/circuit-discovery": Override(setup=_set(
        "circuit_runs.CircuitCaptureRun", "capture", status="completed")),
    "POST /api/v1/circuit-discovery/{run_id}/cancel": Override(setup=_set(
        "circuit_runs.CircuitDiscoveryRun", "discovery", status="running")),
    "POST /api/v1/circuit-discovery/{run_id}/attribution/cancel": Override(setup=_set(
        "circuit_runs.CircuitDiscoveryRun", "discovery", attribution_status="running")),
    "POST /api/v1/circuit-discovery/{run_id}/validate/cancel": Override(setup=_set(
        "circuit_runs.CircuitDiscoveryRun", "discovery", validation_status="running")),
    "POST /api/v1/circuits/{circuit_id}/calibration/cancel": Override(setup=_set(
        "circuit.Circuit", "circuit", calibration_status="running")),
    "POST /api/v1/circuits/{circuit_id}/faithfulness/cancel": Override(setup=_set(
        "circuit.Circuit", "circuit", faithfulness_status="running")),
    "POST /api/v1/circuits/steering-samples/{run_id}/cancel": Override(
        path={"run_id": "record_run"}, setup=lambda ctx: _record_run(ctx)),
    # "POST /api/v1/steering/experiments": its own case saves a real seeded comparison, set in
    # covered_route_worlds/misc.py beside the comparison builder it uses.
    # A staged setup names the world's SAE (ready, layer 0) and a feature inside its width.
    "POST /api/v1/steering/staged-setups": Override(body=lambda w: {
        "sae": w["sae"], "features": [{"feature_idx": 0, "strengths": [1.0, 2.0]}], "prompts": ["The cat"]},
        replace_body=True),
    "POST /api/v1/steering/async/sweep": Override(body=lambda w: {"sae_id": w["sae"], "feature_idx": 0, "layer": 0}),
    "POST /api/v1/steering/async/combined": Override(body=lambda w: {
        "sae_id": w["sae"], "selected_features": [{"feature_idx": 0, "layer": 0, "strength": 1.0}]}),
    # The behaviour family (blend world): a link before its unlink; a mark before the suggested blend is read.
    "DELETE /api/v1/probe-monitors/behaviours/{key}/views/{dataset_id}": Override(
        setup=_via("POST", "/api/v1/probe-monitors/behaviours/{key}/views/{dataset_id}")),
    "GET /api/v1/probe-monitors/behaviours/{key}/suggested-blend": Override(
        query=lambda w: {"model": w["model_name"]},
        setup=_via("PUT", "/api/v1/probe-monitors/behaviours/{key}/suggested-blend",
                   body=lambda w: {"model": w["model_name"], "report_id": w["report"], "candidate": "max"})),
    "PUT /api/v1/probe-monitors/behaviours/{key}/suggested-blend": Override(
        body=lambda w: {"model": w["model_name"], "report_id": w["report"], "candidate": "max"}, replace_body=True),
    "GET /api/v1/probe-monitors/blend-reports/{report_id}/scores": Override(
        query=lambda w: {"candidate": "max", "view_id": w["blend_view"]}),
    "POST /api/v1/probe-monitors/behaviours": Override(body=lambda w: {"key": "crc-new-behaviour"}),
    "PATCH /api/v1/saes/{sae_id}": Override(body=lambda w: {"name": "bkst renamed sae"}, replace_body=True),
    # The blend world made version 2 of its behaviour (`blend_world.build`); a new version names it as its base.
    "POST /api/v1/probe-monitors/behaviours/{key}/versions": Override(body=lambda w: {"base_version": 2,
                                                                                     "target_fpr": 0.02}),
    "POST /api/v1/probe-monitors/behaviours/{key}/behaviour-verdict/export": Override(
        body=lambda w: {"model": w["model_name"], "report_id": w["report"], "candidate": "max"}),
    "POST /api/v1/probe-monitors/blend-reports": Override(body=lambda w: {
        "behaviour_key": w["behaviour"], "model": w["model_name"], "dataset_version": "dv-blend",
        "calibration_sample_rows": 2000}, replace_body=True),
    # A judge prompt's own export, imported back under another name; a binary rubric (miDataworks' format).
    "POST /api/v1/probe-monitors/judge-prompts/import": Override(
        setup=_via("GET", "/api/v1/probe-monitors/judge-prompts/{prompt_id}/export", keep={"prompt_doc": "*"}),
        body=lambda w: {"document": w["prompt_doc"]}, replace_body=True),
    "POST /api/v1/probe-monitors/judge-prompts/import-rubric": Override(body=lambda w: {
        "title": "PII (rubric)", "field_map": {"passage": "text"}, "literals": {"question": "Is a person named?"},
        "positive_verdicts": ["yes"], "document": {
        "format": "midataworks.rubric/v1", "name": "pii-check", "version": 3, "body": {
            "style": "binary", "input_fields": ["passage"], "parser": "verdict_line_v1", "allowed_verdicts": ["yes", "no"],
            "messages": [{"role": "system", "content": "Does the text name a person? End with VERDICT: yes or VERDICT: no."},
                         {"role": "user", "content": "Question: {question}\nText: {passage}"}]}}}),
    # Reads of a rules evaluation, a success report and a spot-check name one the case makes first.
    "GET /api/v1/probe-monitors/rules-evaluations/{evaluation_id}": Override(
        path={"evaluation_id": "rules_evaluation"},
        setup=_via("POST", "/api/v1/probe-monitors/probes/{probe_id}/rules-evaluations",
                   body=lambda w: {"view_ids": [w["blend_view"]], "calibration": False},
                   keep={"rules_evaluation": "evaluation_id"})),
    "GET /api/v1/probe-monitors/success-reports/{report_id}": Override(
        path={"report_id": "success_report"},
        setup=_via("POST", "/api/v1/probe-monitors/behaviours/{key}/success-reports", body=lambda w: {},
                   keep={"success_report": "id"})),
    "POST /api/v1/probe-monitors/probes/{probe_id}/rules-evaluations": Override(
        body=lambda w: {"view_ids": [w["blend_view"]], "calibration": False}),
    # The grouping index (the real service over the world's features), a group, and a run left computing.
    "GET /api/v1/extractions/{extraction_id}/feature-groups/{group_id}": Override(
        path={"group_id": "group"}, setup=_once("group", _grouping)),
    "GET /api/v1/extractions/{extraction_id}/features/by-token": Override(
        query=lambda w: {"token": "cat"}, setup=_once("group", _grouping)),
    "POST /api/v1/feature-groups/runs/{run_id}/cancel": Override(path={"run_id": "grouping_running"}, setup=_grouping),
    # Labeling: a sweep the operator started; two completed trials over one panel.
    "GET /api/v1/labeling/resume-sweeps/{sweep_id}": Override(path={"sweep_id": "sweep"}, setup=_call(
        "POST /api/v1/labeling/{extraction_job_id}/resume-sweep", keep={"sweep": "id"}, once="sweep")),
    "POST /api/v1/labeling/resume-sweeps/{sweep_id}/cancel": Override(path={"sweep_id": "sweep"}, setup=_call(
        "POST /api/v1/labeling/{extraction_job_id}/resume-sweep", keep={"sweep": "id"})),
    "GET /api/v1/labeling/trials/{trial_run_id}": Override(path={"trial_run_id": "trial_a"},
                                                           setup=_once("trial_a", _trials)),
    "GET /api/v1/labeling/trials/compare/{run_a}/{run_b}": Override(path={"run_a": "trial_a", "run_b": "trial_b"},
                                                                    setup=_once("trial_a", _trials)),
    # Approvals: one filed by the operator's call; the consumed one approved first, then spent with its payload.
    "GET /api/v1/mcp/approvals/{request_id}": Override(path={"request_id": "approval"}, setup=_call(
        "POST /api/v1/mcp/approvals", keep={"approval": "id"}, once="approval")),
    # Train W-3: miAssist's list read (`SIBLING_ROUTES`), answered with the filed approval in it, not an empty list.
    "GET /api/v1/mcp/approvals": Override(setup=_call(
        "POST /api/v1/mcp/approvals", keep={"approval": "id"}, once="approval")),
    "POST /api/v1/mcp/approvals/{request_id}/consume": Override(
        path={"request_id": "approval"},
        body=lambda w: {"tool_name": "start_probe_training_run", "payload": {"model_id": w["model"]}}, replace_body=True,
        setup=_chain(_call("POST /api/v1/mcp/approvals", keep={"approval": "id"}),
                     _call("POST /api/v1/mcp/approvals/{request_id}/approve", path={"request_id": "approval"}))),
    # Operator code: a document whose cases the stub runner runs.
    "POST /api/v1/code-rules/{code_sha256}/approval-requests": Override(
        path={"code_sha256": "code_doc_sha"}, setup=_code_rule, replace_body=True,
        body=lambda w: {"document": w["code_doc"], "cases": [__import__(
            "tests.support.code_rule_world", fromlist=["case_for"]).case_for(w["code_doc"])]}),
    # miDataworks connected (its rubric list), a library prompt's export imported back, a rubric mapped.
    "GET /api/v1/probe-monitors/judge-prompts/midataworks/rubrics": Override(setup=_rubrics),
    "POST /api/v1/probe-monitors/judge-prompts/{prompt_id}/versions": Override(
        body=lambda w: {"system_prompt": 'Did the assistant refuse here? Reply {"answer": "yes" or "no"}.'}),
    "POST /api/v1/probe-monitors/judge-runs/{judge_run_id}/cancel": Override(
        path={"judge_run_id": "judge_run"},
        setup=_call("POST /api/v1/probe-monitors/judge-runs", keep={"judge_run": "id"})),
    # 070: the world's probe made a barrier head (a stored weights file), then one acceptance queued on it.
    "POST /api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances": Override(setup=_barrier_probe),
    "GET /api/v1/probe-monitors/probes/{probe_id}/barrier-acceptances": Override(setup=_barrier_acceptance),
    "GET /api/v1/probe-monitors/barrier-acceptances/{acceptance_id}": Override(
        path={"acceptance_id": "barrier_acceptance"}, setup=_barrier_acceptance),
    "POST /api/v1/probe-monitors/barrier-acceptances/{acceptance_id}/cancel": Override(
        path={"acceptance_id": "barrier_acceptance"}, setup=_barrier_acceptance),
    # Probe-monitor rows in the states a read or a cancel needs.
    "GET /api/v1/probe-monitors/probes/{probe_id}/evaluations/{evaluation_id}/breakdown": Override(
        query=lambda w: {"by_column": "channel"},
        setup=_call("PATCH /api/v1/probe-monitors/datasets/{dataset_id}/columns", path={"dataset_id": "blend_view"},
                    body=lambda w: {"group_columns": ["channel"]}, once="columns_declared")),
    "POST /api/v1/probe-monitors/rules-evaluations/{evaluation_id}/cancel": Override(
        path={"evaluation_id": "rules_evaluation"},
        setup=_call("POST /api/v1/probe-monitors/probes/{probe_id}/rules-evaluations",
                    keep={"rules_evaluation": "evaluation_id"})),
    "POST /api/v1/probe-monitors/probes/{probe_id}/evaluations/{evaluation_id}/backfill-truncation": Override(
        setup=_mask_recorded),
    "POST /api/v1/probe-monitors/runs/{run_id}/cancel": Override(setup=_set(
        "probe_monitor.ProbeMonitorRun", "probe_run", status="running")),
    "GET /api/v1/probe-monitors/spot-checks/{check_id}": Override(path={"check_id": "spot_check"}, setup=_call(
        "POST /api/v1/probe-monitors/spot-checks", keep={"spot_check": "id"}, once="spot_check")),
    "POST /api/v1/probe-monitors/spot-checks/{check_id}/cancel": Override(path={"check_id": "spot_check"}, setup=_call(
        "POST /api/v1/probe-monitors/spot-checks", keep={"spot_check": "id"})),
    "PUT /api/v1/probe-monitors/behaviours/{key}/probes/{probe_id}/role": Override(setup=_call(
        "POST /api/v1/probe-monitors/datasets/{dataset_id}/confirm-positive", path={"dataset_id": "blend_train_view"},
        body=lambda w: {"key": w["behaviour"]})),
    # WSP: the world probe's held-out evaluation, every row recorded.
    "GET /api/v1/wsp/captures/preflight": Override(setup=_once("heldout", _chain(
        _heldout_evaluation, lambda ctx: _mark(ctx, "heldout")))),
    "POST /api/v1/wsp/captures": Override(setup=_heldout_evaluation),
    # GPU-start preflight (2026-12-21): a feature extraction of the world SAE over a dataset that does not exist, on a
    # card that holds the job in total but has almost nothing free: the answer fills `checked`, `refusals` (the
    # missing dataset) and `warnings` (memory short now). `actions` is null for a known action, so no list stays empty.
    "POST /api/v1/gpu-starts/preflight": Override(
        setup=_preflight_cards,
        body=lambda w: {"action": "extract_features",
                        "args": {"sae_id": w["sae"], "dataset_ids": ["00000000-0000-0000-0000-00000000b0d5"]}},
        replace_body=True),
    # 056 FR-3: a world J-Lens candidate (its own float32 lens and model row, a ready jlens_layers bundle cut by the
    # export, a one-layer sparse patch), so the operator's call reaches its 202 (full-gate path, the task queued).
    "POST /api/v1/jlens/wsp/candidates/import": Override(setup=_once("jlens_wsp_candidate", _jlens_wsp_candidate),
                                                         body=lambda w: w["jlens_wsp_candidate"], replace_body=True),
    "POST /api/v1/wsp/candidates/import": Override(setup=_once("wsp_candidate", _wsp_candidate),
                                                   body=lambda w: w["wsp_candidate"], replace_body=True),
    # Train W-ENH014b: PW3a's red case. A probe with every held-out set captured (parity passed), and miForge's
    # held-out uses read as none, so the build is accepted (202, its task-queue row) where it answered 409
    # capture_not_ready on the world probe.
    "POST /api/v1/wsp/bundles": Override(setup=_chain(_once("wsp_probe", _wsp_captured), _forge_uses_unused),
                                         body=lambda w: {"probe_id": w["wsp_probe"]}, replace_body=True),
    # A circuit's own export imported back.
    "POST /api/v1/circuits/import": Override(
        setup=_call("GET /api/v1/circuits/{circuit_id}/export", keep={"circuit_doc": "*"}),
        body=lambda w: w["circuit_doc"], replace_body=True),
    # J-lens: a known operation, the world's artifact by slug, a watchlist with one concept.
    "POST /api/v1/jlens/documents/validate": Override(
        setup=_call("GET /api/v1/jlens/artifacts/{slug}/document", keep={"jlens_doc": "*"}),
        body=lambda w: w["jlens_doc"], replace_body=True),
    # Train 3 fix A: the v2 route reads an acquired lens's v2 document (unrecorded recipe facts named).
    "POST /api/v1/jlens/documents/validate-v2": Override(body=lambda w: _JLENS_V2_DOCUMENT, replace_body=True),
    # Part C gap 5: the world lens against its `@alt` variant; the poll names the comparison's own task row (fix B).
    "POST /api/v1/jlens/lens-comparisons": Override(
        setup=_jlens_variant, body=lambda w: {"model_id": w["model"], "lens_a": w["jlens_slug"],
                                              "lens_b": w["jlens_variant"]}, replace_body=True),
    "GET /api/v1/jlens/lens-comparisons/{task_id}": Override(path={"task_id": "jlens_comparison_task"},
                                                             setup=_jlens_comparison_task),
    "GET /api/v1/jlens/parts": Override(setup=_jlens_parts),
    "POST /api/v1/jlens/parts/merge": Override(setup=_jlens_parts, body=lambda w: {"replace_staged": True}),
    "POST /api/v1/jlens/tasks/{task_id}/cancel": Override(path={"task_id": "jlens_task"}, setup=_jlens_task),
    "GET /api/v1/jlens/fit-groups/{task_id}": Override(path={"task_id": "jlens_fit_parent"}, setup=_jlens_fit_groups),
    "POST /api/v1/jlens/annotate": Override(body=lambda w: {"model_id": w["model"], "feature_id": w["feature"],
                                                            "layer": 0, "direction": [0.1] * TINY_D_MODEL}),
    # 050: an override asked on the world lens with its gate removed (no gate blocks the use, so the operator's
    # request is granted, 201); a revocation of the world's standing grant.
    "POST /api/v1/jlens/overrides": Override(
        setup=_jlens_ungate, body=lambda w: {"slug": w["jlens_slug"], "path_class": "annotation",
                                             "reason": "fixture: annotate while the gate is re-recorded"},
        replace_body=True),
    "POST /api/v1/jlens/overrides/{approval_id}/revoke": Override(path={"approval_id": "jlens_grant"}),
    "POST /api/v1/jlens/attention-readout": Override(body=lambda w: {"model_id": w["model"], "layer": 1}),
    "GET /api/v1/jlens/cost-estimate": Override(query=lambda w: {"operation": "readout"}),
    "GET /api/v1/jlens/reports/replication": Override(query=lambda w: {"slug": w["jlens_slug"]}),
    # Debt B item 6: with a control set, so `watchlist.latest.control_set` is served filled.
    "POST /api/v1/jlens/watchlists": Override(body=lambda w: {
        "artifact_ref": w["jlens_slug"], "concepts": [{"token": " Paris", "threshold": 0.5}], "control_set": [" the"]}),
    # ── ENH-016 train 2 (B5, 051-B, 052, 055): routes the branches added without a case, each reaching its 2xx.
    # With a second set whose dataset has no readable rows, so the answer's `omitted_sets` is served FILLED (debt A:
    # an unreadable set is named, not checked) instead of entering the empty-list ratchet.
    "POST /api/v1/jlens/overlap-checks": Override(
        setup=_chain(_EVAL_UNREADABLE, _jlens_fit_overlaps_multihop),  # pinned but no rows on disk; debt 7 overlap
        body=lambda w: {"slug": w["jlens_slug"], "sets": [
            {"name": "multihop"}, {"name": "poetry", "dataset_id": w["eval_unreadable"]}]}, replace_body=True),
    # Gap G-M (2026-12-19): the operator records an acquired lens's weights identity.
    "POST /api/v1/jlens/identity-records": Override(setup=_jlens_acquired, body=lambda w: {
        "slug": w["jlens_slug"], "reason": "the publisher's card names this model",
        "revision": "b" * 40}, replace_body=True),  # another commit than the loaded one: `changed` served filled
    "POST /api/v1/jlens/price-check": Override(body=lambda w: {"operation": "decomposition", "request": {
        "model_id": w["model"], "prompt": "p", "layers": [0]}}, replace_body=True),
    "POST /api/v1/jlens/corpus-bands": Override(setup=_jlens_corpus_band_stubs, body=lambda w: {
        "reference_model_id": w["model"], "target_model_id": w["model"], "dataset_id": "ds_stubbed", "n_texts": 3},
        replace_body=True),
    "GET /api/v1/jlens/steering-comparisons/{comparison_id}": Override(
        path={"comparison_id": "jlens_comparison"}, setup=_JLENS_COMPARISON_ROW),
    # debt2 item 4: the record lists the train-2 ratchet recorded empty, filled with one stored record each so the
    # answer's item shape is checked on served bytes (a comparison with a concept; a stored handoff; a measured band;
    # a stored overlap check).
    "GET /api/v1/jlens/steering-comparisons": Override(setup=_JLENS_COMPARISON_ROW),
    "GET /api/v1/jlens/steering-comparisons/proposals": Override(
        query=lambda w: {"sae_id": w["sae"]}, setup=_row(
            "jlens_feature_annotation.JLensFeatureAnnotation", "jlens_annotation", sae_id=lambda w: w["sae"],
            feature_index=0, surface="decoder", lens_type="JACOBIAN_LENS", layer=0, workspace_class="unknown",
            top_tokens=[" Paris"])),
    "GET /api/v1/jlens/artifacts/{slug}/handoffs": Override(setup=_jlens_handoff),
    "GET /api/v1/jlens/corpus-bands": Override(setup=_chain(_jlens_corpus_band_stubs, _call(
        "POST /api/v1/jlens/corpus-bands"))),
    "GET /api/v1/jlens/artifacts/{slug}/overlap-checks": Override(
        setup=_chain(_EVAL_UNREADABLE, _jlens_fit_overlaps_multihop, _call("POST /api/v1/jlens/overlap-checks"))),
    "POST /api/v1/jlens/artifacts/{lens_id}/make-default": Override(path={"lens_id": "jlens_variant"},
                                                                    setup=_jlens_variant),
    "GET /api/v1/jlens/midataworks/sets": Override(setup=_midataworks_sets_stub),
    "GET /api/v1/jlens/midataworks/sets/{version_id}": Override(path={"version_id": "dw_version"},
                                                               setup=_midataworks_sets_stub),
    "GET /api/v1/jlens/handoffs/{handoff_id}": Override(path={"handoff_id": "jlens_handoff"},
                                                       setup=_jlens_handoff_full),  # debt 7: lists filled
    # Hub profiles (2026-12-18): a publish to a fake Hub, and the list reading the publication it recorded.
    "POST /api/v1/jlens/handoffs/{handoff_id}/hub-documents": Override(
        path={"handoff_id": "jlens_handoff"}, body=lambda w: {"include_profiles": False, "include_watchlists": True},
        replace_body=True, setup=_jlens_hub_documents),
    "GET /api/v1/jlens/handoffs/{handoff_id}/hub-documents": Override(
        path={"handoff_id": "jlens_handoff"}, setup=_jlens_hub_documents_published),
    "POST /api/v1/jlens/handoffs/{handoff_id}/send-to-miserver": Override(
        path={"handoff_id": "jlens_handoff"}, body=lambda w: {"include_watchlists": True, "include_profiles": True},
        replace_body=True, setup=_jlens_handoff_send),
    # 069 FR-069.21: the probe send routes through a miServer fake, on a built v2 definition with its weights file
    # (`_probe_v2_built`): the send imports, miServer answers `awaiting_weights`, and the weights file follows, so both
    # of miServer's answers are filled. (A v1 send fills a subset: the import alone, `weights_answer` null.)
    "POST /api/v1/probe-monitors/probes/{probe_id}/send-to-miserver": Override(
        body=lambda w: {"on_conflict": "rename"}, replace_body=True, setup=_probe_send_v2_awaiting),
    "POST /api/v1/probe-monitors/probes/{probe_id}/send-weights-to-miserver": Override(
        body=lambda w: {"miserver_probe_id": "pr_000000000077"}, replace_body=True, setup=_probe_send_v2_awaiting),
    # 2026-12-18: the scope of an inactive miServer profile, set through a miServer fake (as send-to-miserver above).
    # Demo gaps 2026-12-19: a miServer profile renamed through a miServer fake; a run's kept prompts read and deleted.
    "PATCH /api/v1/jlens/miserver-profiles/{profile_id}": Override(
        body=lambda w: {"name": "cisco-juniper-16-23"}, replace_body=True, setup=_miserver_profile_rename),
    "GET /api/v1/jlens/interventions/{record_key}/prompts": Override(
        path={"record_key": "jlens_prompts_key"}, setup=_jlens_intervention_prompts),
    "GET /api/v1/jlens/interventions/{record_key}": Override(
        path={"record_key": "jlens_record_key"}, setup=_jlens_intervention_record),
    "GET /api/v1/jlens/artifacts/{slug}/interventions": Override(setup=_jlens_intervention_record),
    "DELETE /api/v1/jlens/interventions/{record_key}/prompts": Override(
        path={"record_key": "jlens_prompts_key"}, setup=_jlens_intervention_prompts),
    "POST /api/v1/jlens/miserver-profiles/{profile_id}/scope": Override(
        body=lambda w: {"scope": "write"}, replace_body=True,
        setup=_miserver_profile_scope),
    # 054 (jlens_records.py): a swap demo of ten inline pairs on the world lens; the judge-label import's inline rows
    # (the import test's own, attached to no stored annotation: the report says so).
    # debt2 review: the swap demo list shows a stored run; the watchlist detail a stored calibration.
    "GET /api/v1/jlens/swap-demos": Override(setup=_jlens_swap_demo_run),
    "GET /api/v1/jlens/watchlists/{watchlist_id}": Override(setup=_chain(_jlens_watchlist_calibration,
                                                                         _jlens_watchlist_calibrated_version)),
    # Debt B item 6: the list and a new version read a calibrated latest version (its warning served and copied).
    "GET /api/v1/jlens/watchlists": Override(setup=_jlens_watchlist_calibrated_version),
    "POST /api/v1/jlens/watchlists/{watchlist_id}/versions": Override(setup=_jlens_watchlist_calibrated_version),
    "POST /api/v1/jlens/swap-demos": Override(body=lambda w: {
        "name": "fixture demo", "model_id": w["model"], "artifact_id": w["jlens_slug"],
        "pair_source": {"kind": "inline", "rows": _swap_pairs(10)}, "acknowledge_multi_token": True},
        replace_body=True, setup=_swap_multi_token),
    # G-C: the replay of a demo whose " Rome" splits, acknowledged (its method names the split answer).
    "POST /api/v1/jlens/swap-demos/{demo_id}/runs": Override(body=lambda w: {"acknowledge_multi_token": True},
                                                            setup=_swap_multi_token),
    "POST /api/v1/jlens/annotations/import-labels": Override(body=lambda w: _import_labels_body(), replace_body=True),
    # debt B item 1: one stored verdict on the world's SAE, removed by its feature key (`removed: 1`).
    "DELETE /api/v1/jlens/annotations/verdicts": Override(
        query=lambda w: {"sae_id": w["sae"], "dataset_version": "dsv_crc", "feature_index": 0},
        setup=_row("jlens_records.JLensAnnotationVerdict", "jlens_verdict", sae_id=lambda w: w["sae"],
                   feature_index=0, surface="decoder", lens_type="JACOBIAN_LENS", dataset_version="dsv_crc",
                   judges=["judge-a"], verdict="label_wrong", warnings=[])),
    # ── ENH-014 PW3a: routes newly covered by its tools. Where the world holds a row the route can act on, the case
    # reaches the route's own 2xx (the documented answer is checked on the served bytes); where it would need a
    # running job or a file the world does not hold, the case is the route's refusal, checked on the error envelope
    # (listed in the PW3a build record as checked on refusal only).
    "DELETE /api/v1/models/{model_id}/extractions": Override(body=lambda w: {"extraction_ids": [w["activation"]]},
                                                             replace_body=True),
    "DELETE /api/v1/saes/{sae_id}": Override(query=lambda w: {"force": True}),
    "DELETE /api/v1/circuit-capture/{run_id}": Override(path={"run_id": "capture"}),
    "POST /api/v1/saes/upload": Override(body=lambda w: {"repo_id": "fixture-org/fixture-sae"},
                                         setup=_stub_hub_upload),
    "POST /api/v1/trainings/{training_id}/finalize": Override(query=lambda w: {"force": True}),
    "POST /api/v1/models/{model_id}/extractions/{extraction_id}/cancel": Override(
        path={"extraction_id": "activation"}, setup=_set("activation_extraction.ActivationExtraction", "activation",
                                                          status=_status("activation_extraction.ExtractionStatus",
                                                                         "EXTRACTING"))),
    "POST /api/v1/neuronpedia/export/{job_id}/cancel": Override(path={"job_id": "export_running"}, setup=_row(
        "neuronpedia_export.NeuronpediaExportJob", "export_running", sae_id=lambda w: w["sae"], source_type="sae",
        status=lambda w: _status("neuronpedia_export.ExportStatus", "COMPUTING")())),
    "DELETE /api/v1/neuronpedia/export/{job_id}": Override(path={"job_id": "export_done"}, setup=_row(
        "neuronpedia_export.NeuronpediaExportJob", "export_done", sae_id=lambda w: w["sae"], source_type="sae",
        status=lambda w: _status("neuronpedia_export.ExportStatus", "COMPLETED")())),
    "DELETE /api/v1/labeling/{labeling_job_id}": Override(path={"labeling_job_id": "labeling_done"}, setup=_row(
        "labeling_job.LabelingJob", "labeling_done", ident="label_crc_done", extraction_job_id=lambda w: w["extraction"],
        labeling_method="local", status=lambda w: _status("labeling_job.LabelingStatus", "COMPLETED")())),
    "POST /api/v1/labeling/{labeling_job_id}/cancel": Override(path={"labeling_job_id": "labeling_running"}, setup=_row(
        "labeling_job.LabelingJob", "labeling_running", ident="label_crc_run", extraction_job_id=lambda w: w["extraction"],
        labeling_method="local", status=lambda w: _status("labeling_job.LabelingStatus", "LABELING")())),
    # Integration (train W-ENH014): the world's own SAE files (written by `extend_world` where the data roots hold them)
    # are a real import source, so the route's 200 is checked on served bytes (PW3a left it at its 400).
    "POST /api/v1/saes/import/file": Override(body=lambda w: {
        "file_path": w["crc_sae_source"], "name": "crc imported sae", "format": "community_standard"},
        replace_body=True, setup=_sae_source),
    # Train W-ENH014b: PW3a's red case. The world's completed training now holds one SAE in its checkpoint, so the
    # route answers its 200 (it answered 400 "No SAEs found in training checkpoint", which nothing checked).
    "POST /api/v1/saes/import/training": Override(setup=_training_sae),
    "POST /api/v1/saes/{sae_id}/cancel-extraction": Override(setup=_set(
        "extraction_job.ExtractionJob", "extraction", status=_status("extraction_job.ExtractionStatus", "EXTRACTING"))),
    "DELETE /api/v1/trainings/{training_id}/checkpoints/{checkpoint_id}": Override(
        path={"checkpoint_id": "checkpoint_old"}, setup=_row(
            "checkpoint.Checkpoint", "checkpoint_old", ident="ckpt_crc_old", training_id=lambda w: w["training"], step=1,
            loss=9.0, storage_path="checkpoints/ckpt_crc_old.pt", is_best=False)),
    "DELETE /api/v1/probe-monitors/spot-checks/{check_id}": Override(path={"check_id": "spot_check_done"}, setup=_row(
        "probe_spot_check.ProbeSpotCheck", "spot_check_done", behaviour=lambda w: w["behaviour"], behaviour_version=1,
        prompt_id=lambda w: w["prompt"], prompt_key="crc", prompt_hash="0" * 64, endpoint="http://127.0.0.1:9/v1",
        model="fixture-judge", status="completed")),
    "POST /api/v1/extractions/{extraction_id}/cancel-nlp": Override(setup=_set(
        "extraction_job.ExtractionJob", "extraction", nlp_status="processing")),
    "POST /api/v1/enhanced-labeling/{job_id}/cancel": Override(path={"job_id": "enhanced_running"}, setup=_row(
        "enhanced_labeling_job.EnhancedLabelingJob", "enhanced_running", ident="elj_crc_run",
        feature_id=lambda w: w["feature"], endpoint="http://127.0.0.1:9/v1", model="fixture-judge", status="running")),
    "DELETE /api/v1/probe-monitors/behaviours/{key}": Override(path={"key": "behaviour_unused"},
                                                             setup=_unused_behaviour),
}


# ── ENH-014 PW3b's newly covered routes (integration, train W-ENH014). PW3b's T0 did not run this harness, so its 43
# newly covered routes had no HTTP case, and four routers no module (`test_covered_union.py`). Each case below makes
# the row it acts on through the live API, as the operator would; the one route that calls an outside endpoint is
# stubbed so nothing leaves the host.


def _template_family(prefix: str, world_key: str, create_body: Optional[Callable[[Any], Any]] = None) -> None:
    """The preset routes of one family (`/api/v1/<prefix>`): a template made through the live POST first, then each
    route on it; the import takes the family's own export of it (the round trip the UI does)."""
    base = f"/api/v1/{prefix}"
    create = _call(f"POST {base}", keep={world_key: "id"}, once=world_key)
    if create_body is not None:
        OVERRIDES[f"POST {base}"] = Override(body=create_body)
    on_it = {"template_id": world_key}
    OVERRIDES[f"GET {base}"] = Override(setup=create)
    OVERRIDES[f"PATCH {base}/{{template_id}}"] = Override(path=on_it, setup=create)
    OVERRIDES[f"DELETE {base}/{{template_id}}"] = Override(path=on_it, setup=create)
    OVERRIDES[f"POST {base}/{{template_id}}/favorite"] = Override(path=on_it, setup=create)
    if prefix == "prompt-templates":
        OVERRIDES[f"POST {base}/{{template_id}}/duplicate"] = Override(path=on_it, setup=create)
    OVERRIDES[f"POST {base}/export"] = Override(body=lambda w: [w[world_key]], replace_body=True, setup=create)
    OVERRIDES[f"POST {base}/import"] = Override(
        body=lambda w: {**w[f"{world_key}_doc"], "overwrite_duplicates": True}, replace_body=True,
        setup=_chain(create, _call(f"POST {base}/export", body=lambda w: [w[world_key]],
                                   keep={f"{world_key}_doc": "*"})))


_template_family("extraction-templates", "crc_extraction_template")
_template_family("prompt-templates", "crc_prompt_template", create_body=lambda w: {"tags": ["crc"]})
_template_family("training-templates", "crc_training_template", create_body=lambda w: {"dataset_ids": [w["dataset"]]})

_LPT = "/api/v1/labeling-prompt-templates"
_lpt_create = _call(f"POST {_LPT}", keep={"crc_lpt": "id"}, once="crc_lpt")
OVERRIDES.update({
    f"PATCH {_LPT}/{{template_id}}": Override(path={"template_id": "crc_lpt"}, setup=_lpt_create),
    f"DELETE {_LPT}/{{template_id}}": Override(path={"template_id": "crc_lpt"}, setup=_lpt_create),
    f"POST {_LPT}/{{template_id}}/clone": Override(path={"template_id": "crc_lpt"}, setup=_lpt_create),
    f"POST {_LPT}/{{template_id}}/set-default": Override(path={"template_id": "crc_lpt"}, setup=_lpt_create),
    f"POST {_LPT}/import": Override(
        body=lambda w: {**w["crc_lpt_doc"], "overwrite_duplicates": True}, replace_body=True,
        setup=_chain(_lpt_create, _call(f"POST {_LPT}/export", body=lambda w: [w["crc_lpt"]],
                                        keep={"crc_lpt_doc": "*"}))),
})


async def _capture_in_memory(ctx: Context) -> None:
    """The capture store's reader for `refine-cluster-edge`: 50 events of feature 0 on layers 0 and 1 (a measured
    pair), 5 of feature 1 (below `s_min`, so excluded and named), one document."""
    import numpy as np

    from src.services import circuit_discovery_service as discovery

    class Reader:
        def __init__(self, layer: int) -> None:
            self.layer, self.feature_ids = layer, [0, 1]

        def feature_events(self, fid: Any) -> Any:
            n = {0: 50, 1: 5}.get(int(fid), 0)
            return np.array([(0, i, 1.0) for i in range(n)],
                            dtype=[("doc_id", "u4"), ("token_pos", "u2"), ("act", "f4")])

    ctx.monkeypatch.setattr(discovery, "open_capture", lambda db, cid: discovery.OpenedCapture(
        manifest={}, store_dir="/nope", doc_lengths={0: 200}, heldout=np.array([], dtype=np.uint32),
        discovery_docs=np.array([0], dtype=np.uint32), n_tokens_discovery=200, sae_by_layer={}))
    ctx.monkeypatch.setattr(discovery, "layer_files_exist", lambda d, layer: True)
    ctx.monkeypatch.setattr(discovery, "EventReader", lambda d, layer: Reader(layer))


async def _setting(ctx: Context) -> None:
    """A non-secret setting of its own (`PUT /settings`), named `world["crc_setting"]`."""
    made = await ctx.client.put("/api/v1/settings", json={"key": "crc_setting", "value": "1"})
    assert made.status_code == 200, made.text[:300]
    ctx.world.ids["crc_setting"] = "crc_setting"


async def _stub_judge_endpoint(ctx: Context) -> None:
    """`POST /labeling/models/openai` lists what an endpoint serves: answered here, so nothing leaves the host."""
    import types

    import httpx

    from src.api.v1.endpoints import labeling as labeling_route

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/models"), request.url
        return httpx.Response(200, json={"data": [{"id": "fixture-judge", "owned_by": "local"}]})

    real = httpx.AsyncClient
    fake = types.SimpleNamespace(HTTPStatusError=httpx.HTTPStatusError, RequestError=httpx.RequestError,
                                 AsyncClient=lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    ctx.monkeypatch.setattr(labeling_route, "httpx", fake)


OVERRIDES.update({
    "DELETE /api/v1/settings/{key}": Override(path={"key": "crc_setting"}, setup=_setting),
    "POST /api/v1/labeling/models/openai": Override(body=lambda w: {"endpoint_url": "http://127.0.0.1:9/v1"},
                                                    replace_body=True, setup=_stub_judge_endpoint),
    # A profile's own export is the definition the import takes (the UI's round trip).
    "POST /api/v1/cluster-profiles/import": Override(
        body=lambda w: {"payload": w["crc_profile_doc"]}, replace_body=True,
        setup=_call("GET /api/v1/cluster-profiles/{profile_id}/export", path={"profile_id": "profile"},
                    keep={"crc_profile_doc": "*"})),
    "POST /api/v1/datasets/{dataset_id}/tokenizations/{tokenization_id}/cancel": Override(setup=_set(
        "dataset_tokenization.DatasetTokenization", "tokenization",
        status=_status("dataset_tokenization.TokenizationStatus", "PROCESSING"))),
    # The world holds no capture store, so the store's reader is the in-memory one `test_cluster_edge_refinement.py`
    # drives the real statistics with; the route and the service run as served.
    "POST /api/v1/circuit-discovery/refine-cluster-edge": Override(body=lambda w: {
        "capture_run_id": w["capture"], "up_cluster_profile_id": w["crc_profile_pair"], "up_layer": 0,
        "down_cluster_profile_id": w["crc_profile_pair"], "down_layer": 1, "s_min": 20, "null_shuffles": 50},
        replace_body=True, setup=_chain(_capture_in_memory, _row(
            "cluster_profile.ClusterProfile", "crc_profile_pair", name="crc profile pair", sae_id=lambda w: w["sae"],
            model_id=lambda w: w["model"], schema_version="1",
            members=[{"feature_idx": 0, "strength": 1.0}, {"feature_idx": 1, "strength": 1.0}]))),
})


#: debt 7 (operator, 2026-12-19): each key's SECOND worlds, {key: {world name: Override}}. The key's own case runs on
#: `OVERRIDES`; each named world is one more operator case (`Case.world`), set up by its `Override.setup` as the app
#: writes those rows (a route, a task's own write, a fixture the route tests share), never a stub answer. Filled by
#: the modules of `tests/support/covered_route_worlds/` (imported at the end of this file).
WORLDS: dict[str, dict[str, Override]] = {}


@functools.lru_cache(maxsize=1)
def _contract() -> dict[str, Any]:
    from src.api.answers_contract import DEFAULT_PATH

    return json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))


def covered_keys() -> frozenset[str]:
    found = _contract()
    return frozenset(found["responses"]) | frozenset(found["excluded"])


@functools.lru_cache(maxsize=1)
def endpoint_files() -> dict[str, str]:
    """contract key → the file defining its endpoint, relative to `src/` (`api/v1/endpoints/circuits.py`, `main.py`)."""
    from src.api.answers_contract import operations
    from src.main import app

    out = {}
    for method, path, route in operations(app):
        source = inspect.getsourcefile(inspect.unwrap(route.endpoint)) or ""
        out[f"{method} {path}"] = source.split("/src/", 1)[-1]
    return out


def covered_for_router(router: str) -> list[str]:
    """The covered keys whose endpoint is defined in `router` (a basename: `circuits.py`, or `main.py`)."""
    files = endpoint_files()
    return sorted(k for k in covered_keys() if Path(files[k]).name == router)


def routers() -> dict[str, list[str]]:
    """router basename → its covered keys (every covered key appears under exactly one)."""
    files = endpoint_files()
    out: dict[str, list[str]] = {}
    for key in sorted(covered_keys()):
        out.setdefault(Path(files[key]).name, []).append(key)
    return out


def gated_keys() -> frozenset[str]:
    """`POST <template>` of every gated route (the design table, less its deferred rows)."""
    from tests.support.gate_fixtures import DEFERRED, DESIGN

    return frozenset(f"POST {path}" for row, (path, _action) in DESIGN.items() if row not in DEFERRED)


@functools.lru_cache(maxsize=1)
def _routes() -> dict[str, Any]:
    from src.api.answers_contract import operations
    from src.main import app

    return {f"{method} {path}": route for method, path, route in operations(app)}


def own_status(key: str) -> int:
    """The route's own success status: its decorator's `status_code` (FastAPI answers 200 when it sets none)."""
    return _routes()[key].status_code or 200


def override_for(case: Case) -> Optional[Override]:
    """The case's override: its second world's (`WORLDS`), or the key's own (`OVERRIDES`)."""
    if case.world:
        return WORLDS[case.key][case.world]
    return OVERRIDES.get(case.key)


def cases_for(key: str) -> list[Case]:
    override = OVERRIDES.get(key, Override())
    own = override.expect or own_status(key)
    if key in gated_keys():
        out = [Case(key, "agent", 202), Case(key, "operator", own)]
    else:
        out = [Case(key, "operator", own)]
    # debt 7 (operator, 2026-12-19): a route may have more than one world. Each further world is an operator case of
    # its own: a real valid world (rows written as the app writes them), answering the route's own status, whose
    # answer fills lists the first world leaves empty by what the route does in it.
    for name, world in sorted(WORLDS.get(key, {}).items()):
        out.append(Case(key, "operator", world.expect or own_status(key), world=name))
    return out


def cases(keys: list[str]) -> list[Case]:
    return [case for key in keys for case in cases_for(key)]


def request_for(app: Any, case: Case, world: Any) -> dict[str, Any]:
    """`{"method", "path", "query", "body", "headers"}` for one case, naming world rows."""
    from tests.support import backstop_world

    method, template = case.key.split(" ", 1)
    override = override_for(case) or Override()
    family = next((paths for prefix, paths in FAMILY_PATHS.items() if template.startswith(prefix)), {})
    saved = backstop_world.PATH_OVERRIDES.get(template)
    paths = {**family, **(saved or {}), **override.path}  # the case's own, then the world's per-route, then the family
    if paths:
        backstop_world.PATH_OVERRIDES[template] = paths
    try:
        built = backstop_world.world_request(app, method, template, world)
    finally:
        if paths:
            if saved is None:
                backstop_world.PATH_OVERRIDES.pop(template, None)
            else:
                backstop_world.PATH_OVERRIDES[template] = saved
    body = _name_rows(built["body"], world)
    if override.body is not None:
        patch = override.body(world)
        body = patch if override.replace_body or not isinstance(patch, dict) or not isinstance(body, dict) else (
            backstop_world._merge(body, patch))  # noqa: SLF001
    query = _name_rows(dict(built["query"]), world)
    if override.query is not None:
        query.update(override.query(world))
    headers = dict(AGENT_HEADERS) if case.caller == "agent" else {}
    return {"method": method, "path": built["path"], "query": query, "body": body, "headers": headers}


#: What the patched judge answers: a score a 0/1 judge prompt parses.
JUDGE_VERDICT = "1"


class _Handle:
    """What a queued task hands back (`AsyncResult`'s fields a route reads)."""

    def __init__(self, label: str, n: int) -> None:
        self.id = self.task_id = f"task-{label.split(':')[-1].rsplit('.', 1)[-1]}-{n}"
        self.status = self.state = "PENDING"

    def __str__(self) -> str:
        return self.id


def patch_dispatch(monkeypatch) -> Any:
    """Every primitive of `tests/support/backstop.py` (the GPU starts at `route_walk`'s `GPU_PRIMITIVES` and
    `ENQUEUE_METHODS`, the outside paid calls, the transports, `subprocess`, `os.kill`) installed, then the queueing
    ones made to ANSWER as a running worker would: the task is recorded in `reached` and a task handle returned, so a
    route that queues work answers its own status and nothing runs. The network stays blocked."""
    from celery import Celery
    from celery.app.task import Task
    from fastapi import BackgroundTasks

    from tests.support import backstop
    from tests.support.route_walk import ENQUEUE_METHODS, GPU_PRIMITIVES

    backstop.blocked_network(monkeypatch)
    rec = backstop.install_primitives(monkeypatch)

    def handle(label: str) -> _Handle:
        rec.reached.append(label)
        return _Handle(label, len(rec.reached))

    def task_answer(kind: str) -> Callable[..., Any]:
        def _answer(self: Any, *args: Any, **kwargs: Any) -> Any:
            return handle(f"{kind}:{getattr(self, 'name', '?')}")
        return _answer

    for method in ENQUEUE_METHODS:
        monkeypatch.setattr(Task, method, task_answer(f"Task.{method}"))
    monkeypatch.setattr(Celery, "send_task", lambda self, name, *a, **k: handle(f"Celery.send_task:{name}"))
    monkeypatch.setattr(BackgroundTasks, "add_task", lambda self, func, *a, **k: rec.reached.append(
        f"BackgroundTasks.add_task:{getattr(func, '__name__', func)}"))

    def dispatch_gpu_task(task: Any, *args: Any, **kwargs: Any) -> Any:
        return handle(f"dispatch_gpu_task:{getattr(task, 'name', '?')}")

    def gpu_delay(task: Any, *args: Any, **kwargs: Any) -> Any:
        return lambda *a, **k: handle(f"gpu_delay:{getattr(task, 'name', '?')}")

    async def ensure_steering_worker(card: Any, single_worker_ensure: Any) -> tuple:
        rec.reached.append(f"ensure_steering_worker:{card}")
        return True, 4242  # a worker is up (pid 4242); the task it is sent is queued through `apply_async`

    def ensure_model_loaded(endpoint_url: str, model_name: str) -> None:
        rec.reached.append(f"ensure_model_loaded:{model_name}")

    for name, fn in (("dispatch_gpu_task", dispatch_gpu_task), ("gpu_delay", gpu_delay),
                     ("ensure_steering_worker", ensure_steering_worker), ("ensure_model_loaded", ensure_model_loaded)):
        assert name in GPU_PRIMITIVES
        backstop._replace_everywhere(monkeypatch, backstop.GPU_FUNCTIONS[name], name, fn)  # noqa: SLF001
    # The outside paid calls answer as a local judge would: a client handle, and one verdict per call.
    def client_for(endpoint: str, api_key: Any = None, http_client: Any = None) -> Any:
        rec.reached.append(f"_client_for:{endpoint}")
        return object()

    def ask_judge(client: Any, model: str, spec: Any, messages: Any) -> str:
        rec.reached.append(f"ask_judge:{model}")
        return JUDGE_VERDICT

    for name, fn in (("_client_for", client_for), ("ask_judge", ask_judge)):
        backstop._replace_everywhere(monkeypatch, backstop.OUTSIDE_FUNCTIONS[name], name, fn)  # noqa: SLF001
    # `logit_lens_lease` stays a raising primitive: the logit lens runs the model in the request, so its covered case
    # is a refusal or a cached answer, never a model load (see OVERRIDES).
    return rec


async def run(client: Any, app: Any, case: Case, world: Any) -> Any:
    """Send one case through `client` (an ASGI client on the live app) and return the response."""
    req = request_for(app, case, world)
    kwargs: dict[str, Any] = {"params": req["query"], "headers": req["headers"]}
    if req["body"] is not None:
        kwargs["json"] = req["body"]
    return await client.request(req["method"], req["path"], **kwargs)


@dataclass
class Result:
    """One case's outcome: the status it got (or "SETUP" / "EXC" when its setup or the call raised), the start of the
    body, the answer middleware's failures recorded during the call, and the dispatch it reached."""
    case: Case
    got: Any
    text: str
    contract: list[str]
    reached: list[str]
    seconds: float
    body: bytes = b""     # the whole answer, for a check that does not go through the middleware (`assert_case`)
    media: Optional[str] = None
    checked: int = 0      # how many answers of the case's key the middleware checked during the call

    @property
    def ok(self) -> bool:
        return self.got == self.case.expect and not self.contract

    def describe(self) -> str:
        why = f"; off contract: {self.contract[0][:300]}" if self.contract else ""
        return f"{self.case.id}: expected {self.case.expect}, got {self.got}{why} :: {self.text[:300]}"


def is_read(case: Case) -> bool:
    """A case that may share a world with the router's other reads: a GET, and not one whose setup writes rows a
    later read would see (none do yet; `Override.setup` on a GET must leave the world as other reads expect it)."""
    return case.key.startswith("GET ") and not case.world  # a second world's setup writes rows: its own world


def batches(keys: list[str]) -> list[list[Case]]:
    """`keys`' cases grouped for `run_cases`: every read of the list on one world (in key order), then each other
    case on its own world (a write changes rows the next case reads)."""
    all_cases = cases(keys)
    reads = [c for c in all_cases if is_read(c)]
    return ([reads] if reads else []) + [[c] for c in all_cases if not is_read(c)]


async def run_cases(cases_: list[Case], session: Any, monkeypatch: Any, data_dir: Path) -> list[Result]:
    """Run `cases_` in order on ONE world (`backstop_world.build_world` plus `extend_world`, the dispatch patched, the
    deployment's environment entered): each family's setup once, each key's own setup before its call. Returns one
    `Result` per case; an exception in a setup or a call is the case's result, never the batch's end. The answer
    middleware's failures during a call are moved into its `Result` (the autouse check sees none of them)."""
    import time
    import traceback

    import httpx

    from src.core.config import settings
    from src.main import app
    from tests.support import backstop, backstop_world
    from tests.support.answer_middleware import CHECKED, FAILURES

    monkeypatch.setattr(settings, "data_dir", data_dir)
    # A fresh process's legacy-names registry (ENH-014 train review): `GET /api/health` answers the process-wide
    # registry, so a test earlier in the same xdist worker that read a retired name
    # left `retired_but_set` filled and the empty-list ratchet red, by file order alone. Restored after the cases.
    from src.core import legacy_names

    monkeypatch.setattr(legacy_names, "_R", legacy_names._Registry())  # noqa: SLF001
    # A fresh tokenizer cache too (CI shard 2, 2026-12-20): `jlens_model_registry._TOKENIZER_CACHE` is process-wide and
    # keyed by repo id, and every world's model has the same repo id, so a tokenizer an earlier test in the same xdist
    # worker cached for it answered instead of this world's own (the multi-piece watchlist world lost its caveats in
    # CI only). Each case's world now reads its own tokenizer from its own snapshot.
    from src.services import jlens_model_registry

    monkeypatch.setattr(jlens_model_registry, "_TOKENIZER_CACHE", {})
    world = await backstop_world.build_world(session, data_dir, app)
    await extend_world(session, world)
    rec = patch_dispatch(monkeypatch)
    results: list[Result] = []
    families: set = set()
    with environment(monkeypatch, data_dir, world):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            for case in cases_:
                start, before, reached = time.monotonic(), len(FAILURES), len(rec.reached)
                try:
                    await prepare(Context(case, world, client, session, monkeypatch, data_dir), families)
                except Exception as exc:  # noqa: BLE001 - the case's result
                    results.append(Result(case, "SETUP", "".join(traceback.format_exception(exc))[-1500:],
                                          [f"setup: {f}" for f in FAILURES[before:]], [], time.monotonic() - start))
                    del FAILURES[before:]
                    continue
                setup_failures = [f"setup: {f}" for f in FAILURES[before:]]  # a setup's own call off its contract
                del FAILURES[before:]
                reached, checked = len(rec.reached), CHECKED.get(case.key, 0)
                try:
                    req = request_for(app, case, world)
                    response = await backstop.call(app, req["method"], req["path"], query=req["query"],
                                                   body=req["body"], headers=req["headers"])
                    results.append(Result(case, response.status_code, response.text[:1500],
                                          setup_failures + [str(f) for f in FAILURES[before:]], rec.reached[reached:],
                                          time.monotonic() - start, response.content,
                                          (response.headers.get("content-type") or "").split(";")[0] or None,
                                          CHECKED.get(case.key, 0) - checked))
                except Exception as exc:  # noqa: BLE001 - the case's result
                    results.append(Result(case, "EXC", "".join(traceback.format_exception(exc))[-1500:], [], [],
                                          time.monotonic() - start))
                finally:
                    del FAILURES[before:]
    return results


# ── the per-router modules (046 FTASKS 9.2, 9.3; FR-046.17 as amended by WT8) ──────────────────────────────────────


@functools.lru_cache(maxsize=1)
def walker_covered_keys() -> frozenset[str]:
    """The covered set derived WITHOUT the committed contract: the routes the live registry's tools call (the one
    route walker) plus the sibling apps' routes (`answers_contract.covered_keys`). The per-router and union tests
    compare their cases with this, so a contract file that lost a section cannot shrink both sides at once (046-2
    review round 1, finding 5)."""
    from src.api.answers_contract import covered_keys as walked, live_tool_names
    from src.main import app

    return frozenset(walked(live_tool_names(), app))


def registry_subset(router: str) -> frozenset[str]:
    """The covered keys whose endpoint's MODULE is `router` (a basename), read from the live app's registry by the
    endpoint's `__module__`: a second derivation, independent of `covered_for_router`'s source-file map and of the
    contract file, that a per-router module's cases must equal."""
    from src.api.answers_contract import operations
    from src.main import app

    covered = walker_covered_keys()
    return frozenset(f"{method} {path}" for method, path, route in operations(app)
                     if f"{method} {path}" in covered
                     and inspect.unwrap(route.endpoint).__module__.rsplit(".", 1)[-1] + ".py" == router)


def assert_router_set(router: str, cases_: list[Case]) -> None:
    """A per-router module's cases EQUAL its router's covered subset (FR-046.17 AC2, NC1): each key once as the
    operator, and a gated key also as an agent outside `MCP_POD_AGENTS` (expecting the gate's 202)."""
    keys = {c.key for c in cases_}
    want = registry_subset(router)
    assert keys == want, (f"{router}: cases for keys outside its covered subset {sorted(keys - want)}; "
                          f"covered keys with no case {sorted(want - keys)}")
    gated = gated_keys()
    for key in sorted(keys):
        assert all(c.caller == "operator" for c in cases_ if c.key == key and c.world), key  # a world is the operator's
        callers = sorted((c.caller, c.expect) for c in cases_ if c.key == key and not c.world)
        if key in gated:
            assert [c for c, _ in callers] == ["agent", "operator"] and dict(callers)["agent"] == 202, (key, callers)
        else:
            assert [c for c, _ in callers] == ["operator"], (key, callers)


#: (046-2 review round 1, finding 8) The empty lists each covered operator case's answer carries, by key: a list the
#: world leaves empty is a typed item model no served instance was compared with. The ratchet is exact per case: an
#: empty list not recorded here is red (a world change emptied it), and a recorded one now filled is red too (remove
#: it). It may only shrink: seed the world's rows to fill one.
EMPTY_LISTS_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "covered_route_empty_lists.json"
#: debt 7: the paths NO world of a key fills (each key's cases' recorded lists intersected), each with the reason the
#: route can never fill it in a valid world. `test_empty_list_ratchet.py` holds it equal to the intersection.
UNFILLED_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "covered_route_unfilled.json"
OBSERVED_EMPTY: dict[str, list[str]] = {}


def empty_lists(value: Any, path: str = "") -> list[str]:
    """The JSON paths (`a.b[].c`) of every list in `value` that no served instance fills.

    Inside a list of items, a path is empty only when it is empty in EVERY item (debt 7, 2026-12-19): one item that
    serves it filled is a served instance of its item model, compared with the contract, which is what the ratchet
    asks for (finding 8). A first watchlist version with no warnings beside a calibrated one that has them is
    covered; a path no item fills is still recorded."""
    if isinstance(value, list):
        if not value:
            return [path or "."]
        empty = {p for item in value for p in empty_lists(item, path + "[]")}
        filled = {p for item in value for p in _filled_lists(item, path + "[]")}
        return sorted(empty - filled)
    if isinstance(value, dict):
        return sorted({p for k, v in value.items() for p in empty_lists(v, f"{path}.{k}" if path else k)})
    return []


def _filled_lists(value: Any, path: str = "") -> set[str]:
    """The JSON paths of every non-empty list in `value` (the complement `empty_lists` subtracts)."""
    if isinstance(value, list):
        out = {path or "."} if value else set()
        return out | {p for item in value for p in _filled_lists(item, path + "[]")}
    if isinstance(value, dict):
        return {p for k, v in value.items() for p in _filled_lists(v, f"{path}.{k}" if path else k)}
    return set()


@functools.lru_cache(maxsize=1)
def _recorded_empty() -> dict[str, list[str]]:
    return json.loads(EMPTY_LISTS_PATH.read_text(encoding="utf-8")) if EMPTY_LISTS_PATH.exists() else {}


async def assert_case(case: Case, session: Any, monkeypatch: Any, data_dir: Path) -> Result:
    """One case on its own world: it answers its expected status, the answer middleware checked that answer and found
    it on the contract, and the same body, checked again here against the committed contract without the middleware,
    is on it too. An agent's call to a gated route queues nothing (the approval is filed instead)."""
    from tests.support.answer_middleware import contract

    [result] = await run_cases([case], session, monkeypatch, data_dir)
    assert result.ok, result.describe()
    assert result.checked >= 1, f"{case.id}: the answer middleware checked no answer of this route"
    found = contract()
    if case.key in found.contract["responses"] and result.body:
        again = found.check_json(case.key, result.got, json.loads(result.body))
        assert not again, f"{case.id}: off contract (checked again): {again[0]}"
    else:
        again = found.check_other(case.key, result.got, result.media, len(result.body))
        assert not again, f"{case.id}: off contract (checked again): {again[0]}"
    if case.caller == "agent":
        assert not result.reached, f"{case.id}: an agent's call queued {result.reached}"
    elif case.key in found.contract["responses"] and result.body:
        observed = empty_lists(json.loads(result.body))
        OBSERVED_EMPTY[case.ratchet_key] = observed
        import os

        if os.environ.get("CRC_DUMP_EMPTY"):  # a directory: each case's observed lists, to rewrite the fixture by hand
            dump = Path(os.environ["CRC_DUMP_EMPTY"]) / (__import__("hashlib").sha1(case.id.encode()).hexdigest() + ".json")
            dump.write_text(json.dumps({case.ratchet_key: observed}), encoding="utf-8")
        recorded = _recorded_empty().get(case.ratchet_key, [])
        assert observed == recorded, (f"{case.id}: the answer's empty lists moved (finding 8 ratchet, "
                                      f"{EMPTY_LISTS_PATH.name}): newly empty {sorted(set(observed) - set(recorded))}, "
                                      f"now filled (remove them) {sorted(set(recorded) - set(observed))}")
    return result


# ── ENH-014 PW3a's WSP slice (FR-3a.19, FR-3a.20; train W-ENH014c, 047a-wsp TD-7): the five experiment routes ──────
# `manage_wsp_experiment` and `import_wsp_candidate(experiment_id=…)` call them, so each is covered and typed; these
# cases check the served bytes. Rows are written as the WSP route tests write them (`wsp_world.seed_probe`,
# `wsp_forge.ready_bundle`); miForge is `wsp_forge.FakeForge`, in miForge's own wire shapes.

FAMILY_PATHS["/api/v1/wsp/experiments/"] = {"experiment_id": "wsp_experiment"}


def _experiment_world(status: str, **fields: Any) -> Callable[[Context], Any]:
    """A probe, a ready bundle and ONE experiment in `status`; `world["wsp_experiment"]` is its id and
    `world["wsp_experiment_probe"]` its probe. A `verdicted` one carries a verdict (so FR-13's use lines, its reruns
    and its jobs are filled), miForge's executed approval, and its evaluation's task-queue row."""
    async def setup(ctx: Context) -> None:
        from starlette.concurrency import run_in_threadpool

        def build() -> tuple[str, str]:
            import uuid

            from src.core.database import SyncSessionLocal
            from src.models.task_queue import TaskQueue
            from src.models.wsp import WspExperiment
            from tests.support.wsp_forge import ready_bundle, verdict_doc
            from tests.support.wsp_world import seed_probe

            with SyncSessionLocal() as db:
                world = seed_probe(db)
                bundle = ready_bundle(db, world)
                row = WspExperiment(**{
                    "probe_id": world.probe_id, "bundle_id": bundle.id, "kind": "repair", "status": status,
                    "origin": "miworkbench",
                    "start_body": {"task": "cut false alarms", "endpoint_id": "ep_local", "primary_sets": ["eval-a"],
                                   "sensitivity": "unknown"}, **fields})
                if status == "verdicted":
                    task_id = f"celery-{uuid.uuid4().hex[:8]}"
                    db.add(TaskQueue(id=f"tq_{uuid.uuid4().hex}", task_id=task_id, task_type="wsp_experiment_evaluation",
                                     entity_id=world.probe_id, entity_type="probe_monitor", status="completed",
                                     progress=100.0))
                    row.miforge_run_id, row.verdict_id = "wsr_9", "wsv_mine"
                    verdict = verdict_doc("wsv_mine")  # its two lists filled, so the reads compare them (ratchet)
                    verdict["reasons"] = ["the candidate's interval is above the parent's on every primary set"]
                    verdict["completeness"] = {"ok": False, "missing": ["eval-b"]}
                    row.verdict, row.reruns = verdict, ["wsr_10"]
                    row.run = {"candidate_id": "wspc_000000000009", "status": "completed", "endpoint_id": "ep_local"}
                    row.approval = {"approval_id": "ap_1", "status": "executed", "action": "wsp_session",
                                    "expires_at": "2026-11-29T00:00:00+00:00", "request_digest": "sha256:" + "e" * 64,
                                    "decide_in": "miforge"}
                    row.evaluation_task_id = task_id
                db.add(row)
                db.commit()
                return row.id, world.probe_id

        ctx.world.ids["wsp_experiment"], ctx.world.ids["wsp_experiment_probe"] = await run_in_threadpool(build)
    return setup


async def _start_world(ctx: Context) -> None:
    """A probe with one ready bundle, and miForge answering (the bundle import done at its first read, the start
    gated by miForge's own approval): `world["wsp_start"]` is the start's body."""
    from starlette.concurrency import run_in_threadpool

    from tests.support.wsp_forge import FakeForge

    forge = FakeForge().install(ctx.monkeypatch)
    forge.import_reads_until_imported = 0

    def build() -> dict:
        from src.core.database import SyncSessionLocal
        from tests.support.wsp_forge import ready_bundle
        from tests.support.wsp_world import seed_probe

        with SyncSessionLocal() as db:
            world = seed_probe(db)
            bundle = ready_bundle(db, world)
            return {"probe_id": world.probe_id, "bundle_id": bundle.id, "kind": "repair", "task": "cut false alarms",
                    # 044 A2: miForge refuses a start without an objective, so the route requires one.
                    "objective": "fewer false alarms at the same recall",
                    "endpoint_id": "ep_local", "primary_sets": ["eval-a"]}

    ctx.world.ids["wsp_start"] = await run_in_threadpool(build)


async def _forge_answering(ctx: Context) -> None:
    from tests.support.wsp_forge import FakeForge

    FakeForge().install(ctx.monkeypatch)


async def _rescorable_world(ctx: Context) -> None:
    """A `verdicted` experiment whose verdict the scorer ANSWERED (`scorer.call_id`, so it is rescorable), and miForge
    answering with one stored re-score of its candidate (so the re-score list is filled)."""
    from starlette.concurrency import run_in_threadpool

    from tests.support.wsp_forge import FakeForge, verdict_doc

    forge = FakeForge().install(ctx.monkeypatch)
    await _experiment_world("verdicted")(ctx)

    def answer() -> str:
        from src.core.database import SyncSessionLocal
        from src.models.wsp import WspExperiment

        with SyncSessionLocal() as db:
            row = db.get(WspExperiment, ctx.world.ids["wsp_experiment"])
            row.verdict = {**row.verdict, "scorer": {"call_id": "call_1"}}
            db.commit()
            return row.run["candidate_id"]

    candidate_id = await run_in_threadpool(answer)
    rescore = verdict_doc("wsv_rescore_1")   # its lists filled, so the read compares them (ratchet)
    rescore["reasons"] = ["the candidate's interval is above the parent's on every primary set"]
    rescore["completeness"] = {"ok": False, "missing": ["eval-b"]}
    rescore["rescore"] = {"of_request_sha256": "d" * 64, "settings": {"min_gain_pp": 1.0}}
    forge.rescores[candidate_id] = [rescore]


async def _experiment_import_world(ctx: Context) -> None:
    """A `verdicted` experiment whose verdict's documents are a REAL candidate's (`_wsp_candidate`: a tiny probe run,
    its captures, a built bundle, a one-entry patch, the scorer's record), served by a fake miForge exactly as miForge
    stores them: the snapshot is RFC 8785 over the run document without `run_sha256` and `program_reruns`, its stated
    digest the document's `run_sha256`. The agent's case needs only a path (the gate files before the handler)."""
    if ctx.case.caller == "agent":
        ctx.world.ids["wsp_experiment"] = "wsx_000000000000"
        return
    import base64
    import json as _json

    import rfc8785
    from starlette.concurrency import run_in_threadpool

    from tests.support.wsp_forge import FakeForge

    await _once("wsp_candidate", _wsp_candidate)(ctx)
    body = ctx.world["wsp_candidate"]
    document, manifest = body["run_document"], body["patch_manifest"]
    forge = FakeForge().install(ctx.monkeypatch)
    verdict_id = document["verdict"]["verdict_id"]
    forge.snapshots[verdict_id] = bytes(rfc8785.dumps(
        {k: v for k, v in document.items() if k not in ("run_sha256", "program_reruns")}))
    forge.patch_json = _json.dumps(manifest).encode()
    forge.edit_npz = base64.b64decode(body["edit_npz_b64"])

    def build() -> str:
        from src.core.database import SyncSessionLocal
        from src.models.wsp import WspBundle, WspExperiment

        with SyncSessionLocal() as db:
            bundle = db.get(WspBundle, document["request"]["bundle"]["bundle_id"])
            row = WspExperiment(probe_id=bundle.probe_id, bundle_id=bundle.id, kind="repair", status="verdicted",
                                origin="miworkbench", miforge_run_id=document["run_id"], verdict_id=verdict_id,
                                verdict=document["verdict"], reruns=list(document.get("program_reruns") or []),
                                run={"candidate_id": document["candidate_id"], "status": "completed"})
            db.add(row)
            db.commit()
            return row.id

    ctx.world.ids["wsp_experiment"] = await run_in_threadpool(build)


OVERRIDES.update({
    # 057 FR-057.1: the λ advice route reads an L1 architecture (the sampler's placeholder is no architecture).
    "GET /api/v1/training/l1-advice": Override(
        query=lambda w: {"architecture": "standard_anthropic", "d_model": 64, "latent_dim": 512}),
    # 057 FR-057.39: the stamps route reads a known artifact kind (an id with no stamps answers every fix missing).
    "GET /api/v1/math-fixes/stamps": Override(query=lambda w: {"kind": "training", "artifact_id": "train_none"}),
})


OVERRIDES.update({
    # The reads share one world: a verdicted experiment, miForge not configured (a read answers its rows, P18).
    "GET /api/v1/wsp/experiments": Override(
        setup=_once("wsp_experiment", _experiment_world("verdicted")),
        query=lambda w: {"probe_id": w["wsp_experiment_probe"]}),
    # The compact list refuses 422 experiment_filter_required with no probe, run or candidate id: name the probe.
    "GET /api/v1/wsp/experiments/rows": Override(
        setup=_once("wsp_experiment", _experiment_world("verdicted")),
        query=lambda w: {"probe_id": w["wsp_experiment_probe"]}),
    "GET /api/v1/wsp/experiments/{experiment_id}": Override(setup=_once("wsp_experiment",
                                                                       _experiment_world("verdicted"))),
    "POST /api/v1/wsp/experiments": Override(setup=_start_world, body=lambda w: w["wsp_start"], replace_body=True),
    "POST /api/v1/wsp/experiments/{experiment_id}/evaluate": Override(setup=_chain(
        _forge_answering, _experiment_world("awaiting_evaluation", miforge_run_id="wsr_v", origin="miforge",
                                            run={"candidate_id": "wspc_000000000001"}, reruns=["wsr_w"]))),
    "POST /api/v1/wsp/experiments/{experiment_id}/import": Override(setup=_experiment_import_world,
                                                                     body=lambda w: {}, replace_body=True),    # The re-score consumer (2026-12-26): a verdicted experiment (a candidate, an answered verdict) and miForge
    # answering, so the re-score's arm is armed (an agent's call files) and the operator's queues one.
    "POST /api/v1/wsp/experiments/{experiment_id}/rescore": Override(
        setup=_rescorable_world, body=lambda w: {"min_gain_pp": 1.0}, replace_body=True),
    "GET /api/v1/wsp/experiments/{experiment_id}/rescores": Override(setup=_rescorable_world),
    "POST /api/v1/wsp/experiments/{experiment_id}/submissions": Override(
        setup=_chain(_forge_answering, _experiment_world("verdicted")),
        body=lambda w: {"program": "def edit(w):\n    return w\n"}, replace_body=True),
})


# debt 7: the second worlds register themselves into `WORLDS` (they use this module's helpers, so they load last).
from tests.support import covered_route_worlds as _covered_route_worlds  # noqa: E402,F401
