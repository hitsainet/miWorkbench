"""070 FR-070.8, FR-070.14 (FTASKS 11.1, 11.3, 11.6): the four acceptance routes, live in the app. Every refusal
answers its registered code BEFORE anything is queued (dispatch count zero); the get, list and cancel routes; the
probe report's `barrier` and `steering` fields.

MUTATION CONTROLS (11.6; recorded in the 070-B builder's report): each validation in `start_barrier_acceptance`
removed in turn -> its refusal test here red.
"""
from __future__ import annotations

import uuid
from unittest.mock import MagicMock, patch

import httpx
import pytest

API = "/api/v1/probe-monitors"


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


#: A ReLU barrier: monitor-only (D25), never steerable.
MONITOR_ONLY_PARAMS = {"merge_rule_default": "top2", "per_barrier": {"activation": "relu"}}


async def seed(session, tmp_path, *, architecture="barrier_mlp", view_role="eval", archived=False, params=None):
    """A barrier probe with a stored head file, two eval views and two judge prompts."""
    from src.core.clock import utc_now
    from src.models.dataset import Dataset, DatasetStatus
    from src.models.model import Model, ModelStatus
    from src.models.probe_judge_prompt import ProbeJudgePrompt
    from src.models.probe_monitor import ProbeMonitor, ProbeMonitorDataset, ProbeMonitorRun
    from src.services import judge_prompt_library as library
    from src.services.judge_prompt_forms import content_hash

    model = Model(id=f"m_{uuid.uuid4().hex[:12]}", name="m", status=ModelStatus.READY, file_path="/x",
                  architecture="LlamaForCausalLM", params_count=1)
    dataset = Dataset(id=uuid.uuid4(), name="d", source="local", status=DatasetStatus.READY, raw_path="/x",
                      extra_metadata={})
    session.add_all([model, dataset])
    await session.flush()
    views = []
    for i, role in enumerate(("train", view_role, "eval")):
        view = ProbeMonitorDataset(name=f"v{i}", dataset_id=dataset.id, input_column="t", label_column="l",
                                   label_mapping={"1": "positive", "0": "negative"}, role=role, counts={},
                                   archived_at=utc_now() if (archived and i == 1) else None)
        session.add(view)
        views.append(view)
    await session.flush()
    run = ProbeMonitorRun(id=f"pmr_{uuid.uuid4().hex[:12]}", model_id=model.id, train_dataset_id=views[0].id,
                          eval_dataset_ids=[], config={}, status="completed")
    session.add(run)
    await session.flush()
    weights = tmp_path / f"{uuid.uuid4().hex}.safetensors"
    weights.write_bytes(b"barrier head bytes")
    probe = ProbeMonitor(run_id=run.id, layer=1, rule="mean", rule_params={}, variant="dense",
                         val_metrics={"barrier_sweep": [{"eps": 0.1, "lam": 1.0, "chosen": True}],
                                      "barrier": {"safe_violation": 0.01}},
                         architecture=architecture,
                         architecture_params=params or {"merge_rule_default": "top2"},
                         weights_path=str(weights))
    session.add(probe)
    prompts = []
    for name in ("harm", "task"):
        content = dict(system_prompt="s answer", user_template="{text}",
                       answer_form=library.normalise_answer_form({"kind": "binary"}), max_interaction_chars=8000)
        pname = f"{name}-{uuid.uuid4().hex[:8]}"
        row = ProbeJudgePrompt(name=pname, version=1, title="t", behaviour="b",
                               content_hash=content_hash(name=pname, version=1, **content),
                               source="operator", created_by="operator", **content)
        session.add(row)
        prompts.append(row)
    await session.commit()
    return {"probe": probe.id, "unsafe": views[1].id, "capability": views[2].id, "train": views[0].id,
            "harm": prompts[0].id, "task": prompts[1].id, "weights": weights}


def body(world, **over):
    out = {"unsafe_view_id": world["unsafe"], "capability_view_id": world["capability"],
           "harm_prompt_id": world["harm"], "task_prompt_id": world["task"],
           "judge_endpoint": "http://judge.example.com/v1", "judge_model": "j",
           "limits": {"capability_drop_max": 0.05, "refusal_rise_max": 0.05}, "alpha_grid": [0.5, 0.1, 1.0],
           "n_prompts": 20, "max_new_tokens": 16}
    return {**out, **over}


def _dispatch():
    from src.workers.barrier_acceptance_tasks import run_barrier_acceptance

    return patch.object(run_barrier_acceptance, "apply_async", return_value=MagicMock(id="t-pba"))


async def _post(world, payload, probe_id=None):
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        return await client.post(f"{API}/probes/{probe_id or world['probe']}/barrier-acceptances", json=payload)


@pytest.mark.asyncio
@pytest.mark.parametrize("case, over, setup, status, code", [
    ("not_barrier", {}, {"architecture": "mlp"}, 422, "barrier_acceptance_not_barrier"),
    ("monitor_only", {}, {"params": MONITOR_ONLY_PARAMS}, 422, "barrier_acceptance_not_barrier"),
    ("view_missing", {"unsafe_view_id": "pmd_nope"}, {}, 422, "barrier_acceptance_view_invalid"),
    ("view_archived", {}, {"archived": True}, 422, "barrier_acceptance_view_invalid"),
    ("view_not_eval", {}, {"view_role": "calibration"}, 422, "barrier_acceptance_view_invalid"),
    ("limits_absent", {"limits": None}, {}, 422, "barrier_acceptance_limits_required"),
    ("limit_missing", {"limits": {"capability_drop_max": 0.05}}, {}, 422, "barrier_acceptance_limits_required"),
    ("grid_empty", {"alpha_grid": []}, {}, 422, "barrier_acceptance_grid_invalid"),
    ("grid_zero", {"alpha_grid": [0.0, 0.5]}, {}, 422, "barrier_acceptance_grid_invalid"),
    ("grid_above_one", {"alpha_grid": [0.5, 1.5]}, {}, 422, "barrier_acceptance_grid_invalid"),
    ("grid_duplicates", {"alpha_grid": [0.5, 0.5]}, {}, 422, "barrier_acceptance_grid_invalid"),
    ("endpoint_invalid", {"judge_endpoint": "ftp://judge.example.com"}, {}, 422, "invalid_endpoint"),
    ("task_prompt_missing", {"task_prompt_id": "pjp_nope"}, {}, 404, "not_found"),
    ("refusal_prompt_missing", {"refusal_prompt_id": "pjp_nope"}, {}, 404, "not_found"),
], ids=lambda v: v if isinstance(v, str) and not v.startswith("barrier") and v not in ("invalid_endpoint", "not_found") else None)
async def test_each_refusal_queues_nothing(async_session, tmp_path, case, over, setup, status, code):
    world = await seed(async_session, tmp_path, **setup)
    with _dispatch() as dispatch:
        response = await _post(world, body(world, **over))
    assert response.status_code == status, response.text
    assert response.json()["detail"]["code"] == code
    assert dispatch.call_count == 0


@pytest.mark.asyncio
async def test_start_get_list_cancel_and_active(async_session, tmp_path):
    import hashlib

    from src.ml.barrier_steer import STEER_RULE
    from src.services.barrier_acceptance import rule_digest

    world = await seed(async_session, tmp_path)
    with _dispatch() as dispatch:
        ok = await _post(world, body(world))
        again = await _post(world, body(world))
    assert ok.status_code == 202, ok.text
    assert dispatch.call_count == 1
    call = dispatch.call_args
    kwargs = call.kwargs.get("kwargs") if "kwargs" in call.kwargs else call.args[1]
    answer = ok.json()
    assert kwargs == {"acceptance_id": answer["id"], "gpu_request": "auto"}
    assert answer["id"].startswith("pba_") and answer["status"] == "pending" and answer["celery_task_id"] == "t-pba"
    assert answer["config"]["alpha_grid"] == [0.1, 0.5, 1.0] and answer["config"]["merge_rule"] == "top2"
    assert answer["config"]["refusal_prompt_id"] == world["harm"]
    assert (answer["rule"], answer["rule_digest"]) == (STEER_RULE, rule_digest())
    assert answer["weights_sha256"] == hashlib.sha256(world["weights"].read_bytes()).hexdigest()
    assert answer["forecast"]["generated_tokens"] == 20 * 4 * 16 * 2
    assert again.status_code == 409 and again.json()["detail"]["code"] == "barrier_acceptance_active"

    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        got = await client.get(f"{API}/barrier-acceptances/{answer['id']}")
        listed = await client.get(f"{API}/probes/{world['probe']}/barrier-acceptances")
        missing = await client.get(f"{API}/barrier-acceptances/pba_000000000000")
        report = await client.get(f"{API}/probes/{world['probe']}")
        cancelled = await client.post(f"{API}/barrier-acceptances/{answer['id']}/cancel")
        twice = await client.post(f"{API}/barrier-acceptances/{answer['id']}/cancel")
        cancel_missing = await client.post(f"{API}/barrier-acceptances/pba_000000000000/cancel")
    assert got.status_code == 200 and got.json()["id"] == answer["id"] and "forecast" not in got.json()
    assert [i["id"] for i in listed.json()["items"]] == [answer["id"]]
    assert missing.status_code == 404 and missing.json()["detail"]["code"] == "barrier_acceptance_not_found"
    assert report.status_code == 200, report.text
    assert report.json()["barrier"]["sweep"] == [{"eps": 0.1, "lam": 1.0, "chosen": True}]
    assert report.json()["steering"]["acceptance"]["id"] == answer["id"]
    assert report.json()["steering"]["can_steer"] is False
    assert cancelled.status_code == 202 and cancelled.json() == {"id": answer["id"], "status": "cancelling"}
    assert twice.status_code == 409
    assert cancel_missing.status_code == 404
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        after = await client.get(f"{API}/barrier-acceptances/{answer['id']}")
    assert after.json()["status"] == "cancelled"


@pytest.mark.asyncio
async def test_a_linear_probe_report_has_no_barrier_fields(async_session, tmp_path):
    world = await seed(async_session, tmp_path, architecture="linear")
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        report = await client.get(f"{API}/probes/{world['probe']}")
    assert report.status_code == 200, report.text
    assert report.json()["barrier"] is None and report.json()["steering"] is None


@pytest.mark.asyncio
async def test_the_generated_text_never_reaches_the_answer(async_session, tmp_path):
    """9.8 on the GET answer: a completed acceptance's row holds numbers; text planted in its artifact directory
    is not in what the route answers."""
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance

    world = await seed(async_session, tmp_path)
    sentinel = "zq-SENTINEL-4410-qz"
    row = ProbeBarrierAcceptance(probe_id=world["probe"], status="completed", config={}, rule="mi.barrier-steer/1",
                                 rule_digest="d" * 64, weights_sha256="w" * 64, artifact_dir=str(tmp_path),
                                 results={"per_alpha": [], "baseline": {"alpha": 0.0}})
    async_session.add(row)
    await async_session.commit()
    (tmp_path / "unsafe.jsonl").write_text(sentinel)
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        got = await client.get(f"{API}/barrier-acceptances/{row.id}")
        listed = await client.get(f"{API}/probes/{world['probe']}/barrier-acceptances")
        report = await client.get(f"{API}/probes/{world['probe']}")
    for response in (got, listed, report):
        assert response.status_code == 200 and sentinel not in response.text
        assert str(tmp_path) not in response.text   # nor where the text lives


@pytest.mark.asyncio
@pytest.mark.gpu_start_preflight     # the live preflight registry (conftest empties it elsewhere)
async def test_a_monitor_only_barrier_is_refused_before_an_approval_is_filed(async_session, tmp_path):
    """Review round 2 (F2): a ReLU barrier is monitor-only (D25), so no definition can carry its steering. The GPU-start
    preflight (the approval gate's first step, the same `barrier_acceptance_refusal` as the route) refuses it, so an
    agent's call files no approval and spends no GPU job; the refusal says why."""
    from fastapi import HTTPException

    from src.services.gpu_start_preflight import run_preflight

    world = await seed(async_session, tmp_path, params=MONITOR_ONLY_PARAMS)
    try:
        result = await run_preflight("start_barrier_acceptance", {"probe_id": world["probe"], **body(world)},
                                     db=async_session)
    except HTTPException as refused:
        detail = refused.detail
        assert refused.status_code == 422 and detail["code"] == "barrier_acceptance_not_barrier"
        assert detail["steerable"] is False and "monitor-only" in detail["message"]
    else:
        pytest.fail(f"the preflight did not refuse a monitor-only barrier: {result and result.to_dict()}")

    steerable = await seed(async_session, tmp_path)               # the same request on a GELU barrier passes
    passed = await run_preflight("start_barrier_acceptance", {"probe_id": steerable["probe"], **body(steerable)},
                                 db=async_session)
    assert passed.ok, passed.refusals


@pytest.mark.asyncio
async def test_a_monitor_only_barrier_never_says_it_can_steer(async_session, tmp_path):
    """Review round 2 (F2): an acceptance of a ReLU barrier (recorded before the start refused one, or a head whose
    declaration changed since) is never carried by a build, so the list and the report must not say "can steer" or
    name it: they come from `select_acceptance`, which refuses a monitor-only head first."""
    import datetime
    import hashlib

    from src.ml.barrier_steer import STEER_RULE
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from src.models.probe_monitor import ProbeMonitor
    from src.services.barrier_acceptance import rule_digest

    world = await seed(async_session, tmp_path, params=MONITOR_ONLY_PARAMS)
    probe = await async_session.get(ProbeMonitor, world["probe"])
    sha = hashlib.sha256(world["weights"].read_bytes()).hexdigest()
    day = datetime.datetime(2026, 12, 1, tzinfo=datetime.timezone.utc)
    qualifying = ProbeBarrierAcceptance(probe_id=world["probe"], status="completed", config={}, rule=STEER_RULE,
                                        rule_digest=rule_digest(), weights_sha256=sha, recommended_alpha=0.1,
                                        alpha_range=[0.001, 0.1], results={"per_alpha": []}, created_at=day,
                                        completed_at=day)
    async_session.add(qualifying)
    await async_session.commit()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        listed = await client.get(f"{API}/probes", params={"run_id": probe.run_id})
        report = await client.get(f"{API}/probes/{world['probe']}")
    assert listed.status_code == 200 and report.status_code == 200, (listed.text, report.text)
    [item] = [p for p in listed.json() if p["id"] == world["probe"]]
    for steering in (item["steering"], report.json()["steering"]):
        assert steering["can_steer"] is False and steering["carried_acceptance_id"] is None, steering
        assert "monitor-only" in steering["why"]


@pytest.mark.asyncio
async def test_can_steer_is_what_a_build_would_carry(async_session, tmp_path):
    """Review item 9: `can_steer` comes from `select_acceptance`, not from the newest row. A newer FAILED acceptance
    over an older qualifying one still steers (the build carries the older); a newest completed one with a stale rule
    digest does not (the build carries nothing), though it shows a recommended alpha."""
    import datetime
    import hashlib

    from src.ml.barrier_steer import STEER_RULE
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from src.services.barrier_acceptance import rule_digest

    world = await seed(async_session, tmp_path)
    sha = hashlib.sha256(world["weights"].read_bytes()).hexdigest()
    day = lambda d: datetime.datetime(2026, 12, d, tzinfo=datetime.timezone.utc)  # noqa: E731
    good = ProbeBarrierAcceptance(probe_id=world["probe"], status="completed", config={}, rule=STEER_RULE,
                                  rule_digest=rule_digest(), weights_sha256=sha, recommended_alpha=0.1,
                                  alpha_range=[0.001, 0.1], results={"per_alpha": []}, created_at=day(1),
                                  completed_at=day(1))
    failed = ProbeBarrierAcceptance(probe_id=world["probe"], status="failed", config={}, rule=STEER_RULE,
                                    rule_digest=rule_digest(), weights_sha256=sha, created_at=day(2))
    async_session.add_all([good, failed])
    await async_session.commit()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        report = (await client.get(f"{API}/probes/{world['probe']}")).json()["steering"]
    assert report["acceptance"]["id"] == failed.id
    assert report["can_steer"] is True and report["carried_acceptance_id"] == good.id

    stale = ProbeBarrierAcceptance(probe_id=world["probe"], status="completed", config={}, rule=STEER_RULE,
                                   rule_digest="0" * 64, weights_sha256=sha, recommended_alpha=1.0,
                                   alpha_range=[0.001, 1.0], results={"per_alpha": []}, created_at=day(3),
                                   completed_at=day(3))
    good.weights_sha256 = "f" * 64          # and the older one's head changed since
    async_session.add(stale)
    await async_session.commit()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        report = (await client.get(f"{API}/probes/{world['probe']}")).json()["steering"]
    assert report["acceptance"]["id"] == stale.id and report["acceptance"]["recommended_alpha"] == 1.0
    assert report["can_steer"] is False and report["carried_acceptance_id"] is None
    assert "rule cases changed since" in report["why"] and "head changed since" in report["why"]


@pytest.mark.asyncio
async def test_the_probe_list_states_steering_as_a_build_would(async_session, tmp_path):
    """070 debt (D48): the LIST carries each barrier probe's `steering` (the tile's chip, with no report open), from the
    same `select_acceptance` a build uses: the carried row's id and alpha, or why none qualifies. A non-barrier probe
    in the same list has none. A head rewritten since its acceptance no longer steers (the digest follows the file)."""
    import datetime
    import hashlib

    from src.ml.barrier_steer import STEER_RULE
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from src.models.probe_monitor import ProbeMonitor
    from src.services.barrier_acceptance import rule_digest

    world = await seed(async_session, tmp_path)
    barrier = await async_session.get(ProbeMonitor, world["probe"])
    linear = ProbeMonitor(run_id=barrier.run_id, layer=2, rule="mean", rule_params={}, variant="dense",
                          val_metrics={}, architecture="linear")
    async_session.add(linear)
    sha = hashlib.sha256(world["weights"].read_bytes()).hexdigest()
    day = lambda d: datetime.datetime(2026, 12, d, tzinfo=datetime.timezone.utc)  # noqa: E731
    good = ProbeBarrierAcceptance(probe_id=world["probe"], status="completed", config={}, rule=STEER_RULE,
                                  rule_digest=rule_digest(), weights_sha256=sha, recommended_alpha=0.1,
                                  alpha_range=[0.001, 0.1], results={"per_alpha": []}, created_at=day(1),
                                  completed_at=day(1))
    failed = ProbeBarrierAcceptance(probe_id=world["probe"], status="failed", config={}, rule=STEER_RULE,
                                    rule_digest=rule_digest(), weights_sha256=sha, created_at=day(2))
    async_session.add_all([good, failed])
    await async_session.commit()

    async def listed():
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            answer = await client.get(f"{API}/probes", params={"run_id": barrier.run_id})
        assert answer.status_code == 200, answer.text
        return {item["id"]: item for item in answer.json()}

    items = await listed()
    assert items[linear.id]["steering"] is None
    steering = items[world["probe"]]["steering"]
    assert steering["can_steer"] is True and steering["carried_acceptance_id"] == good.id
    assert steering["recommended_alpha"] == 0.1 and good.id in steering["why"]
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        report = (await client.get(f"{API}/probes/{world['probe']}")).json()
    assert report["probe"]["steering"] == steering          # the report's probe says what the list says

    world["weights"].write_bytes(b"a retrained barrier head")      # the stored head changed since the acceptance
    steering = (await listed())[world["probe"]]["steering"]
    assert steering["can_steer"] is False and steering["carried_acceptance_id"] is None
    assert steering["recommended_alpha"] is None and "head changed since" in steering["why"]
    assert steering["live_acceptance_id"] is None                  # only finished acceptances so far


async def test_the_probe_list_names_a_live_acceptance(async_session, tmp_path):
    """070 debt (D48): a closed tile learns an acceptance is under way, and the page re-reads the list until it
    ends. The newest pending or running acceptance of the probe is named; a finished one, or another probe's, is
    not; when it ends the field is None again."""
    import datetime

    from src.ml.barrier_steer import STEER_RULE
    from src.models.probe_barrier_acceptance import ProbeBarrierAcceptance
    from src.models.probe_monitor import ProbeMonitor
    from src.services.barrier_acceptance import rule_digest

    world = await seed(async_session, tmp_path)
    barrier = await async_session.get(ProbeMonitor, world["probe"])
    other = ProbeMonitor(run_id=barrier.run_id, layer=2, rule="mean", rule_params={}, variant="dense",
                         val_metrics={}, architecture="barrier_mlp", weights_path=barrier.weights_path)
    async_session.add(other)
    await async_session.commit()
    day = lambda d: datetime.datetime(2026, 12, d, tzinfo=datetime.timezone.utc)  # noqa: E731

    def acceptance(probe_id, status, d):
        return ProbeBarrierAcceptance(probe_id=probe_id, status=status, config={}, rule=STEER_RULE,
                                      rule_digest=rule_digest(), weights_sha256="0" * 64, created_at=day(d))

    older = acceptance(world["probe"], "pending", 1)
    newest = acceptance(world["probe"], "running", 3)
    done = acceptance(world["probe"], "completed", 4)
    elsewhere = acceptance(other.id, "failed", 5)
    async_session.add_all([older, newest, done, elsewhere])
    await async_session.commit()

    async def listed():
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            answer = await client.get(f"{API}/probes", params={"run_id": barrier.run_id})
        assert answer.status_code == 200, answer.text
        return {item["id"]: item["steering"] for item in answer.json()}

    steering = await listed()
    assert steering[world["probe"]]["live_acceptance_id"] == newest.id
    assert steering[other.id]["live_acceptance_id"] is None
    for row in (older, newest):
        row.status = "completed"
    await async_session.commit()
    assert (await listed())[world["probe"]]["live_acceptance_id"] is None
