"""Fix stamps and the re-run list (feature 057, FR-057.39; FTID section 10)."""
from __future__ import annotations

import pytest
import pytest_asyncio
from sqlalchemy import func, select

from src.core.math_fixes import FIXES
from src.models.math_fix_stamp import MathFixStamp
from src.models.model import Model, ModelStatus, QuantizationFormat
from src.models.training import Training, TrainingStatus
from src.services import math_fix_stamps as svc

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def model(async_session):
    m = Model(id="m_057", name="m", repo_id="t/m", status=ModelStatus.READY.value,
              quantization=QuantizationFormat.FP16.value, architecture="gpt2", params_count=1,
              architecture_config={})
    async_session.add(m)
    await async_session.commit()
    return m


def _training(tid, arch, l1=None, status=TrainingStatus.COMPLETED.value):
    hp = {"architecture_type": arch, "latent_dim": 64, "hidden_dim": 16}
    if l1 is not None:
        hp["l1_alpha"] = l1
    return Training(id=tid, model_id="m_057", dataset_id="d", status=status, progress=100.0, current_step=1,
                    total_steps=1, hyperparameters=hp)


async def test_stamp_upserts_and_merges(async_session):
    await svc.stamp(async_session, "training", "t1", ["057.l1_default"])
    await svc.stamp(async_session, "training", "t1", ["057.topk_loss", "057.l1_default"])
    assert await svc.stamps_for(async_session, "training", "t1") == ["057.l1_default", "057.topk_loss"]
    assert await async_session.scalar(select(func.count()).select_from(MathFixStamp)) == 1
    assert await svc.stamps_for(async_session, "training", "other") == []


@pytest.mark.parametrize("kind,fixes", [("training", ["057.nope"]), ("nope", ["057.l1_default"]),
                                        ("circuit", ["057.l1_default"])])
async def test_stamp_refuses_unknown_ids_kinds_and_mismatches(async_session, kind, fixes):
    with pytest.raises(svc.UnknownFixError):
        await svc.stamp(async_session, kind, "t1", fixes)
    assert await async_session.scalar(select(func.count()).select_from(MathFixStamp)) == 0


async def test_rerun_list_selects_by_predicate_and_drops_stamped(async_session, model):
    async_session.add_all([
        _training("t_default", "standard_anthropic", 5.0),
        _training("t_tuned", "standard_anthropic", 0.02),
        _training("t_stamped", "standard_anthropic", 5.0),
        _training("t_running", "standard_anthropic", 5.0, status=TrainingStatus.RUNNING.value),
        _training("t_topk", "topk"),
    ])
    await async_session.commit()
    await svc.stamp(async_session, "training", "t_stamped", ["057.l1_default"])

    answer = await svc.rerun_list(async_session, "057.l1_default")
    assert set(answer) == {"fixes", "counted_at"}
    (fix,) = answer["fixes"]
    assert fix["id"] == "057.l1_default" and fix["findings"] == ["M2b", "N1"]
    assert fix["label"] == "computed before ENH-018 fix 057.l1_default"
    assert fix["count"] == 1 and [i["id"] for i in fix["items"]] == ["t_default"]
    item = fix["items"][0]
    assert item["kind"] == "training" and item["rerun"]["tool"] == "manage_sae_training"
    assert fix["unchecked_kinds"] == []

    topk = (await svc.rerun_list(async_session, "057.topk_loss"))["fixes"][0]
    assert [i["id"] for i in topk["items"]] == ["t_topk"] and topk["items"][0]["rerun"] is None


async def test_rerun_list_pages_and_reports_unchecked_kinds(async_session, model):
    async_session.add_all([_training(f"t{i}", "batchtopk") for i in range(3)])
    await async_session.commit()
    page = (await svc.rerun_list(async_session, "057.topk_loss", limit=1, offset=1))["fixes"][0]
    assert page["count"] == 3 and len(page["items"]) == 1
    every = (await svc.rerun_list(async_session))["fixes"]
    assert [f["id"] for f in every] == list(FIXES)
    encode = next(f for f in every if f["id"] == "057.topk_encode")
    assert encode["count"] == 0 and encode["unchecked_kinds"] == list(FIXES["057.topk_encode"].kinds)


async def test_rerun_list_refuses_an_unknown_fix(async_session):
    with pytest.raises(svc.UnknownFixError):
        await svc.rerun_list(async_session, "057.nope")


async def test_stamp_sync_upserts_and_merges_on_a_sync_session(async_session):
    # 057 FR-057.15: the circuit validation worker holds a sync Session.
    await async_session.run_sync(lambda s: svc.stamp_sync(s, "circuit_run", "cdr_1", ["057.rung2"]))
    await async_session.run_sync(lambda s: svc.stamp_sync(s, "circuit_run", "cdr_1", ["057.faithfulness", "057.rung2"]))
    assert await svc.stamps_for(async_session, "circuit_run", "cdr_1") == ["057.rung2", "057.faithfulness"]
    with pytest.raises(svc.UnknownFixError):
        await async_session.run_sync(lambda s: svc.stamp_sync(s, "training", "t1", ["057.rung2"]))
