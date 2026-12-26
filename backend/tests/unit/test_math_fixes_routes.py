"""The math-fixes routes are served by the live app and answer from the stored stamps (057 FR-057.39, FTASKS 12.1).

Control: delete ``api_router.include_router(math_fixes.router)``; the served-paths test goes red.
"""
from __future__ import annotations

import httpx
import pytest
import pytest_asyncio


@pytest_asyncio.fixture
async def async_client(async_session):
    from src.core.deps import get_db
    from src.main import app
    from src.models.model import Model, ModelStatus, QuantizationFormat

    async_session.add(Model(id="m_057r", name="m", repo_id="t/m", status=ModelStatus.READY.value,
                            quantization=QuantizationFormat.FP16.value, architecture="gpt2", params_count=1,
                            architecture_config={}))
    await async_session.commit()

    async def _db():
        yield async_session

    app.dependency_overrides[get_db] = _db
    try:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
            yield client
    finally:
        app.dependency_overrides.pop(get_db, None)


def test_the_three_routes_are_served():
    from src.main import app

    paths = app.openapi()["paths"]
    for path in ("/api/v1/math-fixes", "/api/v1/math-fixes/rerun-list", "/api/v1/math-fixes/stamps"):
        assert "get" in paths[path], path


@pytest.mark.asyncio
async def test_list_counts_and_chip_follow_the_stamps(async_client, async_session):
    from src.models.training import Training
    from src.services.math_fix_stamps import stamp

    row = Training(id="train_057_route", model_id="m_057r", dataset_id="d", status="completed", progress=100.0,
                   current_step=1, total_steps=1,
                   hyperparameters={"architecture_type": "standard_anthropic", "l1_alpha": 5.0, "latent_dim": 64,
                                    "hidden_dim": 16})
    async_session.add(row)
    await async_session.commit()

    fixes = (await async_client.get("/api/v1/math-fixes")).json()["fixes"]
    l1 = next(f for f in fixes if f["id"] == "057.l1_default")
    assert l1["count"] >= 1 and "training" in l1["kinds"]

    listed = (await async_client.get("/api/v1/math-fixes/rerun-list", params={"fix_id": "057.l1_default"})).json()
    assert [i["id"] for i in listed["fixes"][0]["items"]] == ["train_057_route"]

    chip = (await async_client.get("/api/v1/math-fixes/stamps",
                                   params={"kind": "training", "artifact_id": "train_057_route"})).json()
    assert {m["id"] for m in chip["missing"]} == {"057.l1_default"}

    await stamp(async_session, "training", "train_057_route", ["057.l1_default"])
    await async_session.commit()
    chip = (await async_client.get("/api/v1/math-fixes/stamps",
                                   params={"kind": "training", "artifact_id": "train_057_route"})).json()
    assert chip["stamps"] == ["057.l1_default"] and chip["missing"] == []
    listed = (await async_client.get("/api/v1/math-fixes/rerun-list", params={"fix_id": "057.l1_default"})).json()
    assert listed["fixes"][0]["items"] == []


@pytest.mark.asyncio
async def test_bad_fix_and_kind_refuse_422(async_client):
    assert (await async_client.get("/api/v1/math-fixes/rerun-list", params={"fix_id": "nope"})).status_code == 422
    assert (await async_client.get("/api/v1/math-fixes/stamps",
                                   params={"kind": "nope", "artifact_id": "x"})).status_code == 422


@pytest.mark.asyncio
async def test_chip_service_lists_only_fixes_whose_predicate_names_the_artifact(async_session):
    """``computed_before`` without the HTTP layer: a standard_anthropic training at λ 5.0 misses 057.l1_default only;
    057.topk_loss covers trainings too, but its predicate (TopK only) does not name this one."""
    from src.models.model import Model, ModelStatus, QuantizationFormat
    from src.models.training import Training
    from src.services.math_fix_stamps import computed_before

    async_session.add(Model(id="m_057c", name="m", repo_id="t/m", status=ModelStatus.READY.value,
                            quantization=QuantizationFormat.FP16.value, architecture="gpt2", params_count=1,
                            architecture_config={}))
    async_session.add(Training(id="train_057_chip", model_id="m_057c", dataset_id="d", status="completed",
                               progress=100.0, current_step=1, total_steps=1,
                               hyperparameters={"architecture_type": "standard_anthropic", "l1_alpha": 5.0,
                                                "latent_dim": 64, "hidden_dim": 16}))
    await async_session.commit()
    chip = await computed_before(async_session, "training", "train_057_chip")
    assert [m["id"] for m in chip["missing"]] == ["057.l1_default"]
    with pytest.raises(ValueError):
        await computed_before(async_session, "nope", "x")
