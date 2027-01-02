"""057 FTASKS 5.4: every producer of an artifact built on a TopK SAE stamps `057.topk_encode` (FTDD section 3).

The stamp helper runs against the test database. Each worker producer is pinned by the call it makes in the
function that marks its artifact complete: the kind literal, the count (exactly one) and that it comes before the
commit; the async steering-experiment producer runs for real.
"""
from __future__ import annotations

import ast
import inspect
import textwrap

import pytest
import pytest_asyncio

from src.models.external_sae import ExternalSAE
from src.services import math_fix_stamps as svc


def _sae(sid, arch):
    return ExternalSAE(id=sid, name=sid, source="local", status="ready", architecture=arch, format="community_standard",
                       sae_metadata={})


@pytest.fixture
def db(async_engine):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    engine = create_engine(async_engine.url.set(drivername=async_engine.url.drivername.replace("+asyncpg", "")))
    session = sessionmaker(bind=engine)()
    session.add_all([_sae("sae_topk", "topk"), _sae("sae_btk", "batchtopk"), _sae("sae_std", "standard")])
    session.commit()
    yield session
    session.close()
    engine.dispose()


def test_a_topk_sae_stamps_and_a_standard_one_does_not(db):
    assert svc.stamp_topk_encode_sync(db, "circuit_capture", "cap_1", ["sae_std", "sae_topk"]) is True
    assert svc.stamp_topk_encode_sync(db, "circuit_capture", "cap_2", ["sae_std"]) is False
    assert svc.stamp_topk_encode_sync(db, "probe_run", "run_1", ["sae_btk", None]) is True
    assert svc.stamp_topk_encode_sync(db, "probe_run", "run_2", []) is False
    db.commit()
    from src.models.math_fix_stamp import MathFixStamp

    rows = {(r.artifact_kind, r.artifact_id): r.fixes for r in db.query(MathFixStamp).all()}
    assert rows == {("circuit_capture", "cap_1"): ["057.topk_encode"], ("probe_run", "run_1"): ["057.topk_encode"]}


def test_stamp_sync_merges_and_validates(db):
    svc.stamp_sync(db, "circuit_run", "r", ["057.topk_encode"])
    svc.stamp_sync(db, "circuit_run", "r", ["057.faithfulness", "057.topk_encode"])
    from src.models.math_fix_stamp import MathFixStamp

    assert db.query(MathFixStamp).one().fixes == ["057.topk_encode", "057.faithfulness"]
    with pytest.raises(svc.UnknownFixError):
        svc.stamp_sync(db, "training", "t", ["057.topk_encode"])


# ── The wiring in each worker producer ───────────────────────────────────────

def _producer_calls(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", None)) == "stamp_topk_encode_sync"]
    commits = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call)
               and getattr(n.func, "attr", None) in ("commit", "update_extraction_status_sync")]
    return calls, commits


def _producers():
    from src.services.circuit_capture_service import CircuitCaptureService
    from src.services.circuit_discovery_service import CircuitDiscoveryService
    from src.services.extraction_service import ExtractionService
    from src.services.probe_monitor_run import execute_probe_run

    return [
        (ExtractionService.extract_features_for_sae, "feature_extraction"),
        (CircuitCaptureService.run_capture, "circuit_capture"),
        (CircuitDiscoveryService.run, "circuit_run"),
        (execute_probe_run, "probe_run"),
    ]


@pytest.mark.parametrize("index", range(4))
def test_each_worker_producer_stamps_its_kind_once_before_it_commits(index):
    fn, kind = _producers()[index]
    calls, commits = _producer_calls(fn)
    assert len(calls) == 1, f"{fn.__qualname__}: expected one stamp_topk_encode_sync call, found {len(calls)}"
    [call] = calls
    assert isinstance(call.args[1], ast.Constant) and call.args[1].value == kind
    assert any(line > call.lineno for line in commits), f"{fn.__qualname__}: the stamp must precede a commit"
    assert len(call.args) == 4, "db, kind, artifact id and the SAE ids"


# ── The steering-experiment producer, for real ───────────────────────────────

@pytest_asyncio.fixture
async def saes(async_session):
    async_session.add_all([_sae("sae_topk", "topk"), _sae("sae_std", "standard")])
    await async_session.commit()


@pytest.mark.asyncio
@pytest.mark.parametrize("sae_id, stamped", [("sae_topk", ["057.topk_encode"]), ("sae_std", [])])
async def test_a_steering_experiment_on_a_topk_sae_is_stamped(async_session, saes, sae_id, stamped):
    from src.services.steering_experiments_service import SteeringExperimentsService

    exp = await SteeringExperimentsService.create_experiment(
        async_session, name="e", comparison_id=f"cmp_{sae_id}",
        results={"sae_id": sae_id, "model_id": "m", "prompt": "p", "steered": []})
    assert await svc.stamps_for(async_session, "steering_experiment", exp.id) == stamped


def test_the_probe_run_passes_the_saes_its_variants_used():
    """Survivor of the 5.6 sweep: dropping the append left the stamp call with an always-empty list."""
    from src.services.probe_monitor_run import execute_probe_run

    tree = ast.parse(textwrap.dedent(inspect.getsource(execute_probe_run)))
    [call] = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
              and getattr(n.func, "id", None) == "stamp_topk_encode_sync"]
    collected = call.args[3].id
    appends = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "append"
               and getattr(n.func.value, "id", None) == collected]
    assert len(appends) == 1 and ast.unparse(appends[0].args[0]) == "sae_id"
    resolved = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == "sae_id" and "_sae_for_layer" in ast.unparse(n.value)]
    assert resolved, "the appended id is the SAE the variant trains through"
