"""ENH-016 B5: several named J-lenses per model (multi-lens slots; plan `specs/ENH-016-jlens-everywhere/
PLAN_multi_lens_slots.md`, operator decisions D1/D2 of 2026-12-12).

A model's DEFAULT lens stays at `<model-slug>/`; further lenses live at `<model-slug>@<variant>/`, and the LENS ID is
the directory name. The proofs the plan names, each a test that fails when its wiring is removed:

* two lenses of one model live at once, and a readout through each reads THAT lens's numbers;
* a bare model slug (or no lens id) resolves to the default lens;
* `set_default` swaps the two lenses and back, deletes nothing, rolls back a failed step, and the route refuses while
  a J-lens task of the model is queued or running;
* publishing into a variant leaves the default untouched; publishing without one behaves exactly as before;
* the gate block and the overrides follow the lens id / lens file: an override of one lens never covers the other;
* the route and the MCP tool are in the LIVE app / deployed registry, with payload and call count asserted.

Negative controls are recorded in `0xcc/reviews/enh016_b5_controls_2026-12-12.md`.
"""
from __future__ import annotations

import asyncio
import types
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
import torch

from src.services.jlens_artifact_service import (
    SUPERSEDED_SUFFIX,
    SWAP_SUFFIX,
    ArtifactConflict,
    ForeignLens,
    JLensArtifactService,
    derive_variant,
    free_variant,
    lens_dir_name,
    lens_key_for,
    split_lens_id,
    with_variant,
)
from src.services.jlens_validation import CheckClass, CheckResult, CheckStatus, ValidationReport

REPO = "org/Model-7B"
SLUG = "model-7b"


def _passing():
    return ValidationReport([CheckResult(c, CheckStatus.PASS, f"{c.value} ok") for c in CheckClass])


def _publish(service: JLensArtifactService, key: str, value: float, layers=(0, 1)):
    """Stage and commit a lens whose every matrix is `value * I`, so a reader can tell the lenses apart."""
    service.write_staged(key, {l: torch.eye(4) * value for l in layers}, "corpus: test\n")
    return service.commit(key, _passing())


@pytest.fixture
def service(tmp_path) -> JLensArtifactService:
    return JLensArtifactService(tmp_path / "artifacts")


# ── lens ids ──────────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_lens_id_is_the_directory_name_and_the_file_keeps_the_conformance_name(service):
    ref = _publish(service, with_variant(REPO, "neuronpedia"), 2.0)
    assert ref.slug == ref.lens_id == f"{SLUG}@neuronpedia"
    assert ref.directory.name == f"{SLUG}@neuronpedia"
    assert ref.lens_path.name == f"{SLUG}_jacobian_lens.pt", "the NAMING check and third parties read this name"
    assert (ref.model_slug, ref.variant, ref.is_default) == (SLUG, "neuronpedia", False)


def test_a_bare_slug_or_no_id_means_the_default_lens_and_another_models_id_is_refused():
    assert lens_key_for(REPO, None) == REPO
    assert lens_key_for(REPO, SLUG) == REPO
    assert lens_key_for(REPO, f"{SLUG}@fit-20261212") == f"{REPO}@fit-20261212"
    with pytest.raises(ForeignLens):
        lens_key_for(REPO, "other-model@neuronpedia")
    with pytest.raises(ValueError):
        lens_key_for(REPO, f"{SLUG}@BAD/../x")
    assert split_lens_id(f"{SLUG}@np") == (SLUG, "np") and split_lens_id(SLUG) == (SLUG, None)
    assert lens_dir_name(f"{REPO}@np") == f"{SLUG}@np"


def test_variant_names_are_DERIVED_from_the_source_and_never_collide(service, tmp_path):
    """D1 (operator 2026-12-12): `@neuronpedia`, `@fit-<date>`, not free text."""
    assert derive_variant("acquire", upstream_repo="neuronpedia/jacobian-lens") == "neuronpedia"
    assert derive_variant("fit", today="20261212") == "fit-20261212"
    assert derive_variant("merge", today="20261212") == "merge-20261212"
    with pytest.raises(ValueError):
        derive_variant("anything")
    _publish(service, with_variant(REPO, "fit-20261212"), 1.0)
    assert free_variant(service.root, REPO, "fit-20261212") == "fit-20261212-2"
    assert free_variant(service.root, REPO, "neuronpedia") == "neuronpedia"


# ── two lenses live at once ──────────────────────────────────────────────────────────────────────────────────────


def test_two_lenses_of_one_model_are_listed_with_their_ids_and_the_default_marked(service):
    _publish(service, REPO, 1.0)
    _publish(service, with_variant(REPO, "neuronpedia"), 2.0)
    listed = {r.slug: r for r in service.list_artifacts()}
    assert set(listed) == {SLUG, f"{SLUG}@neuronpedia"}
    assert listed[SLUG].is_default and not listed[f"{SLUG}@neuronpedia"].is_default


def test_publishing_into_a_variant_leaves_the_default_untouched(service):
    default = _publish(service, REPO, 1.0)
    before = service._lens_digest(default.lens_path)
    _publish(service, with_variant(REPO, "neuronpedia"), 2.0)
    assert service._lens_digest(service.find(REPO).lens_path) == before
    assert not (service.root / f"{SLUG}{SUPERSEDED_SUFFIX}").exists(), "a variant publish archived the default"


def test_publishing_WITHOUT_a_variant_behaves_exactly_as_before(service):
    """Regression: the default slot plus its one-slot archive."""
    _publish(service, REPO, 1.0)
    _publish(service, REPO, 3.0)
    assert (service.root / f"{SLUG}{SUPERSEDED_SUFFIX}").is_dir()
    assert [r.slug for r in service.list_artifacts()] == [SLUG]


def test_the_coverage_gate_compares_a_variant_against_that_variant_only(service):
    """The default covers more layers than the new variant; that must not refuse the variant's publish."""
    _publish(service, REPO, 1.0, layers=(0, 1, 2, 3))
    _publish(service, with_variant(REPO, "np"), 2.0, layers=(0, 1))  # would raise ArtifactCoverageLoss if compared


def _loaded():
    return types.SimpleNamespace(name=REPO, d_model=4, n_layers=4, n_vocab=10, model_id="m1")


def _transport_jacobians(service, artifact_id):
    """`_jacobian_transport` for `artifact_id`, returning the matrices the transport was built from."""
    from src.api.v1.endpoints import jlens as endpoint

    endpoint._VALIDATION_CACHE.clear()
    seen = {}

    def fake_transport(jacobians, scales=None):
        seen["j"] = jacobians
        return types.SimpleNamespace()

    check = types.SimpleNamespace(result="match", lens=None)
    with patch.object(endpoint, "_service", lambda: service), \
            patch("src.services.jlens_identity.check_loaded", return_value=check), \
            patch("src.services.jlens_gate.refuse_stale", return_value=None), \
            patch("src.services.jlens_readout_service.JacobianTransport", side_effect=fake_transport):
        endpoint._jacobian_transport(_loaded(), artifact_id, use="readout")
    return seen["j"]


def test_a_readout_through_each_lens_reads_THAT_lens(service):
    _publish(service, REPO, 1.0)
    _publish(service, with_variant(REPO, "neuronpedia"), 2.0)
    default = _transport_jacobians(service, None)
    bare = _transport_jacobians(service, SLUG)
    variant = _transport_jacobians(service, f"{SLUG}@neuronpedia")
    assert float(default[0][0, 0]) == pytest.approx(1.0)
    assert float(bare[0][0, 0]) == pytest.approx(1.0), "a bare model slug must resolve to the default lens"
    assert float(variant[0][0, 0]) == pytest.approx(2.0), "the variant id read the default lens"


def test_a_readout_naming_ANOTHER_models_lens_is_refused(service):
    from src.services.jlens_artifact_service import ArtifactNotValidated

    _publish(service, REPO, 1.0)
    with pytest.raises(ArtifactNotValidated):
        _transport_jacobians(service, "other-model@np")


# ── set_default ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_set_default_swaps_the_two_lenses_and_back_and_deletes_nothing(service):
    a = _publish(service, REPO, 1.0)
    b = _publish(service, with_variant(REPO, "np"), 2.0)
    sha_a, sha_b = service._lens_digest(a.lens_path), service._lens_digest(b.lens_path)
    (b.directory / "gate.json").write_text('{"x": 1}')  # a per-lens record moves with its lens

    out = service.set_default(f"{SLUG}@np")
    assert out == {**out, "lens_id": SLUG, "promoted_from": f"{SLUG}@np", "displaced_to": f"{SLUG}@np"}
    assert service._lens_digest(service.find(REPO).lens_path) == sha_b
    assert service._lens_digest(service.find(f"{REPO}@np").lens_path) == sha_a
    assert (service.root / SLUG / "gate.json").exists() and not (service.root / f"{SLUG}@np" / "gate.json").exists()
    assert not (service.root / f"{SLUG}{SWAP_SUFFIX}").exists()

    service.set_default(f"{SLUG}@np")  # its own undo
    assert service._lens_digest(service.find(REPO).lens_path) == sha_a
    assert service._lens_digest(service.find(f"{REPO}@np").lens_path) == sha_b
    assert sorted(p.name for p in service.root.iterdir()) == [SLUG, f"{SLUG}@np"]


def test_set_default_without_a_default_promotes(service):
    b = _publish(service, with_variant(REPO, "np"), 2.0)
    sha_b = service._lens_digest(b.lens_path)
    out = service.set_default(f"{SLUG}@np")
    assert out["displaced_to"] is None
    assert service._lens_digest(service.find(REPO).lens_path) == sha_b


def test_set_default_refuses_swap_debris_a_default_id_and_a_missing_lens(service):
    _publish(service, REPO, 1.0)
    _publish(service, with_variant(REPO, "np"), 2.0)
    with pytest.raises(ValueError):
        service.set_default(SLUG)
    with pytest.raises(FileNotFoundError):
        service.set_default(f"{SLUG}@nope")
    (service.root / f"{SLUG}{SWAP_SUFFIX}").mkdir()
    with pytest.raises(ArtifactConflict):
        service.set_default(f"{SLUG}@np")


def test_a_failed_middle_step_puts_both_lenses_back(service, monkeypatch):
    """ATOMIC: the second rename fails, the first is undone; nothing is left under the swap name."""
    a = _publish(service, REPO, 1.0)
    b = _publish(service, with_variant(REPO, "np"), 2.0)
    sha_a, sha_b = service._lens_digest(a.lens_path), service._lens_digest(b.lens_path)
    real = Path.rename
    calls = {"n": 0}

    def flaky(self, target):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("disk said no")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(OSError):
        service.set_default(f"{SLUG}@np")
    monkeypatch.setattr(Path, "rename", real)
    assert service._lens_digest(service.find(REPO).lens_path) == sha_a
    assert service._lens_digest(service.find(f"{REPO}@np").lens_path) == sha_b
    assert not (service.root / f"{SLUG}{SWAP_SUFFIX}").exists()


# ── the route, live app ──────────────────────────────────────────────────────────────────────────────────────────


def _asgi():
    from src.main import app

    return httpx.ASGITransport(app=app, raise_app_exceptions=False)


def test_the_make_default_route_is_in_the_live_app():
    from src.main import app

    paths = app.openapi()["paths"]
    assert "post" in paths.get("/api/v1/jlens/artifacts/{lens_id}/make-default", {})


@pytest.mark.asyncio
async def test_the_route_swaps_and_lists_both_lenses_with_their_ids(async_session, tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from tests.unit.test_jlens_gate_record import _model

    svc = JLensArtifactService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: svc)
    repo = f"org/b5-{tmp_path.name[-8:]}".lower()
    slug = repo.split("/")[1]
    a = _publish(svc, repo, 1.0)
    b = _publish(svc, with_variant(repo, "np"), 2.0)
    await _model(async_session, repo)
    sha_b = svc._lens_digest(b.lens_path)
    with patch.object(svc, "set_default", wraps=svc.set_default) as spy:
        async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
            listed = (await client.get("/api/v1/jlens/artifacts")).json()
            response = await client.post(f"/api/v1/jlens/artifacts/{slug}@np/make-default")
            refused = await client.post(f"/api/v1/jlens/artifacts/{slug}/make-default")
    mine = {e["lens_id"]: e for e in listed if e["model_slug"] == slug}
    assert set(mine) == {slug, f"{slug}@np"}
    assert mine[slug]["is_default"] is True and mine[f"{slug}@np"]["variant"] == "np"
    assert response.status_code == 200, response.text
    assert response.json()["displaced_to"] == f"{slug}@np"
    assert spy.call_count == 1 and spy.call_args.args == (f"{slug}@np",)
    assert svc._lens_digest(svc.find(repo).lens_path) == sha_b
    assert refused.status_code == 400
    del a


@pytest.mark.asyncio
@pytest.mark.parametrize("task_status", ["queued", "pending", "running"])
async def test_the_route_REFUSES_while_a_task_of_the_model_is_queued(async_session, tmp_path, monkeypatch,
                                                                     task_status):
    import uuid

    from src.api.v1.endpoints import jlens as endpoint
    from src.models.task_queue import TaskQueue
    from tests.unit.test_jlens_gate_record import _model

    svc = JLensArtifactService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: svc)
    repo = f"org/b5busy-{tmp_path.name[-8:]}".lower()
    slug = repo.split("/")[1]
    a = _publish(svc, repo, 1.0)
    _publish(svc, with_variant(repo, "np"), 2.0)
    sha_a = svc._lens_digest(a.lens_path)
    model_id = await _model(async_session, repo)
    async_session.add(TaskQueue(id=f"tq_{uuid.uuid4().hex}", task_id="celery-busy-1", task_type="jlens_band_report",
                                entity_id=model_id, entity_type="model", status=task_status))
    await async_session.commit()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        response = await client.post(f"/api/v1/jlens/artifacts/{slug}@np/make-default")
    assert response.status_code == 409, response.text
    assert "jlens_lens_in_use" in response.text and "celery-busy-1" in response.text
    assert svc._lens_digest(svc.find(repo).lens_path) == sha_a, "the swap ran while a task held the model"


# ── the gate and overrides follow the lens ───────────────────────────────────────────────────────────────────────


def test_the_gate_dependency_judges_the_NAMED_lens(service, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from src.api.v1.endpoints import jlens_gate_deps as deps

    _publish(service, REPO, 1.0)
    _publish(service, with_variant(REPO, "np"), 2.0)
    monkeypatch.setattr(endpoint, "_service", lambda: service)
    row = types.SimpleNamespace(repo_id=REPO, name=REPO)
    assert deps._lens_of(row, f"{SLUG}@np").slug == f"{SLUG}@np"
    assert deps._lens_of(row, None).slug == SLUG
    assert deps._lens_of(row, SLUG).slug == SLUG
    assert deps._lens_of(row, "other@np").slug == SLUG, "a foreign id is judged as the default, as before B5"


def test_the_worker_rechecks_the_lens_its_ticket_names(service, monkeypatch):
    from src.services import jlens_gate

    _publish(service, REPO, 1.0)
    _publish(service, with_variant(REPO, "np"), 2.0)
    seen = []
    monkeypatch.setattr(jlens_gate, "recheck", lambda ticket, row, ref, pc, **k: seen.append(ref) or "ok")
    from src.core.config import settings as _settings

    monkeypatch.setattr(type(_settings), "jlens_artifacts_dir", property(lambda self: service.root))
    row = types.SimpleNamespace(repo_id=REPO, name=REPO)
    jlens_gate.worker_recheck({"applies": True, "slug": f"{SLUG}@np", "lens_sha256": "x"}, row,
                              jlens_gate.PathClass.INTERVENTION, uses_lens=True)
    jlens_gate.worker_recheck({"applies": True, "slug": SLUG, "lens_sha256": "x"}, row,
                              jlens_gate.PathClass.INTERVENTION, uses_lens=True)
    assert [r.slug for r in seen] == [f"{SLUG}@np", SLUG]


@pytest.mark.asyncio
async def test_an_override_of_one_lens_never_lists_under_the_other_and_follows_its_file_across_a_swap(async_session):
    import uuid

    from src.core.database import get_sync_db
    from src.services import jlens_overrides
    from tests.unit.test_jlens_overrides import _grant_row

    slug = f"b5ov-{uuid.uuid4().hex[:8]}"
    sha_a, sha_b = uuid.uuid4().hex * 2, uuid.uuid4().hex * 2
    a1 = _grant_row(sha_a, slug=slug)
    b1 = _grant_row(sha_b, slug=f"{slug}@np")
    with get_sync_db() as session:
        before = jlens_overrides.list_in(session, slug=slug, lens_sha256s={slug: sha_a, f"{slug}@np": sha_b})
        # after make-default: file B now sits under `slug`, file A under `slug@np`
        after = jlens_overrides.list_in(session, slug=slug, lens_sha256s={slug: sha_b, f"{slug}@np": sha_a})
    assert [e["approval_id"] for e in before] == [a1], "an override of the other lens was listed under this one"
    assert [e["approval_id"] for e in after] == [b1], "the override did not follow its lens file"


# ── task wiring ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_a_variant_fit_stages_and_commits_into_its_own_slot(tmp_path, monkeypatch):
    from src.workers import jlens_fit_tasks

    svc = JLensArtifactService(tmp_path)
    calls = []
    monkeypatch.setattr(jlens_fit_tasks, "_validate_and_commit",
                        lambda **k: calls.append(k) or (True, None, _passing(), None))
    monkeypatch.setattr(jlens_fit_tasks.jlens_progress, "update_row", lambda *a, **k: True)
    result = types.SimpleNamespace(jacobians={0: torch.eye(4)}, prompts_seen=1)
    ref = svc.write_staged(with_variant(REPO, "fit-20261212"), result.jacobians, "x: 1\n")
    assert ref.directory.name == f"{SLUG}@fit-20261212.staging"
    # The commit key is what lands in the variant slot.
    commit = svc.commit(with_variant(REPO, "fit-20261212"), _passing())
    assert commit.slug == f"{SLUG}@fit-20261212" and svc.find(REPO) is None


def _calls_in(module, fn_name, attr):
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(module))
    fn = next(n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == fn_name)
    return [n for n in ast.walk(fn) if isinstance(n, ast.Call)
            and (getattr(n.func, "attr", None) == attr or getattr(n.func, "id", None) == attr)]


def test_the_fit_task_stages_and_commits_under_the_variant_key():
    """`_fit_and_publish` derives `lens_key = with_variant(repo_id, variant)` and passes it to BOTH the staging write
    and the commit (AST of the calls, their arguments and their count)."""
    import ast

    from src.workers import jlens_fit_tasks as W

    [derive] = _calls_in(W, "_fit_and_publish", "with_variant")
    assert [ast.unparse(a) for a in derive.args] == ["repo_id", "variant"]
    [stage] = _calls_in(W, "_fit_and_publish", "write_staged")
    assert ast.unparse(stage.args[0]) == "lens_key"
    [vc] = _calls_in(W, "_fit_and_publish", "_validate_and_commit")
    assert {k.arg: ast.unparse(k.value) for k in vc.keywords}["lens_key"] == "lens_key"
    [commit] = _calls_in(W, "_validate_and_commit", "commit")
    assert ast.unparse(commit.args[0]) == "lens_key or repo_id"
    [rv] = _calls_in(W, "revalidate_staged_artifact", "lens_key_for")
    assert [ast.unparse(a) for a in rv.args] == ["repo_id", "lens_id"]


def test_the_acquire_task_stages_and_commits_under_the_variant_key():
    import ast

    from src.workers import jlens_acquire_tasks as W

    [derive] = _calls_in(W, "acquire_jlens_artifact", "with_variant")
    assert [ast.unparse(a) for a in derive.args] == ["repo_of_model", "variant"]
    [stage] = _calls_in(W, "acquire_jlens_artifact", "stage_from_file")
    assert ast.unparse(stage.args[0]) == "lens_key"
    [commit] = _calls_in(W, "acquire_jlens_artifact", "commit")
    assert ast.unparse(commit.args[0]) == "lens_key"
    [pub] = _calls_in(W, "publish_jlens_artifact_task", "lens_key_for")
    assert [ast.unparse(a) for a in pub.args] == ["repo_of_model", "lens_id"]


def test_the_band_and_gate_tasks_resolve_the_named_lens(service, monkeypatch):
    import ast

    from src.workers import jlens_band_tasks as W

    [band] = _calls_in(W, "_profile_and_save", "lens_key_for")
    assert [ast.unparse(a) for a in band.args] == ["loaded.name", "lens_id"]
    [gate] = _calls_in(W, "record_gate_task", "lens_key_for")
    assert [ast.unparse(a) for a in gate.args] == ["repo_id", "lens_id"]


def test_the_merge_stages_into_the_variant_slot(tmp_path):
    from src.services import jlens_merge
    from src.services.jlens_artifact_service import slug_for
    from tests.unit import test_jlens_merge_parts as M

    svc = JLensArtifactService(tmp_path)
    M._part(svc, "g0", [0, 1])
    M._part(svc, "g1", [2, 3], seed=1)
    out = jlens_merge.merge_parts(svc, M.REPO, ["g0", "g1"], variant="merge-20261212")
    assert out.ref.directory.name == f"{slug_for(M.REPO)}@merge-20261212.staging"
    assert not (svc.root / f"{slug_for(M.REPO)}.staging").exists(), "the variant merge took the default's staging"


def test_the_intervention_record_is_filed_beside_the_CREDITED_lens():
    """The worker files `record_intervention_result` under the lens key of `artifact_id` (AST of the call)."""
    import ast
    import inspect

    from src.workers import jlens_intervention_tasks as W

    tree = ast.parse(inspect.getsource(W))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", None) == "record_intervention_result"]
    assert len(calls) == 1
    arg = calls[0].args[0]
    assert isinstance(arg, ast.Call) and getattr(arg.func, "id", None) == "lens_key_for"
    assert [ast.unparse(a) for a in arg.args] == ["loaded.name", "artifact_id"]


def test_routes_dispatch_the_derived_variant_and_the_lens_id(tmp_path, monkeypatch):
    """Every dispatch carries the B5 argument (AST over the route module): fit/acquire `variant`, band/gate/publish/
    revalidate `lens_id`, merge `variant=`."""
    import ast
    import inspect

    from src.api.v1.endpoints import jlens as endpoint

    tree = ast.parse(inspect.getsource(endpoint))
    by_fn = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.AsyncFunctionDef, ast.FunctionDef))}

    def kwargs_in(fn_name):
        out = set()
        for n in ast.walk(by_fn[fn_name]):
            if isinstance(n, ast.Call):
                out |= {k.arg for k in n.keywords if k.arg}
        return out

    assert "variant" in kwargs_in("fit")
    assert "variant" in kwargs_in("acquire_artifact")
    assert "variant" in kwargs_in("merge_fit_parts")
    for fn in ("compute_band_report", "_queue_gate_record", "publish_artifact_endpoint", "revalidate_staged"):
        assert "lens_id" in kwargs_in(fn), fn


# ── MCP: the deployed registry, payload and call count ───────────────────────────────────────────────────────────


def test_set_default_jlens_is_on_the_deployed_server(monkeypatch):
    from tests.support.live_registry import deployed_tools

    assert "set_default_jlens" in deployed_tools(monkeypatch)


def test_the_live_tools_send_the_lens_id_and_as_variant(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch) as router:
        router.on("POST", r"/api/v1/jlens/artifacts/[^/]+/make-default$", status=200,
                  body={"lens_id": SLUG, "promoted_from": f"{SLUG}@np", "displaced_to": f"{SLUG}@np",
                        "promoted": {}, "displaced": {}})
        router.on("POST", r"/api/v1/jlens/band-report$", status=202,
                  body={"task_id": "t", "model_id": "m1", "queue": "extraction"})
        router.on("POST", r"/api/v1/jlens/fit$", status=202,
                  body={"task_id": "t", "model_id": "m1", "queue": "extraction", "lens_id": f"{SLUG}@fit-1"})
        mcp = drive.build("read,jlens")
        results = [
            drive.call(mcp, "set_default_jlens", {"lens_id": f"{SLUG}@np"}),
            drive.call(mcp, "compute_jlens_band_report",
                       {"model_id": "m1", "prompts": ["a"], "control_seed": 1, "lens_id": f"{SLUG}@np"}),
            drive.call(mcp, "fit_jlens_artifact", {"model_id": "m1", "as_variant": True}),
        ]
    assert not any(r.is_error for r in results), [r.content for r in results]
    [swap] = router.calls("POST", r"/make-default")
    assert swap.url.path == f"/api/v1/jlens/artifacts/{SLUG}@np/make-default"
    [band] = router.calls("POST", r"/jlens/band-report")
    assert router.body(band)["lens_id"] == f"{SLUG}@np"
    [fit] = router.calls("POST", r"/jlens/fit")
    assert router.body(fit)["as_variant"] is True


def test_every_affected_tool_declares_its_lens_argument_in_the_live_registry(monkeypatch):
    from tests.support import result_language_drive as drive

    with drive.routed(monkeypatch):
        mcp = drive.build("read,jlens")
        tools = {t.name: t for t in asyncio.run(mcp.list_tools())}
    expect = {
        "compute_jlens_band_report": "lens_id", "record_jlens_gate": "lens_id", "publish_jlens_artifact": "lens_id",
        "revalidate_jlens_artifact": "lens_id", "set_default_jlens": "lens_id",
        "fit_jlens_artifact": "as_variant", "acquire_jlens_artifact": "as_variant", "merge_jlens_parts": "as_variant",
        "jlens_readout": "artifact_id", "run_jlens_intervention": "artifact_id",
        "start_jlens_pass_at_k": "slug", "start_jlens_replication_run": "slug",
    }
    for name, arg in expect.items():
        assert arg in tools[name].input_schema["properties"], (name, arg)
    assert "lens id" in tools["jlens_readout"].input_schema["properties"]["artifact_id"]["description"].lower()


def test_list_answers_lens_fields():
    """The listing's summary shape carries lens_id/model_slug/variant/is_default (the contract field set)."""
    from src.api.v1.endpoints.jlens import ArtifactSummary

    fields = set(ArtifactSummary.model_fields)
    assert {"lens_id", "model_slug", "variant", "is_default", "size_bytes"} <= fields


# ── review (2026-12-12): lines the builder's controls did not cover ─────────────────────────────────────────────


def test_a_failed_THIRD_step_puts_both_lenses_back(service, monkeypatch):
    """The last rename (swap -> variant id) fails: the promoted lens goes back to its id, the old default to its own."""
    a = _publish(service, REPO, 1.0)
    b = _publish(service, with_variant(REPO, "np"), 2.0)
    sha_a, sha_b = service._lens_digest(a.lens_path), service._lens_digest(b.lens_path)
    real = Path.rename
    calls = {"n": 0}

    def flaky(self, target):
        calls["n"] += 1
        if calls["n"] == 3:
            raise OSError("disk said no")
        return real(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    with pytest.raises(OSError):
        service.set_default(f"{SLUG}@np")
    monkeypatch.setattr(Path, "rename", real)
    assert service._lens_digest(service.find(REPO).lens_path) == sha_a
    assert service._lens_digest(service.find(f"{REPO}@np").lens_path) == sha_b
    assert not (service.root / f"{SLUG}{SWAP_SUFFIX}").exists()


def test_a_lens_without_a_matching_verdict_is_never_made_the_default(service):
    from src.services.jlens_artifact_service import ArtifactNotValidated

    a = _publish(service, REPO, 1.0)
    b = _publish(service, with_variant(REPO, "np"), 2.0)
    sha_a = service._lens_digest(a.lens_path)
    b.lens_path.write_bytes(b.lens_path.read_bytes() + b"x")  # the verdict now describes another file
    with pytest.raises(ArtifactNotValidated):
        service.set_default(f"{SLUG}@np")
    assert service._lens_digest(service.find(REPO).lens_path) == sha_a


@pytest.mark.parametrize("suffix", [".staging", ".superseded", ".swap"])
def test_a_derived_variant_skips_a_staged_archived_or_swap_slot(service, suffix):
    (service.root).mkdir(parents=True, exist_ok=True)
    (service.root / f"{SLUG}@fit-20261212{suffix}").mkdir()
    assert free_variant(service.root, REPO, "fit-20261212") == "fit-20261212-2"


def test_a_cached_verdict_is_not_served_for_the_other_file_after_a_swap(service):
    """The cache key carries the inode: a swap with no cache clear (a direct service call) must not reuse the verdict
    cached for the file that used to be under the id, even when mtime and size agree."""
    import os

    from src.api.v1.endpoints import jlens as endpoint

    a = _publish(service, REPO, 1.0)
    b = _publish(service, with_variant(REPO, "np"), 2.0)
    st = a.lens_path.stat()
    os.utime(b.lens_path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert b.lens_path.stat().st_size == st.st_size
    endpoint._VALIDATION_CACHE.clear()
    with patch.object(endpoint, "_service", lambda: service):
        first = endpoint._validated_report(_loaded(), None)
        service.set_default(f"{SLUG}@np")
        second = endpoint._validated_report(_loaded(), None)
    assert second is not first
    endpoint._VALIDATION_CACHE.clear()


@pytest.mark.asyncio
async def test_the_route_clears_the_validation_cache_after_a_swap(async_session, tmp_path, monkeypatch):
    from src.api.v1.endpoints import jlens as endpoint
    from tests.unit.test_jlens_gate_record import _model

    svc = JLensArtifactService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: svc)
    repo = f"org/b5cache-{tmp_path.name[-8:]}".lower()
    slug = repo.split("/")[1]
    _publish(svc, repo, 1.0)
    _publish(svc, with_variant(repo, "np"), 2.0)
    await _model(async_session, repo)
    endpoint._VALIDATION_CACHE[("sentinel",)] = object()
    async with httpx.AsyncClient(transport=_asgi(), base_url="http://t") as client:
        response = await client.post(f"/api/v1/jlens/artifacts/{slug}@np/make-default")
    assert response.status_code == 200, response.text
    assert ("sentinel",) not in endpoint._VALIDATION_CACHE


@pytest.mark.asyncio
async def test_publish_and_gate_routes_refuse_another_models_lens_id(async_session, tmp_path, monkeypatch):
    """A foreign lens id is a 400 at the handler, never silently the model's default lens."""
    from fastapi import HTTPException

    from src.api.v1.endpoints import jlens as endpoint
    from tests.unit.test_jlens_gate_record import _model

    svc = JLensArtifactService(tmp_path)
    monkeypatch.setattr(endpoint, "_service", lambda: svc)
    monkeypatch.setattr("src.services.jlens_artifact_service.JLensArtifactService", lambda *_a, **_k: svc)
    repo = f"org/b5foreign-{tmp_path.name[-8:]}".lower()
    _publish(svc, repo, 1.0)
    model_id = await _model(async_session, repo)

    publish = endpoint.PublishRequest(model_id=model_id, target_repo="someone/else", lens_id="other-model@np")
    with pytest.raises(HTTPException) as refused:
        await endpoint.publish_artifact_endpoint(publish, None, async_session)
    assert refused.value.status_code == 400 and "other-model@np" in str(refused.value.detail)

    gate = endpoint.GateRequest(model_id=model_id, claim_set_replicated=False, rationale="r", lens_id="other-model@np")
    with pytest.raises(HTTPException) as refused:
        await endpoint._bind_gate_request(gate, async_session)
    assert refused.value.status_code == 400 and "other-model@np" in str(refused.value.detail)
