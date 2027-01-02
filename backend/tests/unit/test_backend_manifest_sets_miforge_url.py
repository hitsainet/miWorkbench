"""ENH-010 044 task 3.5 (R1A-W12): the BACKEND container gets `MIFORGE_API_URL`, in k8s and in compose.

Without it production answers `unavailable: miforge` forever, which reads exactly like correct standalone behaviour —
nothing else would fail. So this test reads the rendered manifests, not the settings class. Live proof is 044 17.3
(the deployed backend reports `miforge: reachable`).
"""
from __future__ import annotations

from pathlib import Path

import yaml

from tests.support.k8s_env import container_env

REPO = Path(__file__).resolve().parents[3]
MIFORGE = "http://miforge-backend.miforge.svc.cluster.local:8000"


def _k8s_backend_env() -> dict:
    for doc in yaml.safe_load_all((REPO / "k8s" / "base" / "backend.yaml").read_text()):
        if not doc or doc.get("kind") != "Deployment":
            continue
        for container in doc["spec"]["template"]["spec"]["containers"]:
            env = container_env(container)
            if env.get("SERVICE_TYPE") == "api":
                return env
    raise AssertionError("no API container (SERVICE_TYPE=api) in k8s/base/backend.yaml")


def test_k8s_backend_sets_miforge_url():
    env = _k8s_backend_env()
    assert env.get("MIFORGE_API_URL") == MIFORGE, env.get("MIFORGE_API_URL")
    # The same in-cluster address the MCP pod already uses.
    mcp = [d for d in yaml.safe_load_all((REPO / "k8s" / "base" / "mcp.yaml").read_text()) if d and d.get("kind") == "Deployment"]
    mcp_env = {k: v for c in mcp[0]["spec"]["template"]["spec"]["containers"] for k, v in container_env(c).items()}
    assert mcp_env.get("MIFORGE_API_URL") == env["MIFORGE_API_URL"]


def test_compose_backend_sets_miforge_url():
    env = yaml.safe_load((REPO / "docker-compose.yml").read_text())["services"]["backend"]["environment"]
    assert env.get("MIFORGE_API_URL") == "${MIFORGE_API_URL:-}"


def test_the_setting_reads_the_variable(monkeypatch):
    from src.core.config import Settings

    monkeypatch.setenv("MIFORGE_API_URL", "http://forge.example:8000")
    assert Settings().miforge_api_url == "http://forge.example:8000"
    monkeypatch.delenv("MIFORGE_API_URL")
    assert Settings().miforge_api_url == ""


#: Review W-2 (2026-11-28): the tasks that call miForge from a WORKER (an experiment's evaluation, the experiment beat).
MIFORGE_TASKS = ("src.workers.wsp_tasks.evaluate_wsp_experiment", "src.workers.wsp_tasks.advance_wsp_experiments",
                 "src.workers.wsp_tasks.rescore_wsp_experiment")  # 2026-12-26: a re-score asks miForge from the worker


def _queues_of_the_miforge_tasks() -> set:
    """Each task's queue, read from Celery's own routing (never a name kept here)."""
    from src.core.celery_app import celery_app

    routes = celery_app.conf.task_routes
    queues = {_queue_name(routes[name]["queue"]) for name in MIFORGE_TASKS}
    beat = celery_app.conf.beat_schedule["advance-wsp-experiments"]["options"]["queue"]
    return queues | {_queue_name(beat)}


def _queue_name(queue) -> str:
    """W-6 review: Celery's router expands a route's `"queue": "wsp"` IN PLACE into a kombu `Queue` the first time a
    task on it is sent in the process, so after any earlier test in the same worker sent one, the route holds
    `<unbound Queue wsp …>` and a string comparison finds no consumer (red in the W-6 review's T1, by file order)."""
    return getattr(queue, "name", queue)


def _consumers(containers: list, queue: str) -> list:
    return [c for c in containers if queue in str(c.get("CELERY_QUEUES") or "").split(",")]


def test_the_worker_that_calls_miforge_has_its_address_in_k8s():
    """Review W-2 (survivor W5): without `MIFORGE_API_URL` on the worker that runs the evaluation and the beat, every
    evaluation fails `unavailable` and the beat does nothing — quietly, while the page's own reads still move.
    Control: delete the env line on `celery-worker-wsp` → red."""
    envs = []
    for doc in yaml.safe_load_all((REPO / "k8s" / "base" / "backend.yaml").read_text()):
        if doc and doc.get("kind") == "Deployment":
            for container in doc["spec"]["template"]["spec"]["containers"]:
                envs.append(container_env(container))
    for queue in _queues_of_the_miforge_tasks():
        consumers = _consumers(envs, queue)
        assert consumers, f"no k8s container consumes {queue!r}"
        assert all(c.get("MIFORGE_API_URL") == MIFORGE for c in consumers), (queue, consumers)


def test_the_worker_that_calls_miforge_has_its_address_in_compose():
    """The same in docker-compose (survivor W5c). Control: delete the line on `celery-worker-wsp` → red."""
    services = yaml.safe_load((REPO / "docker-compose.yml").read_text())["services"]
    envs = [s.get("environment") or {} for s in services.values() if isinstance(s.get("environment"), dict)]
    for queue in _queues_of_the_miforge_tasks():
        consumers = _consumers(envs, queue)
        assert consumers, f"no compose service consumes {queue!r}"
        assert all(c.get("MIFORGE_API_URL") == "${MIFORGE_API_URL:-}" for c in consumers), (queue, consumers)


def test_the_queue_names_survive_celery_expanding_a_route(monkeypatch):
    """The order-dependent red above, made deterministic: a route already expanded to a kombu `Queue` still names its
    queue. Control (W-6 review record): `_queue_name` returning its argument unchanged → red here."""
    from kombu import Queue

    from src.core.celery_app import celery_app

    name = MIFORGE_TASKS[0]
    plain = _queues_of_the_miforge_tasks()
    expanded = dict(celery_app.conf.task_routes)
    expanded[name] = {**expanded[name], "queue": Queue(expanded[name]["queue"] if isinstance(
        expanded[name]["queue"], str) else expanded[name]["queue"].name)}
    monkeypatch.setattr(celery_app.conf, "task_routes", expanded)
    assert _queues_of_the_miforge_tasks() == plain and all(isinstance(q, str) for q in plain)
