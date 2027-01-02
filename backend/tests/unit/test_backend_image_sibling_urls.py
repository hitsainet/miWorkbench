"""Every container that runs the backend image has the sibling URLs (found live 2026-12-19).

`k8s/base/backend.yaml` set `MISERVER_API_URL` on the `backend` container only, so `run_jlens_consumer_checks`, which
runs in a Celery worker, reported not_run "MISERVER_API_URL is not set". The URLs now come from ONE ConfigMap
(`k8s/base/sibling-urls.yaml`) by `envFrom`; this test reads every manifest kustomize deploys and fails when any
container of the backend image (API, each worker, beat, MCP) lacks one of them, or sets one per container (a second
source that would drift). Control: delete the envFrom from one worker -> red.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from tests.support.k8s_env import BASE, container_env

IMAGE = "hitsai/miworkbench-backend"
URLS = {
    "MISERVER_API_URL": "http://miserver-backend.miserver.svc.cluster.local:8000",
    "MIDATAWORKS_API_URL": "http://midataworks-backend.midataworks.svc.cluster.local:8000",
    "MIFORGE_API_URL": "http://miforge-backend.miforge.svc.cluster.local:8000",
}


def _deployed_files() -> list[Path]:
    kust = yaml.safe_load((BASE / "kustomization.yaml").read_text(encoding="utf-8"))
    return [BASE / name for name in kust["resources"]]


def _backend_containers():
    for path in _deployed_files():
        for doc in yaml.safe_load_all(path.read_text(encoding="utf-8")):
            if not isinstance(doc, dict) or doc.get("kind") not in ("Deployment", "StatefulSet", "CronJob", "Job"):
                continue
            spec = doc.get("spec") or {}
            if doc["kind"] == "CronJob":
                spec = (spec.get("jobTemplate") or {}).get("spec") or {}
            pod = (spec.get("template") or {}).get("spec") or {}
            for c in pod.get("containers") or []:
                if str(c.get("image", "")).split(":")[0] == IMAGE:
                    yield f"{path.name}:{doc['metadata']['name']}/{c['name']}", c


CONTAINERS = dict(_backend_containers())


def test_the_backend_image_runs_in_the_expected_containers():
    # the walk found the API, beat, MCP and the workers (a walk that matched nothing would assert nothing)
    names = {k.rsplit("/", 1)[1] for k in CONTAINERS}
    assert {"backend", "celery-worker", "celery-gpu-workers", "celery-worker-cpu", "celery-worker-blend",
            "celery-worker-wsp", "celery-worker-rules", "celery-beat", "mcp-server"} <= names, sorted(names)


@pytest.mark.parametrize("where", sorted(CONTAINERS))
def test_every_backend_image_container_has_every_sibling_url(where):
    env = container_env(CONTAINERS[where])
    assert {k: env.get(k) for k in URLS} == URLS, where


@pytest.mark.parametrize("where", sorted(CONTAINERS))
def test_the_urls_have_one_source(where):
    own = {e["name"] for e in CONTAINERS[where].get("env") or []}
    assert not own & set(URLS), (where, sorted(own & set(URLS)), "set them in k8s/base/sibling-urls.yaml only")
