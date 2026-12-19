"""What `gpu_preflight` reads from miForge, held to miForge's OWN code (046 MF6, FTASKS 13.9).

`gpu_ops.miforge_block` asks miForge's run list twice, `GET /api/v1/runs?status=running|pending&limit=<RUN_PAGE>`, and
counts by its `total` (MF6 Q5). Its unit tests answer from a fake (`test_mcp_gpu_ops.py`), which the fake check holds to
the vendored contract; this file holds the request itself to the miForge checkout `sibling_repos.miforge_repo()` finds:

* `GET /api/v1/runs` is a route of miForge's live `/api/v1` router and takes `status` and `limit` (its OpenAPI);
* `limit=RUN_PAGE` is within miForge's `MAX_LIMIT` (a larger one is miForge's 422, and the preflight goes dark);
* `running` and `pending` are miForge's run statuses (`RUN_STATUSES`), so neither read is refused as unknown.

Loud skip without miForge; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` (or the suite-wide switch).

Control (0xcc/reviews/train_w1_2026-11-28.md, part 2): `RUN_PAGE = 201` → test_the_page_is_within_miforges_limit red.
"""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo
from tests.support.sibling_env import sibling_modules  # noqa: E402
from tests.support.sibling_repos import miforge_repo


@contextmanager
def miforge():
    src = miforge_repo() / "backend" / "src"
    if not (src / "api" / "v1" / "endpoints" / "runs_index.py").is_file():
        message = (f"miForge's run list is not at {src} (set MIFORGE_REPO to a miForge checkout). Skipping is "
                   f"expected on the public mirror; set {REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    # A scrubbed environment and an empty working directory (debt2 item 3): miForge reads `.env` from the cwd.
    with sibling_modules(src):
        from fastapi import FastAPI

        import api.v1.endpoints.runs_index as runs_index
        import models.run as run_model
        from api.v1.router import api_v1_router

        app = FastAPI()
        app.include_router(api_v1_router)
        yield SimpleNamespace(paths=app.openapi()["paths"], runs_index=runs_index, run_model=run_model)


def test_the_run_list_route_takes_the_preflights_parameters():
    with miforge() as forge:
        route = forge.paths.get("/api/v1/runs", {}).get("get")
    assert route is not None, "miForge serves no GET /api/v1/runs"
    names = {p["name"] for p in route.get("parameters", []) if p.get("in") == "query"}
    assert {"status", "limit"} <= names, sorted(names)


def test_the_page_is_within_miforges_limit():
    from src.mcp_server.tools.gpu_ops import RUN_PAGE

    with miforge() as forge:
        assert RUN_PAGE <= forge.runs_index.MAX_LIMIT, (RUN_PAGE, forge.runs_index.MAX_LIMIT)


def test_both_statuses_the_preflight_asks_for_are_miforges():
    with miforge() as forge:
        statuses = set(forge.run_model.RUN_STATUSES)
    assert {"running", "pending"} <= statuses, sorted(statuses)
