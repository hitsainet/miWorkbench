"""ENH-010 044 FR-11 (FTASKS 12.2, 12.3; train W-2): every route `services/miforge_wsp_client.py` calls is a route of
miForge's OWN live `/api/v1` router, with that method — read from the miForge checkout `tests/support/sibling_repos.py`
finds (never a copy), so a renamed or removed miForge route goes red here rather than answering 404 in production.

The header's EFFECT (a start with it is a pending approval, without it a run) is FTASKS 12.4's cross-repo test, which
needs miForge's app on its own database and is not built here (recorded in the W-2 record).

Loud skip without miForge; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` (or the suite-wide switch).
Control: misspell one route constant (`/wsp/runs/{run_id}/recor`) → red.
"""
from __future__ import annotations

from tests.unit.test_wsp_import_by_candidate_cross_repo import miforge  # noqa: F401 (the shared loader)


def test_every_client_route_is_a_miforge_route_with_its_method():
    from src.services import miforge_wsp_client as mc

    assert len(mc.ROUTES) == 13
    with miforge() as forge:
        for name, (method, template) in mc.ROUTES.items():
            path = mc.API_PREFIX + template
            assert path in forge.paths, (name, path, sorted(p for p in forge.paths if "/wsp/" in p or "approv" in p))
            assert method.lower() in forge.paths[path], (name, path, sorted(forge.paths[path]))

