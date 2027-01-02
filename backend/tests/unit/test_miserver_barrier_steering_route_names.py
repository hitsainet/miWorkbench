"""ENH-019 070-C (FTASKS 14.3; the `test_miforge_wsp_route_names.py` pattern): every route the four barrier-steering
relays call is a route of miServer's OWN app, with that method — read from the miServer checkout's `app.openapi()`
(never a copy), so a renamed or removed miServer 056 route goes red here rather than answering 404 in production.

The paths are not restated: each relay is DRIVEN against a recording stub and the path it actually sent is the one
checked, so the pin follows the wiring.

Skips loudly ONLY when the sibling is absent (the public mirror); fails under MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1.
A checkout that is present but does not serve the routes FAILS: until miServer 056 is merged there this test is red
locally and in CI's cross-repo job, by design.
Control: point one relay at a wrong path → red.
"""
from __future__ import annotations

import json
import subprocess
import sys

import pytest

from src.services.miserver_read import normalise_path
from tests.support.cross_repo import require_cross_repo
from tests.support.sibling_repos import miserver_package, miserver_python, miserver_repo
from tests.unit.test_mcp_miserver_barrier_steering import TOOLS, _call, _MiServer, _registered

ARGS = {"miserver_preview_barrier_steering": {"probe_id": "pr_b1", "alpha": 0.05},
        "miserver_arm_barrier_steering": {"probe_id": "pr_b1", "alpha": 0.05},
        "miserver_disarm_barrier_steering": {"probe_id": "pr_b1"},
        "miserver_barrier_steering_status": {},
        "miserver_barrier_steering_captures": {"probe_id": "pr_b1", "limit": 5}}


def _sent() -> dict[str, tuple[str, str]]:
    """tool → (method, normalised path) it sends, by driving it."""
    out = {}
    for name in TOOLS:
        fake = _MiServer(body={})
        mcp, _ = _registered(fake)
        _call(mcp, name, **ARGS[name])
        assert len(fake.seen) == 1, (name, fake.seen)
        method, path, _params, _body = fake.seen[0]
        out[name] = (method.lower(), normalise_path(path.replace("pr_b1", "{probe_id}")))
    return out


def _miserver_paths() -> dict[str, set[str]]:
    repo = miserver_repo()
    pkg = miserver_package(repo)
    if pkg is None:
        message = (f"miServer is not checked out at {repo} (set MISERVER_REPO). Expected on the public mirror; "
                   "MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1 makes it fail.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    code = (f"import json; from {pkg}.main import create_app; app = create_app(); "
            "print(json.dumps({p: sorted(v) for p, v in app.openapi()['paths'].items()}))")
    python = miserver_python(repo)
    interpreter = str(python) if python.is_file() else sys.executable
    out = subprocess.run([interpreter, "-c", code], cwd=repo, capture_output=True, text=True, timeout=180)
    assert out.returncode == 0, f"miServer's app at {repo} could not be imported: {out.stderr.strip()[-500:]}"
    return {normalise_path(p): set(m) for p, m in json.loads(out.stdout.splitlines()[-1]).items()}


def test_the_relays_send_056s_paths():
    """In-repo pin (no sibling needed): miServer 056 FPRD FR-056.4, .7 (preview, 070 debt TD-056-1), .28, .43, .59."""
    assert _sent() == {
        "miserver_preview_barrier_steering": ("get", "/api/probes/{}/steer/preview"),
        "miserver_arm_barrier_steering": ("post", "/api/probes/{}/steer"),
        "miserver_disarm_barrier_steering": ("post", "/api/probes/{}/steer/disarm"),
        "miserver_barrier_steering_status": ("get", "/api/probes/steering"),
        "miserver_barrier_steering_captures": ("get", "/api/probes/steering/captures"),
    }


def test_every_relay_route_is_a_miserver_route_with_its_method():
    served = _miserver_paths()
    missing = [f"{name}: {m.upper()} {p}" for name, (m, p) in _sent().items() if m not in served.get(p, set())]
    assert not missing, (f"miServer at {miserver_repo()} does not serve {missing} (miServer 056 not merged there?)",
                         sorted(p for p in served if p.startswith("/api/probes")))
