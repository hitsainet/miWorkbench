"""Every miForge read is visible to the one route walker and is a route of miForge's vendored contract (046 MF6,
FR-046.32), and the reader checks what each one answers at run time (FR-046.34, operator decision Q3).

* `route_map.tool_routes()` records exactly one miForge route for `gpu_preflight` and four for
  `import_wsp_candidate`; none is `GET /api/v1{}` (F4: `forge.get(f"/api/v1{path}")` was a path no guard could check).
* `wsp.FORGE_SUMMARY` / `FORGE_DOCUMENTS` (the cross-repo test's names) are the walker's paths.
* Each read matches a key of `miforge-answers-v1.json` by template, and those keys are exactly the entries the
  reader compiles a validator for (`miforge_client.READS`).
* The compiled checks are built when the server registers the tools, once, and the reader's strict form is the
  backend's (`src.api.contract_tools.strict_form`, which the MCP pod cannot import).

Controls (0xcc/reviews/train_w1_2026-11-28.md, part 2):
  restore `forge.get(f"/api/v1{path}")` in `wsp._forge_get`          → test_the_walker_sees_every_miforge_read red
  plant `/api/v1/wsp/candidates/{}/nope` among the reads              → test_every_miforge_read_is_a_contract_route red
  remove `answer_checks()` from `gpu_ops.register` and `wsp.register` → test_the_checks_are_built_at_registration red
  `MiForgeReader.get` skips `self.checks.check`                       → test_mcp_gpu_ops / test_wsp_tools_registered NCs red
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from src.mcp_server.route_map import normalise, tool_routes

CONTRACT = Path(__file__).resolve().parents[2] / "src" / "mcp_server" / "vendored" / "miforge-answers-v1.json"


def _reads() -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for name, routes in tool_routes().items():
        for product, method, path in routes:
            if product == "miforge":
                out.setdefault(name, set()).add(f"{method} {normalise(path)}")
    return out


def test_the_walker_sees_every_miforge_read():
    assert _reads() == {
        "gpu_preflight": {"GET /api/v1/runs"},
        "import_wsp_candidate": {"GET /api/v1/wsp/candidates/{}", "GET /api/v1/wsp/candidates/{}/run-document",
                                 "GET /api/v1/wsp/candidates/{}/patch/patch.json",
                                 "GET /api/v1/wsp/candidates/{}/patch/edit.npz"},
        # 056 FR-3 (2026-12-21): the J-Lens import by candidate id reads the summary and the two JSON documents through
        # `resolve_candidate_documents` (tools/wsp.py, followed across modules by the walker); it NEVER reads
        # `edit.npz` itself: the id travels and miWorkbench's backend fetches the arrays (the 1 MiB body cap).
        "import_jlens_wsp_candidate": {"GET /api/v1/wsp/candidates/{}", "GET /api/v1/wsp/candidates/{}/run-document",
                                       "GET /api/v1/wsp/candidates/{}/patch/patch.json"},
    }
    assert not [r for routes in tool_routes().values() for r in routes if normalise(r[2]).startswith("/api/v1{}")]


def test_the_cross_repo_names_are_the_walkers_paths():
    from src.mcp_server.tools import wsp

    named = {normalise("/api/v1" + p) for p in (wsp.FORGE_SUMMARY, *wsp.FORGE_DOCUMENTS.values())}
    assert {f"GET {p}" for p in named} == _reads()["import_wsp_candidate"]


def _matching(read: str, keys: list[str]) -> list[str]:
    method, path = read.split(" ", 1)
    out = []
    for key in keys:
        k_method, k_path = key.split(" ", 1)
        pattern = "^" + "/".join("[^/]+" if part.startswith("{") else re.escape(part)
                                 for part in k_path.split("/")) + "$"
        if k_method == method and re.match(pattern, path.replace("{}", "x")):
            out.append(key)
    return out


def test_every_miforge_read_is_a_contract_route():
    from src.mcp_server.miforge_client import READS

    keys = list(json.loads(CONTRACT.read_text(encoding="utf-8"))["responses"])
    matched: set[str] = set()
    for reads in _reads().values():
        for read in reads:
            found = _matching(read, keys)
            assert len(found) == 1, (read, found)
            matched |= set(found)
    assert matched == set(READS), (sorted(matched), READS)


def test_the_checks_are_built_at_registration():
    """The compiled validators exist once the server is BUILT, before any tool is called (built once, at start)."""
    from src.mcp_server import miforge_client
    from tests.support import mcp_drive

    for category in ("jobs", "wsp"):
        miforge_client.answer_checks.cache_clear()
        mcp_drive.build_category(category)
        assert miforge_client.answer_checks.cache_info().currsize == 1, category
        checks = miforge_client.answer_checks()
        assert set(key for key, _status in checks.validators) == set(miforge_client.READS)


def test_the_readers_strict_form_is_the_backends():
    from src.api.contract_tools import strict_form as backend_strict_form
    from src.mcp_server.miforge_client import strict_form

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    assert strict_form(contract) == backend_strict_form(contract)
    for path in sorted((CONTRACT.parents[2] / "schemas" / "vendored").glob("miforge-wsp-*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        assert strict_form(document) == backend_strict_form(document), path.name


def test_a_binary_alternative_is_not_parsed_and_a_non_json_body_is_refused():
    import httpx
    import pytest

    from src.mcp_server.miforge_client import ContractMismatch, answer_checks

    checks = answer_checks()
    npz = httpx.Request("GET", "http://miforge.invalid/api/v1/wsp/candidates/wspc_0123456789ab/patch/edit.npz")
    checks.check("t", httpx.Response(200, content=b"PK\x03\x04 arrays", request=npz))  # declared octet-stream
    runs = httpx.Request("GET", "http://miforge.invalid/api/v1/runs")
    with pytest.raises(ContractMismatch, match="not JSON"):
        checks.check("t", httpx.Response(200, content=b"<html>", request=runs))
    with pytest.raises(ContractMismatch, match="not one this server reads"):
        checks.check("t", httpx.Response(200, json={}, request=httpx.Request("GET", "http://miforge.invalid/api/v1/x")))
    checks.check("t", httpx.Response(404, json={"error": {}}, request=runs))  # a refusal is the tool's to read


def test_an_answer_reaching_a_document_this_image_lacks_is_refused_not_raised(tmp_path):
    """The run document's schema is a pinned document read from `src/schemas/vendored/`; an image without it cannot
    judge the answer, so the answer is refused (`contract_mismatch`), never an unhandled error."""
    import httpx
    import pytest

    from src.mcp_server.miforge_client import AnswerChecks, ContractMismatch
    from tests.support.miforge_fakes import candidate

    whole = candidate("wspc_31853e0db322", "wsp_c142ae55c756", "b" * 64)
    request = httpx.Request("GET", "http://miforge.invalid/api/v1/wsp/candidates/wspc_31853e0db322/run-document")
    AnswerChecks().check("t", httpx.Response(200, json=whole["run"], request=request))  # with the documents: fine
    with pytest.raises(ContractMismatch, match="does not hold"):
        AnswerChecks(document_dir=tmp_path).check("t", httpx.Response(200, json=whole["run"], request=request))
