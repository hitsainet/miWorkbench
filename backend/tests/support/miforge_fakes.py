"""miForge answers in the shapes its contract declares (`vendored/miforge-answers-v1.json`, MF6), for tests that fake
the two miForge readers (`gpu_preflight`, `import_wsp_candidate`). Since MF6 every fake miForge 2xx is judged against
that contract's STRICT form (`tests/support/contract_fakes.py`: an undeclared key fails here), and the reader itself
refuses an answer that breaks the contract (`src/mcp_server/miforge_client.py`, operator decisions Q3 and
MF6-STRICTNESS: a missing required key or a wrong type; an undeclared key only logs and counts at run time), so a
partial fake fails twice.

* `run_row(run_id, status)`: one whole `RunRow`.
* `runs_answer(rows, status, total=None)`: a whole `GET /api/v1/runs` answer (`RunListRunsAnswer`).
* `reader(url, handler, tool, off_contract=None)`: a real `MiForgeReader` over a fake transport.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Optional

import httpx

CONTRACT = Path(__file__).resolve().parents[2] / "src" / "mcp_server" / "vendored" / "miforge-answers-v1.json"


@functools.lru_cache(maxsize=1)
def contract() -> dict[str, Any]:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def run_row(run_id: str, status: str, run_type: str = "lora_sft", **overrides: Any) -> dict[str, Any]:
    row = {"run_id": run_id, "status": status, "run_type": run_type, "created_at": "2026-11-28T00:00:00Z",
           "finished_at": None, "archived_at": None, "failure_code": None, "last_step": None, "stop_reason": None,
           # miForge answers revision 19 (ENH-018 028): every run row carries its math-fix label.
           "math_fix_version": "enh018-028", "computed_before_label": None}
    row.update(overrides)
    return row


def runs_answer(rows: list[dict[str, Any]], status: str, total: Optional[int] = None, limit: int = 200) -> dict:
    return {"runs": rows, "total": len(rows) if total is None else total, "limit": limit, "offset": 0,
            "statuses": [status], "run_types": [], "include_archived": False}


def answer(key: str, http_status: str = "200", **overrides: Any) -> Any:
    """A complete answer for one of miForge's routes (`key` is the contract's `"<METHOD> <path>"`), every property of
    its first non-null alternative filled; `overrides` on top."""
    from tests.support.answer_samples import sample

    value = sample(contract()["responses"][key][http_status], contract())
    if isinstance(value, dict):
        value = {**value, **overrides}
    return value


def reader(url: str, handler: Any, tool: str, off_contract: Optional[str] = None) -> Any:
    """A real `MiForgeReader` (its run-time contract check included) whose transport answers from `handler`."""
    from src.mcp_server.miforge_client import MiForgeReader
    from tests.support.mcp_drive import transport_for

    built = MiForgeReader(url, 8.0, tool=tool)
    built._http = httpx.AsyncClient(base_url=url, transport=transport_for(handler, off_contract))  # noqa: SLF001
    return built


def candidate(candidate_id: str, run_id: str, bundle_sha256: str, verdict: str = "regressed") -> dict[str, Any]:
    """One WHOLE miForge candidate, as its `wsp_candidates` routes serve it (MF6 F7): a sparse patch manifest and its
    `edit.npz` (`tests/support/wsp_candidate.sparse_patch`, validated against the vendored patch schema), the run
    document that carries it (`run_document`, validated against the vendored run schema; its `candidate_id` and
    `run_sha256` set to this candidate's), and the candidate summary (`WspCandidateGetCandidateAnswer`, whole).
    Returns `{summary, run, manifest, npz}`."""
    from types import SimpleNamespace

    import numpy as np

    from src.services.wsp_import import run_sha256_of, validate_run_document
    from src.services.wsp_patch import WspTensor
    from tests.support.wsp_candidate import CREATED_AT, run_document, sparse_patch

    bundle = SimpleNamespace(bundle_sha256=bundle_sha256, id="wsb_9",
                             manifest={"heldout_ref": {"sets": [{"name": "heldout_a", "role": "eval", "rows": 10}]}})
    base = {"weight": WspTensor("float32", np.zeros(8, dtype=np.uint32))}
    manifest, npz, _ = sparse_patch(bundle, base, entries=[1, 3], run_id=run_id)
    run = run_document(bundle, manifest, run_id=run_id, verdict=verdict)
    run["candidate_id"] = candidate_id
    run["run_sha256"] = run_sha256_of(run)
    run = validate_run_document(run)
    summary = {"candidate_id": candidate_id, "run_id": run_id, "parent": {"kind": "bundle", "ref": bundle_sha256},
               "bundle_base_sha256": bundle_sha256, "patch_sha256": manifest["patch_sha256"],
               "changed_entries": manifest["changed_entries_total"], "tensors": manifest["tensors"],
               "created_at": CREATED_AT,
               "verdict": {"verdict_id": run["verdict"]["verdict_id"], "value": verdict, "standing": verdict,
                           "confirmed_by": [], "math_fix_version": "enh018-028",
                           # miForge answers revision 27 (A2 D32): the not-blind flags, empty when blind.
                           "computed_before_label": None, "not_blind": []},
               # miForge answers revision 57 (034-B, 2026-12-28): the evaluate miForge runs itself; none recorded.
               "evaluate_request": None}
    return {"summary": summary, "run": run, "manifest": manifest, "npz": npz}
