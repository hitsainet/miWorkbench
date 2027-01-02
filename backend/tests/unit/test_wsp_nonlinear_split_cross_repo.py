"""071 review R1 (2026-12-28): the nonlinear scorer against miForge's OWN split protocol (FTDD Amendment A1).

miForge cuts a run's request into calls (`wsp.evaluate.split_request`): the first always carries parent, candidate, the
permuted control and every baseline (D52b, even past a lower cap), then numbered controls up to `cap`; each later call carries
`parent` and up to `cap - 1` more heads. It then joins the answers (`merge_answers`), which refuses calls that scored
different rows or scored `parent` differently. The scorer's tests build their continuation calls by hand; this file
runs miForge's real functions (taken from the miForge checkout `tests/support/sibling_repos.py` finds, never a copy)
on a real `mlp_probe` bundle, at the nonlinear kind's own cap (`NONLINEAR_MAX_HEADS_PER_CALL`), so the two sides of
the protocol cannot drift apart unseen:

* every call validates against the published `nonlinear_request` part (what miForge's client checks before sending);
* every call is scored (none is refused), the first one with the candidate bound locally;
* miForge's `merge_answers` joins the answers into one, holding every head's scores on every scored set.

The two functions are pure (typing only), so they are compiled from miForge's source by name; a missing function FAILS
(never a silent pass). Loud skip without miForge; fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1`.
"""
from __future__ import annotations

import ast
from typing import Any

import pytest

pytest.importorskip("datasets")

from src.services import nonlinear_wsp_score as nws  # noqa: E402
from tests.support.cross_repo import REQUIRE_NEW, require_cross_repo  # noqa: E402
from tests.support.sibling_repos import miforge_repo  # noqa: E402
from tests.support.wsp_nonlinear_score import baselines_of, mlp_patch, patch_body, request  # noqa: E402
from tests.support.wsp_nonlinear_world import (  # noqa: E402,F401 (fixtures)
    mlp_built,
    mlp_captures,
    mlp_gate_on,
    mlp_probe,
    mlp_world,
)
from tests.support.wsp_pipeline import (  # noqa: E402,F401 (fixtures)
    arrow_dataset,
    heldout_arrow,
    monkeypatch_module,
    pipeline_db,
    tiny_lm,
    tiny_tokenizer,
    wsp_data_dir,
)

FUNCTIONS = ("split_request", "merge_answers")


def miforge_protocol() -> dict:
    """`{name: function}` for `FUNCTIONS`, compiled from miForge's `backend/src/wsp/evaluate.py`."""
    path = miforge_repo() / "backend" / "src" / "wsp" / "evaluate.py"
    if not path.is_file():
        message = (f"miForge's evaluate module is not at {path} (set MIFORGE_REPO to a miForge checkout). Skipping is "
                   f"expected on the public mirror; set {REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    missing = sorted(set(FUNCTIONS) - {node.name for node in found})
    assert not missing, f"miForge's evaluate.py no longer defines {missing}: re-read the split protocol (FTDD A1)"
    namespace: dict = {"Any": Any}
    exec(compile(ast.Module(body=found, type_ignores=[]), str(path), "exec"), namespace)  # noqa: S102
    return {name: namespace[name] for name in FUNCTIONS}


@pytest.fixture(autouse=True)
def gate_on():
    from src.core import runtime_settings

    runtime_settings.apply({"wsp_mlp_enabled": True})
    yield
    runtime_settings.reset()


@pytest.fixture
def bundle(mlp_built):
    row, result = mlp_built
    assert row.status == "ready", (row.error, result)
    return row


def test_a_run_split_by_miforge_is_scored_call_by_call_and_merges(pipeline_db, bundle):
    from jsonschema import Draft202012Validator

    from src.models.wsp import WspHeldoutRowHead
    from src.schemas.wsp_scoring import NONLINEAR_MAX_HEADS_PER_CALL, scoring_contract

    protocol = miforge_protocol()
    pipeline_db.query(WspHeldoutRowHead).delete()
    pipeline_db.commit()

    # miForge's order (`build_nonlinear_request`): parent, candidate, control, every fitted baseline, then controls.
    candidate, candidate_npz, _ = mlp_patch(bundle, entries=[0])
    control, control_npz, _ = mlp_patch(bundle, entries=[1], delta=-0.25)
    numbered = []
    for n in range(1, 13):
        manifest, npz, _ = mlp_patch(bundle, entries=[n + 1], delta=0.25 if n % 2 else -0.25)
        numbered.append({"label": f"control:{n}", "patch": patch_body(manifest, npz)})
    heads = [{"label": "parent"}, {"label": "candidate", "patch": patch_body(candidate, candidate_npz)},
             {"label": "control", "patch": patch_body(control, control_npz)}, *baselines_of(bundle), *numbered]
    whole = request(bundle, heads[:1], patch_sha256_=candidate["patch_sha256"]).model_dump(mode="json")
    whole["heads"] = heads
    assert len(heads) > NONLINEAR_MAX_HEADS_PER_CALL   # the run needs a continuation call

    calls = protocol["split_request"](whole, NONLINEAR_MAX_HEADS_PER_CALL)
    assert len(calls) == 2 and "candidate" not in [h["label"] for h in calls[1]["heads"]]
    validator = Draft202012Validator(scoring_contract()["nonlinear_request"])
    answers = []
    for call in calls:
        assert sorted(e.message for e in validator.iter_errors(call)) == []
        answers.append(nws.score_request(pipeline_db, request(bundle, call["heads"],
                                                              patch_sha256_=candidate["patch_sha256"])))
    merged = protocol["merge_answers"](answers)
    assert isinstance(merged, dict), merged   # a string is miForge's reason the calls are not one answer
    labels = [h["label"] for h in heads]
    scored = [s for s in merged["sets"] if s.get("scores") is not None]
    assert scored, "no held-out set carried scores"
    for one in merged["sets"]:
        assert sorted(one["bars"]) == sorted(labels), one["name"]
    for one in scored:
        assert sorted(one["scores"]) == sorted(labels), one["name"]
