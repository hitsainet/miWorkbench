"""057 FR-057.17 to .19, .49: the steering documents published in push 057-A.

* The three schemas and `steering-document-cases.json` are regenerated from `src/schemas/steering_documents.py`
  and `tests/support/make_steering_contracts.py` and must equal the committed bytes.
* Every case runs through miWorkbench's reader (`read_steering_document`) and the sensing rule, against its
  `expect` (the shared outcome, or `expect.miworkbench`); numbers compare with the file's tolerance.
* `old_reader`: miServer's readers at `9077b6d2` (copied byte for byte into `tests/fixtures/miserver_v1/`, digests
  checked) must raise on each v2 document. If `old_reader_profile` stops refusing, CROSS_CHAIN_LOG X58 reopens.
* Every case validates against its published schema.

Regenerate: `MIWORKBENCH_WRITE_CONTRACTS=1 pytest tests/unit/test_steering_document_cases.py`.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np
import pydantic
import pytest
from pydantic import BaseModel, Field

from src.schemas.steering_documents import read_steering_document
from src.services.steering_scope import SteeringRefusal, sensing_threshold
from tests.support import make_steering_contracts as gen
from tests.support.sibling_repos import MISERVER_PACKAGE

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "miserver_v1"
CASES = json.loads((gen.SCHEMAS / gen.CASES_FILE).read_text())
TOL = CASES["tolerance"]


@pytest.mark.parametrize("name", sorted(gen.all_files()))
def test_committed_file_is_the_generators(name):
    text = gen.all_files()[name]
    if os.environ.get("MIWORKBENCH_WRITE_CONTRACTS") == "1":
        (gen.SCHEMAS / name).write_text(text)
    assert (gen.SCHEMAS / name).read_text() == text, f"regenerate {name} with MIWORKBENCH_WRITE_CONTRACTS=1"


def _mine(case) -> dict:
    e = case["expect"]
    return e["miworkbench"] if "miworkbench" in e else e


def _close(got, want) -> bool:
    return np.allclose(np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64),
                       atol=TOL["atol"], rtol=TOL["rtol"])


@pytest.mark.parametrize("case", CASES["cases"], ids=[c["id"] for c in CASES["cases"]])
def test_case_on_miworkbench(case):
    want = _mine(case)
    try:
        if case["group"] == "sensing":
            i = case["input"]
            got = {"outcome": "accepted", "theta": sensing_threshold(i["max_activation"], epsilon=i["epsilon"],
                                                                     floor=i["floor"])}
        else:
            r = read_steering_document(case["document"])
            got = {"outcome": "accepted", "effective_strengths": r.effective_strengths}
    except SteeringRefusal as e:
        got = {"outcome": "refused", "code": e.code}
    assert got["outcome"] == want["outcome"], (case["id"], got)
    if want["outcome"] == "refused":
        assert got["code"] == want["code"]
    for key in ("effective_strengths", "theta"):
        if key in want:
            assert _close(got[key], want[key]), (case["id"], key, got[key])


def test_the_runner_fails_a_number_outside_the_files_tolerance():
    """Behavioural tolerance guard (review M4): an expected strength moved by 3 x (atol + rtol*|v|) must fail."""
    v = 150.0
    assert _close([v], [v])
    assert not _close([v + 3 * (TOL["atol"] + TOL["rtol"] * v)], [v])


def test_every_group_has_cases_and_a_check():
    groups = {c["group"] for c in CASES["cases"]}
    assert groups == set(CASES["groups"]) == {"sign", "range", "scope", "unit", "old_reader", "sensing"}


# ── old readers (miServer at 9077b6d2) ─────────────────────────────────────────

def _verified(name: str) -> str:
    src = json.loads((FIX / "SOURCES.json").read_text())["files"][name]
    data = (FIX / name).read_bytes()
    assert hashlib.sha256(data).hexdigest() == src["sha256"], f"{name} is not miServer's bytes"
    return data.decode()


def _old_readers() -> dict:
    cluster_ns: dict[str, Any] = {"__name__": "miserver_v1_cluster"}
    exec(compile(_verified("cluster.py.txt"), "miserver_v1/cluster.py", "exec"), cluster_ns)
    circuit_src = _verified("circuit.py.txt").replace(
        f"from {MISERVER_PACKAGE}.api.schemas.cluster import", "from miserver_v1_cluster import")
    import sys
    import types
    mod = types.ModuleType("miserver_v1_cluster")
    mod.__dict__.update(cluster_ns)
    sys.modules["miserver_v1_cluster"] = mod
    try:
        circuit_ns: dict[str, Any] = {"__name__": "miserver_v1_circuit"}
        exec(compile(circuit_src, "miserver_v1/circuit.py", "exec"), circuit_ns)
    finally:
        sys.modules.pop("miserver_v1_cluster", None)
    tree = ast.parse(_verified("profiles.py.txt"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ProfileImportRequest")
    # SAE_ID_MAX_LENGTH is 100 in miserver/api/schemas/common.py at 9077b6d2.
    prof_ns: dict[str, Any] = {"BaseModel": BaseModel, "Field": Field, "Any": Any, "SAE_ID_MAX_LENGTH": 100,
                               "__name__": "miserver_v1_profiles"}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), "miserver_v1/profiles.py", "exec"), prof_ns)
    for ns in (cluster_ns, circuit_ns, prof_ns):
        for v in ns.values():
            if isinstance(v, type) and issubclass(v, BaseModel) and v is not BaseModel:
                v.model_rebuild(_types_namespace=ns)
    return {"ClusterDefinitionV1": cluster_ns["ClusterDefinitionV1"],
            "CircuitDefinitionV1": circuit_ns["CircuitDefinitionV1"],
            "ProfileImportRequest": prof_ns["ProfileImportRequest"]}


OLD = [c for c in CASES["cases"] if c["group"] == "old_reader"]


@pytest.mark.parametrize("case", OLD, ids=[c["id"] for c in OLD])
def test_old_reader_refuses(case):
    model = _old_readers()[case["old_reader"]["model"]]
    assert case["old_reader"]["outcome"] == "refused"
    with pytest.raises(pydantic.ValidationError):
        model.model_validate(case["document"])


def test_old_reader_still_reads_v1():
    """The copied readers are live: they accept a v1 document, so their refusals above mean something."""
    readers = _old_readers()
    readers["ClusterDefinitionV1"].model_validate(gen.cluster_v1([(50.0, 1)]))
    readers["CircuitDefinitionV1"].model_validate(gen.circuit_v1())
    readers["ProfileImportRequest"].model_validate({"name": "flat", "steering": {}})


# ── published schemas ──────────────────────────────────────────────────────────

SCHEMA_OF = {"1": None}


@pytest.mark.parametrize("case", [c for c in CASES["cases"] if "document" in c and c.get("version") == "2"
                                  or c["id"] == "old_reader_profile"],
                         ids=lambda c: c["id"])
def test_v2_documents_validate_against_their_schema(case):
    doc = case["document"]
    name = ("steering-definition-v1.json" if "schema" in doc else
            "cluster-definition-v2.json" if doc["kind"].endswith("cluster-definition") else
            "circuit-definition-v2.json")
    schema = json.loads((gen.SCHEMAS / name).read_text())
    errors = list(jsonschema.Draft202012Validator(schema).iter_errors(doc))
    shape_refused = case["group"] in ("scope", "unit") and _mine(case)["outcome"] == "refused" \
        and doc["steering"]["scope" if case["group"] == "scope" else "strength_unit"] not in (
            "image_token", "residual_norm_relative")
    assert bool(errors) == shape_refused, (case["id"], [e.message for e in errors][:3])


def test_steering_definition_has_exactly_two_top_level_keys():
    schema = json.loads((gen.SCHEMAS / "steering-definition-v1.json").read_text())
    root = schema["$defs"][schema["$ref"].rsplit("/", 1)[1]]
    assert set(root["properties"]) == {"schema", "definition"}
    assert root.get("additionalProperties") is False
    assert set(gen.steering_definition()) == {"schema", "definition"}


SENSING = [c for c in CASES["cases"] if c["group"] == "sensing"]


@pytest.mark.parametrize("case", SENSING, ids=[c["id"] for c in SENSING])
def test_sensing_case_on_the_capture_threshold(case):
    """057 FR-057.49 (M4b): the capture's `_event_threshold` reads the same cases. A refused case either refuses
    the layer (no maximum: `sensing_threshold_missing`) or gives the feature no threshold (maximum not positive:
    infinite, so it stores no event). Never the 0.01 floor in place of a maximum."""
    import torch

    from src.services.circuit_capture_service import SensingThresholdMissing, _event_threshold

    i, want = case["input"], _mine(case)
    z = torch.zeros(1, 1)
    pm = None if i["max_activation"] is None else torch.tensor([float(i["max_activation"])])
    try:
        theta = float(_event_threshold(z, pm, i["epsilon"], i["floor"], layer=7)[0])
        got = {"outcome": "refused", "code": "sensing_threshold_missing"} if theta == float("inf") else \
            {"outcome": "accepted", "theta": theta}
    except SensingThresholdMissing as e:
        assert e.layer == 7
        got = {"outcome": "refused", "code": e.code}
    assert got["outcome"] == want["outcome"], (case["id"], got)
    if want["outcome"] == "refused":
        assert got["code"] == want["code"]
    else:
        assert _close(got["theta"], want["theta"]), (case["id"], got)
