"""The source of `docs/schemas/model-weights-identity-cases.json` (050 FR-050.23, FTDD 4.4; ENH-016 BR-107).

miWorkbench publishes the weights identity object (its JSON Schema `$defs`, generated from
`jlens_identity.WeightsIdentity`) and the comparison cases every app runs through its own comparer: miServer (feature
046) and miForge (feature 024) vendor the file byte-identically. `document()` builds it; the pin test
(`tests/unit/test_model_weights_identity_cases.py`) regenerates it, compares bytes, and runs every case through
`jlens_identity.compare`.

The identities below are fixtures: example repository ids and hex strings, no real model.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .jlens_identity import HUB_IDENTIFIED_BY_REVISION, INSTANTIATED, UNQUANTIZED, WeightsIdentity

VERSION = 1

REV_A = "a1" * 20
REV_B = "b2" * 20
SHA_X = "c3" * 32
SHA_Y = "d4" * 32
SHA_BASE_MANIFEST = "e5" * 32


def _id(**over: Any) -> Dict[str, Any]:
    """A plain Hub load, as miWorkbench records one at fit, with `over` applied."""
    base: Dict[str, Any] = {
        "repo_id": "example-org/example-model", "revision": REV_A, "quantization": "FP16", "dtype": "bfloat16",
        "origin": "hub", "weights_sha256": None, "base": None, "commits_since_load": 0,
        "unrecorded": {"weights_sha256": HUB_IDENTIFIED_BY_REVISION},
    }
    base.update(over)
    WeightsIdentity.model_validate(base)  # every case identity is a valid object
    return base


def _checkpoint(sha: str, **over: Any) -> Dict[str, Any]:
    """A miForge checkpoint: identified by its weights digest, revision not recorded, `base` null (the schema keeps
    `base` for an adapter or merge; miForge's golden checkpoint records none)."""
    return _id(revision=None, origin="checkpoint", weights_sha256=sha, base=None,
               unrecorded={"revision": "revision_unrecorded"}, **over)


#: miForge's golden (miForge 024 FR-024.4, `docs/schemas/examples/weights-identity/expected-identity.json`, key
#: `checkpoint`, written 2026-12-09): the identity of its committed tiny checkpoint at rest, value for value.
#: `test_model_weights_identity_cases.py` compares it with miForge's file when the sibling checkout is present.
MIFORGE_GOLDEN_CHECKPOINT: Dict[str, Any] = {
    "repo_id": "miforge-fixtures/tiny-llama", "revision": None, "quantization": None, "dtype": "bfloat16",
    "origin": "checkpoint", "weights_sha256": "e9ee2cd57b0d470609ba36606184088c7df9f437b2be6d3011f0678e042ea2c1",
    "base": None, "commits_since_load": 0,
    "unrecorded": {"quantization": UNQUANTIZED, "revision": "revision_unrecorded"},
}
#: A Hub lens fitted on the checkpoint's base (the base's own commit, a fixture value).
GOLDEN_BASE_LENS: Dict[str, Any] = {
    "repo_id": "miforge-fixtures/tiny-llama", "revision": "f6" * 20, "quantization": "FP16", "dtype": "bfloat16",
    "origin": "hub", "weights_sha256": None, "base": None, "commits_since_load": 0,
    "unrecorded": {"weights_sha256": HUB_IDENTIFIED_BY_REVISION},
}


def _golden(**over: Any) -> Dict[str, Any]:
    """miForge's golden checkpoint with `over` applied (a load of it, as miServer would record one)."""
    body = {**MIFORGE_GOLDEN_CHECKPOINT, **over}
    WeightsIdentity.model_validate(body)
    return body


def _case(name: str, about: str, lens: Optional[Dict[str, Any]], current: Dict[str, Any], check: str,
          changed: List[str]) -> Dict[str, Any]:
    return {"name": name, "about": about, "lens": lens, "current": current,
            "expected": {"check": check, "changed": changed}}


CASES: List[Dict[str, Any]] = [
    _case("hub_equal", "the lens's Hub identity equals the loaded one", _id(), _id(), "match", []),
    _case("revision_differs", "the model was re-downloaded at another commit", _id(), _id(revision=REV_B),
          "stale", ["revision"]),
    _case("dtype_differs", "the same commit loaded at another dtype", _id(), _id(dtype="float16"),
          "stale", ["dtype"]),
    _case("quantization_differs", "the same commit loaded at another quantization", _id(),
          _id(quantization="Q4"), "stale", ["quantization"]),
    _case("origin_differs", "everything equal but where the weights came from", _id(), _id(origin="checkpoint"),
          "stale", ["origin"]),
    _case("weights_sha256_alone_differs", "two miForge checkpoints that differ only in their weights",
          _checkpoint(SHA_X), _checkpoint(SHA_Y), "stale", ["weights_sha256"]),
    _case("lens_identity_absent", "a lens fitted before identities were recorded (D50)", None, _id(),
          "not_checked", []),
    _case("lens_revision_unrecorded", "a Hub lens whose revision was not recorded: its identifying tier is a hole",
          _id(revision=None, unrecorded={"revision": "ambiguous_snapshots",
                                         "weights_sha256": HUB_IDENTIFIED_BY_REVISION}),
          _id(), "not_checked", []),
    _case("lens_dtype_unrecorded", "a lens whose dtype was not recorded",
          _id(dtype=None, unrecorded={"dtype": "config_unreadable", "weights_sha256": HUB_IDENTIFIED_BY_REVISION}),
          _id(), "not_checked", []),
    _case("flat_download_current", "the lens recorded a revision; the weights now loaded are a flat download that "
          "records none (PD-050-6)", _id(),
          _id(revision=None, unrecorded={"revision": "flat_download", "weights_sha256": HUB_IDENTIFIED_BY_REVISION}),
          "stale", ["revision"]),
    _case("instantiated_current", "miServer weights made in process: nothing identifies them (R9, rule 2)", _id(),
          _id(revision=None, origin=None, unrecorded={"origin": INSTANTIATED, "revision": INSTANTIATED,
                                                      "weights_sha256": INSTANTIATED}),
          "not_checked", []),
    _case("instantiated_current_with_recorded_revision", "the same in-process weights, their config's revision "
          "recorded and equal to the lens's: still not checked (rule 2 precedes rule 3)", _id(),
          _id(origin=None, unrecorded={"origin": INSTANTIATED, "weights_sha256": INSTANTIATED}),
          "not_checked", []),
    _case("commits_since_load_differs", "a lens fitted at zero commits against a run with three commits applied",
          _id(), _id(commits_since_load=3), "stale", ["commits_since_load"]),
    _case("commits_since_load_null_reads_zero", "a null count reads as zero", _id(), _id(commits_since_load=None),
          "match", []),
    _case("adapter_base_differs", "one adapter's weights on two different bases",
          _id(revision=None, origin="adapter", weights_sha256=SHA_X,
              base={"repo_id": "example-org/example-model", "revision": REV_A, "manifest_sha256": None},
              unrecorded={"revision": "revision_unrecorded"}),
          _id(revision=None, origin="adapter", weights_sha256=SHA_X,
              base={"repo_id": "example-org/example-model", "revision": None, "manifest_sha256": SHA_BASE_MANIFEST},
              unrecorded={"revision": "revision_unrecorded"}),
          "stale", ["base"]),
    _case("miforge_checkpoint_against_base_lens", "miForge's golden checkpoint (024 FR-024.4, verbatim) named as the "
          "model under its base's Hub lens (BR-108): stale. Its quantization is not named: weights at rest and an "
          "FP16 load are both unquantized", dict(GOLDEN_BASE_LENS), _golden(),
          "stale", ["revision", "origin", "weights_sha256"]),
    _case("miforge_checkpoint_loaded_unquantized", "a lens fitted on miForge's golden checkpoint at rest; miServer "
          "serves the same weights at a full-precision load (quantization FP16, dtype bfloat16): match", _golden(),
          _golden(quantization="FP16", unrecorded={"revision": "revision_unrecorded"}), "match", []),
    _case("miforge_checkpoint_loaded_quantized", "the same lens; miServer serves the checkpoint at Q4: stale",
          _golden(), _golden(quantization="Q4", unrecorded={"revision": "revision_unrecorded"}),
          "stale", ["quantization"]),
    _case("full_precision_loads_compare_alike", "the same commit loaded FP32 instead of FP16 with the dtype "
          "unchanged: quantization is not named (dtype names precision)", _id(), _id(quantization="FP32"),
          "match", []),
    _case("quantization_unrecorded_is_stale", "a load that recorded no quantization, without the reason "
          "'unquantized': unknown, so stale against a recorded value", _id(),
          _id(quantization=None, unrecorded={"quantization": "model_row_records_none",
                                             "weights_sha256": HUB_IDENTIFIED_BY_REVISION}),
          "stale", ["quantization"]),
]


ABOUT = (
    "The weights identity of a J-lens (ENH-016 D9(a), D16) and the comparison cases every app runs through its own "
    "comparer, in order: (1) not_checked when the lens records no identity or a lens tier is null (repo_id, origin, "
    "dtype, and the tier that identifies the origin's weights: revision for hub, weights_sha256 otherwise; D50); "
    "(2) not_checked when the current weights carry unrecorded.origin = 'instantiated'; (3) stale, naming every "
    "differing field among repo_id, revision, quantization, dtype, origin, weights_sha256, base, commits_since_load "
    "(a null commits_since_load reads as 0; quantization compares by class: FP16, BF16, FP32 and a null whose "
    "unrecorded.quantization is 'unquantized' (weights at rest, as miForge records them) are one class, "
    "'unquantized'; Q8, Q4, Q2 and any other null compare as themselves; dtype names precision); (4) else match. Producer: miWorkbench "
    "(backend/src/services/jlens_identity_cases.py, generated); consumers vendor it byte-identical."
)


def document() -> Dict[str, Any]:
    schema = WeightsIdentity.model_json_schema(ref_template="#/$defs/{model}")
    defs = dict(schema.pop("$defs", {}))
    defs["WeightsIdentity"] = schema
    return {"version": VERSION, "about": ABOUT, "$defs": dict(sorted(defs.items())), "cases": CASES}


def render() -> str:
    """The file's bytes: two-space indent, keys in insertion order, one trailing newline."""
    return json.dumps(document(), indent=2, ensure_ascii=False) + "\n"
