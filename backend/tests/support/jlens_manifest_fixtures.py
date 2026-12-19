"""One miDataworks dataset-version manifest per J-Lens `set_kind` (052 FTASKS 1.2, FR-052.14).

The files under `tests/fixtures/jlens_manifests/` are byte-identical copies of miDataworks' own contract fixtures
(`backend/tests/unit/contract/fixtures/jlens_manifests/<kind>.json`, miDataworks `0cbb70cd`); the cross-repo test
`test_jlens_manifest_facts.py::test_the_fixtures_are_miDataworks_own` keeps them so. `fit_corpus_manifest` derives the
variants the fit-from-a-version tests need (published, sensitivity, rows, a second split) from the copy.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, Optional

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "jlens_manifests"
SET_KINDS = ("fit_corpus", "minimal_pairs", "watchlist_calibration", "control_vocabulary", "annotation_features",
             "annotation_labels", "replication_eval")
COMMIT = "c" * 40
REPO = "org/llama-fit-corpus"
_UNSET: Any = object()


def manifest(kind: str) -> Dict[str, Any]:
    return json.loads((FIXTURES / f"{kind}.json").read_text(encoding="utf-8"))


def published(doc: Dict[str, Any], *, repo_id: str = REPO, commit: str = COMMIT) -> Dict[str, Any]:
    doc = copy.deepcopy(doc)
    doc["publication"] = {"state": "published", "repo_id": repo_id, "repo_type": "dataset", "visibility": "private",
                          "commit": commit, "published_at": "2026-12-12T00:00:00Z",
                          "verification": {"result": "hashes_match", "files_checked": 2,
                                           "checked_at": "2026-12-12T00:00:00Z"}}
    return doc


def fit_corpus_manifest(*, rows: int = 120, n: int = 120, min_chars: int = 10, max_chars: int = 200,
                        seed: int = 7, sensitivity: Any = "not_sensitive", is_published: bool = True,
                        extra_split: Optional[str] = None, text_column: bool = True,
                        version_id: str = "dv_fit_1") -> Dict[str, Any]:
    doc = manifest("fit_corpus")
    split = doc["content"]["splits"][0]
    split["rows"] = rows
    split["jlens"].update({"n": n, "min_chars": min_chars, "max_chars": max_chars, "seed": seed})
    if extra_split:
        other = copy.deepcopy(split)
        other["name"], other["jlens"] = extra_split, None
        doc["content"]["splits"].append(other)
    if not text_column:
        for column in doc["content"]["columns"]:
            if column["name"] == "text":
                column["name"] = "body"
    doc["version"]["version_id"] = version_id
    if sensitivity is not _UNSET:
        doc["sensitivity"] = sensitivity
    return published(doc) if is_published else doc


def replication_eval_manifest(*, eval_set: str = "multihop", rows: int = 3, version_id: str = "dv_eval_1",
                              set_kind: str = "replication_eval") -> Dict[str, Any]:
    doc = published(manifest("replication_eval"), repo_id="org/jlens-eval-" + eval_set)
    # The MARKED split (`test`; `train` carries no mark). Review 052: this read splits[0] and failed on first use.
    split = next(s for s in doc["content"]["splits"] if s.get("jlens"))
    split["rows"] = rows
    if set_kind != "replication_eval":
        split["jlens"] = None
    else:
        split["jlens"]["eval_set"] = eval_set
    doc["version"]["version_id"] = version_id
    return doc
