"""The six lens-quality evaluation sets, vendored from the reference at one commit (ENH-016 B3).

`docs/schemas/jlens-eval-sets/` is the published copy (Apache-2.0, Anthropic PBC; see its NOTICE); the image reads the
package copy under `src/schemas/vendored/jlens-eval-sets/` (the backend build context is `backend/`), pinned byte-equal
and by SHA-256 by `tests/unit/test_jlens_eval_sets.py`. `MANIFEST.json` records the source, the commit, each set's file,
digest, item count and read position.

A set whose bytes no longer match the manifest's digest is REFUSED, never read: a figure is a claim about the rows at
the recorded commit, and silently measuring other rows under that commit is the failure the pin exists to prevent.
"""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

EVAL_SETS_DIR = Path(__file__).resolve().parents[1] / "schemas" / "vendored" / "jlens-eval-sets"
MANIFEST_FILE = "MANIFEST.json"

#: The set the acceptance gate reads (the paper's multihop distribution) and the k it reads at.
GATE_SET = "multihop"
GATE_K = 10


class EvalSetTampered(ValueError):
    """A vendored set's bytes differ from the digest its manifest records."""


@lru_cache(maxsize=2)
def manifest(directory: str = str(EVAL_SETS_DIR)) -> Dict[str, Any]:
    return json.loads((Path(directory) / MANIFEST_FILE).read_text(encoding="utf-8"))


def commit(directory: Path = EVAL_SETS_DIR) -> str:
    """The reference commit the vendored sets were taken at."""
    return str(manifest(str(directory))["commit"])


def set_names(directory: Path = EVAL_SETS_DIR) -> List[str]:
    return list(manifest(str(directory))["sets"])


def load_items(name: str, directory: Path = EVAL_SETS_DIR) -> List[Dict[str, Any]]:
    """The items of one vendored set (`prompt`, `intermediates`, and `target` where the set has one), after checking the
    file's SHA-256 against the manifest."""
    entry = manifest(str(directory))["sets"].get(name)
    if entry is None:
        raise KeyError(f"{name!r} is not a vendored evaluation set ({', '.join(set_names(directory))})")
    raw = (Path(directory) / entry["file"]).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    if got != entry["sha256"]:
        raise EvalSetTampered(f"the vendored set {name!r} ({entry['file']}) has SHA-256 {got}, not the manifest's "
                              f"{entry['sha256']}: refusing to measure rows other than the pinned ones")
    return list(json.loads(raw.decode("utf-8"))["items"])


def record(name: str, directory: Path = EVAL_SETS_DIR) -> Dict[str, Any]:
    """What a report records about one set: source, commit, file, SHA-256 and item count."""
    m = manifest(str(directory))
    entry = m["sets"][name]
    return {"name": name, "source": "vendored", "commit": m["commit"], "file": entry["file"],
            "sha256": entry["sha256"], "rows": entry["items"], "readout": entry["readout"]}
