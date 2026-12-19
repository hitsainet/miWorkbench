"""Read a miDataworks dataset-version manifest at probe-dataset registration (Feature 034, FR-26).

miDataworks publishes each dataset version with a manifest (`midataworks.dataset-version`,
schema `docs/schemas/midataworks-dataset-version-v1.json`, owned by miDataworks). When a probe
dataset is registered WITH one, miWorkbench checks it and records what it verified:

* the manifest is valid against the VENDORED schema (a byte-identical package copy — the image's
  build context is `backend/`, so `docs/schemas/` never reaches it; pinned by
  `test_vendored_dataset_schema.py`);
* the manifest names the split being registered, and its row count equals the downloaded split's
  row count BEFORE miWorkbench's own keyword filter and label mapping narrow it.

miWorkbench holds NO pydantic model of this schema (IDL-55): it is miDataworks' document, read with
`jsonschema` and a small table of paths. Every fact read is in `FACT_PATHS` below, and a test checks
each path exists in the committed schema — a renamed field fails at test time, not as a `KeyError`
in production.

**A missing fact is recorded as `null`, never defaulted.** A version still in a repository and not
yet published (M-14 "published state only") has no commit; writing a default there would turn an
absence into a recorded claim.
"""

from __future__ import annotations

import functools
import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from typing import Any, Optional

#: The package copy the image reads.
SCHEMA_PACKAGE = "src.schemas.vendored"
SCHEMA_FILE = "midataworks-dataset-version-v1.json"

#: Every fact this module reads, as a path through the manifest (008 FPRD §5.2 M-2, M-10, M-14).
#: `[]` marks an array whose items are searched. Checked against the schema's own `properties` /
#: `$defs` by `test_probe_dataset_manifest.py::test_every_fact_path_exists_in_the_schema`.
FACT_PATHS: dict[str, tuple[str, ...]] = {
    "dataset_name": ("version", "dataset"),           # M-2
    "version_id": ("version", "version_id"),          # M-2
    "version_number": ("version", "number"),          # M-2
    "split_name": ("content", "splits", "[]", "name"),  # M-10
    "split_rows": ("content", "splits", "[]", "rows"),  # M-10
    "publication_state": ("publication", "state"),    # M-14
    "repository": ("publication", "repo_id"),         # M-14
    "commit": ("publication", "commit"),              # M-14 (published state only)
    # 044 FR-7 (P33; miDataworks 021 push 1). All three are optional in the file: `null` and absent both
    # record `null`; a `null` sensitivity is "not stated" (F44-D27, 2026-11-17), and a source with nothing stated
    # reads UNKNOWN, treated as sensitive (P11; `wsp_sensitivity`). The two split facts
    # sit two keys below the split item, so they are read by `split_fact` for the registered split only.
    "sensitivity": ("sensitivity",),
    "wsp_role": ("content", "splits", "[]", "wsp", "role"),
    "wsp_set_kind": ("content", "splits", "[]", "wsp", "set_kind"),
    # 052 FR-052.14 (D30, miDataworks 026): the J-Lens mark `content.splits[].jlens`, discriminated by `set_kind`.
    # `null` on a split that is not a J-Lens set. Columns are document-level (`content.columns[].name`), not per split.
    "jlens_set_kind": ("content", "splits", "[]", "jlens", "set_kind"),
    "jlens_model_id": ("content", "splits", "[]", "jlens", "model_id"),
    "jlens_n": ("content", "splits", "[]", "jlens", "n"),
    "jlens_min_chars": ("content", "splits", "[]", "jlens", "min_chars"),
    "jlens_max_chars": ("content", "splits", "[]", "jlens", "max_chars"),
    "jlens_seed": ("content", "splits", "[]", "jlens", "seed"),
    "jlens_unit": ("content", "splits", "[]", "jlens", "unit"),
    "jlens_eval_set": ("content", "splits", "[]", "jlens", "eval_set"),
    "jlens_overlap": ("content", "splits", "[]", "jlens", "overlap"),
    "column_name": ("content", "columns", "[]", "name"),
}

#: The facts read per split (below the `[]` of `content.splits`), not from the document root.
SPLIT_FACTS: tuple[str, ...] = (
    "wsp_role", "wsp_set_kind",
    "jlens_set_kind", "jlens_model_id", "jlens_n", "jlens_min_chars", "jlens_max_chars", "jlens_seed", "jlens_unit",
    "jlens_eval_set", "jlens_overlap",
)

RECORD_KIND = "mistudio.verified-dataset-version/1"


class ManifestInvalid(ValueError):
    """The manifest does not validate; `path` is the JSON path of the failing element."""

    def __init__(self, path: str, message: str):
        self.path = path
        super().__init__(f"dataset-version manifest is invalid at {path}: {message}")


@functools.cache
def load_schema() -> dict:
    text = resources.files(SCHEMA_PACKAGE).joinpath(SCHEMA_FILE).read_text(encoding="utf-8")
    return json.loads(text)


@functools.cache
def load_validator():
    """A compiled validator for the draft the FILE declares (`$schema`), so miDataworks picks it."""
    from jsonschema.validators import validator_for

    schema = load_schema()
    cls = validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def canonical_sha256(document: dict) -> str:
    """SHA-256 of the request's canonical JSON. It identifies WHAT WAS VERIFIED — the manifest as
    sent — not miDataworks' file bytes, and not the split's content (deferred, IDL-55)."""
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _get(document: Any, path: tuple[str, ...]) -> Any:
    node = document
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


@dataclass(frozen=True)
class ManifestFacts:
    """What miWorkbench reads from a valid manifest."""

    document: dict

    def _fact(self, name: str) -> Any:
        return _get(self.document, FACT_PATHS[name])

    def fact(self, name: str) -> Any:
        """A document-level fact by its `FACT_PATHS` name (052); `None` when absent or `null`."""
        if name in SPLIT_FACTS or "[]" in FACT_PATHS[name]:
            raise KeyError(f"{name} is not a document-level fact")
        return self._fact(name)

    def column_names(self) -> list[str]:
        """The shipped columns' names (`content.columns[].name`); empty when the manifest lists none."""
        path = FACT_PATHS["column_name"]
        array = _get(self.document, path[: path.index("[]")])
        key = path[-1]
        return [c[key] for c in array if isinstance(c, dict) and key in c] if isinstance(array, list) else []

    def _splits(self) -> list[dict]:
        path = FACT_PATHS["split_name"]
        array = _get(self.document, path[: path.index("[]")])
        return [s for s in array if isinstance(s, dict)] if isinstance(array, list) else []

    def split_names(self) -> list[str]:
        name_key = FACT_PATHS["split_name"][-1]
        return [s[name_key] for s in self._splits() if name_key in s]

    def repository(self) -> Optional[str]:
        """The repository the manifest says the version is in; `None` when it states none."""
        return self._fact("repository")

    def row_count(self, split: str) -> Optional[int]:
        """The manifest's row count for `split`; `None` when the manifest does not name it.

        A manifest whose content is not rows (a config, a reward bundle) describes no splits, so
        every split reads as absent — which is the truth.
        """
        name_key = FACT_PATHS["split_name"][-1]
        rows_key = FACT_PATHS["split_rows"][-1]
        for entry in self._splits():
            if entry.get(name_key) == split:
                return entry.get(rows_key)
        return None

    def split_fact(self, split: str, name: str) -> Any:
        """A per-split fact (`SPLIT_FACTS`) for `split`: the path below the `[]`, walked from the split item.
        `None` when the split is absent, or the fact is absent or `null` there — never a default."""
        if name not in SPLIT_FACTS:
            raise KeyError(f"{name} is not a per-split fact")
        path = FACT_PATHS[name]
        below = path[path.index("[]") + 1:]
        name_key = FACT_PATHS["split_name"][-1]
        for entry in self._splits():
            if entry.get(name_key) == split:
                return _get(entry, below)
        return None

    def record(self, split: str, manifest_rows: int, downloaded_rows: int) -> dict:
        """The `probe_monitor_datasets.dataset_version` value: exactly what was verified."""
        published = self._fact("publication_state") == "published"
        return {
            "kind": RECORD_KIND,
            "version_id": self._fact("version_id"),
            "version_number": self._fact("version_number"),
            "dataset_name": self._fact("dataset_name"),
            "split": split,
            "manifest_rows": manifest_rows,
            "downloaded_rows": downloaded_rows,
            # Unknown is explicit: no publication → no repository; not published → no commit.
            "repository": self._fact("repository"),
            "commit": self._fact("commit") if published else None,
            "publication_state": self._fact("publication_state"),
            "manifest_sha256": canonical_sha256(self.document),
            # 044 FR-7 (5.5a): recorded, read by nothing yet (5.4 and 5.5b read them in push 044-A).
            "sensitivity": self._fact("sensitivity"),
            "wsp_role": self.split_fact(split, "wsp_role"),
            "wsp_set_kind": self.split_fact(split, "wsp_set_kind"),
            "recorded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        }


def _json_path(error) -> str:
    parts = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in error.absolute_path)
    return "$" + parts


def validate(document: Any) -> ManifestFacts:
    """Validate against the vendored schema; raise `ManifestInvalid` naming the failing path."""
    from jsonschema.exceptions import best_match

    error = best_match(load_validator().iter_errors(document))
    if error is not None:
        raise ManifestInvalid(_json_path(error), error.message)
    return ManifestFacts(document)
