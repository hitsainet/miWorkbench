"""J-Lens corpora and evaluation sets named by a miDataworks dataset version (052 FR-052.1 to FR-052.5, FR-052.7, FR-052.8).

`resolve_fit_corpus` turns a version id into the downloaded dataset a fit samples, refusing BEFORE any download call or
dispatch, in this order (FR-052.2; tests assert the FIRST refusal of a fixture breaking two rules):

 1. miDataworks present (`midataworks_not_connected` 503 / `midataworks_unreachable` 502);
 2. the manifest fetched and valid against the vendored schema (`jlens_manifest_invalid`, with its JSON path);
 3. published with a commit (`jlens_version_unpublished`);
 4. sensitivity, from the manifest AND the live read (`wsp_sensitivity.read_live`): `sensitive` or unstated refuses
    `jlens_sensitive_fit_corpus` (PD-052-4, D51); a live read that cannot answer refuses `midataworks_unreachable`
    ("cannot say" is not "says no");
 5. exactly one split, named `fit`, with a `fit_corpus` mark and a `text` column (`jlens_fit_corpus_unformable`);
 6. the manifest's `fit` rows and any requested subsample at least `MIN_PROMPTS` (`jlens_fit_corpus_too_small`, R7);
 7. sampling parameters inside the mark (`jlens_fit_params_conflict`, PD-052-3): fewer prompts is a recorded
    subsample; a narrower band or more prompts than the mark states is refused;
 8. the download found by repository, split and commit (`jlens_version_not_downloaded`, `next: download_dataset`);
 9. the downloaded rows equal the manifest's (`jlens_version_rows_mismatch`);
10. the rows the sampler would read at least `MIN_PROMPTS` (`jlens_fit_corpus_too_small` with `usable_rows`).

The sampler (`sample_prompts`) is shared with the plain dataset path, which now names its split and column when the
dataset has several splits or no `text` column (`jlens_dataset_ambiguous`, PD-052-7). Its row predicate (`usable`) is
the one the usable-row count uses, so the count and the sample cannot disagree.

STANDALONE: `midataworks_reader` is imported inside functions only (FR-052.12).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .jlens_gate import JLensRefusal

FIT_SPLIT = "fit"
TEXT_COLUMN = "text"


def _min_prompts() -> int:
    from ..ml.jlens_fitter import MIN_PROMPTS

    return int(MIN_PROMPTS)


def usable(value: Any, min_chars: int) -> Optional[str]:
    """The sampler's row predicate: the stripped text when it is non-empty and at least `min_chars` long, else None."""
    text = (value or "").strip() if isinstance(value, str) or value is None else str(value).strip()
    return text if text and len(text) >= min_chars else None


def pick_split_and_column(ds: Any, split: Optional[str], column: Optional[str], *, what: str) -> Tuple[Any, str, str]:
    """`(rows, split, column)`: the named split or the only one; the named column or `text`. Anything else is
    ambiguous and refused naming the choices (PD-052-7) - the plain path used to take the first of each silently."""
    if hasattr(ds, "keys"):
        names = list(ds.keys())
        if split is None and len(names) == 1:
            split = names[0]
        if split is None or split not in names:
            raise JLensRefusal(
                422, "jlens_dataset_ambiguous",
                f"{what} has the splits {names}; name one with `split`." if split is None else
                f"{what} has no split {split!r} (it has {names}).", {"field": "split", "splits": names})
        rows = ds[split]
    else:
        rows = ds
        split = split or "train"
    columns = list(rows.column_names)
    column = column or (TEXT_COLUMN if TEXT_COLUMN in columns else None)
    if column is None or column not in columns:
        raise JLensRefusal(
            422, "jlens_dataset_ambiguous",
            f"{what} split {split!r} has no `text` column (it has {columns}); name one with `column`."
            if column is None else f"{what} split {split!r} has no column {column!r} (it has {columns}).",
            {"field": "column", "columns": columns, "split": split})
    return rows, split, column


def sample_prompts(rows: Any, column: str, *, n: int, min_chars: int, max_chars: int, seed: int) -> List[str]:
    """The deterministic stride (unchanged from the plain path): from `seed % stride`, every `stride`-th row whose
    text is `usable`, cut at `max_chars`, then filled from the rows off the stride when that came back short. For a version read with its mark's parameters the stride is 1 and the cut
    takes nothing (every shipped row is inside the band), so the version is read whole (FR-052.4)."""
    total = len(rows)
    stride = max(1, total // max(n, 1))
    prompts: List[str] = []
    idx = seed % max(stride, 1)
    taken = set()
    while idx < total and len(prompts) < n:
        text = usable(rows[idx].get(column), min_chars)
        if text is not None:
            prompts.append(text[:max_chars])
        taken.add(idx)
        idx += stride
    # 052 debt: unusable rows on the stride left the draw short of `n` while the split held enough usable rows. Fill,
    # deterministically, from the rows off the stride in index order. A draw the stride already filled is unchanged,
    # so recorded recipes still reproduce; a split with fewer than `n` usable rows still comes back short.
    idx = 0
    while idx < total and len(prompts) < n:
        if idx not in taken:
            text = usable(rows[idx].get(column), min_chars)
            if text is not None:
                prompts.append(text[:max_chars])
        idx += 1
    return prompts


def count_usable(rows: Any, column: str, min_chars: int) -> int:
    return sum(1 for value in rows[column] if usable(value, min_chars) is not None)


@dataclass
class FitCorpus:
    """A resolved version source: what the fit samples and what the recipe records (FR-052.5)."""

    dataset: Any
    raw_path: str
    n: int
    min_chars: int
    max_chars: int
    seed: int
    record: Dict[str, Any] = field(default_factory=dict)


def _version_refusal(status: int, code: str, message: str, **facts: Any) -> JLensRefusal:
    return JLensRefusal(status, code, message, facts)


async def _live_sensitivity(version_id: str) -> Any:
    from starlette.concurrency import run_in_threadpool

    from . import wsp_sensitivity

    return await run_in_threadpool(wsp_sensitivity.read_live, version_id)


async def resolve_fit_corpus(db: Any, version_id: str, *, split: str = FIT_SPLIT, requested: Dict[str, Any],
                             transport: Any = None) -> FitCorpus:
    """Resolve a fit's version source (module docstring), refusing before any download or dispatch.

    `requested` holds only the sampling parameters the caller NAMED (`n_prompts`, `min_chars`, `max_chars`,
    `sample_seed`); the mark supplies the rest."""
    from . import dataset_version_manifest as manifests
    from . import midataworks_reader as reader
    from . import wsp_sensitivity

    minimum = _min_prompts()
    try:
        document = await reader.get_manifest(version_id, transport=transport)
    except reader.MidataworksUnavailable as exc:
        raise exc.to_refusal() from None
    try:
        facts = manifests.validate(document)
    except manifests.ManifestInvalid as invalid:
        raise _version_refusal(422, "jlens_manifest_invalid", str(invalid), path=invalid.path, version_id=version_id)
    commit = facts.fact("commit")
    if facts.fact("publication_state") != "published" or not commit:
        raise _version_refusal(409, "jlens_version_unpublished",
                      f"miDataworks version {version_id} is not published with a commit, so the rows a lens would be "
                      "fitted on cannot be pinned. Publish it in miDataworks first.",
                      version_id=version_id, publication_state=facts.fact("publication_state"))
    stated = facts.fact("sensitivity")
    if stated != "not_sensitive":
        raise _version_refusal(409, "jlens_sensitive_fit_corpus",
                      f"miDataworks version {version_id}'s manifest " + (
                          "marks it sensitive" if stated == "sensitive" else "states no sensitivity, which is read "
                          "as sensitive") + "; a lens fitted on it would be published to Hugging Face. Fit from a "
                      "version without session data.", version_id=version_id, which="manifest", sensitivity=stated)
    live = await _live_sensitivity(version_id)
    if live is wsp_sensitivity.UNREACHABLE:
        raise _version_refusal(502, "midataworks_unreachable",
                      f"miDataworks could not say whether version {version_id} is sensitive now; nothing is fitted "
                      "until it can.", version_id=version_id, which="live")
    if live != "not_sensitive":
        raise _version_refusal(409, "jlens_sensitive_fit_corpus",
                      f"miDataworks now " + ("marks version " + version_id + " sensitive" if live == "sensitive" else
                                             "states no sensitivity for version " + version_id + ", read as sensitive")
                      + "; a lens fitted on it would be published to Hugging Face.",
                      version_id=version_id, which="live", sensitivity=live)
    names = facts.split_names()
    if (names != [FIT_SPLIT] or split != FIT_SPLIT
            or facts.split_fact(FIT_SPLIT, "jlens_set_kind") != "fit_corpus"):
        raise _version_refusal(422, "jlens_fit_corpus_unformable",
                      f"miDataworks version {version_id} is not a fitting corpus: it needs exactly one split, named "
                      f"`fit`, carrying a `fit_corpus` J-Lens mark (it has the splits {names}).",
                      version_id=version_id, splits=names,
                      set_kind=facts.split_fact(names[0], "jlens_set_kind") if names else None)
    if TEXT_COLUMN not in facts.column_names():
        raise _version_refusal(422, "jlens_fit_corpus_unformable",
                      f"miDataworks version {version_id} ships no `text` column (it has {facts.column_names()}).",
                      version_id=version_id, column=TEXT_COLUMN, columns=facts.column_names())

    mark_n = int(facts.split_fact(FIT_SPLIT, "jlens_n"))
    mark_min = int(facts.split_fact(FIT_SPLIT, "jlens_min_chars"))
    mark_max = int(facts.split_fact(FIT_SPLIT, "jlens_max_chars"))
    mark_seed = int(facts.split_fact(FIT_SPLIT, "jlens_seed"))
    manifest_rows = facts.row_count(FIT_SPLIT)
    n = int(requested.get("n_prompts", mark_n))
    if (manifest_rows or 0) < minimum or n < minimum:
        raise _version_refusal(409, "jlens_fit_corpus_too_small",
                      f"miDataworks version {version_id} holds {manifest_rows} fitting rows"
                      + (f" and {n} were asked for" if n != manifest_rows else "")
                      + f"; a fit needs at least {minimum}.",
                      version_id=version_id, manifest_rows=manifest_rows, requested=n, minimum=minimum)
    conflicts = {}
    if n > mark_n:
        conflicts["n_prompts"] = {"requested": n, "mark": mark_n}
    if "max_chars" in requested and int(requested["max_chars"]) < mark_max:
        conflicts["max_chars"] = {"requested": int(requested["max_chars"]), "mark": mark_max}
    if "min_chars" in requested and int(requested["min_chars"]) > mark_min:
        conflicts["min_chars"] = {"requested": int(requested["min_chars"]), "mark": mark_min}
    if conflicts:
        raise _version_refusal(422, "jlens_fit_params_conflict",
                      f"The request narrows miDataworks version {version_id}'s corpus ({', '.join(conflicts)}): a "
                      "version holds exactly the rows a fit reads, whole. Ask for fewer prompts, or omit the band.",
                      version_id=version_id, conflicts=conflicts, field=next(iter(conflicts)))
    max_chars = max(int(requested.get("max_chars", mark_max)), mark_max)
    min_chars = min(int(requested.get("min_chars", mark_min)), mark_min)
    seed = int(requested.get("sample_seed", mark_seed))

    from .dataset_service import DatasetService

    repository = facts.repository()
    dataset = await DatasetService.get_dataset_by_view(db, repository, None, FIT_SPLIT, revision=commit)
    if dataset is None:
        from . import jlens_next

        raise JLensRefusal(
            409, "jlens_version_not_downloaded",
            f"miDataworks version {version_id} ({repository} at {commit[:12]}) is not downloaded here. Download its "
            "`fit` split at that commit, then fit again.",
            {"version_id": version_id, "repo_id": repository, "split": FIT_SPLIT, "revision": commit},
            next=[jlens_next.next_download_version(repository, FIT_SPLIT, commit)])
    raw_path = dataset.raw_path
    if not raw_path or not os.path.isdir(raw_path):
        raise _version_refusal(409, "jlens_version_not_downloaded",
                      f"The download of version {version_id} ({dataset.id}) has no readable files.",
                      version_id=version_id, dataset_id=str(dataset.id))
    rows = load_rows(raw_path, version_id)
    if len(rows) != manifest_rows:
        raise _version_refusal(409, "jlens_version_rows_mismatch",
                      f"miDataworks version {version_id} states {manifest_rows} `fit` rows and the download holds "
                      f"{len(rows)}.", version_id=version_id, manifest_rows=manifest_rows,
                      downloaded_rows=len(rows), dataset_id=str(dataset.id))
    usable_rows = count_usable(rows, TEXT_COLUMN, min_chars)
    if usable_rows < minimum or usable_rows < n:
        raise _version_refusal(409, "jlens_fit_corpus_too_small",
                      f"miDataworks version {version_id} has {usable_rows} usable rows (non-empty text of at least "
                      f"{min_chars} characters) of {manifest_rows}; the fit needs {max(minimum, n)}.",
                      version_id=version_id, usable_rows=usable_rows, manifest_rows=manifest_rows, minimum=minimum,
                      requested=n)
    record = {
        "kind": "midataworks_version", "version_id": version_id,
        "manifest_sha256": manifests.canonical_sha256(document), "repo_id": repository, "commit": commit,
        "dataset_id": str(dataset.id), "split": FIT_SPLIT, "column": TEXT_COLUMN, "n": n, "min_chars": min_chars,
        "max_chars": max_chars, "seed": seed, "subsample": n < mark_n,
    }
    return FitCorpus(dataset=dataset, raw_path=raw_path, n=n, min_chars=min_chars, max_chars=max_chars, seed=seed,
                     record=record)


def load_rows(raw_path: str, version_id: str) -> Any:
    from datasets import load_from_disk

    try:
        ds = load_from_disk(raw_path)
    except Exception as exc:  # noqa: BLE001 - an unreadable download is refused, never sampled around
        raise _version_refusal(409, "jlens_version_not_downloaded", f"The download of version {version_id} could not be "
                      f"opened: {exc}", version_id=version_id) from exc
    rows, _, _ = pick_split_and_column(ds, FIT_SPLIT if hasattr(ds, "keys") and FIT_SPLIT in ds else None,
                                       TEXT_COLUMN, what=f"the download of version {version_id}")
    return rows


def corpus_name(record: Dict[str, Any], dataset_name: str) -> str:
    """The recipe's corpus name for a version source; a subsample says so (FTID §7)."""
    tag = "-subsample" if record.get("subsample") else ""
    return (f"midataworks:{record['version_id']}@{str(record['commit'])[:12]}:{dataset_name}-{record['n']}docs"
            f"-{record['max_chars']}chars-seed{record['seed']}{tag}")


# ── evaluation sets (FR-052.8) ────────────────────────────────────────────────────────────────────────────────────


async def resolve_eval_set(db: Any, name: str, version_id: str, *, transport: Any = None) -> Dict[str, Any]:
    """A replication set named by a miDataworks version: published, its marked split `replication_eval` for `name`,
    downloaded at its commit. Returns the pinned record fields (`source: midataworks_version`)."""
    from . import dataset_version_manifest as manifests
    from . import midataworks_reader as reader

    try:
        document = await reader.get_manifest(version_id, transport=transport)
    except reader.MidataworksUnavailable as exc:
        refusal = exc.to_refusal()
        refusal.facts = {**(refusal.facts or {}), "set": name, "version_id": version_id}
        raise refusal from None
    try:
        facts = manifests.validate(document)
    except manifests.ManifestInvalid as invalid:
        raise _version_refusal(422, "jlens_manifest_invalid", str(invalid), path=invalid.path, version_id=version_id, set=name)
    marked = [s for s in facts.split_names() if facts.split_fact(s, "jlens_set_kind") == "replication_eval"]
    if len(marked) != 1:
        raise _version_refusal(422, "jlens_eval_set_unmarked",
                      f"miDataworks version {version_id} has {'no' if not marked else 'more than one'} split marked "
                      f"`replication_eval`, so it is not the evaluation set {name!r}.",
                      set=name, version_id=version_id, splits=facts.split_names(),
                      set_kinds={s: facts.split_fact(s, "jlens_set_kind") for s in facts.split_names()})
    split = marked[0]
    eval_set = facts.split_fact(split, "jlens_eval_set")
    if eval_set != name:
        raise _version_refusal(422, "jlens_eval_set_unmarked",
                      f"miDataworks version {version_id} is marked as the evaluation set {eval_set!r}, not {name!r}.",
                      set=name, version_id=version_id, eval_set=eval_set)
    commit = facts.fact("commit")
    if facts.fact("publication_state") != "published" or not commit:
        raise _version_refusal(409, "jlens_version_unpublished",
                      f"miDataworks version {version_id} (set {name!r}) is not published with a commit.",
                      set=name, version_id=version_id)
    from .dataset_service import DatasetService

    repository = facts.repository()
    dataset = await DatasetService.get_dataset_by_view(db, repository, None, split, revision=commit)
    if dataset is None:
        from . import jlens_next

        raise JLensRefusal(
            409, "jlens_version_not_downloaded",
            f"miDataworks version {version_id} (set {name!r}; {repository} at {commit[:12]}) is not downloaded here.",
            {"set": name, "version_id": version_id, "repo_id": repository, "split": split, "revision": commit},
            next=[jlens_next.next_download_version(repository, split, commit)])
    return {"name": name, "source": "midataworks_version", "version_id": version_id, "commit": commit,
            "dataset_id": str(dataset.id), "rows": facts.row_count(split), "split": split}
