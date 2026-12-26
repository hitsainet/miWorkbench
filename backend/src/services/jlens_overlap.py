"""The local fitting/evaluation overlap check (052 FR-052.6, FR-052.9 to FR-052.11; FTDD TQ1, TQ2, TQ6).

A replication figure measured on rows the lens was fitted on is inflated by memorised rows, so an evaluation row whose
NORMALISED text equals a fitting row's refuses the run (`jlens_eval_overlap`) until someone acknowledges it with a
reason. This check is miWorkbench's own and the authority here (D36); it needs no miDataworks: hashes only, no text.

* `normalise`: NFKC, `casefold()`, every whitespace run to one space, stripped (PD-052-10, `nfkc_casefold_ws/1`).
* `row_hashes`: SHA-256 of each normalised row's UTF-8 bytes.
* `write_fit_hashes`: every fit, from any source, writes `fit-corpus-hashes.json` beside its artifact (FR-052.6).
* `fit_hashes(directory, corpus_name)`: the stored file (`stored`); else, for an older lens whose recipe names a
  dataset corpus `_sample_dataset_prompts` produced and whose dataset is still present, the re-derived rows
  (`rederived`, PD-052-15); else `not_checked`, which REFUSES like an overlap until acknowledged (PD-052-6).
* `check(...)`: per set, the overlapping row count and up to ten row ids; raises `JLensEvalOverlap` on any overlap or
  `not_checked` without an acknowledgement. Reports are stored as `overlap/<id>.json` beside the artifact (PD-052-11).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

HASH_FILE = "fit-corpus-hashes.json"
OVERLAP_DIR = "overlap"
NORMALISATION = "nfkc_casefold_ws/1"
SAMPLE_IDS = 10
STORED, REDERIVED, NOT_CHECKED = "stored", "rederived", "not_checked"
_REPORT_ID = re.compile(r"^ov_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$")
#: The corpus name `_sample_dataset_prompts` writes: `{dataset name}-{n}docs-{max_chars}chars-seed{seed}`.
_DATASET_CORPUS = re.compile(r"^(?P<name>.+)-(?P<n>[0-9]+)docs-(?P<max>[0-9]+)chars-seed(?P<seed>-?[0-9]+)$")


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def row_hash(text: str) -> str:
    return hashlib.sha256(normalise(text).encode("utf-8")).hexdigest()


def row_hashes(rows: Iterable[str]) -> List[str]:
    return [row_hash(r if isinstance(r, str) else "") for r in rows]


def _atomic_write(path: Path, body: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(body, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def read_hash_file(directory: Path) -> Optional[List[str]]:
    path = Path(directory) / HASH_FILE
    if not path.is_file():
        return None
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if body.get("normalisation") != NORMALISATION or not isinstance(body.get("sha256"), list):
        return None
    return [str(h) for h in body["sha256"]]


def write_fit_hashes(directory: Path, prompts: Sequence[str], *, previous: Optional[Sequence[str]] = None) -> Path:
    """`fit-corpus-hashes.json` in `directory`: one hash per supplied fitting row (no text), plus any `previous`
    (a continued part's or merged parts' earlier rows), de-duplicated in order. Every row SUPPLIED to the fit is
    hashed, not only those the stop rule counted: a superset can only over-refuse, never miss an overlap."""
    seen: Dict[str, None] = {}
    for h in list(previous or []) + row_hashes(prompts):
        seen.setdefault(h, None)
    hashes = list(seen)
    path = Path(directory) / HASH_FILE
    _atomic_write(path, {"version": 1, "normalisation": NORMALISATION, "rows": len(hashes), "sha256": hashes})
    return path


def union_hash_files(directories: Iterable[Path]) -> Optional[List[str]]:
    """Every directory's stored hashes joined (a merge of parts); None when any part has none."""
    out: Dict[str, None] = {}
    for directory in directories:
        hashes = read_hash_file(directory)
        if hashes is None:
            return None
        for h in hashes:
            out.setdefault(h, None)
    return list(out)


# ── the fitting side ──────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class FitHashes:
    state: str  # stored | rederived | not_checked
    hashes: List[str] = field(default_factory=list)
    reason: Optional[str] = None


def parse_dataset_corpus(corpus_name: Optional[str]) -> Optional[Dict[str, Any]]:
    match = _DATASET_CORPUS.match(corpus_name or "")
    if not match:
        return None
    return {"name": match["name"], "n": int(match["n"]), "max_chars": int(match["max"]), "seed": int(match["seed"])}


def fit_hashes(directory: Path, corpus_name: Optional[str] = None,
               rederive: Optional[Callable[[Dict[str, Any]], Optional[List[str]]]] = None) -> FitHashes:
    """The lens's fitting-row hashes (FR-052.9, PD-052-6 and -15)."""
    stored = read_hash_file(Path(directory))
    if stored is not None:
        return FitHashes(STORED, stored)
    parsed = parse_dataset_corpus(corpus_name)
    if parsed is None or rederive is None:
        return FitHashes(NOT_CHECKED, reason="the lens stores no fitting-row hashes (fitted before 052) and its "
                                             "corpus name cannot be re-derived")
    prompts = rederive(parsed)
    if prompts is None:
        return FitHashes(NOT_CHECKED, reason=f"the dataset {parsed['name']!r} its corpus was drawn from is not here")
    return FitHashes(REDERIVED, row_hashes(prompts))


# ── the check ─────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass
class EvalRows:
    """One evaluation set as the check sees it: its identity and its rows' texts (the `prompt` column)."""

    name: str
    source: str  # midataworks_version | dataset | vendored
    rows: List[str]
    id: Optional[str] = None
    commit: Optional[str] = None


class JLensEvalOverlap(Exception):
    """An evaluation set overlaps the lens's fitting corpus, or the fitting corpus could not be checked."""

    def __init__(self, report: Dict[str, Any]) -> None:
        self.report = report
        super().__init__(summary(report))

    def to_refusal(self):
        from . import jlens_gate

        return jlens_gate.JLensRefusal(
            409, "jlens_eval_overlap", summary(self.report),
            {"fit_hashes": self.report["fit_hashes"], "fit_hashes_reason": self.report.get("fit_hashes_reason"),
             "sets": [{k: s[k] for k in ("name", "source", "id", "rows", "overlap", "sample_row_ids")}
                      for s in self.report["sets"]],
             "omitted_sets": list(self.report.get("omitted_sets") or []),
             "field": "acknowledge_overlap"})


def summary(report: Dict[str, Any]) -> str:
    if report["fit_hashes"] == NOT_CHECKED:
        return (f"The lens's fitting corpus could not be checked for overlap ({report.get('fit_hashes_reason')}). "
                "Acknowledge it with a reason (acknowledge_overlap, overlap_reason) to run anyway.")
    hits = [f"{s['name']}: {s['overlap']} of {s['rows']}" for s in report["sets"] if s["overlap"]]
    omitted = [f"{o.get('name')}: {o.get('reason')}" for o in report.get("omitted_sets") or []]
    unread = ("" if not omitted else " Evaluation sets that could not be read, so were NOT checked (" + "; ".join(omitted)
              + ").")
    if not hits and not omitted:
        return "No evaluation row overlaps the lens's fitting corpus."
    if not hits:
        return ("The overlap check is incomplete." + unread + " Fix or remove those sets, or acknowledge it with a "
                "reason (acknowledge_overlap, overlap_reason) to run anyway.")
    return ("Evaluation rows also appear in the lens's fitting corpus (" + "; ".join(hits) + ")." + unread + " A figure "
            "on them is inflated by memorised rows. Acknowledge it with a reason (acknowledge_overlap, overlap_reason) "
            "to run anyway.")


def new_report_id(now: Optional[datetime] = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"ov_{now.strftime('%Y%m%dT%H%M%SZ')}_{secrets.token_hex(4)}"


def check(*, slug: str, lens_sha256: Optional[str], fit: FitHashes, sets: Sequence[EvalRows],
          acknowledge: Optional[Dict[str, Any]] = None, midataworks_report: Optional[Dict[str, Any]] = None,
          now: Optional[datetime] = None, omitted: Sequence[Dict[str, Any]] = ()) -> Dict[str, Any]:
    """The report; raises `JLensEvalOverlap` on any overlap or a `not_checked` fitting corpus, unless `acknowledge`
    (`{"reason", "by"}`, a non-empty reason) is given, which the report records. `omitted` names each set whose rows
    could not be read (`{name, source, reason}`): it is NOT checked, the report says so (`omitted_sets`), and the check
    is blocked (incomplete) until acknowledged."""
    fitted = set(fit.hashes)
    out_sets = []
    for s in sets:
        ids = [i for i, h in enumerate(row_hashes(s.rows)) if h in fitted]
        out_sets.append({"name": s.name, "source": s.source, "id": s.id, "commit": s.commit, "rows": len(s.rows),
                         "overlap": len(ids), "sample_row_ids": ids[:SAMPLE_IDS]})
    now = now or datetime.now(timezone.utc)
    report = {
        "id": new_report_id(now), "slug": slug, "lens_sha256": lens_sha256,
        "fit_hashes": fit.state, "fit_hashes_reason": fit.reason, "fit_rows": len(fit.hashes),
        "normalisation": NORMALISATION, "sets": out_sets, "midataworks_report": midataworks_report,
        "acknowledged": None, "created_at": now.isoformat(), "omitted_sets": [dict(o) for o in omitted],
    }
    # Debt 8 (2026-12-19): fail closed. A set that could not be read was not checked, so the check is incomplete and
    # blocks exactly as an unchecked fitting corpus does: refused unless acknowledged with a reason.
    blocked = fit.state == NOT_CHECKED or any(s["overlap"] for s in out_sets) or bool(report["omitted_sets"])
    report["blocked"] = blocked
    reason = (acknowledge or {}).get("reason")
    if blocked and not (isinstance(reason, str) and reason.strip()):
        raise JLensEvalOverlap(report)
    if blocked:
        report["acknowledged"] = {"reason": reason.strip(), "by": (acknowledge or {}).get("by") or "unknown",
                                  "at": now.isoformat()}
    return report


def save_report(artifact_dir: Path, report: Dict[str, Any]) -> Path:
    path = Path(artifact_dir) / OVERLAP_DIR / f"{report['id']}.json"
    _atomic_write(path, report)
    return path


def list_reports(artifact_dir: Path) -> List[Dict[str, Any]]:
    """Every stored overlap report of a lens, newest first."""
    folder = Path(artifact_dir) / OVERLAP_DIR
    if not folder.is_dir():
        return []
    out = []
    for path in folder.glob("ov_*.json"):
        if not _REPORT_ID.match(path.stem):
            continue
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r.get("created_at") or "", reverse=True)


def midataworks_block(answer: Any) -> Optional[Dict[str, Any]]:
    """miDataworks' overlap block (its `JlensOverlap`: state, against, report_ids, counts), as the report records it
    (FR-052.10). Never text, and never a refusal here: in miDataworks its findings are caveats (D36)."""
    if not isinstance(answer, dict) or not isinstance(answer.get("overlap"), dict):
        return None
    block = answer["overlap"]
    return {"fit_version_id": answer.get("fit_version_id"), "state": block.get("state"),
            "against": block.get("against"), "report_ids": block.get("report_ids"), "counts": block.get("counts")}
