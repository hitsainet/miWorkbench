"""
The replication report (BR-001, Phase 5.5).

PUBLISHED WHETHER FAVOURABLE OR NOT. That is the requirement, and it is the
whole point: a replication that only gets recorded when it succeeds is not a
replication, it is a press release. `ReplicationReport` has no "publish if"
switch and no draft state — building one records it.

WHAT IT MEASURES, per lens (logit / J-lens / tuned where available):
  * normalised pass@k AUC for intermediate-concept recovery, over the six
    evaluation distributions
  * ablation KL divergence
  * lens-coordinate swap success rate

WHAT IT MUST NEVER MEASURE. Next-token agreement is not a quality metric here
either (BR-004). The J-lens is DELIBERATELY worse on it than the logit lens
through most of the network, so a replication that scored it would report the
J-lens as a failure and be wrong. An AST guard over this module enforces that,
the same way it does for the gate.

PROVENANCE IS PART OF THE RESULT. The reference implementation is vendored at a
recorded commit and is explicitly unmaintained, so "which commit" is not
bookkeeping — nobody upstream will fix a discrepancy, and a figure without its
commit cannot be compared to anything later.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

REPLICATION_FILENAME = "replication-report.json"

# The six evaluation distributions the reference harness ships. Named here so a
# partial run is VISIBLE as partial rather than reported as a complete result
# over whatever happened to run.
#
# 050 P0 (PD-050-7): the reference's own six, `anthropics/jacobian-lens` at commit
# 581d398613e5602a5af361e1c34d3a92ea82ba8e, `data/evaluations/lens-eval-{multihop,multilingual,order-ops,poetry,typo,
# association}.json` (93, 107, 55, 98, 96 and 102 items). The tuple this replaces named five sets the reference does
# not have (arithmetic, modulation, entity_tracking, list_recall, counterfactual).
EVALUATION_SETS = (
    "multihop",
    "multilingual",
    "order_ops",
    "poetry",
    "typo",
    "association",
)


@dataclass
class LensResult:
    """One lens's figures. Absent means NOT MEASURED, never zero."""

    lens: str
    pass_at_k_auc: Dict[str, Optional[float]] = field(default_factory=dict)
    ablation_kl: Optional[float] = None
    swap_success_rate: Optional[float] = None

    @property
    def coverage(self) -> List[str]:
        """Which evaluation sets actually produced a figure."""
        return sorted(k for k, v in self.pass_at_k_auc.items() if v is not None)

    @property
    def is_complete(self) -> bool:
        return set(self.coverage) == set(EVALUATION_SETS)


@dataclass
class ReplicationReport:
    """A recorded replication attempt. Existence IS publication (BR-001)."""

    model_id: str
    reference_commit: str
    results: List[LensResult]
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.reference_commit.strip():
            raise ValueError(
                "a replication report requires the reference implementation's "
                "commit. The upstream repository is unmaintained, so a figure "
                "without its commit cannot be compared to anything later."
            )

    @property
    def is_complete(self) -> bool:
        """Every lens measured on every evaluation set.

        Reported rather than enforced: an incomplete replication is a real
        result and must still be published. What is forbidden is presenting one
        AS complete.
        """
        return bool(self.results) and all(r.is_complete for r in self.results)

    @property
    def missing(self) -> Dict[str, List[str]]:
        return {
            r.lens: sorted(set(EVALUATION_SETS) - set(r.coverage))
            for r in self.results
            if not r.is_complete
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "reference_commit": self.reference_commit,
            "complete": self.is_complete,
            # Named explicitly so a partial run cannot be read as a full one.
            "missing": self.missing,
            "evaluation_sets": list(EVALUATION_SETS),
            "notes": self.notes,
            "results": [
                {
                    "lens": r.lens,
                    # Nulls preserved: "not measured" is not "scored zero".
                    "pass_at_k_auc": {k: r.pass_at_k_auc.get(k) for k in EVALUATION_SETS},
                    "ablation_kl": r.ablation_kl,
                    "swap_success_rate": r.swap_success_rate,
                    "coverage": r.coverage,
                }
                for r in self.results
            ],
        }


#: Reports stored by id, one file each (050 FR-050.26, FTDD TQ5): `replication/<report_id>.json` in the artifact
#: directory, so a lens can carry several runs and a gate cites exactly one of them.
REPLICATION_DIR = "replication"

#: The id a pre-050 `replication-report.json` is listed under. Readable, never citable: nothing in it says which
#: lens file it measured.
LEGACY_REPORT_ID = "legacy-unbound"

#: `rr_<UTC yyyymmddThhmmss>_<8 hex>`. Checked before any path is built from an id, so an id is never a path.
REPORT_ID_PATTERN = re.compile(r"^rr_\d{8}T\d{6}_[0-9a-f]{8}$")


def new_report_id(now: Optional[datetime] = None) -> str:
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S")
    return f"rr_{stamp}_{secrets.token_hex(4)}"


def load_report(directory: Path, report_id: str) -> Optional[Dict[str, Any]]:
    """The stored report `report_id` of this artifact, or None when it has none by that id.

    The legacy id and any id that is not of the stored form answer None: they can be listed but never cited.
    """
    if not isinstance(report_id, str) or not REPORT_ID_PATTERN.match(report_id):
        return None
    path = Path(directory) / REPLICATION_DIR / f"{report_id}.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:  # noqa: BLE001 - reported
        logger.warning("Replication report at %s is unreadable: %s", path, exc)
        return None
    return data if isinstance(data, dict) and data.get("report_id") == report_id else None


@dataclass
class EvalSetRecord:
    """One evaluation set as a run used it (FTDD 4.6; FR-050.27): where it came from, at which commit, and whether it
    was measured. A failed set stays in the report with its reason (FR-050.25); it is never dropped."""

    name: str
    source: str  # "dataset" (050); "midataworks_version" (052); "vendored" (ENH-016 B3: docs/schemas/jlens-eval-sets)
    commit: str
    dataset_id: Optional[str] = None
    sha256: Optional[str] = None  # a vendored set's file digest (MANIFEST.json)
    version_id: Optional[str] = None
    rows: Optional[int] = None
    status: str = "measured"  # "measured" | "failed"
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "source": self.source, "dataset_id": self.dataset_id,
                "version_id": self.version_id, "commit": self.commit, "sha256": self.sha256, "rows": self.rows,
                "status": self.status, "reason": self.reason}


def stored_report(report: ReplicationReport, *, report_id: str, slug: str, lens_sha256: str,
                  identity: Optional[Dict[str, Any]], sets: List[EvalSetRecord], created_at: datetime,
                  task_id: Optional[str] = None, gpu: Optional[Dict[str, Any]] = None,
                  overlap_check_id: Optional[str] = None) -> Dict[str, Any]:
    """The stored form (FTDD 4.6): `ReplicationReport.to_dict` wrapped with what the report is bound to. The tuned lens
    is `not_available` (Q8)."""
    return {
        "report_id": report_id, "slug": slug, "lens_sha256": lens_sha256, "identity": identity,
        **report.to_dict(),
        "created_at": created_at.isoformat(),
        "sets": [s.to_dict() for s in sets],
        "tuned_lens": "not_available",
        "task_id": task_id, "gpu": gpu,
        # 052 FR-052.9: the overlap report this run was checked against (`overlap/<id>.json` beside the lens).
        "overlap_check_id": overlap_check_id,
    }


def save_report(directory: Path, report: ReplicationReport, *, slug: str, lens_sha256: str,
                identity: Optional[Dict[str, Any]], sets: List[EvalSetRecord], task_id: Optional[str] = None,
                gpu: Optional[Dict[str, Any]] = None, now: Optional[datetime] = None,
                overlap_check_id: Optional[str] = None) -> tuple[Path, str]:
    """Write one report under its own id (050 FR-050.24, FR-050.26; FTDD TQ5 (a)): `replication/<report_id>.json`,
    atomically (a temporary file, then replace). No favourable/unfavourable branch, as `save_replication_report`."""
    import os
    import tempfile

    created = now or datetime.now(timezone.utc)
    report_id = new_report_id(created)
    folder = Path(directory) / REPLICATION_DIR
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{report_id}.json"
    body = stored_report(report, report_id=report_id, slug=slug, lens_sha256=lens_sha256, identity=identity,
                         sets=sets, created_at=created, task_id=task_id, gpu=gpu, overlap_check_id=overlap_check_id)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".tmp-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(body, indent=2))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    logger.info("Replication report %s for %s recorded (complete=%s)", report_id, slug, report.is_complete)
    return path, report_id


def list_reports(directory: Path) -> List[Dict[str, Any]]:
    """Every stored report of this artifact, newest first (FR-050.26), each WHOLE as stored. A pre-050
    `replication-report.json` is listed last as `report_id: "legacy-unbound"`: readable, never citable. An unreadable
    file is skipped with a warning."""
    out: List[Dict[str, Any]] = []
    folder = Path(directory) / REPLICATION_DIR
    if folder.is_dir():
        for path in folder.glob("rr_*.json"):
            report_id = path.stem
            if not REPORT_ID_PATTERN.match(report_id):
                continue
            loaded = load_report(directory, report_id)
            if loaded is not None:
                out.append(loaded)
    out.sort(key=lambda r: (str(r.get("created_at") or ""), str(r.get("report_id"))), reverse=True)
    legacy = load_replication_report(directory)
    if legacy is not None:
        out.append({**legacy, "report_id": LEGACY_REPORT_ID})
    return out


def save_replication_report(directory: Path, report: ReplicationReport) -> Path:
    """Write the report. There is no favourable/unfavourable branch here.

    Deliberately so: the only way to make BR-001's "published whether
    favourable or not" structural is for the writer to have no opinion about
    the contents.
    """
    path = Path(directory) / REPLICATION_FILENAME
    path.write_text(json.dumps(report.to_dict(), indent=2))
    logger.info(
        "Replication report for %s recorded (complete=%s)",
        report.model_id,
        report.is_complete,
    )
    return path


def load_replication_report(directory: Path) -> Optional[Dict[str, Any]]:
    path = Path(directory) / REPLICATION_FILENAME
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:  # noqa: BLE001 - reported
        logger.warning("Replication report at %s is unreadable: %s", path, exc)
        return None


# ── 050 P5 task 5.1 (FR-050.27, FR-050.29): what a run names, checked before anything is queued ─────────────────────


class ReplicationRunRefused(Exception):
    """A run refused before queuing: `(status, code, message, facts)` for the route's `JLensRefusal`."""

    def __init__(self, status: int, code: str, message: str, facts: Dict[str, Any]) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.facts = status, code, message, facts


def pin_sets(session: Any, sets: List[Dict[str, Any]]) -> List[EvalSetRecord]:
    """Each named set as a pinned `EvalSetRecord`, or a refusal NAMING the set (FR-050.27, BR-102): an unknown set name,
    a dataset that does not exist, and a dataset downloaded before its commit was recorded (`revision` null) are
    refused. In 050 a set is a miWorkbench dataset at its resolved commit (`source: dataset`); 052 adds miDataworks
    versions. A set named twice is refused (one figure per set). A set with no `dataset_id` is the vendored copy at its
    pinned commit (ENH-016 B3; `source: vendored`)."""
    from uuid import UUID

    from ..models.dataset import Dataset

    out: List[EvalSetRecord] = []
    seen: set = set()
    for ref in sets:
        name, dataset_id = ref.get("name"), ref.get("dataset_id")
        if name not in EVALUATION_SETS:
            raise ReplicationRunRefused(
                422, "jlens_replication_set_unknown",
                f"{name!r} is not one of the reference's six evaluation sets ({', '.join(EVALUATION_SETS)}).",
                {"set": name, "evaluation_sets": list(EVALUATION_SETS)})
        if name in seen:
            raise ReplicationRunRefused(422, "jlens_replication_set_unknown", f"The set {name!r} is named twice.",
                                        {"set": name, "evaluation_sets": list(EVALUATION_SETS)})
        seen.add(name)
        if ref.get("version_id"):
            # 052 FR-052.8: a miDataworks version, resolved by the route (`jlens_version_source.resolve_eval_set`:
            # marked `replication_eval` for this name, published, downloaded at its commit) before this runs.
            resolved = ref.get("resolved")
            if not resolved:
                raise ReplicationRunRefused(409, "jlens_replication_set_unpinned",
                                            f"The set {name!r} names a miDataworks version that was not resolved.",
                                            {"set": name, "version_id": ref.get("version_id")})
            out.append(EvalSetRecord(name=name, source="midataworks_version", commit=resolved["commit"],
                                     dataset_id=resolved["dataset_id"], version_id=resolved["version_id"],
                                     rows=resolved.get("rows")))
            continue
        if not dataset_id:
            # ENH-016 B3: no dataset named means the VENDORED copy (`docs/schemas/jlens-eval-sets`), pinned at its
            # recorded commit with each file's SHA-256, so a run needs no manual download.
            from . import jlens_eval_sets

            vendored = jlens_eval_sets.record(name)
            out.append(EvalSetRecord(name=name, source="vendored", commit=vendored["commit"],
                                     sha256=vendored["sha256"], rows=vendored["rows"]))
            continue
        try:
            key = UUID(str(dataset_id))
        except (TypeError, ValueError):
            key = None
        row = session.get(Dataset, key) if key is not None else None
        if row is None:
            raise ReplicationRunRefused(404, "jlens_replication_set_unpinned",
                                        f"The set {name!r} names no dataset here ({dataset_id!r}).",
                                        {"set": name, "dataset_id": dataset_id})
        if not row.revision:
            raise ReplicationRunRefused(
                409, "jlens_replication_set_unpinned",
                f"The set {name!r} (dataset {dataset_id}) has no recorded commit: it was downloaded before downloads "
                "were pinned, so the figure could not be tied to the rows it measured. Download it again (pinned) "
                "and name the new dataset.",
                {"set": name, "dataset_id": str(dataset_id)})
        out.append(EvalSetRecord(name=name, source="dataset", commit=row.revision, dataset_id=str(row.id),
                                 rows=row.num_samples))
    return out
