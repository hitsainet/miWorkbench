"""The J-Lens gate: what a lens's Phase-0 decision allows, read in one place (050; ENH-016 D3, D18 to D20, D48, D50).

Two halves:

* **Recording a gate** (FR-050.2 to FR-050.6): `bind_gate` computes what a new gate is bound to (the lens file's and
  band report's SHA-256, the cited replication report, the weights identity) and refuses what cannot be bound. The
  route calls it before queuing (zero dispatches on a refusal) and the task calls it again before writing.
* **Using a lens** (FR-050.8 to FR-050.16): `evaluate` reads the gate state for a path class and returns the gate
  block to stamp on the result, or raises the refusal.

THE DECISION IS READ AS BLOCKING ONLY THROUGH `GateRecord.is_blocking()` (FR-050.1); this module never compares a
decision itself, and a test walks `src/` to keep it so.
"""
from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .detector_next import DetectorRefused
from .jlens_band_report import GateDecision
from .jlens_identity import file_digest


class PathClass(str, Enum):
    """One row of BR-104's table. The values are the wire values (IC-2)."""

    INTERVENTION = "intervention"
    WATCHLIST = "watchlist"
    ANNOTATION = "annotation"
    DECOMPOSITION = "decomposition"
    EXPORT_MISERVER = "export_miserver"
    EXPORT_HF = "export_hf"


class JLensRefusal(DetectorRefused):
    """A J-Lens request refused with a registered code (`src/core/error_codes.py`, family `jlens`), its facts and the
    call that fixes it. `to_http()` gives `{"detail": {"code", "message", ..., "next"}}` (IC-1)."""


# ── the weights identity (FR-050.6, FR-050.21, FR-050.22) ─────────────────────────────────────────────────────


def stale_lens_refusal(*, slug: str, model_id: Optional[str], check: Any) -> JLensRefusal:
    """The lens was fitted on other weights than the row names now (BR-108): every use refuses, naming each field
    that changed with both values. No override covers this: the override is for the gate's blocking states."""
    from . import jlens_next

    changed = list(check.changed)
    return JLensRefusal(
        409, "jlens_stale_lens",
        f"The lens {slug!r} was fitted on other weights than the model loads now (changed: {', '.join(changed)}).",
        {"slug": slug, "changed": changed,
         "lens": {k: (check.lens or {}).get(k) for k in changed},
         "current": {k: (check.current or {}).get(k) for k in changed}},
        next=[jlens_next.next_refit(model_id)] if model_id else [])


def identity_unrecorded_refusal(*, slug: str, model_id: Optional[str], what: str) -> JLensRefusal:
    """The lens records no weights identity (every lens fitted before 050): it cannot be gated or exported (D50)."""
    from . import jlens_next

    return JLensRefusal(
        409, "jlens_identity_unrecorded",
        f"The lens {slug!r} records no weights identity, so which weights it was fitted on cannot be checked; "
        f"{what} needs a lens whose identity is recorded. A lens fitted here is refitted; an ACQUIRED lens's identity "
        "is recorded by the operator (record_jlens_identity).",
        {"slug": slug, "identity_check": "not_checked"},
        next=[jlens_next.next_record_identity(slug)] + ([jlens_next.next_refit(model_id)] if model_id else []))


def require_identity(check: Any, *, slug: str, model_id: Optional[str], what: str) -> None:
    """Refuse a stale lens always, and an unrecorded identity where `what` needs one (a gate record, an export)."""
    if check.result == "stale":
        raise stale_lens_refusal(slug=slug, model_id=model_id, check=check)
    if check.result != "match":
        raise identity_unrecorded_refusal(slug=slug, model_id=model_id, what=what)


def refuse_stale(check: Any, *, slug: str, model_id: Optional[str]) -> Optional[str]:
    """Refuse a stale lens; for an unrecorded identity return the warning the result carries (FR-050.22)."""
    if check.result == "stale":
        raise stale_lens_refusal(slug=slug, model_id=model_id, check=check)
    return "identity_unrecorded" if check.result == "not_checked" else None


def identity_fields(transports: Any) -> Dict[str, Any]:
    """What a lens result carries about the weights identity (FR-050.12, FR-050.22): `identity_check` (`match` or
    `not_checked`; a stale lens never got this far) and `identity_warning` (`identity_unrecorded` or None).

    Both None when no transport used a lens (the logit lens): nothing was compared, and saying `match` would be a
    claim no check made. Accepts one transport or several (a readout asks for more than one lens).
    """
    if not isinstance(transports, (list, tuple)):
        transports = [transports]
    used = [t for t in transports if getattr(t, "identity_check", None) is not None]
    if not used:
        return {"identity_check": None, "identity_warning": None}
    worst = next((t for t in used if t.identity_check != "match"), used[0])
    return {"identity_check": worst.identity_check, "identity_warning": getattr(worst, "identity_warning", None)}


# ── recording a gate ─────────────────────────────────────────────────────────────────────────────────────────────


def band_report_for_gate(directory: Path, *, model_id: str) -> Dict[str, Any]:
    """The stored band report a gate weighs, refused when it cannot be weighed as stored.

    FR-050.5: a report without its `control_seed` is refused. It used to be re-derived under seed 0
    (`control_seed or 0`), so a report stored without its seed was silently replaced by one computed under another
    control. A stored seed of 0 is a seed and passes.
    """
    from . import jlens_next
    from .jlens_band_service import load_band_report

    stored = load_band_report(directory)
    if stored is None:
        raise JLensRefusal(
            409, "jlens_band_report_missing",
            "No band report is stored for this lens; compute one before recording a gate. A gate decision without "
            "the evidence it weighs is not a record.",
            {"model_id": model_id}, next=[jlens_next.next_recompute_band_report(model_id)])
    if stored.get("control_seed") is None:
        raise JLensRefusal(
            409, "jlens_band_report_seed_missing",
            "The stored band report records no control seed, so its null control cannot be reproduced; recompute "
            "the band report before recording a gate.",
            {"model_id": model_id}, next=[jlens_next.next_recompute_band_report(model_id)])
    return stored


def resolve_cited_report(
    directory: Path, *, slug: str, decision: GateDecision, report_id: Optional[str], lens_sha256: str
) -> Optional[Dict[str, Any]]:
    """The replication report a gate cites, resolved (FR-050.4, PD-050-3).

    * An id that names no report stored for this artifact is refused, naming the id.
    * GO and GO-AT-LARGER-SCALE must cite a report measured on THIS lens file (`lens_sha256` equal); NO-GO may cite
      none, because a lens can fail on its band report alone.
    """
    from . import jlens_next
    from .jlens_replication import load_report

    report = None
    if report_id is not None:
        report = load_report(directory, report_id)
        if report is None:
            raise JLensRefusal(
                409, "jlens_gate_replication_unknown",
                f"No replication report {report_id!r} is stored for this lens.",
                {"slug": slug, "replication_report_id": report_id}, next=[jlens_next.next_read_replication(slug)])
    if decision is GateDecision.NO_GO:
        return report
    if report is None or report.get("lens_sha256") != lens_sha256:
        raise JLensRefusal(
            409, "jlens_gate_replication_unbound",
            f"A {decision.value} gate cites a replication report measured on this lens file; "
            + ("none was cited." if report is None else f"{report_id!r} was measured on another lens file."),
            {"slug": slug, "decision": decision.value, "replication_report_id": report_id,
             "lens_sha256": lens_sha256,
             "report_lens_sha256": None if report is None else report.get("lens_sha256")},
            next=[jlens_next.next_read_replication(slug)])
    return report


def bind_gate(ref: Any, *, model_id: str, decision: GateDecision, report_id: Optional[str],
              identity_check: Any) -> Dict[str, Any]:
    """What a new gate is bound to, or the refusal (FR-050.2, .4 to .6). `ref` is the `ArtifactRef` it judges and
    `identity_check` its `jlens_identity.check` against the model row: a stale lens or one whose identity is not
    recorded cannot be gated (FR-050.6, D50).

    Called by the route before queuing and by the task before writing: the lens can change in between, and the
    task's binding is the one recorded.
    """
    from .jlens_band_service import BAND_REPORT_FILENAME

    require_identity(identity_check, slug=ref.slug, model_id=model_id, what="recording a gate")
    band_report_for_gate(ref.directory, model_id=model_id)
    lens_sha256 = file_digest(ref.lens_path)
    resolve_cited_report(ref.directory, slug=ref.slug, decision=decision, report_id=report_id,
                         lens_sha256=lens_sha256)
    return {
        "lens_sha256": lens_sha256,
        "band_report_sha256": file_digest(Path(ref.directory) / BAND_REPORT_FILENAME),
        "replication_report_id": report_id,
        "identity": identity_check.lens,
    }


# ── using a lens: the gate block, `evaluate`, the worker's `recheck` (FR-050.8 to FR-050.12, FTDD 6.2 and 6.4) ──

#: The note every result made under GO-AT-LARGER-SCALE carries (FR-050.10; the wording of the frontend's
#: `PhaseZeroCard` label). One constant, so a result and the screen cannot word it differently.
GALS_NOTE = "the claim set did not replicate at this scale; a larger model is indicated"

#: The path classes that send the lens off this machine. An export needs a CHECKED identity: an unrecorded one is
#: refused here, not merely gated, and no override covers it (D50).
EXPORTS = frozenset({PathClass.EXPORT_MISERVER, PathClass.EXPORT_HF})

GateState = Literal["none", "go", "go_at_larger_scale", "no_go", "stale"]
StaleReason = Literal["lens_changed", "band_report_changed", "weights_changed"]


class GateBlock(BaseModel):
    """What a lens result carries about the gate it ran under (FTDD 4.2). `applies: False` is a lens-less request:
    stamped `{"applies": false, "reason": "no_lens"}`, never refused (FR-050.9)."""

    model_config = ConfigDict(extra="forbid")

    applies: bool
    reason: Optional[str] = None
    slug: Optional[str] = None
    decision: Optional[str] = None
    state: Optional[GateState] = None
    stale_reason: Optional[StaleReason] = None
    identity_check: Optional[Literal["match", "stale", "not_checked"]] = None
    lens_sha256: Optional[str] = None
    note: Optional[str] = None
    override: Optional[Dict[str, Any]] = None
    warnings: List[str] = Field(default_factory=list)

    @property
    def blocked(self) -> bool:
        """The three blocking states of BR-104 (no gate, a stale gate, NO-GO) plus an unchecked identity, which
        cannot be gated (D50). A standing override does not change this; it is carried beside it."""
        return self.applies and (self.state in ("none", "stale", "no_go") or self.identity_check != "match")

    def to_dict(self) -> Dict[str, Any]:
        if not self.applies:
            return {"applies": False, "reason": self.reason or "no_lens"}
        return self.model_dump(mode="json", exclude={"reason"})

    def ticket(self) -> Dict[str, Any]:
        """What the route hands the task: the lens it judged, by slug and digest. The worker re-checks against it
        (FTDD 6.4); a lens refitted between the two refuses `jlens_lens_changed_since_queued`."""
        if not self.applies:
            return {"applies": False}
        return {"applies": True, "slug": self.slug, "lens_sha256": self.lens_sha256}


NO_LENS = GateBlock(applies=False, reason="no_lens")


class OverrideNeeded(Exception):
    """The request asked to run ungated (`acknowledge_ungated`) and no standing override covers it: the route's
    dependency grants one for the operator or files the approval for an agent (FTDD 6.3; built at 050 P4)."""

    def __init__(self, block: GateBlock, path_class: PathClass, reason: Optional[str]) -> None:
        super().__init__(f"override needed for {block.slug} ({path_class.value})")
        self.block, self.path_class, self.reason = block, path_class, reason


def _record_of(gate: Dict[str, Any]) -> Any:
    """A `GateRecord` rebuilt from the stored file, so the blocking question is asked of `is_blocking` alone."""
    from .jlens_band_report import GateRecord

    return GateRecord(model_id=gate.get("model_id", ""), decision=GateDecision(gate["decision"]),
                      rationale=gate.get("rationale", ""), band_report=None,  # type: ignore[arg-type]
                      replication_report_id=(gate.get("bound") or {}).get("replication_report_id"))


def assess(ref: Any, identity_check: Any) -> GateBlock:
    """The gate block for a lens, never refusing: what the gate route shows and what every rung-0 answer is stamped
    with (FR-050.12). `identity_check` is the lens against the current weights (`jlens_identity`)."""
    from .jlens_band_service import BAND_REPORT_FILENAME, load_gate

    if ref is None:
        return NO_LENS
    lens_sha256 = file_digest(ref.lens_path)
    warnings = ["identity_unrecorded"] if identity_check.result == "not_checked" else []
    fields: Dict[str, Any] = dict(applies=True, slug=ref.slug, lens_sha256=lens_sha256,
                                  identity_check=identity_check.result, warnings=warnings)
    gate = load_gate(ref.directory)
    if gate is None or gate.get("legacy_unbound"):
        # A legacy gate judged no lens anyone can name: it reads as NO gate (FR-050.3); the gate route shows it.
        return GateBlock(**fields, state="none")
    bound = gate["bound"]
    band_path = Path(ref.directory) / BAND_REPORT_FILENAME
    band_sha256 = file_digest(band_path) if band_path.exists() else None
    if bound["lens_sha256"] != lens_sha256:
        stale: Optional[str] = "lens_changed"
    elif bound["band_report_sha256"] != band_sha256:
        stale = "band_report_changed"
    elif bound["identity"] != identity_check.lens:
        stale = "weights_changed"
    else:
        stale = None
    decision = GateDecision(gate["decision"])
    if stale is not None:
        return GateBlock(**fields, decision=decision.value, state="stale", stale_reason=stale)
    if _record_of(gate).is_blocking():
        return GateBlock(**fields, decision=decision.value, state="no_go")
    note = GALS_NOTE if decision is GateDecision.GO_AT_LARGER_SCALE else None
    return GateBlock(**fields, decision=decision.value, state=decision.value, note=note)


def ungated_refusal(block: GateBlock, path_class: PathClass) -> JLensRefusal:
    """`jlens_ungated`: the use is blocked and no override stands. `next` asks for the override first (an agent's
    request waits for the operator, FR-050.13), then reads the gate."""
    from . import jlens_next

    why = {"none": "no gate is recorded for it (or only one written before gates were bound to a lens)",
           "stale": f"its gate no longer matches it ({block.stale_reason})",
           "no_go": "its gate is NO-GO"}.get(block.state or "", "its weights identity is not recorded")
    return JLensRefusal(
        409, "jlens_ungated",
        f"The lens {block.slug!r} is not open for this use ({path_class.value}): {why}. Record a gate, or ask for an "
        "override of this use with a reason (request_jlens_override; from the UI, acknowledge_ungated).",
        {"gate": block.to_dict(), "path_class": path_class.value},
        next=[jlens_next.next_request_override(block.slug, path_class.value), jlens_next.next_read_gate(block.slug)])


def evaluate(model_row: Any, ref: Any, path_class: PathClass, *, acknowledge: bool = False,
             reason: Optional[str] = None, standing: Optional[Callable[[str, PathClass], Optional[Dict[str, Any]]]]
             = None, current: Any = None) -> GateBlock:
    """The gate for one use of a lens (FTDD 6.2), in this order: a stale lens refuses (no override covers it); an
    export refuses an unrecorded identity; the gate state; a block that does not block passes; a standing override
    passes, carried on the block; `acknowledge` asks for one (`OverrideNeeded`); else `jlens_ungated`.

    `standing(lens_sha256, path_class)` returns the standing override record or None (050 P4 supplies it).
    `current` is the current weights' identity when the caller already read it (a worker whose row is detached);
    otherwise it is read from `model_row`.
    """
    from . import jlens_identity

    if ref is None:
        return NO_LENS
    check = (jlens_identity.check(model_row, ref) if current is None
             else jlens_identity.compare(jlens_identity.lens_identity(ref), current))
    slug, model_id = ref.slug, getattr(model_row, "id", None)
    if check.result == "stale":
        raise stale_lens_refusal(slug=slug, model_id=model_id, check=check)
    if path_class in EXPORTS:
        require_identity(check, slug=slug, model_id=model_id, what=f"an export ({path_class.value})")
    block = assess(ref, check)
    if not block.blocked:
        return block
    record = standing(block.lens_sha256, path_class) if standing is not None else None
    if record is not None:
        return block.model_copy(update={"override": record})
    if acknowledge:
        raise OverrideNeeded(block, path_class, reason)
    raise ungated_refusal(block, path_class)


def ticket_missing_refusal(path_class: PathClass) -> JLensRefusal:
    return JLensRefusal(
        409, "gate_ticket_missing",
        f"This {path_class.value} names a lens but reached the worker without the gate's ticket; only a route that "
        "checked the gate may queue it.", {"path_class": path_class.value})


def recheck(ticket: Optional[Dict[str, Any]], model_row: Any, ref: Any, path_class: PathClass, *,
            standing: Optional[Callable[[str, PathClass], Optional[Dict[str, Any]]]] = None,
            current: Any = None) -> GateBlock:
    """The worker's check (FTDD 6.4): the gate is evaluated again when the work starts, because it can change while
    the task waits. A lens-less task needs no ticket; a task using a lens refuses without one, refuses when the lens
    changed since the route judged it, and otherwise re-runs `evaluate` without acknowledging (a standing override
    is honoured; none is created in a worker)."""
    from . import jlens_next

    if ref is None:
        return NO_LENS
    if not ticket or not ticket.get("applies"):
        raise ticket_missing_refusal(path_class)
    now = file_digest(ref.lens_path)
    if ticket.get("lens_sha256") != now:
        raise JLensRefusal(
            409, "jlens_lens_changed_since_queued",
            f"The lens {ref.slug!r} changed after this work was queued; queue it again so the gate judges this lens.",
            {"slug": ref.slug, "queued_lens_sha256": ticket.get("lens_sha256"), "lens_sha256": now},
            next=[jlens_next.next_read_gate(ref.slug)])
    return evaluate(model_row, ref, path_class, standing=standing, current=current)


def stamp(answer: Dict[str, Any], block: GateBlock) -> Dict[str, Any]:
    """Put the gate block on a result, record or export (FR-050.10, FR-050.12). Returns `answer`."""
    answer["gate"] = block.to_dict()
    return answer


def worker_recheck(gate_ticket: Optional[Dict[str, Any]], model_row: Any, path_class: PathClass, *,
                   uses_lens: bool) -> GateBlock:
    """`recheck` with the lens the worker will use: the model's own artifact when the task uses a lens. Called at the
    top of each BR-104 task, while the model row is attached and before any card is claimed (FTID 3.7)."""
    from ..core.config import settings
    from .jlens_artifact_service import JLensArtifactService, lens_key_for

    ref = None
    if uses_lens:
        repo_id = getattr(model_row, "repo_id", None) or getattr(model_row, "name", None)
        # ENH-016 B5: the lens the ROUTE judged, by the lens id on its ticket (a variant, or the default). A ticket
        # without one (lens-less, or queued before B5) means the model's default lens, as before.
        lens_id = (gate_ticket or {}).get("slug") if (gate_ticket or {}).get("applies") else None
        try:
            key = lens_key_for(repo_id, lens_id) if repo_id else None
        except ValueError:
            key = repo_id
        ref = JLensArtifactService(settings.jlens_artifacts_dir).find(key) if key else None
    from . import jlens_overrides

    return recheck(gate_ticket, model_row, ref, path_class, standing=jlens_overrides.standing)
