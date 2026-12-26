"""
Band-report computation as a background task (BR-002, BR-003).

WHY THIS FILE EXISTS. `compute_band_report`, `save_band_report`, `decide_gate`
and `save_gate` were fully implemented and unit-tested with ZERO production
callers — the same shape as the 16 MCP tools this project once shipped
registered with nothing. Every test passed by importing the module directly, so
the suite was green while no user or agent could produce a band report at all,
and the panel's band rendering was permanently unreachable as a result.

BANDS ARE MEASURED HERE OR NOWHERE (BR-002). The published sensory / workspace /
motor boundaries come from one specific model, and there is no default band
constant anywhere in this product by construction. A model without a report
computed against ITS OWN kurtosis profile draws no bands — which is why this
task is the only thing that can ever make bands appear, and why it refuses to
invent them: `derive_boundaries` returns None when the profile does not support
a three-way split, and None is stored and rendered as "no bands" rather than
being softened into a guess.

ON THE CARD THE CALLER CHOSE, released when the report is written — see
`jlens_readout_tasks` for why a GPU copy is not kept across tasks.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from .task_heartbeat import beat

#: The share of a band report's progress the prompt loop takes; the per-layer derivation takes the rest (gap 7).
PROFILING_SHARE = 90.0
from . import jlens_progress
from ..core.cancellation import refuses_terminal_row
from .gpu_job import gpu_job

logger = logging.getLogger(__name__)


@celery_app.task(
    name="src.workers.jlens_band_tasks.compute_band_report",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_band_report")
@jlens_progress.owns_its_failure
def compute_band_report_task(
    self,
    model_id: str,
    prompts: List[str],
    control_seed: int,
    layers: Optional[List[int]] = None,
    use_artifact: bool = True,
    gpu_request: str = AUTO,
    # ENH-016 B5: the lens (a lens id) whose directory holds the report; None is the model's default lens.
    lens_id: Optional[str] = None,
    # 053 FR-9: the prompts' provenance, stored with the report.
    prompts_source: str = "free text",
    disjoint_from_fit_corpus: Any = "unknown",
) -> Dict[str, Any]:
    """Measure a model's per-layer profile and derive its own boundaries.

    `control_seed` is REQUIRED rather than defaulted, all the way up through
    the API: the autocorrelation null is drawn from it, and a report whose
    control cannot be reproduced is not evidence.

    `use_artifact` supplies the fitted lens dictionary when one exists.
    Effective dimensionality is a property of that dictionary, not of the
    residual stream — for the logit lens the dictionary is the identity, whose
    effective dimensionality is d_model at every layer and says nothing, so it
    is recorded ABSENT rather than as a number that looks like a measurement.

    `gpu_request` is what the endpoint resolved: "auto", or the UUID of the card
    the caller named. A card that cannot be used fails the task with the reason.

    `max_retries=0` for the readout's reason: every way this fails fails the
    same way on a retry, and it holds a model for minutes on a shared card.
    """
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services.jlens_model_registry import (
        ModelNotAvailable,
        estimate_weights_mb,
        load_for_readout,
    )

    # BOTH NAMES EXIST BEFORE ANYTHING CAN RAISE, so the `finally` can always
    # run — and the load is inside it, because a CUDA OOM part-way through
    # `from_pretrained` leaves allocations on the card.
    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")

            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            # MAY SPLIT: the band report captures through `ReadoutService`,
            # which moves the ids to the embedding's card, copies each residual
            # off its card, and normalises on the norm's own card.
            placement = jlens_progress.place_on_card(
                self.request.id,
                gpu_request,
                required_mb=estimate_weights_mb(record),
                allow_shard=True,
            )
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc

        result = _profile_and_save(
            self,
            loaded=loaded,
            prompts=prompts,
            control_seed=control_seed,
            layers=layers,
            use_artifact=use_artifact,
            lens_id=lens_id,
            provenance={"prompts_source": prompts_source, "disjoint_from_fit_corpus": disjoint_from_fit_corpus},
        )
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)

    jlens_progress.update_row(self.request.id, status="completed", progress=100.0)
    return result


def _profile_and_save(
    self,
    loaded,
    prompts: List[str],
    control_seed: int,
    layers: Optional[List[int]],
    use_artifact: bool,
    lens_id: Optional[str] = None,
    provenance: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The measurement itself, split out so the task can guarantee the release.

    The `ReadoutService` built here holds `model=loaded.model`. Its frame is gone
    by the time the caller's `finally` runs on success; on a failure the
    traceback keeps it, and `release_card` clears those frames.
    """
    from ..services.jlens_band_report import build_band_report
    from ..services.jlens_band_service import save_band_report
    from ..services.jlens_readout_service import ReadoutService

    from ..api.v1.endpoints.jlens import _service

    from ..services.jlens_artifact_service import lens_key_for

    service = _service()
    ref = service.find(lens_key_for(loaded.name, lens_id))
    if ref is None:
        raise ValueError(
            f"No J-lens artifact directory {lens_id or ''} for {loaded.name}. The band report is "
            "stored beside the artifact, so one must exist to hold it."
        )

    jacobians = None
    identity = None
    if use_artifact:
        payload = service._load_payload(ref)  # noqa: SLF001 - same package concern
        if isinstance(payload, dict):
            jacobians = {int(k): v for k, v in payload.items()}
            # THE LENS IS USED, SO ITS WEIGHTS ARE CHECKED (050 FR-050.21, FR-050.22): a lens fitted on other weights
            # refuses; one that records no identity profiles with `not_checked` and the warning stored beside it.
            identity = _band_identity(loaded, ref)

    # The layer set is the ARTIFACT's when a lens is being used, because
    # effective dimensionality is undefined at a layer it does not cover — and
    # a profile silently missing that field on some layers reads as a measured
    # absence rather than an unfitted one.
    n_layers = int(loaded.structure.num_layers)
    if layers is not None:
        selected = list(layers)
    elif jacobians:
        selected = sorted(jacobians)
    else:
        selected = list(range(n_layers))

    out_of_range = [l for l in selected if l < 0 or l >= n_layers]
    if out_of_range:
        raise ValueError(f"layers {out_of_range} outside range 0..{n_layers - 1}")

    self.update_state(state="PROGRESS", meta=beat({"stage": "profiling"}))
    readout_service = ReadoutService(
        model=loaded.model,
        tokenizer=loaded.tokenizer,
        structure=loaded.structure,
        unembedding=loaded.unembedding,
        model_name=loaded.name,
    )

    from ..services.jlens_band_service import compute_band_report

    def on_prompt(index: int, total: int) -> None:
        # Profiling is 0-90 %: the per-layer derivation after the last prompt is the rest (Part C gap 7).
        jlens_progress.update_row(
            self.request.id, status="running", progress=PROFILING_SHARE * index / max(total, 1)
        )
        # Inside the loop, not at its edges: this stage runs for tens of
        # minutes and a beat only at its start would be indistinguishable from
        # a worker that died at its start.
        self.update_state(
            state="PROGRESS",
            meta=beat({"stage": "profiling", "prompt": index + 1, "of": total}),
        )

    # Part C gap 7: after the last prompt the per-layer derivation (CPU) ran for about an hour at 98.3 % with no word.
    # It now reports the layer it is on, and the time spent, from PROFILING_SHARE to 99 %.
    derivation = jlens_progress.StageTicker(self, "deriving_layer_profiles", start=PROFILING_SHARE, end=99.0,
                                            total=len(selected))

    def on_layer(index: int, total: int) -> None:
        if index == 0:
            derivation.__enter__()
        derivation.step(index)

    # After the last layer, the cross-layer CKA (CPU, every pair of layers) ran over an hour at 98.7 % under the
    # previous stage's name (2026-12-13). It is its own stage now, counting pairs.
    comparing: Dict[str, Any] = {}

    def on_cka_pair(done: int, total: int) -> None:
        if "ticker" not in comparing:
            derivation.__exit__(None, None, None)
            comparing["ticker"] = jlens_progress.StageTicker(
                self, "comparing_layers", start=99.0, end=99.0, total=total
            )
            comparing["ticker"].__enter__()
        if done == total or done % max(1, total // 50) == 0:  # about 50 row writes, not one per pair
            comparing["ticker"].step(done)

    try:
        report = compute_band_report(
            readout_service=readout_service,
            on_progress=on_prompt,
            on_layer=on_layer,
            on_cka_pair=on_cka_pair,
            prompts=prompts,
            layers=selected,
            control_seed=control_seed,
            model_id=loaded.name,
            jacobians=jacobians,
        )
    finally:
        derivation.__exit__(None, None, None)
        if "ticker" in comparing:
            comparing["ticker"].__exit__(None, None, None)

    # `compute_band_report` returns a BandReport already; rebuild through
    # `build_band_report` ONLY if it returned raw profiles. Guarded by shape so
    # the two entry points cannot drift into disagreeing about derivation text.
    if not hasattr(report, "boundaries"):
        report = build_band_report(
            model_id=loaded.name,
            profiles=report,
            control_seed=control_seed,
        )

    self.update_state(state="PROGRESS", meta=beat({"stage": "saving"}))
    path = save_band_report(ref.directory, report, identity=identity, provenance=provenance)
    logger.info("Wrote band report for %s to %s", loaded.name, path)

    return {
        "model_id": loaded.name,
        "slug": ref.slug,
        "layers": selected,
        "used_artifact": jacobians is not None,
        "control_seed": control_seed,
        # NULL is the honest answer, not a missing value: this model's profile
        # did not support a three-way split, and no boundary from another model
        # may be substituted (BR-002).
        "has_bands": report.has_bands,
        "boundaries": report.boundaries,
        "derivation": report.derivation,
        # 053 FR-9: both labelled sets, and where the prompts came from.
        "layer_sets": report.layer_sets,
        **(provenance or {"prompts_source": None, "disjoint_from_fit_corpus": "unknown"}),
        "path": str(path),
        **(identity or {"identity_check": None, "identity_warning": None}),
    }


def _band_identity(loaded, ref) -> Dict[str, Any]:
    """The lens's identity against the loaded weights, for a band report profiled through the lens. Raises
    `JLensRefusal` (`jlens_stale_lens`) for a stale lens; returns the fields the report stores otherwise."""
    from ..services import jlens_gate, jlens_identity

    check = jlens_identity.check_loaded(loaded, ref)
    warning = jlens_gate.refuse_stale(check, slug=ref.slug, model_id=getattr(loaded, "model_id", None))
    return {"identity_check": check.result, "identity_warning": warning}


@celery_app.task(
    name="src.workers.jlens_band_tasks.record_gate",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@jlens_progress.owns_its_failure
def record_gate_task(
    self,
    model_id: str,
    claim_set_replicated: bool,
    larger_scale_indicated: bool,
    rationale: str,
    replication_report_id: Optional[str] = None,
    *,
    decided_by: str,
    approval_id: Optional[str] = None,
    lens_id: Optional[str] = None,
    queued_lens_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Record the Phase-0 GO / NO-GO decision against a computed band report.

    BOUND (050 FR-050.2): the gate is written with the lens file's and band report's SHA-256, the resolved
    replication report and the weights identity it judged, and `decided_by` as the route read it from the header.
    `jlens_gate.bind_gate` refuses what cannot be bound; it ran at the route too, and runs again here because the
    lens can change between queuing and running.

    THE INPUTS ARE FINDINGS, NOT SCORES, and they stay that way through the
    API: `claim_set_replicated` is the question BR-003 actually asks and is
    supplied by the analysis. There is deliberately no numeric criterion — a
    threshold on any single metric would become the definition of the gate, and
    the metric most likely to be reached for is next-token agreement, which
    BR-004 forbids being scored on at all.
    """
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services.jlens_band_report import build_band_report, decide_gate
    from ..services.jlens_band_service import profile_from_dict, save_gate

    from ..api.v1.endpoints.jlens import _service
    from ..services import jlens_identity

    with get_sync_db() as db:
        record = db.query(Model).filter(Model.id == model_id).first()
        if record is None:
            raise ValueError(f"No model with id {model_id!r}")
        repo_id = record.repo_id
        from ..services.jlens_artifact_service import lens_key_for

        ref = _service().find(lens_key_for(repo_id, lens_id))
        if ref is None:
            raise ValueError(f"No J-lens artifact directory for {repo_id}")
        # The weights the row names NOW against the ones the lens records (FR-050.6), read while the row is live.
        identity_check = jlens_identity.check(record, ref)

    from ..services import jlens_gate
    from ..services.jlens_band_report import decision_for

    # REFUSED, not defaulted: no band report, or one stored without its control seed (FR-050.5: it used to be
    # re-derived under seed 0). A gate recorded without the evidence it weighs is what BR-003 exists to prevent.
    stored = jlens_gate.band_report_for_gate(ref.directory, model_id=model_id)
    bound = jlens_gate.bind_gate(
        ref, model_id=model_id,
        decision=decision_for(claim_set_replicated, larger_scale_indicated),
        report_id=replication_report_id,
        identity_check=identity_check,
    )
    # ENH-016 B5 review: the operator decided about the file the ROUTE bound. If another file is under this lens id
    # now (make-default swapped it, or a publish replaced it), recording the decision would credit a lens nobody
    # judged. Refuse; a task queued before this argument existed (None) keeps the old behaviour.
    if queued_lens_sha256 is not None and bound["lens_sha256"] != queued_lens_sha256:
        from ..services import jlens_next

        raise jlens_gate.JLensRefusal(
            409, "jlens_lens_changed_since_queued",
            f"The lens {ref.slug!r} changed after this gate was queued; record the gate again so it judges this lens.",
            {"slug": ref.slug, "queued_lens_sha256": queued_lens_sha256, "lens_sha256": bound["lens_sha256"]},
            next=[jlens_next.next_read_gate(ref.slug)])

    band_report = build_band_report(
        model_id=stored.get("model_id", repo_id),
        profiles=[profile_from_dict(p) for p in stored.get("profiles", [])],
        control_seed=stored["control_seed"],
    )

    gate = decide_gate(
        model_id=repo_id,
        band_report=band_report,
        claim_set_replicated=claim_set_replicated,
        larger_scale_indicated=larger_scale_indicated,
        rationale=rationale,
        replication_report_id=replication_report_id,
    )
    path = save_gate(ref.directory, gate, bound=bound, decided_by=decided_by, approval_id=approval_id)
    logger.info("Recorded gate %s for %s at %s", gate.decision.value, repo_id, path)
    # 057 FTDD section 3: the gate record of a lens whose acceptance verdict uses the paired interval.
    from ..services import math_fix_stamps

    math_fix_stamps.stamp_artifact_sync("jlens_gate", ref.slug, ["057.jlens_gate"])

    return {
        "model_id": repo_id,
        "slug": ref.slug,
        "decision": gate.decision.value,
        "blocking": gate.is_blocking(),
        "rationale": gate.rationale,
        "has_bands": band_report.has_bands,
        "bound": bound,
        "decided_by": decided_by,
        "path": str(path),
    }
