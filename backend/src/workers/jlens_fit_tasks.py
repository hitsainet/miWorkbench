"""
Celery task for fitting a J-lens artifact (Phase 4.3).

GPU-BOUND AND SINGLE-FLIGHT. Fitting runs a forward and a linearised pass per
layer over a corpus, with the whole model resident. It shares the `extraction`
queue for the same reason circuit validation and calibration do: one GPU, and
these are the jobs that occupy it.

THE TASK NAME IS EXPLICIT AND FULLY QUALIFIED. `task_routes` globs match the
TASK NAME, not the module path, so a task registered under a short name
silently lands on the default queue — a defect this project has already shipped
once. The name here matches the route glob in `celery_app.py` exactly.

STAGE, VALIDATE, THEN COMMIT. The fit writes to a staging directory that
discovery excludes; it is moved into the mounted registry only if validation is
serviceable. A half-written or unvalidated artifact in the mounted directory is
served, and the consumer says nothing about it.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional, Sequence

from ..core.celery_app import celery_app
from .task_heartbeat import beat
from . import jlens_progress
from ..core.cancellation import refuses_terminal_row
from .gpu_job import gpu_job
from ..core.config import settings
from ..services.gpu_placement import AUTO

logger = logging.getLogger(__name__)


@celery_app.task(
    name="src.workers.jlens_fit_tasks.fit_jlens_artifact",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_fit", can_split=False)
@jlens_progress.owns_its_failure
def fit_jlens_artifact(
    self,
    model_id: str,
    prompts: List[str],
    layers: Optional[List[int]] = None,
    # FULL BACKWARD IS THE STANDARD RECIPE (D4). Frozen Q/K is an
    # ABLATION — useful, and not the default. This defaulted to True, so
    # every fit started from the API or MCP silently ran the ablation while
    # the fitter class it constructs defaults to False; the aligned recipe
    # was unreachable without naming the flag explicitly, and the artifact
    # published on 2026-08-03 records `frozen_qk` for exactly this reason.
    freeze_qk: bool = False,
    corpus_name: str = "unspecified",
    semantic_probe: Optional[Dict[str, Any]] = None,
    allow_coverage_loss: bool = False,
    allow_quality_regression: bool = False,
    freeze_norms: bool = False,
    target_layer: str = "final",
    convergence_delta: Optional[float] = None,
    # What the endpoint resolved: "auto", or the UUID of the card the caller
    # named. A card that cannot be used fails the task with the reason.
    gpu_request: str = AUTO,
    # ENH-016 053 (operator, 2026-12-10): keep this fit as a LAYER-GROUP PART under `<slug>.parts/<label>/` instead
    # of publishing it; `merge_jlens_parts` combines the parts on the CPU. None publishes as before.
    part_label: Optional[str] = None,
    replace_part: bool = False,
    # ENH-016 B4 (Part A): the reference implementation's positions, token cap and stop rule. None keeps the fitter's
    # defaults (16, 128, running_mean, window 1), and the values used are recorded in config.yaml.
    skip_first_positions: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    stop_rule: Optional[str] = None,
    stop_window: Optional[int] = None,
    max_prompts: Optional[int] = None,
    # A corpus the WORKER draws (a Hugging Face dataset, the default wikitext-103), when `prompts` is empty.
    corpus_source: Optional[Dict[str, Any]] = None,
    # ENH-016 B4 (Part B): continue the part with this label from its saved fit state, and checkpoint every N
    # counted prompts so a killed job resumes instead of losing hours.
    resume_from_part: Optional[str] = None,
    checkpoint_every: Optional[int] = None,
    # 2026-12-15: admit a continuation whose saved state was fitted by other fitter source (`fitter_code`); every
    # other provenance field is still compared, and the part records both digests (`fitter_code_chain`).
    acknowledge_fitter_change: bool = False,
    # ENH-016 B5: publish into the lens slot `<model-slug>@<variant>` (the route derives the name, D1); None is the
    # model's default slot, exactly as before.
    variant: Optional[str] = None,
    # 052 FR-052.5: the corpus as the route resolved it (kind, version id, manifest digest, repository, commit,
    # split, column, sampling parameters), written to config.yaml as one `corpus_source:` flow line.
    corpus_record: Optional[Dict[str, Any]] = None,
    # How the default corpus or dataset was turned into prompts (`chunks`, `records`, or `as_given` for inline prompts and versions). Kept in
    # a part's fit state, so a continuation drawing its corpus another way is refused naming the field.
    corpus_construction: str = "as_given",
    # ENH-016 053 (BR-109): measure the fit and write nothing (no artifact, part or staging directory); the
    # measurement row is the result. `quoted` is what the plan quoted, stored beside the measured figures.
    measure_only: bool = False,
    chunk_n_inputs: Optional[int] = None,
    quoted: Optional[Dict[str, Any]] = None,
    # The lens slot the fit is for, when the caller names one (B5's lens identity); recorded on the measurement.
    lens_id: Optional[str] = None,
    # ENH-016 053 D-053-A: this fit is ONE LAYER GROUP of an automatic grouped fit (`services/jlens_fit_groups`):
    # {parent, repo_id, labels, index, variant}. It is kept as the part `labels[index]`; the last group to finish
    # merges every part under an exclusive claim and completes the parent row.
    auto_group: Optional[Dict[str, Any]] = None,
    # 056 FTDD §4 (operator 2026-12-20): the REFIT BASELINE of a `jlens_layers` WSP bundle. The fit's output target
    # is the bundle's directory (`baselines/refit.safetensors`, sealed on the bundle row); nothing is staged,
    # published or kept as a part.
    wsp_baseline_bundle_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Fit, validate and publish a J-lens artifact for one model.

    Returns a dict rather than raising on a validation failure: a fit that
    produced a real artifact which then failed validation is a RESULT the user
    needs to see per-check, not an opaque task error. A fit that could not run
    at all still raises.

    `max_retries=0` deliberately. A fit takes minutes on a GPU shared with
    serving; an automatic retry of a job that OOMed would take the card again
    at the worst possible moment.
    """
    from ..ml.jlens_fitter import JacobianFitter
    from ..models.model import Model
    from ..services.jlens_artifact_service import (
        ArtifactCoverageLoss,
        ArtifactQualityRegression,
        JLensArtifactService,
    )
    from ..services.jlens_model_registry import (
        estimate_fit_working_mb,
        estimate_weights_mb,
        load_for_readout,
    )
    from ..core.database import get_sync_db

    # RELEASE THE CARD WHEN THE FIT IS DONE. `load_for_readout` caches the model
    # so a fit does not reload it per prompt, and NOTHING dropped it afterwards:
    # `clear_cache` existed with zero callers. An LFM2 fit left 4.0 GB resident
    # on the shared 3090 at 0% utilisation from the moment it finished until the
    # pod was next restarted — on a card miServer serves from.
    #
    # `try/finally` around the LOAD and everything after it, because the release
    # must happen on the failure paths too: an OOM or a validation raise is
    # exactly when the card most needs to come back. The load used to sit
    # outside the guarded block, so a CUDA OOM part-way through `from_pretrained`
    # left its allocations on the card with nothing to release them.
    placement = None
    loaded = None
    if not prompts and corpus_source:
        # DRAWN HERE, not in the request: a 1000-document corpus does not fit the body cap, and the worker is
        # where the dataset can be read. The name records the draw so the corpus can be re-derived.
        from ..services.jlens_fit_corpus import draw_hf_corpus

        prompts, corpus_name = draw_hf_corpus(corpus_source)
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            repo_id = record.repo_id

            # ON THE CARD THE CALLER CHOSE, or the one Auto picks against the
            # memory free NOW. This was `"cuda" if available` — the CURRENT
            # device, index 0, which on this node is the 12 GB card whatever
            # else is free. The card is written to the task's row BEFORE the
            # load, so a fit that dies loading still says where it tried.
            #
            # ONE CARD, NEVER SPLIT (no `allow_shard`). The fit's backward runs
            # `autograd.grad(..., is_grads_batched=True)` with `retain_graph`
            # over the whole forward, in chunks sized to MAX_BACKWARD_BYTES
            # (2 GiB) of cotangents and gradients on top of the saved
            # activations. A split fills each card to its budget and leaves only
            # SHARD_RESERVE_MB (1 GiB) free there, so that workspace has nowhere
            # to go; and a batched backward across accelerate's cross-card
            # copies has not been run on two GPUs. A model no single card holds
            # is refused with the figures rather than started.
            # WITH ITS BACKWARD'S MEMORY, not a forward pass's 2 GiB (review
            # round 3): the fit keeps its forward graph for a batched backward,
            # about 3 GiB beyond the weights for a 12B model at the default
            # prompt length. Sized with the model's tokenizer, before the load.
            placement = jlens_progress.place_on_card(
                self.request.id, gpu_request, required_mb=estimate_weights_mb(record),
                headroom_mb=estimate_fit_working_mb(
                    record, prompts, layers=layers, target_layer=target_layer,
                    max_seq_len=max_seq_len if max_seq_len is not None else _default_max_seq_len(),
                ),
            )
            # THE WEIGHTS IDENTITY, read once from the row the fit loads, before the load (050 FR-050.20): the
            # revision the loader resolves, the dtype the shared rule gives, the quantization and origin.
            from ..services.jlens_identity import current_identity

            identity = current_identity(record)
            loaded = load_for_readout(record, placement=placement)

        _check_identity_dtype(identity, loaded)
        result = _fit_and_publish(
            self,
            loaded=loaded,
            identity=identity,
            model_id=model_id,
            repo_id=repo_id,
            prompts=prompts,
            layers=layers,
            freeze_qk=freeze_qk,
            corpus_name=corpus_name,
            semantic_probe=semantic_probe,
            allow_coverage_loss=allow_coverage_loss,
            allow_quality_regression=allow_quality_regression,
            freeze_norms=freeze_norms,
            target_layer=target_layer,
            convergence_delta=convergence_delta,
            part_label=part_label,
            replace_part=replace_part,
            skip_first_positions=skip_first_positions,
            max_seq_len=max_seq_len,
            stop_rule=stop_rule,
            stop_window=stop_window,
            max_prompts=max_prompts,
            resume_from_part=resume_from_part,
            checkpoint_every=checkpoint_every,
            acknowledge_fitter_change=acknowledge_fitter_change,
            variant=variant,
            corpus_record=corpus_record,
            corpus_construction=corpus_construction,
            measure_only=measure_only,
            chunk_n_inputs=chunk_n_inputs,
            quoted=quoted,
            lens_id=lens_id,
            auto_group=auto_group,
            wsp_baseline_bundle_id=wsp_baseline_bundle_id,
        )
    except BaseException as exc:
        from ..services.gpu_job_claim import DuplicateExecution, JobHandoff

        # THE PARENT FAILS NAMING THIS GROUP (D-053-A); the group's own row is failed by `owns_its_failure`. A
        # handoff is not a failure: the job runs on elsewhere under the same id.
        if auto_group and not isinstance(exc, (JobHandoff, DuplicateExecution)):
            from ..services import jlens_fit_groups

            jlens_fit_groups.group_failed(auto_group, self.request.id, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # DROP OUR OWN REFERENCE FIRST. `clear_cache` nulls the CACHE's entry
        # and then runs gc + `torch.cuda.empty_cache()` — but this frame still
        # held `loaded`, so there was nothing for gc to collect and
        # `empty_cache` had no free blocks to return. The first version of this
        # release looked correct and recovered only the activation workspace:
        # 7706 MiB fell to 2608 MiB, which is LFM2's fp16 weights still sitting
        # on a card miServer serves from.
        #
        # The three tests written with it all passed, because they asserted
        # `clear_cache` was CALLED. Being called is not being effective.
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)
    if auto_group:
        # AFTER the card is released (the finally above): the merge is CPU work.
        from ..services import jlens_fit_groups

        merged = jlens_fit_groups.group_finished(auto_group, self.request.id, result)
        if merged is not None:
            result = {**result, "merged": merged}
    return result


@celery_app.task(
    name="src.workers.jlens_fit_tasks.revalidate_staged_artifact",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_revalidate")
@jlens_progress.owns_its_failure
def revalidate_staged_artifact(
    self,
    model_id: str,
    semantic_probe: Optional[Dict[str, Any]] = None,
    allow_coverage_loss: bool = False,
    allow_quality_regression: bool = False,
    # What the endpoint resolved: "auto", or the UUID of the card the caller
    # named. A card that cannot be used fails the task with the reason.
    gpu_request: str = AUTO,
    # ENH-016 B5: the lens id whose STAGING to re-validate and commit (`<model-slug>@<variant>` for a variant slot);
    # None is the default slot.
    lens_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Re-run validation on an ALREADY-FITTED staged artifact, and commit it.

    THE CAPABILITY THE REFUSAL MESSAGE ALREADY PROMISED. When validation
    refuses, `_validate_and_commit` keeps the staging directory and logs "so it
    can be re-validated without refitting" — and until this task existed there
    was no route, worker or MCP tool that could do that. The only way back was
    to pay for the entire fit again, which is the opposite of what keeping the
    directory was for. Documentation over an unreachable capability is this
    repo's signature failure and this one was in an operator-facing log line.

    Two things make a re-validation worth having rather than a convenience:

      * A FIXTURE IS NOT A LENS. Most SEMANTIC failures are a bad probe — a
        token the model would not reach, or one that appears in the prompt. The
        artifact is fine and only the question was wrong.
      * A READOUT BUG IS NOT A LENS EITHER. gemma-4-12B's 53-minute fit was
        refused because `_resolve_final_norm` missed the norm on a nested
        unified architecture, so every readout dropped the learned per-channel
        gain. The Jacobians were correct throughout.

    It still needs the GPU: SEMANTIC runs a real forward pass. It is far
    cheaper than a fit — one model load and a handful of prompts against
    minutes to hours of accumulation.

    Returns the same `validation` block a fit returns, so a caller can read one
    shape from either path.
    """
    from ..models.model import Model
    from ..services.jlens_artifact_service import JLensArtifactService
    from ..services.jlens_model_registry import estimate_weights_mb, load_for_readout
    from ..core.database import get_sync_db

    # SAME RELEASE DISCIPLINE AS THE FIT, and for the same reason: this holds
    # the whole model on a card miServer serves from, and the release has to happen
    # on the failure paths too — including a load that dies part-way. See
    # `fit_jlens_artifact` for what a missing release cost once.
    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            repo_id = record.repo_id

            # ON THE CARD THE CALLER CHOSE; see `fit_jlens_artifact`.
            #
            # MAY SPLIT, unlike the fit. Re-validation runs no backward: the
            # SEMANTIC check is a readout through `ReadoutService`, whose hooks
            # copy each residual off its card as it is produced.
            placement = jlens_progress.place_on_card(
                self.request.id,
                gpu_request,
                required_mb=estimate_weights_mb(record),
                allow_shard=True,
            )
            loaded = load_for_readout(record, placement=placement)

        from ..services.jlens_artifact_service import lens_dir_name, lens_key_for

        service = JLensArtifactService(settings.jlens_artifacts_dir)
        lens_key = lens_key_for(repo_id, lens_id)
        staging = service.staging_dir(lens_key)
        ref = service._ref_for(staging) if staging.is_dir() else None  # noqa: SLF001
        if ref is None:
            raise ValueError(
                f"No staged J-lens artifact for {repo_id} at {staging}. A "
                "re-validation reads work a fit already did; there is nothing "
                "staged to re-validate."
            )

        # THE LAYERS COME FROM THE ARTIFACT, never from the caller. `validate`
        # compares what it finds against `expected_layers`, so letting a caller
        # name them would let a wrong list turn a complete artifact into a
        # missing-layers failure — or, worse, pass a partial one.
        payload = service._load_payload(ref)  # noqa: SLF001 - same package concern
        if not payload:
            raise ValueError(
                f"The staged artifact at {staging} did not deserialize, so "
                "there is nothing to validate."
            )
        fitted_layers = sorted(int(k) for k in payload)

        # THROUGH `beat()`, like every other report in this module. A bare
        # meta dict REPLACES the previous one, so it erases the liveness
        # timestamp and the janitor reaps work that is still running
        # (MIS-E2E-096). Caught by test_wave7_group3 on the first run of
        # this task — the guard bites.
        self.update_state(state="PROGRESS", meta=beat({"stage": "validating"}))
        published, coverage_refusal, report, semantic_result = _validate_and_commit(
            service=service,
            ref=ref,
            loaded=loaded,
            repo_id=repo_id,
            lens_key=lens_key,
            fitted_layers=fitted_layers,
            semantic_probe=semantic_probe,
            allow_coverage_loss=allow_coverage_loss,
            allow_quality_regression=allow_quality_regression,
        )

        jlens_progress.finish_row(self.request.id)
        return {
            "model_id": model_id,
            "repo_id": repo_id,
            "slug": ref.slug,
            "lens_id": lens_dir_name(lens_key),
            "layers": fitted_layers,
            "revalidated": True,
            "published": published,
            "unpublished_reason": _unpublished_reason(
                published=published,
                coverage_refusal=coverage_refusal,
                semantic_result=semantic_result,
                report=report,
            ),
            "validation": _validation_block(report),
        }
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)


def _check_identity_dtype(identity: Any, loaded: Any) -> None:
    """The identity's dtype must be the dtype the load used (FTID 3.5). A disagreement fails the fit with both values;
    recording either one silently would make the lens claim weights it was not fitted on. A model loaded without a
    dtype record (a test double) has nothing to disagree with."""
    from ..ml.native_dtype import load_dtype_record

    record = load_dtype_record(getattr(loaded, "model", None))
    used = (record or {}).get("model_dtype")
    if used is not None and identity.dtype != used:
        raise ValueError(
            f"the weights identity says dtype {identity.dtype!r} but the model loaded at {used!r}; the lens would "
            "record weights it was not fitted on"
        )


def _fit_and_publish(
    self,
    loaded,
    model_id: str,
    repo_id: str,
    prompts: List[str],
    layers: Optional[List[int]],
    freeze_qk: bool,
    corpus_name: str,
    semantic_probe: Optional[Dict[str, Any]],
    allow_coverage_loss: bool,
    allow_quality_regression: bool,
    freeze_norms: bool,
    target_layer: str,
    convergence_delta: Optional[float],
    *,
    identity: Any,
    part_label: Optional[str] = None,
    replace_part: bool = False,
    skip_first_positions: Optional[int] = None,
    max_seq_len: Optional[int] = None,
    stop_rule: Optional[str] = None,
    stop_window: Optional[int] = None,
    max_prompts: Optional[int] = None,
    resume_from_part: Optional[str] = None,
    checkpoint_every: Optional[int] = None,
    acknowledge_fitter_change: bool = False,
    variant: Optional[str] = None,
    corpus_record: Optional[Dict[str, Any]] = None,
    corpus_construction: str = "as_given",
    measure_only: bool = False,
    chunk_n_inputs: Optional[int] = None,
    quoted: Optional[Dict[str, Any]] = None,
    lens_id: Optional[str] = None,
    auto_group: Optional[Dict[str, Any]] = None,
    wsp_baseline_bundle_id: Optional[str] = None,
) -> Dict[str, Any]:
    """The fit itself, split out so the caller can guarantee the GPU release."""
    from ..ml.jlens_fitter import (
        DEFAULT_CONVERGENCE_DELTA,
        DEFAULT_MAX_SEQ_LEN,
        DEFAULT_STOP_RULE,
        DEFAULT_STOP_WINDOW,
        SKIP_FIRST_N_POSITIONS,
        JacobianFitter,
    )
    from ..services.jlens_artifact_service import JLensArtifactService

    # None means the fitter's default. Passed explicitly rather than defaulted
    # in the signature so the value that was ACTUALLY used is the one written
    # into config.yaml below — a recipe naming a threshold the fit did not use
    # is worse than one naming none.
    fitter = JacobianFitter(
        loaded.model,
        loaded.tokenizer,
        loaded.structure,
        freeze_qk=freeze_qk,
        freeze_norms=freeze_norms,
        target_layer=target_layer,
        convergence_delta=(
            convergence_delta
            if convergence_delta is not None
            else DEFAULT_CONVERGENCE_DELTA
        ),
        skip_first_positions=(
            skip_first_positions if skip_first_positions is not None else SKIP_FIRST_N_POSITIONS
        ),
        max_seq_len=max_seq_len if max_seq_len is not None else DEFAULT_MAX_SEQ_LEN,
        stop_rule=stop_rule or DEFAULT_STOP_RULE,
        stop_window=stop_window if stop_window is not None else DEFAULT_STOP_WINDOW,
        chunk_n_inputs=chunk_n_inputs,
    )

    # MIS-E2E-096: through `beat()`. A bare meta dict REPLACES the previous
    # meta, so a plain `update_state` here erases the liveness timestamp the
    # stuck-task janitor reads — the task then looks like it has not
    # reported since whenever `beat()` last ran, and a long fit gets
    # reaped mid-flight.
    self.update_state(state="PROGRESS", meta=beat({"stage": "fitting", "prompts_seen": 0}))

    # SAY IT IS RUNNING BEFORE THE FIRST PROMPT FINISHES. The row is opened as
    # `queued` and, without this, only flips when `on_progress` first fires —
    # which is after a whole prompt's Jacobians are accumulated. On a 12B model
    # that is MINUTES per prompt (measured 2026-09-05: 3.4 min/prompt across 47
    # layers), so the longest-running job in the product was the one that
    # displayed "queued · 0%" while the GPU sat at 100%.
    #
    # jlens_acquire_tasks already does this in both of its entry points; the
    # fit task was the one that did not, which is exactly backwards — acquire
    # finishes in seconds and a fit runs for hours.
    jlens_progress.mark_running(self.request.id, progress=0.5)

    total_prompts = max(len(prompts) if max_prompts is None else min(len(prompts), int(max_prompts)), 1)

    # ENH-016 B4 (Part B): a PART fit keeps its fp32 state, checkpoints it, and can continue from it.
    if resume_from_part:
        part_label = resume_from_part
        replace_part = True  # the continued fit supersedes the part it continued
    resume = _resume_setup(service_root=settings.jlens_artifacts_dir, repo_id=repo_id, part_label=part_label,
                           resume_from_part=resume_from_part, replace_part=replace_part, identity=identity,
                           checkpoint_every=checkpoint_every, corpus_construction=corpus_construction,
                           acknowledge_fitter_change=acknowledge_fitter_change)
    # THE CUMULATIVE TARGET. `prompts_seen` counts every prompt of a continued part (earlier runs included), so its
    # denominator must too: a 200-prompt part continued by 300 read "461/300" live (2026-12-15) instead of "461/500".
    target_prompts = int(resume.before) + total_prompts

    # The cancellation channel. `on_progress` fires once per prompt, which is
    # the natural checkpoint: seconds on a small model, minutes on a large one,
    # and in both cases far cheaper than the alternative of not being able to
    # stop at all.
    _cancelled = jlens_progress.cancel_checker(self.request.id)

    # THE CONVERGENCE, ON THE TASK RECORD (2026-12-15): the same dict goes to the row's `progress_detail` (read by
    # get_task_status and GET /task-queue/{id}, so a reload keeps "delta vs threshold") and to the Celery meta (read by
    # list_active_jobs). It carries a projected prompt count, an estimate (services/fit_convergence.py).
    from ..services.fit_convergence import ConvergenceTracker

    convergence = ConvergenceTracker(convergence_delta=getattr(fitter, "convergence_delta", None),
                                     stop_rule=getattr(fitter, "stop_rule", None),
                                     stop_window=getattr(fitter, "stop_window", None), total_prompts=target_prompts)

    def on_progress(progress):
        if _cancelled():
            # SCOPE AND TARGET, NOT A BARE MESSAGE. `TaskCancelled` is now an
            # alias of `OperatorCancelled`, whose signature is
            # (scope, target_id, reason, detail). Passing one argument raised
            # TypeError here — which `except TaskCancelled` below does NOT
            # catch, so it reached `owns_its_failure`, which marks the row
            # FAILED. The operator's cancellation became a crash report, on
            # the one path the module docstring cites as hardware-verified.
            raise jlens_progress.TaskCancelled(
                "jlens_task", self.request.id,
                detail=(
                    f"cancelled after {progress.prompts_seen} of "
                    f"{target_prompts} prompts"
                ),
            )
        # The SAME numbers the heartbeat carries, written where Active
        # Operations and the J-Lens panel can see them. Without this a fit is
        # visible only to the browser tab that started it.
        detail = convergence.detail(progress)
        jlens_progress.update_row(
            self.request.id,
            status="running",
            progress=100.0 * min(getattr(progress, "run_prompts", 0) or progress.prompts_seen, total_prompts)
            / total_prompts,
            progress_detail=detail,
        )
        if auto_group:
            # THE PARENT'S PROGRESS IS THE GROUPS' MEAN (D-053-A), refreshed as each group moves.
            from ..services import jlens_fit_groups

            jlens_fit_groups.refresh_parent(auto_group["parent"])
        self.update_state(
            state="PROGRESS",
            meta=beat({
                "stage": "fitting",
                "prompts_seen": progress.prompts_seen,
                # THE DENOMINATOR TRAVELS TOO. It existed only as a local used
                # to compute the percentage and was then dropped, so a reader
                # could show "53%" but not "634 / 1200" without reconstructing
                # the total from a rounded percentage.
                "total_prompts": target_prompts,
                # "prompts this run / total so far" (plan item 6): a continued part's total includes earlier runs.
                "prompts_this_run": getattr(progress, "run_prompts", None),
                "prompts_total": progress.prompts_seen,
                # The RUNNING-MEAN change (the stop rule's value, ENH-016 B4).
                "last_delta": progress.last_delta,
                # The threshold the delta is racing. A delta with no target is
                # a number nobody can judge.
                "convergence_delta": fitter.convergence_delta,
                "converged": progress.converged,
                "stop_rule": fitter.stop_rule,
                # A diagnostic beside it, never the stop rule.
                "split_half_delta": getattr(progress, "split_half_delta", None),
                "prompts_skipped": getattr(progress, "prompts_skipped", 0),
                # The same reading as the row's, where list_active_jobs looks (`active_jobs.live_progress_detail`).
                "progress_detail": detail,
            }),
        )

    from ..services.jlens_fit_measure import PeakMeter, record_measurement

    try:
        # MEASURED, every fit (053 FR-1): wall time, card peak and host peak of THIS fitter's run.
        with PeakMeter(_fit_device(fitter)) as meter:
            result = fitter.fit(prompts, layers=layers, on_progress=on_progress, max_prompts=max_prompts,
                                corpus_name=corpus_name, state=resume.state, recover=resume.recover,
                                checkpoint_every=resume.checkpoint_every, on_checkpoint=resume.on_checkpoint)
    except jlens_progress.TaskCancelled as cancelled:
        from ..core.cancellation import GPU_LEASE_LOST

        if cancelled.reason == GPU_LEASE_LOST:
            # NOT THE OPERATOR'S STOP (multi-GPU Phase 3): the fit lost its GPU
            # lease and nothing made its row terminal. Recorded as its failure.
            logger.error("J-lens fit %s stopped: %s", self.request.id, cancelled.detail)
            jlens_progress.update_row(
                self.request.id, status="failed",
                error_message=f"Stopped: {cancelled.detail}. Run it again.",
            )
            return {"status": "failed", "model_id": model_id, "reason": GPU_LEASE_LOST,
                    "detail": cancelled.detail}
        # The row is ALREADY "cancelled" — the endpoint set it, which is how the
        # task found out. Do not write status here: `update_row` now refuses to
        # move a terminal row, and re-writing it would only add noise. Record
        # the stopping point and let the finally-block free the GPU.
        logger.info("J-lens fit %s stopped: %s", self.request.id, cancelled)
        jlens_progress.update_row(
            self.request.id, error_message=str(cancelled)
        )
        return {
            "status": "cancelled",
            "model_id": model_id,
            "detail": str(cancelled),
        }

    try:
        measurement = record_measurement(
            kind="measure_only" if measure_only else "fit", task_id=self.request.id, model_id=model_id,
            repo_id=repo_id, result=result, measured=meter.measured,
            recipe={**(fitter.recipe(sorted(result.jacobians)) if hasattr(fitter, "recipe") else {}),
                    "chunk_n_inputs": chunk_n_inputs, "corpus_name": corpus_name,
                    "corpus_construction": corpus_construction},
            quoted=quoted, lens_id=lens_id,
        )
    except Exception as exc:
        # A MEASURE-ONLY FIT WHOSE MEASUREMENT IS LOST PRODUCED NOTHING: it fails. A real fit keeps its lens; the
        # missing row is logged, never allowed to discard hours of GPU work. Logged WITHOUT the traceback: a kept
        # traceback holds this frame, and with it the loaded model past the card's release.
        if measure_only:
            raise
        logger.error("J-lens fit %s: the measurement row could not be written: %s: %s",
                     self.request.id, type(exc).__name__, exc)
        measurement = None
    if measure_only:
        # NOTHING WRITTEN (053 BR-109): no artifact, no part, no staging directory. The measurement is the result.
        resume.discard_checkpoint()
        jlens_progress.finish_row(self.request.id)
        return {
            "model_id": model_id, "repo_id": repo_id, "measure_only": True, "published": False,
            "prompts_seen": result.prompts_seen, "layers": sorted(result.jacobians), **_stop_block(result),
            "measurement": measurement,
        }

    if wsp_baseline_bundle_id:
        # THE BUNDLE DIRECTORY IS THE OUTPUT TARGET (056 FTDD §4): never staged, published or kept as a part.
        from ..services.jlens_wsp_score import write_refit

        sealed = write_refit(wsp_baseline_bundle_id, result.jacobians, prompts_seen=result.prompts_seen,
                             corpus_name=corpus_name, corpus_record=corpus_record)
        resume.discard_checkpoint()
        jlens_progress.finish_row(self.request.id)
        return {"model_id": model_id, "repo_id": repo_id, "wsp_baseline_bundle_id": wsp_baseline_bundle_id,
                "published": False, "prompts_seen": result.prompts_seen, "layers": sorted(result.jacobians),
                **_stop_block(result), "refit": sealed, "measurement": measurement}

    service = JLensArtifactService(settings.jlens_artifacts_dir)
    config_yaml = _config_yaml(
        loaded,
        result,
        freeze_qk,
        corpus_name,
        freeze_norms=freeze_norms,
        target_layer=target_layer,
        identity=identity,
        corpus_record=corpus_record,
        corpus_construction=corpus_construction,
        fitter_code_chain=resume.chain_for(result.prompts_seen),
    )
    #  TRAVELS IN THE CHECKPOINT, not only in config.yaml. A
    # consumer that mounts the directory reads the .pt; a community repo that
    # republishes just the .pt carries this and nothing else.
    if part_label:
        # A PART NEVER TOUCHES THE SHARED STAGING DIRECTORY (review 2026-12-11): `write_staged` clears it, which
        # destroyed a staged merge or gate-refused fit, and let two group fits on two cards race on one directory.
        from ..services.jlens_merge import parts_dir, write_part_fit

        ref = write_part_fit(service, repo_id, part_label, result.jacobians, config_yaml,
                             n_prompts=result.prompts_seen)
        # 052 FR-052.6: the fitting rows' hashes travel with the part; a continuation keeps the earlier runs' rows.
        _write_fit_hashes(ref.directory, prompts, previous_dir=(
            parts_dir(service, repo_id) / resume_from_part) if resume_from_part else None)
        # THE STATE TRAVELS WITH THE PART (Part B): written into the part's scratch directory before it is moved,
        # so the kept part and its state appear together. The checkpoint is removed once the part is kept.
        resume.save_final(ref.directory, result)
        self.update_state(state="PROGRESS", meta=beat({"stage": "validating"}))
        kept = _keep_as_part(
            self, service=service, ref=ref, loaded=loaded, model_id=model_id, repo_id=repo_id, result=result,
            semantic_probe=semantic_probe, part_label=part_label, replace_part=replace_part,
        )
        resume.discard_checkpoint()
        return {**kept, "resumed_from_part": resume_from_part, "recovered_from_checkpoint": resume.recover,
                "prompts_this_run": _run_count(result, resume)}
    from ..services.jlens_artifact_service import lens_dir_name, with_variant

    lens_key = with_variant(repo_id, variant)
    ref = service.write_staged(
        lens_key, result.jacobians, config_yaml, n_prompts=result.prompts_seen
    )
    # 052 FR-052.6: written into staging, so the commit moves it with the lens (and archives it with it).
    _write_fit_hashes(ref.directory, prompts)

    self.update_state(state="PROGRESS", meta=beat({"stage": "validating"}))
    published, coverage_refusal, report, semantic_result = _validate_and_commit(
        service=service,
        ref=ref,
        loaded=loaded,
        repo_id=repo_id,
        lens_key=lens_key,
        fitted_layers=sorted(result.jacobians),
        semantic_probe=semantic_probe,
        allow_coverage_loss=allow_coverage_loss,
        allow_quality_regression=allow_quality_regression,
    )
    unpublished_reason = _unpublished_reason(
        published=published,
        coverage_refusal=coverage_refusal,
        semantic_result=semantic_result,
        report=report,
    )

    # A PUBLISHED LENS KEEPS ITS FIT STATE (2026-12-15): the fp32 state is saved as a resumable part under a derived
    # label (`pub-<lens id>`), so the lens can later be continued with resume_from_part. Only a lens that published:
    # a refused fit's state would replace the served lens's. A failure here never undoes the publish; it is reported.
    state_part = _keep_published_state(service=service, repo_id=repo_id, lens_id=lens_dir_name(lens_key),
                                       result=result, config_yaml=config_yaml, prompts=prompts, identity=identity,
                                       corpus_construction=corpus_construction) if published else None

    jlens_progress.finish_row(self.request.id)
    return {
        "model_id": model_id,
        "repo_id": repo_id,
        "slug": ref.slug,
        "lens_id": lens_dir_name(lens_key),
        "state_part": state_part,
        "prompts_seen": result.prompts_seen,
        "converged": result.converged,
        # WHICH TEST THAT FLAG REFERS TO (MIS-E2E-080). "Converged" used to mean
        # "the running mean's own increment got small", which happens because n
        # grows, not because the estimate stabilised. A reader of an existing
        # artifact cannot tell the two apart unless the criterion is named, and
        # the word is doing evidential work in the artifact, the docs and the
        # gate decision.
        "convergence_criterion": result.convergence_criterion,
        "convergence_delta": result.convergence_delta,
        **_stop_block(result),
        "layers": sorted(result.jacobians),
        "size_bytes": result.size_bytes(),
        "published": published,
        "unpublished_reason": unpublished_reason,
        "validation": _validation_block(report),
    }


def _keep_published_state(*, service, repo_id: str, lens_id: str, result, config_yaml: str, prompts,
                          identity: Any, corpus_construction: str) -> Dict[str, Any]:
    """Keep a PUBLISHED fit's fp32 state as the resumable part `pub-<lens id>` (lens files, corpus hashes and
    `fit_state.pt`, with the provenance a part fit records), replacing the slot's previous one. Never raises: the lens
    is already published, so a failure is answered as `{"kept": false, "error"}` and logged."""
    from ..services.jlens_fit_state import STATE_FILE, save_state
    from ..services.jlens_merge import keep_part_fit, published_state_label, write_part_fit

    label = published_state_label(lens_id)
    try:
        if getattr(result, "state", None) is None:
            raise ValueError("the fitter returned no state")
        ref = write_part_fit(service, repo_id, label, result.jacobians, config_yaml, n_prompts=result.prompts_seen)
        _write_fit_hashes(ref.directory, prompts)
        provenance = {**_state_provenance(identity, corpus_construction), "published_lens_id": lens_id}
        info = save_state(ref.directory / STATE_FILE, result.state, provenance)
        keep_part_fit(service, repo_id, label, replace=True)
    except Exception as exc:  # noqa: BLE001 - the publish stands; the lost state is reported, not raised
        logger.error("J-lens fit of %s: the published lens's fit state was not kept as part %s: %s: %s",
                     lens_id, label, type(exc).__name__, exc)
        return {"kept": False, "part_label": label, "error": f"{type(exc).__name__}: {exc}"}
    return {"kept": True, "part_label": label, "resumable": True, "prompts_total": info.get("prompts_total"),
            "state_bytes": info.get("state_bytes"),
            "continue": f"fit_jlens_artifact(resume_from_part={label!r}, max_prompts=N), then "
                        f"merge_jlens_parts(parts=[{label!r}], as_variant=true) and revalidate_jlens_artifact"}


def _write_fit_hashes(directory, prompts, *, previous_dir=None) -> None:
    """052 FR-052.6: `fit-corpus-hashes.json` beside the artifact, hashes only. A continued part adds the rows its
    earlier runs read (from the kept part's own file) so the overlap check sees the whole chain."""
    from ..services import jlens_overlap

    previous = jlens_overlap.read_hash_file(previous_dir) if previous_dir is not None else None
    jlens_overlap.write_fit_hashes(directory, prompts, previous=previous)


def _keep_as_part(self, *, service, ref, loaded, model_id: str, repo_id: str, result, semantic_probe,
                  part_label: str, replace_part: bool) -> Dict[str, Any]:
    """A LAYER-GROUP fit (ENH-016 053): validated like any fit (SEMANTIC only when a probe names a layer of this
    group), then moved from its own `.fitting-<label>` directory to `<slug>.parts/<label>/`. Never published: a part covers some layers only, and
    the merged artifact is what gets validated and published."""
    from ..services.jlens_merge import keep_part_fit

    fitted = sorted(result.jacobians)
    semantic_result = (
        _run_semantic_check(service=service, ref=ref, loaded=loaded, probe=semantic_probe, fitted_layers=fitted)
        if semantic_probe else None
    )
    report = service.validate(ref, d_model=loaded.d_model, expected_layers=fitted, n_vocab=loaded.n_vocab,
                              semantic_result=semantic_result)
    part = keep_part_fit(service, repo_id, part_label, replace=replace_part)
    jlens_progress.finish_row(self.request.id)
    return {
        "model_id": model_id,
        "repo_id": repo_id,
        "slug": ref.slug,
        "part_label": part.slug,
        "prompts_seen": result.prompts_seen,
        "converged": result.converged,
        "convergence_criterion": result.convergence_criterion,
        "convergence_delta": result.convergence_delta,
        **_stop_block(result),
        "layers": fitted,
        "size_bytes": result.size_bytes(),
        "published": False,
        "unpublished_reason": (
            f"Kept as layer-group part {part.slug!r}; merge the parts with merge_jlens_parts, then publish the "
            "merged artifact with revalidate_jlens_artifact."
        ),
        "validation": _validation_block(report),
    }


class _Resume:
    """What a part fit needs to keep, checkpoint and continue its state (ENH-016 B4, Part B)."""

    def __init__(self, *, state=None, recover=False, checkpoint_path=None, checkpoint_every=None, provenance=None,
                 before=0, prior_chain=None):
        self.state = state
        self.recover = recover
        self.checkpoint_path = checkpoint_path
        self.checkpoint_every = checkpoint_every if checkpoint_path is not None else None
        self.provenance = provenance or {}
        self.before = before
        #: The fitter digests that produced the state's earlier prompts when they were not this build's (a
        #: continuation admitted with acknowledge_fitter_change), oldest first; empty when one fitter made them all.
        self.prior_chain = list(prior_chain or [])

    def chain_for(self, counted: int) -> Optional[List[Dict[str, Any]]]:
        """The part's `fitter_code_chain` at `counted` prompts: every digest in order with the prompts it covered;
        None when one fitter version produced every prompt."""
        if not self.prior_chain:
            return None
        from ..services.jlens_fit_state import fitter_chain

        return fitter_chain(self.prior_chain, self.provenance.get("fitter_code"), counted)

    def provenance_at(self, counted: int) -> Dict[str, Any]:
        chain = self.chain_for(counted)
        return {**self.provenance, "fitter_code_chain": chain} if chain else dict(self.provenance)

    def on_checkpoint(self, state) -> None:
        if self.checkpoint_path is None:
            return
        from ..services.jlens_fit_state import save_state

        save_state(self.checkpoint_path, state, self.provenance_at(state.counted))

    def save_final(self, directory, result) -> None:
        if self.checkpoint_path is None or getattr(result, "state", None) is None:
            return
        from pathlib import Path

        from ..services.jlens_fit_state import STATE_FILE, save_state

        save_state(Path(directory) / STATE_FILE, result.state, self.provenance_at(result.state.counted))

    def discard_checkpoint(self) -> None:
        if self.checkpoint_path is not None:
            from ..services.jlens_fit_state import remove_state

            remove_state(self.checkpoint_path)


def _run_count(result, resume: "_Resume") -> int:
    return int(result.prompts_seen) - int(resume.before)


def _state_provenance(identity: Any, corpus_construction: str) -> Dict[str, Any]:
    """What a saved fit state records and a continuation must share (see jlens_fit_state.check_provenance)."""
    from ..services.jlens_fit_state import fitter_code_digest

    return {
        "weights_identity": identity.model_dump_json() if identity is not None else None,
        "dtype": getattr(identity, "dtype", None),
        "library_versions": json.dumps(fit_library_versions(), sort_keys=True),
        "corpus_construction": corpus_construction,
        "fitter_code": fitter_code_digest(),
    }


def _resume_setup(*, service_root, repo_id: str, part_label: Optional[str], resume_from_part: Optional[str],
                  replace_part: bool, identity: Any, checkpoint_every: Optional[int],
                  corpus_construction: str = "as_given",
                  acknowledge_fitter_change: bool = False) -> "_Resume":
    """Decide where this fit's state comes from: a checkpoint of the same part (recovery after a kill), the part
    named by `resume_from_part` (a continuation), or nothing. Refuses, naming the field, a state made on other
    weights, dtype or fitter libraries. A fit with no part label keeps no state (it publishes directly)."""
    if not part_label:
        return _Resume()
    from ..services.jlens_artifact_service import JLensArtifactService
    from ..services.jlens_fit_state import (
        DEFAULT_CHECKPOINT_EVERY, STATE_FILE, check_provenance, load_state, prior_fitter_chain,
        remove_state,
    )
    from ..services.jlens_merge import checkpoint_path, parts_dir

    provenance = _state_provenance(identity, corpus_construction)
    service = JLensArtifactService(service_root)
    ckpt = checkpoint_path(service, repo_id, part_label)
    every = int(checkpoint_every) if checkpoint_every else DEFAULT_CHECKPOINT_EVERY
    if ckpt.is_file():
        state, saved = load_state(ckpt)
        try:
            check_provenance(saved, provenance, acknowledge_fitter_change=acknowledge_fitter_change)
        except ValueError:
            if not replace_part:
                raise
            logger.warning("discarding checkpoint %s made under another provenance (replace_part)", ckpt)
            remove_state(ckpt)
        else:
            return _Resume(state=state, recover=True, checkpoint_path=ckpt, checkpoint_every=every,
                           provenance=provenance, before=state.counted,
                           prior_chain=prior_fitter_chain(saved, state.counted, provenance["fitter_code"]))
    if resume_from_part:
        path = parts_dir(service, repo_id) / resume_from_part / STATE_FILE
        if not path.is_file():
            from ..ml.jlens_fitter import FitStateMismatch

            raise FitStateMismatch("resume_from_part", None, resume_from_part)
        state, saved = load_state(path)
        check_provenance(saved, provenance, acknowledge_fitter_change=acknowledge_fitter_change)
        if saved.get("published_lens_id"):
            # A continued `pub-` part still says which published lens it grew from.
            provenance = {**provenance, "published_lens_id": saved["published_lens_id"]}
        return _Resume(state=state, checkpoint_path=ckpt, checkpoint_every=every, provenance=provenance,
                       before=state.counted,
                       prior_chain=prior_fitter_chain(saved, state.counted, provenance["fitter_code"]))
    return _Resume(checkpoint_path=ckpt, checkpoint_every=every, provenance=provenance)


def _fit_device(fitter) -> Any:
    """The fitter's device for the peak meter; None when it cannot say (a stub model in a test)."""
    try:
        return fitter.device
    except Exception:  # noqa: BLE001
        return None


def _default_max_seq_len() -> int:
    from ..ml.jlens_fitter import DEFAULT_MAX_SEQ_LEN

    return DEFAULT_MAX_SEQ_LEN


def _stop_block(result) -> Dict[str, Any]:
    """The stop rule as run and the measured values, in one shape for every fit result (ENH-016 B4)."""
    return {
        key: getattr(result, key, None)
        for key in ("stop_rule", "stop_window", "final_running_mean_change", "split_half_delta", "prompts_skipped",
                    "skip_first_positions", "max_seq_len",
                    # which per-prompt statistic the stop rule averaged, and the max-layer DIAGNOSTIC (2026-12-16)
                    "delta_statistic", "final_max_layer_change")
    }


def _validation_block(report) -> Dict[str, Any]:
    """The per-check report, in ONE shape for every path that produces one.

    Shared with `revalidate_staged_artifact` deliberately: a caller that reads
    a fit result and a re-validation result should not have to know which
    produced it, and two hand-built copies of this dict are how the two come to
    disagree about a field name.
    """
    return {
        "serviceable": report.serviceable,
        "passed": report.passed,
        "summary": report.summary(),
        "results": [
            {
                "check": r.check.value,
                "status": r.status.value,
                "detail": r.detail,
                # WHAT THE CHECK ACTUALLY SAW. Dropped until now, which made a
                # failed SEMANTIC check unactionable: it said the intermediate
                # was absent from the top-k and never said what WAS there, so
                # the only way to learn was to publish the artifact the check
                # had just refused.
                "evidence": r.evidence,
            }
            for r in report.results
        ],
    }



def _validate_and_commit(
    *,
    service,
    ref,
    loaded,
    repo_id: str,
    fitted_layers: List[int],
    semantic_probe: Optional[Dict[str, Any]],
    allow_coverage_loss: bool,
    allow_quality_regression: bool,
    lens_key: Optional[str] = None,
):
    """Validate a STAGED artifact and commit it when it is serviceable.

    EXTRACTED SO A RE-VALIDATION CAN REACH IT. This sequence lived only inside
    `_fit_and_publish`, which meant the refusal message below — "the staged fit
    is kept ... so it can be re-validated without refitting" — described a
    capability that did not exist. There was no route, task or MCP tool that
    could validate a staged artifact and commit it; the only way back was to
    pay for the whole fit again, which is precisely what keeping the staging
    directory was supposed to avoid. Observed on gemma-4-12B (2026-09-05): a
    53-minute fit was refused by SEMANTIC over a readout bug, the artifact was
    intact, and the documented recovery path was unreachable.

    Returns `(published, coverage_refusal, report, semantic_result)`.
    """
    from ..services.jlens_artifact_service import (
        ArtifactCoverageLoss,
        ArtifactQualityRegression,
    )
    # USED AT THE COMMIT SITE BELOW, and it moved here with it. The extraction
    # left this import behind in `_fit_and_publish` while the only call to it
    # came here — a NameError on the first commit of every fit, which no test
    # exercising the fit path could see because none of them reach the commit
    # line. `test_no_undefined_names` caught it.
    from ..services.jlens_validation import defer_consumer_checks

    # SEMANTIC runs HERE or nowhere. The check needs a loaded model, and this
    # task is the one place in the system that has one alongside a freshly
    # written artifact — so leaving it NOT_RUN made `serviceable` false on every
    # successful fit, and the artifact was discarded seconds after being built.
    # It still needs a FIXTURE, which cannot be invented: the intermediate must
    # be one this model would plausibly reach and must not appear in the prompt.
    # So it is the caller's to supply, and its absence fails closed with a
    # stated reason rather than publishing on an unrun check.
    # ENH-016 B3: the gate needs NO fixture any more (the multihop pass@k set is vendored), so it ALWAYS runs. A caller's
    # `semantic_probe`, else the readout cases file's case for this model, is recorded as an informational row.
    from ..services.jlens_readout_cases import semantic_case

    semantic_result = _run_semantic_check(
        service=service,
        ref=ref,
        loaded=loaded,
        probe=semantic_probe or semantic_case(repo_id).probe(),
        fitted_layers=sorted(fitted_layers),
    )

    report = service.validate(
        ref,
        d_model=loaded.d_model,
        expected_layers=sorted(fitted_layers),
        n_vocab=loaded.n_vocab,
        semantic_result=semantic_result,
    )

    published = False
    coverage_refusal = None
    if report.serviceable:
        # `commit` requires the FULL pass, which needs a live external consumer.
        # Serviceable-but-not-passed still publishes locally, because the two
        # consumer-interop classes cannot run here and gating on them would
        # make every fit unusable. The report travels with the result so the
        # distinction is visible rather than implied.
        try:
            # ENH-016 B5: the LENS KEY (`repo_id` or `repo_id@variant`), so a variant publishes into its own slot.
            service.commit(
                lens_key or repo_id,
                defer_consumer_checks(report),
                allow_coverage_loss=allow_coverage_loss,
                allow_quality_regression=allow_quality_regression,
            )
            published = True
        except ArtifactQualityRegression as exc:
            # SAME SHAPE AS A COVERAGE REFUSAL, and for the same reason: the fit
            # succeeded and publishing was refused to protect something the user
            # already has. The staged fit survives so it can be published
            # deliberately rather than refitted.
            logger.warning("Refused to publish %s: %s", repo_id, exc)
            coverage_refusal = str(exc)
        except ArtifactCoverageLoss as exc:
            # NOT an error the user should have to read in a log. Publishing was
            # refused to protect layers they already paid GPU time for, and the
            # staged fit is kept so they can publish it deliberately.
            logger.warning("Refused to publish %s: %s", repo_id, exc)
            coverage_refusal = str(exc)
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            logger.error("Publishing %s failed: %s", repo_id, exc)
    else:
        # THE STAGED FIT SURVIVES A FAILED VALIDATION. This used to be
        # `service.discard_staged(repo_id)`, which destroyed a converged
        # 15-layer LFM2 artifact — 754 seconds of GPU time — because one
        # fixture token did not appear at one layer. The lens was fine; the
        # fixture was wrong, and there was then nothing left to re-validate
        # against, so proving that required paying for the whole fit again.
        #
        # Keeping it is safe: staging is excluded from discovery, so nothing
        # serves it, and `write_staged` clears the directory before the next
        # fit, so it cannot accumulate beyond one per model.
        logger.warning(
            "Not publishing %s: %s. The staged fit is kept at %s so it can be "
            "re-validated without refitting.",
            repo_id,
            report.summary(),
            service.staging_dir(lens_key or repo_id),
        )

    return published, coverage_refusal, report, semantic_result


def _unpublished_reason(
    *,
    published: bool,
    coverage_refusal: Optional[str],
    semantic_result,
    report,
) -> Optional[str]:
    """Why nothing was published, when the cause is a missing fixture.

    Without this the result reads "semantic=not_run" and the user is left to
    infer that the fit failed, when in fact it succeeded and was discarded
    for want of one prompt.
    """
    unpublished_reason = None
    if not published:
        if coverage_refusal is not None:
            unpublished_reason = coverage_refusal
        elif semantic_result is None:
            unpublished_reason = (
                "No semantic_probe was supplied, so the SEMANTIC check could not "
                "run and the artifact was not published. Supply "
                "{prompt, expected_intermediate, layer} — an intermediate the "
                "model should reach that does NOT appear in the prompt."
            )
        elif not report.serviceable:
            unpublished_reason = (
                "The artifact failed a local validation class; see `validation`."
            )

    return unpublished_reason


def _run_semantic_check(service, ref, loaded, probe: Optional[Dict[str, Any]], fitted_layers):
    """Read out the STAGED artifact through the SEMANTIC acceptance gate (ENH-016 B3).

    THE GATE IS `jlens_pass_at_k.gate_check`: the lens's multihop pass@10 over the reference's vendored multihop set
    must be STRICTLY GREATER than the logit lens's, over the same (fitted) layers. `probe` (a caller's fixture, or the
    readout cases file's single case) is run and recorded as an INFORMATIONAL row only: one item refused good lenses.

    Deliberately reads the file that was just written rather than the tensors
    still in memory. The in-memory ones are known good — they came straight out
    of the fitter — so checking them would confirm the fit and prove nothing
    about the artifact anyone else will load. A truncated or mis-keyed write is
    only visible on the way back in.

    A probe layer outside the fitted set is a fixture error, not a lens failure, and
    is reported as such: reading out at an unfitted layer has no Jacobian to
    apply and would fail for a reason that has nothing to do with the artifact.
    """
    from ..services.jlens_pass_at_k import gate_check
    from ..services.jlens_readout_service import JacobianTransport, ReadoutService
    from ..services.jlens_validation import CheckClass, CheckResult, CheckStatus

    probe = dict(probe or {})
    layer = probe.get("layer")
    if layer is not None and int(layer) not in fitted_layers:
        return CheckResult(
            CheckClass.SEMANTIC,
            CheckStatus.FAIL,
            (
                f"probe layer(s) {[int(layer)]} were not fitted (fitted: "
                f"{list(fitted_layers)}); there is no Jacobian to read out through"
            ),
        )

    payload = service._load_payload(ref)
    if payload is None:
        return CheckResult(
            CheckClass.SEMANTIC,
            CheckStatus.FAIL,
            "the staged artifact did not deserialize, so it cannot be read out",
        )

    # FAIL CLOSED, NEVER CRASH. The gate now runs on every publish (it needs no fixture), so a readout that cannot be
    # built must be a FAILED check with its reason — the staged fit kept, nothing published — not an exception that
    # takes the task's result (and its refusal message) with it.
    try:
        # The STAGED artifact's scales, read from the config written beside it.
        transport = JacobianTransport(
            {int(k): v for k, v in payload.items()},
            scales=service.layer_scales(ref),
        )
        readout_service = ReadoutService(
            model=loaded.model,
            tokenizer=loaded.tokenizer,
            structure=loaded.structure,
            unembedding=loaded.unembedding,
            model_name=loaded.name,
        )
    except Exception as exc:  # noqa: BLE001 - reported as the check's reason
        return CheckResult(CheckClass.SEMANTIC, CheckStatus.FAIL,
                           f"the acceptance gate could not read out the staged artifact: {type(exc).__name__}: {exc}")
    return gate_check(readout_service, transport, sorted(fitted_layers), informational_probe=probe or None)




def _fitter_code_digest() -> str:
    from ..services.jlens_fit_state import fitter_code_digest

    return fitter_code_digest()


def fit_library_versions() -> dict:
    """The library versions a fit ran on, for the recipe (BR-007).

    The recipe declared ``library_versions`` and nothing filled it, so every published
    lens said ``{}`` (GPU block 2, 2026-10-17). A lens is a function of the torch and
    transformers that computed its Jacobians and of the fitter that drove them; the
    fitter's version is the miWorkbench build (``/api/v1/version``: VERSION + commit). A
    library that cannot be read is recorded as ``"unknown"`` rather than omitted, so an
    absent key keeps meaning "not recorded" (pre-2026-10-17 artifacts).
    """
    import platform

    out = {"python": platform.python_version()}
    for name in ("torch", "transformers", "numpy", "safetensors"):
        try:
            out[name] = str(__import__(name).__version__)
        except Exception:  # noqa: BLE001 - provenance must not fail a finished fit
            out[name] = "unknown"
    try:
        from ..api.v1.endpoints.version import _read_version
        out["mistudio"] = _read_version()
    except Exception:  # noqa: BLE001
        out["mistudio"] = "unknown"
    return out


def _field(result, name: str) -> str:
    """A recipe field from the fit result, or `null` when the result does not carry it."""
    value = getattr(result, name, None)
    return "null" if value is None else str(value)


def _corpus_line(result, corpus_name: str) -> str:
    """One corpus name, or the chain's segment names joined when the part was continued."""
    state = getattr(result, "state", None)
    segments = getattr(state, "segments", None) or []
    names = [seg.get("corpus_name") for seg in segments]
    return " + ".join(names) if len(names) > 1 else corpus_name


def _chain_lines(result) -> List[str]:
    state = getattr(result, "state", None)
    if state is None or not getattr(state, "segments", None):
        return []
    chain = [{k: seg.get(k) for k in ("corpus_name", "n_prompts", "n_skipped", "prompt_digest")}
             for seg in state.segments]
    return [f"corpus_chain: {json.dumps(chain)}",
            # THE DELTA AFTER EACH CHECKPOINT AND AT THE END (plan item 5): [counted, running-mean, split-half].
            f"delta_trajectory: {json.dumps(state.trajectory)}"]


def _num(value) -> str:
    """A float for config.yaml, or `null` when it was never measured."""
    return "null" if value is None else repr(float(value))


def _config_yaml(
    loaded,
    result,
    freeze_qk: bool,
    corpus_name: str,
    freeze_norms: bool = False,
    target_layer: str = "final",
    *,
    identity: Any,
    corpus_record: Optional[Dict[str, Any]] = None,
    corpus_construction: str = "as_given",
    fitter_code_chain: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """The construction recipe, sufficient to rebuild the artifact (BR-007).

    `identity` (a `WeightsIdentity`, required) is the weights the lens was fitted on (050 FR-050.20): written as one
    flow-mapping line `weights_identity: {...}` that `jlens_identity.lens_identity` reads back, and the `dtype:` line
    is its resolved dtype, no longer the literal `fp16` every lens recorded whatever it loaded at.

    Per-layer applicability is recorded because a recipe choice can be
    INAPPLICABLE to a layer rather than merely unset: on a hybrid model
    frozen-Q/K is undefined wherever the layer does not attend, and an artifact
    must not be described as "frozen_qk" wholesale when the treatment reached a
    subset.
    """
    from ..services.jlens_readout_service import build_layer_applicability

    applicability = build_layer_applicability(
        loaded.structure, getattr(loaded.model, "config", None)
    )
    attended = [e.layer for e in applicability if e.has_attention]
    treatment = "frozen_qk" if freeze_qk else "full"

    lines = [
        f"model: {loaded.name}",
        f"d_model: {loaded.d_model}",
        f"n_layers: {loaded.n_layers}",
        f"n_vocab: {loaded.n_vocab}",
        f"dtype: {identity.dtype or 'unrecorded'}",
        f"weights_identity: {identity.model_dump_json()}",
        # One line of JSON (a YAML flow mapping): `read_config` is flat by design, and
        # this keeps the block readable by it without a second parser.
        f"library_versions: {json.dumps(fit_library_versions(), sort_keys=True)}",
        # Debt 2026-12-15: the fitter's source digest, so a MERGE compares what resume compares (the build key in
        # library_versions changes on every deploy and is not compared).
        f"fitter_code: {_fitter_code_digest()}",
        # 2026-12-15: a continuation admitted across a fitter change (acknowledge_fitter_change) names every digest
        # in order with the prompts each produced; absent when one fitter version produced them all.
        *([f"fitter_code_chain: {json.dumps(fitter_code_chain)}"] if fitter_code_chain else []),
        # THE RECIPE'S OWN VOCABULARY (BR-007). `JLensArtifactRecipe` declares
        # these fields and this writer emitted none of them, so the schema was a
        # contract nothing honoured and the provenance said nothing about how the
        # lens was built.
        #
        # THE TARGET IS THE CALLER'S CHOICE AND MUST BE REPORTED AS RUN. This
        # line was the literal string "final" — correct when the fitter always
        # ran to the last block, and a LIE the moment the target became
        # selectable. The parameter was added to this function's signature and
        # then never read, so a 15-of-16-layer penultimate fit published a
        # recipe claiming it targeted the final block. Nothing objected: the
        # value was threaded the whole way here and dropped on the last line.
        f"target_layer: {target_layer}",
        # THE PAPER'S DEFINITION, recorded as it was run: an expectation over
        # SOURCE positions of the summed effect on all subsequent target
        # positions. The previous fitter recorded `self_only_isolated` because
        # that is what it did — one source position, length-1 sub-network.
        "target_position_scope: all_subsequent",
        # THE REFERENCE'S POSITIONS (ENH-016 B4): the first `skip_first_positions` and the last position are
        # excluded from the source mean AND the target sum; a prompt keeping none is skipped and not counted.
        "source_position_aggregation: mean_over_valid_positions",
        # 057 FR-057.2 (M12b, a convention): sum over target positions t' > t, mean over source positions t; the name
        # is `core/math_names.py`'s.
        "position_aggregation: sum_tprime_mean_t",
        f"skip_first_positions: {_field(result, 'skip_first_positions')}",
        "skip_last_position: true",
        f"max_seq_len: {_field(result, 'max_seq_len')}",
        f"prompts_skipped: {_field(result, 'prompts_skipped')}",
        "differentiation_mode: reverse",
        "aggregation: mean",
        f"seq_len: {getattr(result, 'mean_seq_len', 0.0):.1f}",
        # PER-LAYER, NOT WHOLESALE. Describing a hybrid model's lens as
        # "frozen_qk" when the treatment reached 6 of 16 layers is the exact
        # overstatement this file's own docstring warns about. The requested
        # treatment and where it actually applied are separate facts.
        f"attention_gradients_requested: {treatment}",
        f"norm_statistics: {'frozen' if freeze_norms else 'differentiated'}",
        f"attention_gradients_applied_to_layers: {attended}",
        # THE LAYERS THIS ARTIFACT ACTUALLY COVERS, stated once and cheaply.
        # Everything else that needs them had to deserialise the whole tensor
        # file — 276 MB to answer "which layers?" — which is why the artifact
        # listing never carried the fact and a partial fit looked identical to
        # a full one right up until the readout refused.
        f"fitted_layers: {sorted(result.jacobians)}",
        # LAYERS WHERE THE LENS IS THE LOGIT LENS, exactly. The last decoder
        # layer has no blocks after it, so its sub-network is the identity and
        # J = I by construction. A Diff there is empty because the two lenses
        # ARE the same lens — not because they happen to agree — and an empty
        # top row read without that context looks like a finding.
        f"degenerate_layers: {result.degenerate_layers}",
        f"corpus: {_corpus_line(result, corpus_name)}",
        f"corpus_construction: {corpus_construction}",
        # 052 FR-052.5: the corpus as resolved (one flow line, as `library_versions`): kind, version id, manifest
        # digest, repository, commit, split, column and the sampling parameters. `null` when the caller gave none.
        f"corpus_source: {json.dumps(corpus_record, sort_keys=True) if corpus_record else 'null'}",
        # THE CORPUS AS A CHAIN (Part B): one segment per run, so a continued part says what each run added.
        *_chain_lines(result),
        f"n_prompts: {result.prompts_seen}",
        # `converged` MEANS THE RUNNING-MEAN RULE WAS MET (ENH-016 B4); the criterion says which test it is.
        f"converged: {str(result.converged).lower()}",
        f"convergence_delta: {result.convergence_delta}",
        f"convergence_criterion: {_field(result, 'convergence_criterion')}",
        f"stop_rule: {_field(result, 'stop_rule')}",
        f"stop_window: {_field(result, 'stop_window')}",
        f"final_running_mean_change: {_num(getattr(result, 'final_running_mean_change', None))}",
        # A DIAGNOSTIC, never the stop rule: two interleaved halves' disagreement.
        f"split_half_delta: {_num(getattr(result, 'split_half_delta', None))}",
        # THE SCALE, WITHOUT WHICH THE ARTIFACT IS WRONG. `_to_storage_dtype`
        # divides each matrix down so the fp16 cast cannot saturate, and its
        # docstring has always said the factor is recorded here — it was not.
        # Ranked readouts never noticed, because the model's final norm divides
        # a positive scalar straight back out. Everything that does NOT
        # normalise did: probe scores and intervention magnitudes were off by
        # an unrecorded per-layer factor, so they were not comparable across
        # layers, and an external consumer multiplying by W_U got the wrong
        # magnitudes — the exact case that docstring names.
        "layer_scales:",
    ]
    for layer in sorted(result.scales):
        lines.append(f"  {layer}: {result.scales[layer]!r}")

    # HOW POSITIONALLY STABLE the lens is, over the whole corpus. Both figures,
    # because the mean says what is typical and the max says how bad it gets —
    # and a lens is judged on the second. This used to be a single number taken
    # from whichever prompt happened to be last, and it used to be published
    # under a name belonging to a quantity nothing computes (MIS-E2E-081).
    # MIS-E2E-081: named for what it measures. These keys used to be
    # `linearisation_residual_{mean,max}`, which is a different quantity — one
    # this fitter never computes in production. The value is the spread of the
    # Jacobian's rows across SOURCE POSITIONS, normalised by |J|.mean().
    if result.position_spread_mean:
        lines.append("source_position_spread_mean:")
        for layer in sorted(result.position_spread_mean):
            lines.append(f"  {layer}: {result.position_spread_mean[layer]:.6g}")
    if result.position_spread_max:
        lines.append("source_position_spread_max:")
        for layer in sorted(result.position_spread_max):
            lines.append(f"  {layer}: {result.position_spread_max[layer]:.6g}")

    lines += [
        "per_layer_applicability:",
    ]
    for entry in applicability:
        lines.append(f"  - layer: {entry.layer}")
        lines.append(f"    has_attention: {str(entry.has_attention).lower()}")
        # Absent, never false: inapplicable is not the same as "checked and no".
        if entry.frozen_qk_applicable is None:
            lines.append("    frozen_qk_applicable: null  # INAPPLICABLE here")
        else:
            lines.append(
                f"    frozen_qk_applicable: {str(entry.frozen_qk_applicable).lower()}"
            )
    return "\n".join(lines) + "\n"
