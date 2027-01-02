"""The probe run, stage by stage (032 FR-5–FR-10, FR-12, FR-15).

`execute_probe_run` is the orchestration the Celery task calls. It is here rather than
in the task so the sequence can be driven by a test without Celery, and so the task
stays what it should be: a lease, a session, and an error handler.

THE STAGES ARE WRITTEN TO THE ROW AS THEY BEGIN. "Failed at token_capture" and "failed
at training" have different causes and different fixes, and a run that dies must be
diagnosable from its row rather than from a worker log that has since rotated.

⚠ THE CANCELLATION CHECK SITS AT EVERY STAGE BOUNDARY, and stage boundaries are the
finest points this pipeline can cleanly abandon work at. A check inside the capture
loop would also be honest, and the capture functions take a progress callback that a
caller can use for one — but the guarantee made here is the boundary, because that is
where the artifacts are consistent.

⚠ EVERY NUMBER THE RUN DEPENDS ON IS RECORDED IN `environment` (FR-15). Model revision,
dtype, template hash, seeds, per-stage wall times. A run nobody can reproduce is an
anecdote, and the reason this estate cannot compare its 21 older SAE trainings is
precisely that what fed them was not written down.
"""
from __future__ import annotations

import hashlib

import logging
import os
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import random

import numpy as np

from ..core.cancellation import record_progress
from .live_progress import StageMeter, _fraction_of, stage_entry_detail
from ..ml.probe_monitor_model import DEFAULT_WINDOW
from ..ml.native_dtype import load_dtype_record, storage_dtype_of_load
from .probe_monitor_metrics import length_band_decisions
from ..core.clock import utc_now
from ..core.config import settings

logger = logging.getLogger(__name__)

StageCallback = Callable[[str, float, Optional[str]], None]

#: Stage names in order, with the fraction of the run each has finished by. Declared
#: rather than computed so progress is monotone and means the same thing across runs.
STAGES: Tuple[Tuple[str, float], ...] = (
    ("rendering", 5.0),
    ("pooled_capture", 30.0),
    ("layer_selection", 40.0),
    ("token_capture", 60.0),
    ("training", 80.0),
    ("calibrating", 85.0),
    ("evaluating", 97.0),
    ("rung", 100.0),
)
STAGE_PROGRESS: Dict[str, float] = dict(STAGES)
STAGE_NAMES: List[str] = [name for name, _ in STAGES]

#: How often a long stage writes a within-stage heartbeat. It was 60 s, the interval the
#: tokenization packing fix settled on after a live job was reaped — enough for the reaper, not
#: for a person: the Runs tab polls every 5 s and a minute-old reading looked frozen (operator,
#: 2026-10-21). 10 s is one cheap UPDATE per stage per ten seconds, and against the reaper's
#: 90-minute window it leaves over five hundred heartbeats of margin.
HEARTBEAT_SECONDS: float = 10.0


def sub_band(name: str, index: int, count: int) -> Tuple[float, float]:
    """The `index`-th of `count` equal slices of `name`'s band.

    A stage that repeats work per probe needs its progress divided, not restarted. With one
    probe this is exactly `heartbeat_band(name)`, so the single-probe case is unchanged.
    """
    if count < 1:
        raise ValueError("count must be at least 1")
    if not 0 <= index < count:
        raise ValueError(f"index {index} is outside 0..{count - 1}")
    low, high = heartbeat_band(name)
    width = (high - low) / count
    return low + index * width, low + (index + 1) * width


def heartbeat_band(name: str) -> Tuple[float, float]:
    """The progress range a within-stage heartbeat may report for `name`.

    ⚠ NOT A PAIR OF LITERALS, BECAUSE I GOT THEM WRONG. `stage()` writes its stage's
    value ON ENTRY, so `pooled_capture` is at 30.0 the moment it begins. I first gave it
    the band (5.0, 30.0) — reading STAGES as "the value this stage ends at" — which would
    have sent the progress bar from 30% straight back to 5% at the first heartbeat and
    then crawled back up. Derived from the tuple instead, so the two cannot disagree:
    a stage heartbeats from its OWN entry value toward the NEXT stage's.

    The last stage has no successor, so it tops out at 100.
    """
    names = [stage for stage, _ in STAGES]
    if name not in names:
        raise KeyError(f"{name} is not a stage; STAGES has {names}")
    index = names.index(name)
    low = STAGE_PROGRESS[name]
    high = STAGE_PROGRESS[names[index + 1]] if index + 1 < len(names) else 100.0
    return low, high


def artifact_dir_for(run_id: str) -> Path:
    """`<data_dir>/probe_monitors/<run_id>` — derived from the id, never from a request.

    A path taken from a request is a path-traversal sink, and this one is passed to
    `unlink` and `rmtree` when a run is deleted.
    """
    return Path(settings.data_dir) / "probe_monitors" / run_id


@dataclass
class RunContext:
    """Everything the stages share, assembled once."""

    run_id: str
    config: Dict[str, Any]
    artifact_dir: Path
    seed: int
    scope: str
    max_length: int
    target_fpr: float
    rules: List[str]
    #: One probe per entry, for rules that take a window. See `rule_windows`.
    rolling_windows: List[int]
    top_n_layers: int
    val_fraction: float
    #: G38 (operator, 2026-11-08): leave the template's fixed prefix out of the windows that contain
    #: it, in EVERY stage that renders a row — capture, training, calibration, evaluation, the
    #: definition's test vectors, the offline score and the forecast all reach `render_all` /
    #: `render_messages` with this. From the run's config (`ProbeRunConfig.skip_template_prefix`,
    #: True for runs submitted from G38 on); a row without the key is a run trained before it, and
    #: is read as False so it scores exactly as it was trained.
    skip_template_prefix: bool = False
    #: ENH-019 069 (FR-069.3): the head's architecture and its resolved parameters (`MlpParams` dumped), from the
    #: run's config. A row without the key is a run trained before 069, and was linear.
    architecture: str = "linear"
    architecture_params: Optional[Dict[str, Any]] = None

    def rule_windows(self, rule: str) -> List[Optional[int]]:
        """The windows to train `rule` at — `[None]` for every rule that has none.

        `None` means "call `train_rule` without a window and let it bind its own default",
        which is exactly what every call did before this existed. Keeping that as a distinct
        value rather than substituting `DEFAULT_WINDOW` means a rule that takes no window
        cannot acquire one by accident, and `rule_parameters` stays the single place that
        decides which rules record one.
        """
        from ..ml.probe_monitor_model import WINDOWED_RULES

        if rule not in WINDOWED_RULES:
            return [None]
        return list(self.rolling_windows) or [None]


def cancel_checker_for(run_id: str, db: Any = None) -> Any:
    """The throttled cancellation checker for this run.

    ⚠ `guard_allows` IS NOT THIS, AND THE FIRST VERSION CALLED IT. `guard_allows(kind,
    current_status, incoming_status)` is a pure predicate about whether a STATUS WRITE
    would be accepted onto a row in a given state — it does not read the cancel flag and
    it returns a bool. Calling it as `guard_allows(kind, run_id)` and discarding the
    result type-checks, runs, and checks NOTHING: the pipeline had a cancellation
    checkpoint at every stage boundary that could never fire.

    Caught by the end-to-end test asserting a requested cancel actually stops the run —
    the mechanism was declared and not wired, which is the failure this repo has
    recorded more than once. `cancel_checker` is the real checkpoint: it returns a
    callable that RAISES `OperatorCancelled`, throttled on time rather than call count.
    """
    from ..core.cancellation import cancel_checker

    return cancel_checker("probe_monitor_run", run_id, db=db)


def resolve_layers(
    config: Dict[str, Any], n_layers: int
) -> List[int]:
    """The layers to sweep: an explicit list, or a stride over the model's depth.

    ⚠ REFUSES AN OUT-OF-RANGE LAYER RATHER THAN CLAMPING IT. `register_hooks` warns and
    SKIPS a layer beyond the model, so a clamped or silently-dropped index produces a
    run that swept fewer layers than its config claims — and the config is what the
    report shows. A 422 naming the depth is the only honest answer.
    """
    explicit = config.get("layers")
    if explicit:
        out_of_range = [layer for layer in explicit if layer < 0 or layer >= n_layers]
        if out_of_range:
            raise ValueError(
                f"layers {sorted(out_of_range)} are outside this model's depth "
                f"(0..{n_layers - 1}); a skipped layer would make the run's config "
                f"claim a sweep it did not perform"
            )
        return sorted(set(int(layer) for layer in explicit))
    stride = int(config.get("stride") or 5)
    if stride < 1:
        raise ValueError(f"stride must be at least 1, got {stride}")
    # From the LAST layer backwards, so the deepest layer is always swept: a probe's
    # concept is usually late-layer, and a forward stride from 0 can miss the final
    # layer entirely for most strides.
    layers = sorted(range(n_layers - 1, -1, -stride))
    return layers or [n_layers - 1]


def context_from_row(row: Any) -> RunContext:
    config = dict(row.config or {})
    return RunContext(
        run_id=row.id,
        config=config,
        artifact_dir=artifact_dir_for(row.id),
        seed=int(config.get("seed", 1337)),
        scope=str(config.get("scope", "all")),
        max_length=int(config.get("max_length", 4096)),
        target_fpr=float(config.get("target_fpr", 0.01)),
        rules=list(config.get("rules") or ["mean"]),
        # ⚠ An OLD RUN ROW HAS NO `rolling_windows`. Falling back to the module default is
        # correct and not a fabrication: every probe trained before this field existed was
        # trained at `DEFAULT_WINDOW`, so this reproduces what actually happened.
        rolling_windows=list(config.get("rolling_windows") or [DEFAULT_WINDOW]),
        top_n_layers=int(config.get("top_n_layers", 1)),
        val_fraction=float(config.get("val_fraction", 0.15)),
        # ⚠ ABSENT IS FALSE, NOT THE NEW DEFAULT: an old run's probes were trained over the prefix,
        # and re-reading them without it would score a different detector under their name.
        skip_template_prefix=bool(config.get("skip_template_prefix", False)),
        architecture=str((config.get("architecture") or {}).get("type") or "linear"),
        architecture_params=(config.get("architecture") or {}).get("params"),
    )


def _architecture_params_model(context: RunContext) -> Any:
    """The run's resolved parameters as the registry's model (`MlpParams` for `mlp`)."""
    from ..ml.probe_architectures import resolve

    return resolve({"type": context.architecture, "params": context.architecture_params})[1]


def train_probe(
    context: RunContext, rule: str, window: Optional[int], layer: int,
    train_rows: Sequence[Any], train_labels: Sequence[int], val_rows: Sequence[Any], val_labels: Sequence[int],
    *, prebuilt: Any = None, device: Any = None, optimisation: Optional[Dict[str, Any]] = None,
    on_epoch: Any = None, epochs: Optional[int] = None,
    concepts: Optional[Tuple[Sequence[int], Sequence[int]]] = None,
) -> Tuple[Any, Any]:
    """S5's one training call (FTID §3): the run's architecture picks the trainer (`resolve_trainer`, I69-D2) and
    every head, linear included, is built by `head_from_tensors`, the one constructor.

    `epochs` overrides the cap (tests only). A linear run's call is the call S5 made before 069, argument for argument
    (`test_linear_run_is_unchanged`)."""
    from ..ml.probe_architectures import head_from_tensors, resolve_trainer

    trainer = resolve_trainer(context.architecture)
    kwargs: Dict[str, Any] = {} if window is None else {"window": int(window)}
    if context.architecture == "linear":
        if optimisation is not None:
            kwargs.update(optimiser_arguments(optimisation))
        if epochs is not None:
            kwargs["epochs"] = int(epochs)
    elif context.architecture == "barrier_mlp":
        # 070 FR-070.5: the barrier trainer, with each row's concept index (train, validation) when the run names a
        # concept column (`barrier_concepts.row_concepts`); `epochs` caps the passes.
        params = dict(context.architecture_params or {})
        if epochs is not None:
            params["max_passes"] = int(epochs)
        kwargs["params"] = params
        kwargs["train_concepts"], kwargs["val_concepts"] = concepts if concepts is not None else (None, None)
    else:
        params = dict(context.architecture_params or {})
        if epochs is not None:
            params["epochs"] = int(epochs)
        kwargs["params"] = params
    trained = trainer(
        rule, train_rows, train_labels, val_rows, val_labels, seed=context.seed,
        prebuilt=prebuilt, device=device, on_epoch=on_epoch, **kwargs,
    )
    head = head_from_tensors(
        context.architecture, getattr(trained, "params", None), trained_tensors(trained), layer,
        bias=getattr(trained, "bias", None),
    )
    return trained, head


def _run_concepts(context: RunContext, train_view: Any, examples: Sequence[Any], train_index: Sequence[int],
                  val_index: Sequence[int]) -> Optional[Tuple[List[int], List[int]]]:
    """A barrier run's per-row concept indices (train, validation) from the TRAINING VIEW'S snapshot of its concept
    column, by each row's split position (I70-D4); None for any other run or a barrier without a column."""
    if context.architecture != "barrier_mlp":
        return None
    params = dict(context.architecture_params or {})
    column = params.get("concept_column")
    if not column:
        return None
    from .barrier_concepts import load_snapshot, row_concepts

    snapshot = load_snapshot(train_view, column)
    concepts = list(params.get("concepts") or [])
    return (row_concepts(snapshot, [int(examples[i].index) for i in train_index], concepts),
            row_concepts(snapshot, [int(examples[i].index) for i in val_index], concepts))


def trained_tensors(trained: Any) -> Dict[str, Any]:
    """The tensors a training result stores, by their file names: a `TrainedHead` carries them; a `TrainedRule`'s are
    `weight`, `mean`, `std` and, for `attention`, `attention_query` (the pre-069 file, unchanged)."""
    if hasattr(trained, "tensors"):
        return dict(trained.tensors)
    tensors = {"weight": trained.weight, "mean": trained.mean, "std": trained.std}
    if trained.attention_query is not None:
        tensors["attention_query"] = trained.attention_query
    return tensors


def persist_calibration_negatives(
    artifact_dir: Path, probe_id: str, scores: Sequence[float], *, name: str = "negatives",
    dtype: Any = None,
) -> Optional[str]:
    """Save the negative scores a threshold was cut from. Returns the path, or None.

    ⚠ **THIS IS WHAT MAKES THE OPERATING POINT A DIAL RATHER THAN A RERUN.** A threshold is the
    `(1 - target_fpr)` quantile of exactly these numbers, so re-deriving it at another target is
    arithmetic over an array already computed. Without the file, answering "what would 5% look
    like on our traffic" meant a fresh ~70-minute run that re-captured activations to recompute a
    percentile — and that is why the operating point felt fixed at training time when it is the
    one part genuinely free to move.

    The evaluation stage has always persisted its score arrays (`probe.id__dataset_id.npy`) for
    the same reason. Calibration did not, and the asymmetry was invisible because nothing failed:
    the threshold was correct, just unrepeatable.

    ⚠ `name` EXISTS BECAUSE ONE ARRAY IS NOT THE WHOLE DIAL. The base `negatives` moves the
    GLOBAL threshold and nothing else. A probe also carries a bar per contract window and a bar
    per length band, and both are quantiles of DIFFERENT arrays — a window changes which tokens
    enter every row's aggregate, and a length band needs the per-row token counts. All of those
    arrays are in memory during the `calibrating` stage and were thrown away, so moving any bar
    but the global one still cost a GPU pass to recover a few kilobytes. Saved under
    `negatives`, `lengths`, and `negatives_window_<scope>`.

    Never raises. Losing the convenience must not cost a probe its threshold, so a failure is
    logged and returns None — which reads correctly downstream as "this probe predates the
    persistence, or its write failed; recomputing needs a new run".
    """
    import numpy as _np

    try:
        path = Path(artifact_dir) / f"{probe_id}__calibration_{name}.npy"
        # ⚠ float32 by default (scores, lengths); Feature 040 S2 saves POSITIONS as int64 (TI-9): a
        # float32 holds integers exactly only up to 2^24, and a calibration corpus has 1,001,551 rows.
        _np.save(path, _np.asarray(list(scores), dtype=dtype if dtype is not None else _np.float32))
        return str(path)
    except Exception as exc:
        logger.warning(
            "probe %s: could not persist calibration %s (%s); the threshold is "
            "unaffected, but re-deriving it at another target FPR will need a new run",
            probe_id, name, exc,
        )
        return None


def resolve_calibration_negatives(
    calibration_dataset_id: Optional[str],
    *,
    from_calibration_set: Callable[[], Tuple[List[float], int]],
    from_validation_negatives: Callable[[], List[float]],
) -> Tuple[List[float], str]:
    """Which negatives place the threshold, and the `threshold_source` that describes them.

    ⚠ **EXTRACTED BECAUSE THE INLINE VERSION COULD NOT BE TESTED, AND MY FIRST GUARD PROVED IT.**
    The branch lived in the calibrating stage, and the test asserting the calibration scorer was
    reachable read the stage's AST for a CALL. Replacing `if calibration_id:` with `if False:` —
    which restores the original defect exactly — left that call present inside a dead branch and
    the whole suite green. A test that reads source cannot tell a statement that RUNS from one
    that is merely there; this repo has recorded that failure repeatedly, and I reproduced it here
    within hours of fixing the same shape in miServer's startup reconciliation.

    So the decision is a function with two injected producers. Its behaviour is exercised directly
    — which path ran, and what source was recorded — and neutering the branch now fails a
    behavioural assertion rather than hiding behind a scrape.

    ⚠ The two returned values MOVE TOGETHER BY CONSTRUCTION, which is the point. `threshold_source`
    is what the exported document tells a consumer the operating point came from, and
    `probe_definition_builder` gates `decision.calibration` on it. Returning the scores and the
    label from one place makes it impossible to read one distribution and claim the other — the
    defect this replaced, where a run named its calibration set in the export while calibrating on
    the training set's validation split.
    """
    if calibration_dataset_id:
        scores, n_rows = from_calibration_set()
        logger.info(
            "calibrating on set %s: %d of %d scored rows are negatives",
            calibration_dataset_id, len(scores), n_rows,
        )
        return scores, "calibration_set"
    return from_validation_negatives(), "validation_negatives"


def execute_probe_run(
    db: Any,
    run_id: str,
    *,
    on_stage: Optional[StageCallback] = None,
    model_loader: Optional[Callable[[Any], Tuple[Any, Any, str]]] = None,
) -> Dict[str, Any]:
    """The whole run. Returns a summary dict for the completion event.

    `model_loader` is injectable so the CPU integration test can drive the real
    sequence against a tiny random LM — the alternative is a test that exercises each
    stage in isolation and never runs the dispatch, which is exactly how feature 030's
    detection path shipped with three independent breaks behind green unit tests.
    """
    from ..models.probe_monitor import (
        ProbeMonitor,
        ProbeMonitorDataset,
        ProbeMonitorRun,
    )
    from .probe_monitor_capture import capture_pooled, capture_tokens, count_scored_tokens
    from .probe_monitor_inputs import class_counts, split_rows
    from .probe_monitor_render import render_all, render_form_record, template_identity, tokenizer_dir
    from .probe_monitor_service import (
        ResolvedColumns,
        build_view,
        load_columns,
        resolve_dataset_path,
    )
    from .probe_monitor_trainer import (
        calibrate,
        select_layers,
    )

    row = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == run_id).first()
    if row is None:
        raise ValueError(f"probe monitor run {run_id} not found")
    context = context_from_row(row)
    context.artifact_dir.mkdir(parents=True, exist_ok=True)
    row.artifact_dir = str(context.artifact_dir)

    environment: Dict[str, Any] = dict(row.environment or {})
    timings: Dict[str, float] = {}
    #: G11 (2026-10-21): peak GPU memory per stage, made once the model is placed (below).
    memory: Dict[str, Any] = {"recorder": None}

    check_cancelled = cancel_checker_for(run_id, db=db)

    def stage(name: str, message: Optional[str] = None) -> float:
        # ⚠ `raise_if_cancelled()`, NOT `check_cancelled()`. The checker's `__call__`
        # RETURNS a bool; only `raise_if_cancelled` raises. Calling it bare and
        # discarding the answer is the same "declared but not wired" defect one level
        # down from the `guard_allows` mix-up, and it type-checks just as cleanly.
        check_cancelled.raise_if_cancelled(f"before stage {name}")
        row.stage = name
        # ⚠ THE ENVIRONMENT IS PERSISTED AT EVERY BOUNDARY, NOT ONLY AT THE END. It used
        # to be assigned once, on the success path, so a run that failed at
        # `token_capture` stored NOTHING about how it had been configured — no swept
        # layers, no template hash, no seed, no stage timings, and no render summary.
        # FR-15 requires a run to be reproducible from what it stored, and the first two
        # Stage 1 acceptance failures were diagnosed from the worker log because the row
        # itself had nothing. A dict reassignment is what JSONB needs to notice the
        # change; mutating it in place does not mark the attribute dirty.
        row.environment = dict(environment)
        db.commit()
        # The live reading restarts with the stage: what was counted in the last one is not what
        # this one counts. Through `record_progress`, AFTER the commit — its read refreshes the row,
        # and nothing may be pending on it then.
        record_progress(
            "probe_monitor_run",
            run_id,
            progress_detail=stage_entry_detail(name, STAGE_NAMES.index(name), len(STAGE_NAMES)),
            db=db,
        )
        progress = STAGE_PROGRESS[name]
        if on_stage is not None:
            on_stage(name, progress, message)
        timings[name] = time.time()
        if memory["recorder"] is not None:
            # The peak is a high-water mark: reset HERE or every stage reports the run's peak so far.
            memory["recorder"].start(name)
        return progress

    def heartbeat(
        name: str, span: Tuple[float, float], unit: str = "batches", scale: int = 1
    ) -> Callable[..., None]:
        """A within-stage progress writer, throttled on TIME (FR-14).

        ⚠ WITHOUT THIS A LONG STAGE IS INDISTINGUISHABLE FROM A DEAD WORKER. The stage
        helper writes once at each boundary, and the first Stage 1 acceptance run spent
        OVER FORTY MINUTES inside `pooled_capture` alone — a single stage longer than
        the reaper's 90-minute threshold is reachable on a larger set, and
        `cleanup_stuck_probe_monitor_runs`'s own docstring asserts the opposite ("tens
        of minutes rather than hours"). That reaper needs three conditions, so today
        `task_looks_alive` is the only thing standing between a live 3090 job and being
        reclaimed. This estate has already reaped a LIVE 5.8-hour packing job that
        reported only over the WebSocket.

        Throttled on TIME, not on batch count, for the reason the cancellation module
        records: `% 5` over attribution batches is up to twenty minutes, while `% 25`
        over training steps can be milliseconds. A batch here is seconds to minutes
        depending on the token budget, so counting batches cannot bound the gap.

        The write goes through `record_progress`, so it REFUSES to move a terminal row:
        an in-flight heartbeat must not overwrite a cancellation the endpoint has just
        written (the whole point of the cooperative design).
        """
        low, high = span
        state = {"last": 0.0}
        # WHAT a reading says (units, the item inside, rate, ETA) — `live_progress.StageMeter`.
        # `scale` turns a caller's fixed-point counts (calibration reports thousandths of a layer
        # forward) back into the units a person reads.
        meter = StageMeter(
            name, unit, stage_index=STAGE_NAMES.index(name), stage_count=len(STAGE_NAMES)
        )
        #: Set by `segment(...)`: the caller's (done, total) are then batches of ONE of `count`
        #: items (an evaluation set), and the stage counts the items. Without it each set restarted
        #: the band from its low end, so the bar went backwards at every set boundary.
        segment_of: Dict[str, Any] = {}

        def segment(index: int, count: int, label: str) -> None:
            segment_of.update(index=index, count=count, label=label)

        def report(done: int, total: int, current: Optional[Dict[str, Any]] = None) -> None:
            if segment_of:
                current = {"name": segment_of["label"], "done": done, "total": total,
                           "unit": "batches"}
                units_done, units_total = float(segment_of["index"]), float(segment_of["count"])
            else:
                units_done, units_total = done / scale, total / scale
            position = units_done + _fraction_of(current)
            meter.observe(position)
            now = time.time()
            if now - state["last"] < HEARTBEAT_SECONDS and done < total:
                return
            state["last"] = now
            fraction = min(1.0, position / units_total) if units_total else 0.0
            record_progress(
                "probe_monitor_run",
                run_id,
                progress=round(low + (high - low) * fraction, 2),
                progress_detail=meter.snapshot(units_done, units_total, current),
                db=db,
            )
            if on_stage is not None:
                on_stage(
                    name, low + (high - low) * fraction, f"{units_done:g}/{units_total:g} {unit}"
                )

        report.segment = segment  # type: ignore[attr-defined]
        return report

    def finish(name: str) -> None:
        started = timings.get(name)
        if started is not None:
            environment.setdefault("stage_seconds", {})[name] = round(time.time() - started, 3)
        if memory["recorder"] is not None:
            memory["recorder"].stop(name)
            environment["gpu_memory"] = memory["recorder"].record()
        # ⚠ NO COMMIT HERE, AND THAT IS MEASURED, NOT ASSUMED. It had one, and mutation
        # H10 — deleting it — left the suite green. The reason is that `stage()` commits
        # the environment on ENTRY, so the timing this line just recorded reaches the
        # database one line later, at the next boundary; the final stage's timing is
        # covered by the completion write. A second commit per stage was redundant, and a
        # line no test can miss is a line that should not be here.

    # ── the train view ────────────────────────────────────────────────────────
    train_view = (
        db.query(ProbeMonitorDataset)
        .filter(ProbeMonitorDataset.id == row.train_dataset_id)
        .first()
    )
    if train_view is None:
        raise ValueError(f"training dataset {row.train_dataset_id} not found")

    loader = model_loader or _load_model_for_run
    loaded = loader(row)
    model, tokenizer, architecture = loaded
    # ⚠ ONLY TRAINING RECORDS ITS CARD ON THE RUN ROW (2026-11-27). The loader returns the placement
    # and writes nothing; every later job on this run (evaluation, capture, re-cut, definition build)
    # records its own card on its own row, so the run's card stays the card it was trained on.
    placement = placement_of(loaded)
    if placement is not None:
        for column, value in placement.gpu_columns().items():
            setattr(row, column, value)
    # ⚠ THE RUN'S OWN BOOKKEEPING IS COMMITTED HERE, BEFORE ANYTHING READS THE ROW.
    #
    # `artifact_dir` above and the `gpu_uuid` / `gpu_uuids` just set from the loader's
    # placement are both assigned and not yet committed at this point, and the next thing
    # to touch the row is `stage()`'s cancel check. `CancelCheck._fetch` reads with
    # `.populate_existing()`, deliberately, so a long-lived task session can observe a
    # cancel written by the API process (MIS-E2E-057) — and `SyncSessionLocal` is
    # configured `autoflush=False`, so that read refreshes every attribute from the
    # database and REVERTS both assignments.
    #
    # MEASURED, not inferred. Of the four Stage 1 runs, the only one that kept its
    # `artifact_dir` and `gpu_uuid` is the one that died BEFORE reaching a stage; every
    # run that reached `stage()` lost both, including the run that completed. So
    # `pmr_f70190de92e6` finished, reached rung 2, and stored `artifact_dir = NULL` while
    # `/data/probe_monitors/pmr_f70190de92e6/tokens_layer11.f16` held 7.7 GB — and
    # `DELETE /runs/{id}` reclaims the directory by reading `artifact_dir`, so the capture
    # of every successful run was unreclaimable. Reproduced directly in the pod:
    # assign, `raise_if_cancelled()`, and the attribute reads back None.
    #
    # One commit, not two: nothing between the assignment and here touches this session,
    # so an earlier commit would be redundant — and a redundant line is one no test can
    # miss.
    db.commit()
    # G11: measured on the card the model was placed on (`row.gpu_uuid`, set above from the placement; the
    # recorder prefers torch's own UUID for the device). On a CPU model it records `measured:
    # false` and null peaks — never zeros.
    from .gpu_stage_memory import StagePeakMemory, cuda_device_of

    memory["recorder"] = StagePeakMemory(cuda_device_of(model), getattr(row, "gpu_uuid", None))
    n_layers = _model_depth(model)
    layers = resolve_layers(context.config, n_layers)
    template = template_identity(tokenizer, tokenizer_dir(tokenizer))

    environment.update(
        {
            "n_layers": n_layers,
            "layers_swept": layers,
            # 057 FR-057.36 (T12): the template the model APPLIES — a processor template beside the model wins over
            # the tokenizer's — and which file it came from (`template_source`: processor | tokenizer |
            # tokenizer_fallback).
            "template_hash": template.get("digest"),
            "template_source": template.get("source"),
            "template_file": template.get("file"),
            # THE RENDER FORM IS IDENTITY (operator, 2026-10-08): every row below is rendered as
            # miServer serves it, and this says so. Absent on every run before that date, which
            # `probe_render` reads as "rendered without the generation prompt", never as this.
            # And the start-of-text rule's outcome for THIS tokenizer (`bos_handling`, F1).
            "render_form": render_form_record(tokenizer),
            "seed": context.seed,
            "scope": context.scope,
            "skip_template_prefix": context.skip_template_prefix,
            "max_length": context.max_length,
            "architecture": architecture,
            # The precision the model ACTUALLY loaded at, and why (`ml/native_dtype.py`). The
            # module docstring has promised "dtype" here since 032, and nothing wrote it — so
            # when the served model's precision differed (miServer: bfloat16; this loader:
            # float16), nothing on the run could say so, and a probe failed parity before
            # anyone knew why. None means "not recorded" (a loader that stamps nothing), never
            # a guessed value. The definition builder copies `model_dtype` from HERE.
            **(load_dtype_record(model) or {"model_dtype": None}),
        }
    )

    # ── S1 render ─────────────────────────────────────────────────────────────
    stage("rendering")
    examples, rendered_examples, render_summary, labels = _prepare_examples(
        db, train_view, context, tokenizer, role="train"
    )
    environment["render"] = render_summary
    train_index, val_index = _split_indices(examples, context)
    finish("rendering")

    positives, negatives = class_counts([examples[i] for i in train_index])
    if min(positives, negatives) < 1:
        raise ValueError(
            f"the training split has {positives} positive and {negatives} negative rows; "
            f"a single-class split cannot train a probe. Lower val_fraction or check the "
            f"pair column, which keeps whole pairs on one side"
        )

    # ENH-006 D116 G10: the refusal in `_standardised_batches` comes at the training stage, after both
    # captures have spent their hours. Every figure it needs is known here, before any of them. A run
    # that will not fit stops now, naming the forecast. A forecast that cannot run is recorded as
    # `checked: False`, and the build's own refusal still stands behind it.
    from .gpu_job_claim import declare_host_reserve, host_reserve_allocated
    from .probe_monitor_trainer import ProbeTrainingTooLarge
    from .probe_run_memory import forecast_for_run

    environment["memory_forecast"] = forecast_for_run(
        db, model, rendered_examples, train_index, val_index,
        scope=context.scope, swept_layers=len(layers), top_n_layers=context.top_n_layers,
        storage_bytes=4 if storage_dtype_of_load(model) == "float32" else 2, context=context,
    )
    if environment["memory_forecast"]["fits"] is False:
        row.environment = dict(environment)
        db.commit()
        raise ProbeTrainingTooLarge(environment["memory_forecast"]["message"])
    # The hours of capture before the batches exist are when another job could take this memory.
    if environment["memory_forecast"].get("fits") and not environment["memory_forecast"].get("batches_on_card"):
        declare_host_reserve(int(environment["memory_forecast"]["batches_bytes"]) // 2 ** 20)

    # ── S2 pooled capture ─────────────────────────────────────────────────────
    stage("pooled_capture", f"{len(layers)} layers in one pass")
    pooled = capture_pooled(
        model,
        rendered_examples,
        layers,
        scope=context.scope,
        architecture=architecture,
        pad_id=_pad_id(tokenizer),
        progress=heartbeat("pooled_capture", heartbeat_band("pooled_capture")),
    )
    finish("pooled_capture")

    # ── S3 layer selection ────────────────────────────────────────────────────
    stage("layer_selection")
    selection = select_layers(
        pooled, labels, train_index, val_index,
        top_n=context.top_n_layers, seed=context.seed,
    )
    # Nothing reads the pooled vectors again, and this frame lived to the end of the run: rows x d_model
    # x 8 B per swept layer held through training, which is the peak. `probe_run_memory` counts on this.
    del pooled
    row.layer_selection = selection.as_dict()
    db.commit()
    finish("layer_selection")

    # ── S4 token capture at the chosen layer(s) ───────────────────────────────
    stage("token_capture", f"layers {selection.chosen}")
    captures = {}
    # Stored at the dtype the load implies (`ml/native_dtype.py`): float16 for a 16-bit load —
    # exact for bfloat16 — and float32 for a float32 one. The suffix names what is inside.
    storage = storage_dtype_of_load(model)
    for layer in selection.chosen:
        captures[layer] = capture_tokens(
            model,
            rendered_examples,
            layer,
            context.artifact_dir / f"tokens_layer{layer}.{'f16' if storage == 'float16' else 'f32'}",
            dtype=storage,
            scope=context.scope,
            architecture=architecture,
            pad_id=_pad_id(tokenizer),
            progress=heartbeat("token_capture", heartbeat_band("token_capture")),
        )
    finish("token_capture")

    # ── S5 train each rule ────────────────────────────────────────────────────
    # ENH-011 WB-2 (#10, #11): RECORDED BEFORE the stage commits, so the row holds them from the start of training,
    # a failed run included. `threads` is what this process trains with (G25: nothing recorded it); `optimisation` is
    # the one source of the settings every `train_rule` call below is handed, defaults written out (G6). Records only.
    from .probe_monitor_trainer import barrier_optimisation_record, mlp_optimisation_record, optimisation_record

    optimisation = (
        optimisation_record() if context.architecture == "linear"
        else barrier_optimisation_record(_architecture_params_model(context))
        if context.architecture == "barrier_mlp"
        else mlp_optimisation_record(_architecture_params_model(context))
    )
    # 070 FR-070.5: each row's concept index for a barrier run naming a concept column (None otherwise).
    run_concepts = _run_concepts(context, train_view, examples, train_index, val_index)
    environment["threads"] = threads_record()
    environment["optimisation"] = dict(optimisation)
    stage("training", f"{len(context.rules)} rules")
    #
    # ⚠ TRAINING WAS THE ONLY LONG STAGE WITH NO DATABASE HEARTBEAT, AND IT IS THE LONGEST.
    # `pooled_capture`, `token_capture`, `calibrating` and `evaluating` all heartbeat; this
    # one did not, so `probe_monitor_runs.updated_at` went stale for the WHOLE stage —
    # `_persist_probe` writes to `probe_monitors`, a different table, so a probe landing did
    # not refresh it either.
    #
    # Measured on run `pmr_54563518010f` (2026-10-01): the quiet timer climbed monotonically
    # through 737s -> 841s -> 963s -> 1084s across four probes landing, on a 24-probe run
    # pacing at ~3.5 min/probe. `cleanup_stuck_probe_monitor_runs` examines a row at 90
    # minutes of silence and reaps it on the following pass, so a run of this size was
    # arithmetically certain to be killed MID-TRAINING while burning 207% CPU.
    #
    # This is the exact failure `heartbeat`'s own docstring warns about eight lines up —
    # "this estate has already reaped a LIVE 5.8-hour packing job that reported only over
    # the WebSocket" — and the socket emits were indeed flowing the entire time.
    #
    total_probes = sum(
        len(context.rule_windows(rule)) for rule in context.rules
    ) * max(len(captures), 1)
    train_beat = heartbeat("training", heartbeat_band("training"), unit="probes")
    probes: List[Any] = []
    sae_ids_used: List[str] = []  # 057 FTASKS 5.4: the SAEs this run encoded through
    for layer, capture in captures.items():
        memmap = capture.open_memmap()
        rows_by_index = [
            np.asarray(memmap[int(capture.offsets[i]) : int(capture.offsets[i + 1])])
            for i in range(len(rendered_examples))
        ]
        train_rows = [rows_by_index[i] for i in train_index]
        val_rows = [rows_by_index[i] for i in val_index]
        train_labels = [labels[i] for i in train_index]
        val_labels = [labels[i] for i in val_index]

        # ⚠ BUILT ONCE PER LAYER, NOT ONCE PER RULE. The standardisation statistics and the
        # length-bucketed batches depend only on the TRAIN rows and the byte budget — nothing
        # that varies by rule — so a four-rule run was rebuilding ~16.6 GiB of standardised
        # activations four times from the same memmap, for four identical results.
        #
        # Statistics from TRAIN ONLY, which is the thing the hoist could quietly break: computing
        # them over train+validation leaks the validation distribution's scale into the model and
        # would still train, still converge and still look fine.
        # `test_training_refactors_change_nothing` requires bit-identical weights under reuse and
        # has a fixture that can tell the two statistic sets apart.
        # `torch` is imported inside this function further down (the calibrating stage), which
        # makes it a LOCAL name for the whole function — using it here, above that statement,
        # raises UnboundLocalError. Imported locally rather than relying on an import that has
        # not run yet.
        import torch as _torch

        from ..services.probe_monitor_trainer import (
            _standardisation,
            _standardised_batches,
            barrier_device,
            batch_holding,
            deterministic_kernels,
            float32_batch_bytes,
            storage_bytes_of,
        )
        from .gpu_stage_memory import cuda_device_of
        from .probe_run_memory import barrier_card_bytes, batch_room_now

        # The previous layer's batches go first, or the card holds two layers' worth while the
        # next is built.
        _prebuilt = None
        _model_device = cuda_device_of(model)
        _free: Optional[int] = None
        if _model_device is not None:
            _torch.cuda.empty_cache()
            _free = int(_torch.cuda.mem_get_info(_model_device)[0])
        # ENH-006 G25: where the batches live and at what width, by the one rule the forecast also asks
        # (`batch_holding`). A 16-bit model's are held raw only when float32 does not fit: raw costs every
        # epoch a widening pass, 2.3-6x float32's epoch.
        _holding = batch_holding(
            storage_bytes=storage_bytes_of(train_rows),
            float32_bytes=float32_batch_bytes([train_rows, val_rows]),
            card=_model_device,
            card_free=_free,
            host_room=batch_room_now(db),
        )
        _device, _why, _batch_bytes = _holding.device, _holding.device_reason, _holding.batch_bytes
        _held_on = _device
        if context.architecture == "barrier_mlp":
            _device, _why = barrier_device(_held_on, _why, _model_device, _free, barrier_card_bytes(
                context.architecture_params, int(train_rows[0].shape[1])))
        environment.setdefault("training_device", {})[str(layer)] = {
            "device": str(_device),
            "reason": _why,
            "batch_bytes": _batch_bytes,
            "free_bytes": _free,
            **_holding.as_record(),
        }
        logger.info("probe training at layer %s on %s (%s): %s; %s", layer, _device,
                    _holding.as_record()["held"], _why, _holding.width_reason)
        _mean, _std = _standardisation(train_rows)
        # The previous layer's batches were dropped above, so this layer's are a fresh allocation.
        if _held_on.type != "cuda":
            declare_host_reserve(_batch_bytes // 2 ** 20)
        _prebuilt = (
            _mean, _std,
            _standardised_batches(train_rows, _mean, _std, _held_on, hold_raw=_holding.hold_raw),
            _standardised_batches(val_rows, _mean, _std, _held_on, hold_raw=_holding.hold_raw)
            if val_rows else [],
        )
        # MemAvailable already excludes them from here on.
        host_reserve_allocated()

        for rule in context.rules:
            # One probe per (rule, window). `rule_windows` yields `[None]` for every rule
            # that takes no window, so this loop is a no-op widening for all of them and
            # the `window=None` call below is byte-for-byte the call that was here before.
            for window in context.rule_windows(rule):
                check_cancelled.raise_if_cancelled("between rules")
                # Epoch by epoch inside a probe, so a long fit is not a frozen "3 of 8 probes".
                probe_label = f"{rule} at layer {layer}" + (
                    "" if window is None else f", window {int(window)}"
                )

                def after_pass(epoch: int, epochs: int, _label: str = probe_label) -> None:
                    # One fit can be hundreds of passes over hours: a stop asked for inside it must not
                    # wait for the next rule (2026-12-30: a stopped run held its worker until a restart).
                    check_cancelled.raise_if_cancelled("between passes")
                    train_beat(
                        len(probes), total_probes,
                        {"name": _label, "done": epoch, "total": epochs, "unit": "epochs"},
                    )

                with deterministic_kernels(_device):
                    # ENH-019 069: the architecture picks the trainer and `head_from_tensors` builds every head.
                    trained, head = train_probe(
                        context, rule, window, layer, train_rows, train_labels, val_rows, val_labels,
                        prebuilt=_prebuilt, device=_device,
                        optimisation=optimisation if context.architecture == "linear" else None,
                        concepts=run_concepts,
                        on_epoch=after_pass,
                    )
                probe = _persist_probe(
                    db, row, trained, head, layer, context, capture, selection
                )
                probes.append((probe, head, trained, val_rows, val_labels))
                # AFTER the probe is persisted, so the heartbeat reports work that is
                # durable rather than work in flight. `record_progress` refuses to move a
                # terminal row, so this cannot overwrite a cancellation.
                train_beat(len(probes), total_probes)

            # The k-sparse SAE variant, one probe per k (FR-8, D15). Trained from the
            # SAME token capture, so the dense and sparse probes describe the same rows.
            if context.config.get("sae_variant"):
                sae_id = _sae_for_layer(db, row.model_id, layer)
                sae_ids_used.append(sae_id)
                for k in context.config.get("sae_k") or [128]:
                    check_cancelled.raise_if_cancelled("between sae variants")
                    probes.append(
                        train_sae_variant(
                            db, row, context, capture, labels, train_index, val_index,
                            sae_id=sae_id, rule=rule, k=int(k), optimisation=optimisation,
                        )
                    )
        # Released before the next layer and before calibration, which runs the model again.
        _prebuilt = None
        if _device.type == "cuda":
            _torch.cuda.empty_cache()
    finish("training")

    # ENH-006 G39: dilution (the evidence's tokens over the row's scored tokens, from the view's span column)
    # and each probe's constant floor on the validation rows, recorded on the run.
    environment["rule_diagnostics"] = _rule_diagnostics(
        db, train_view, examples, rendered_examples, context, tokenizer, probes
    )

    # ── S6 calibrate ──────────────────────────────────────────────────────────
    stage("calibrating")
    from ..ml.probe_monitor_model import combine

    import torch

    calibration_id = getattr(row, "calibration_dataset_id", None)

    # ⚠ A HEARTBEAT AND SUB-PROGRESS, BECAUSE THIS STAGE GREW FOUR-FOLD.
    #
    # `calibrating` used to be one scoring pass and finished inside a minute on validation
    # negatives. Per-window thresholds made it `probes x (1 + windows)` passes over the whole
    # calibration corpus — MEASURED on `pmr_15c9e85a1d04`: one pass over 2000 OpenHermes
    # conversations took about seven minutes, and the stage sat at a fixed 85% for over half an
    # hour writing NOTHING to the row.
    #
    # Two separate failures in that sentence. Writing nothing for half an hour is how this estate
    # reaped a LIVE 5.8-hour packing job as "worker lost". And a fixed 85% over a half-hour stage
    # means the only way to answer "which pass is it on?" is to grep a worker log for a line that
    # happens to be emitted once per pass — which is what an operator actually had to do.
    #
    # The scorer already takes a progress callback, so the beat reaches BATCH level inside each
    # pass rather than only between them.
    #
    # ⚠ ONE FORWARD PER LAYER, NOT FOUR PER PROBE. The stage used to run, for every probe, a base
    # pass and then one pass per contract window — each re-reading the corpus, re-rendering the
    # same rows and running a full forward. `pmr_416ce6b1ee63` (9 probes, 3 layers) paid 36 of them
    # at ~482 s: 17,346 s. A window is a mask applied after the forward and probes on one layer
    # read the same activations, so the rows are prepared once and each layer is run once, scoring
    # every probe on it under every scope. Thresholds are bit-identical to the old passes; see
    # `_score_calibration_group`.
    _calibrate_probes(
        db, probes, calibration_id, context, model, tokenizer, architecture,
        beat=heartbeat(
            "calibrating", heartbeat_band("calibrating"), unit="layer forwards", scale=1000
        ),
    )
    db.commit()
    finish("calibrating")

    # ── S7/S8 evaluation and rung ─────────────────────────────────────────────
    stage("evaluating", f"{len(row.eval_dataset_ids or [])} sets")
    evaluated = 0
    # ⚠ ONE SUB-BAND PER PROBE, BECAUSE THE BAR WENT BACKWARDS. Every probe gets its own
    # heartbeat closure, and each one started at the band's low end again — observed live
    # on run `pmr_413d1e0e03cf`: 99.2% → 100.0% → **97.7%** as the second probe began.
    # `test_progress_is_monotone` could not see it: the fixture's evaluation sets fit in a
    # single batch, so each probe emitted exactly one report at `done == total`, i.e. 100.0
    # every time — three identical values are sorted, and the rewind was invisible.
    # ⚠ GROUPED BY LAYER, SO ONE FORWARD SERVES EVERY PROBE THAT READS IT.
    #
    # This ran the model once per (probe, set). With `top_n_layers=1` every probe reads the SAME
    # layer, so the activations were identical and recomputed for each: measured at 1164 s for
    # one probe over five sets and 2388.6 s for two — linear in probes, for one layer's work.
    # A four-rule run paid ~80 minutes where ~20 would do, which is most of the reason nobody
    # runs the sweep the feature exists to support.
    #
    # Grouped rather than assumed: with `top_n_layers > 1` probes do NOT share a layer, and
    # scoring one against another layer's activations would give plausible numbers in the wrong
    # basis, invisible in every metric. `forward_scores_many` refuses a mixed group outright, so
    # this grouping is a requirement rather than a convention.
    by_layer: Dict[int, List[Any]] = {}
    for entry in probes:
        by_layer.setdefault(entry[0].layer, []).append(entry)

    for group_index, (group_layer, group) in enumerate(sorted(by_layer.items())):
        evaluated += _evaluate_probes_on_sets(
            db, group, context, model, tokenizer, architecture,
            list(row.eval_dataset_ids or []),
            progress=heartbeat(
                "evaluating", sub_band("evaluating", group_index, len(by_layer)), unit="sets"
            ),
            # ENH-006 G15: the run's evaluation sample, the same rows `evaluate_probe` scores at this size.
            sample_rows=context.config.get("eval_max_rows"),
        )
        # ⚠ INSIDE THE GROUP LOOP, NOT AFTER IT. Promoting the rung only once every group had
        # finished would mean a run that fails on the second group leaves the first group's
        # probes at rung 0 with complete out-of-distribution evaluations beside them — which is
        # the exact defect `pm_8428015843e3` hit, and which grouping by layer almost
        # reintroduced. Caught by `test_recompute_rung_is_called_INSIDE_the_evaluation_loop`.
        for probe, *_rest in group:
            # ⚠ PROMOTED HERE, NOT ONLY IN THE "rung" STAGE BELOW, and that is a fix rather than a
            # belt-and-braces duplicate. The rung stage runs after EVERY probe, so a run that fails on
            # probe 2 left probe 1 at rung 0 with five complete out-of-distribution evaluations beside
            # it. That is exactly what happened to `pm_8428015843e3` on `pmr_5d81ad3b81f2`: the SAE
            # probe raised, the loop never reached the rung stage, and a fully-evaluated dense probe
            # kept a rung that said "trained".
            #
            # It is not a cosmetic staleness. The rung is what 033's export gate reads, so the probe
            # was refused for lacking evidence it had; and had it been exported with an
            # acknowledgement, the document would have stated "rung 0 — trained" above five
            # out-of-distribution AUROCs, contradicting itself in the field a consumer trusts most.
            #
            # `recompute_rung` is idempotent and cheap (it reads rows and commits), so the stage below
            # stays as the place that reports progress, and this call is the one that makes the value
            # true the moment it can be.
            recompute_rung(db, probe.id)
    finish("evaluating")

    stage("rung")
    for probe, *_ in probes:
        recompute_rung(db, probe.id)
    finish("rung")

    # ⚠ AN UNTHROTTLED POLL BEFORE COMPLETION: `stage()`'s check is throttled on time, so a cancel
    # landing in the last seconds would otherwise be overwritten by the COMPLETED below (the same gap
    # the judge run had; found 2026-10-21).
    check_cancelled.poll_now()
    check_cancelled.raise_if_cancelled("before recording the result")

    best = record_selection(db, row, [p for p, *_ in probes], environment)
    # 057 FTASKS 5.4: a run whose SAE variant encoded through a TopK SAE carries the 057.topk_encode stamp.
    from .math_fix_stamps import stamp_topk_encode_sync

    stamp_topk_encode_sync(db, "probe_run", row.id, sae_ids_used)
    # 057 FTASKS 11.6: the split audit ran at submit (057.probe_groups) and the template was read from the files the
    # model applies (057.template_hash).
    from .math_fix_stamps import probe_run_fixes, stamp_sync

    fixes = probe_run_fixes(row, environment)
    if fixes:
        stamp_sync(db, "probe_run", row.id, fixes)
    row.status = "completed"
    row.progress = 100.0
    row.environment = environment
    row.completed_at = utc_now()
    db.commit()

    return {
        "run_id": run_id,
        "probes": [p.id for p, *_ in probes],
        "selected": best.id if best is not None else None,
        "layers_chosen": selection.chosen,
        "evaluations": evaluated,
        "stage_seconds": environment.get("stage_seconds", {}),
    }


def probe_selection_key(
    val_auroc: Optional[float], ood_aurocs: Sequence[Optional[float]]
) -> Tuple[float, float]:
    """`(mean OOD AUROC, val AUROC)` — the order probes are ranked in.

    ⚠ **SELECTION USED TO BE `max(val_auroc)` ALONE, AND THAT NUMBER CANNOT CHOOSE.** Every
    `mean` probe trained here scores 0.9982 on it; the layer sweep ties to within 0.0001 and
    the run's own report said so in as many words — "a near-tie, so the chosen layer is close
    to arbitrary". Worse, it understates what matters: `attention` scored 0.9590 in
    distribution against `mean`'s 0.9982, a gap of 0.04, while out of distribution the same
    two probes scored 0.6986 and 0.8841, a gap of 0.19. A saturated in-distribution metric
    was deciding which probe ships.

    The out-of-distribution evaluations are already computed and committed by the time the
    selection runs — this function simply reads them. `val_auroc` stays as the tie-break,
    because a probe with no OOD evaluation at all must still be rankable and must still lose
    to one that has them.

    Returns a tuple so `max` is total and stable: no OOD evidence sorts as 0.0, which is
    below any real AUROC including a chance one, and is NOT the same as scoring chance.
    """
    scored = [float(a) for a in ood_aurocs if a is not None]
    mean_ood = sum(scored) / len(scored) if scored else 0.0
    return (mean_ood, float(val_auroc or 0.0))


def recall_selection_key(recalls: Sequence[Optional[float]], aurocs: Sequence[Optional[float]]) -> Tuple[float, float, float]:
    """040-T28: `(mean recall at the recorded decision, worst-set recall, mean AUROC)` over the sets.

    Recall at the decision a deployment applies is what an operator gets; AUROC ranks without deciding.
    No evidence sorts as 0.0 (below any real recall), never as chance."""
    scored = [float(r) for r in recalls if r is not None]
    mean = sum(scored) / len(scored) if scored else 0.0
    worst = min(scored) if scored else 0.0
    auc = [float(a) for a in aurocs if a is not None]
    return (mean, worst, sum(auc) / len(auc) if auc else 0.0)


def recall_at_decision(probe: Any, run: Any, evaluation: Any) -> Optional[float]:
    """Recall of one stored evaluation at the probe's recorded decision, or None without arrays."""
    from ..core.config import settings
    from .probe_breakdown import recorded_decisions
    from .probe_evaluation_scores import EvaluationArtifactError, load_evaluation_arrays, untruncated

    if not getattr(evaluation, "positions_path", None):
        return None
    try:
        loaded = load_evaluation_arrays(evaluation, root=Path(settings.data_dir) / "probe_monitors")
    except EvaluationArtifactError:
        return None
    # ⚠ ENH-010 G5 (GR-2): selection decides, so it reads the untruncated rows.
    arrays, _truncation = untruncated(loaded)
    scope = (getattr(run, "config", None) or {}).get("scope", "all")
    decisions = recorded_decisions(probe, scope, arrays["n_scored"])
    fires = decisions.fires(np.asarray(arrays["score"], dtype=np.float64))
    positives = np.asarray(arrays["label"]) == 1
    n = int(positives.sum())
    return float((fires & positives).sum()) / n if n else None


#: G40 (operator, 2026-11-08): selection never ranks a probe below these. Run `pmr_55715c1c87e2` selected an
#: `attention` probe with validation AUROC 0.4998 whose bar (−35.10) fired on every positive, all 5,000
#: everyday rows and all 2,000 nonsense rows: perfect recall at the decision, because it decided nothing.
SELECTION_MIN_VAL_AUROC = 0.55
#: …and a bar firing on more than this multiple of its target false-positive rate on the calibration negatives.
SELECTION_MAX_FPR_MULTIPLE = 10.0


def calibration_firing_rate(probe: Any, run: Any) -> Optional[Tuple[float, str]]:
    """The share of the calibration negatives the probe's bar fires on, and how it was measured.

    `recorded_decision`: the decision a deployment applies (global bar, length bands, window entry) over the
    stored negatives and their scored lengths, through `recorded_decisions`, the one place a stored probe
    becomes a decision. `global_bar`: the stored negatives against the global threshold, when no lengths
    were kept. `realised_fpr`: the rate the row recorded at calibration, when no negatives were kept.
    None when there is nothing to measure, which excludes nothing: an unmeasured bar is not a bad one."""
    from .probe_breakdown import recorded_decisions
    from .probe_recalibration import load_calibration_array

    negatives = load_calibration_array(getattr(probe, "calibration_scores_path", None), what="negatives")
    if negatives:
        from .probe_recalibration import load_truncation_mask

        # ENH-010 G5 (GR-6): the rate is measured on the negatives the bar was cut from.
        cal_mask = load_truncation_mask(getattr(probe, "calibration_truncated_path", None), what="negatives",
                                        length=len(negatives))
        scores = np.asarray(untruncated_only(negatives, cal_mask), dtype=np.float64)
        lengths = load_calibration_array(getattr(probe, "calibration_lengths_path", None), what="lengths")
        if lengths is not None and cal_mask is not None and len(lengths) == len(cal_mask):
            lengths = untruncated_only(lengths, cal_mask)
        if lengths is not None and len(lengths) == len(scores):
            scope = (getattr(run, "config", None) or {}).get("scope", "all")
            fires = recorded_decisions(probe, scope, np.asarray(lengths)).fires(scores)
            return float(fires.mean()), "recorded_decision"
        if probe.threshold is None:
            return 0.0, "global_bar"
        return float((scores >= float(probe.threshold)).mean()), "global_bar"
    if getattr(probe, "realised_fpr", None) is not None:
        return float(probe.realised_fpr), "realised_fpr"
    return None


def selection_exclusions(probes: Sequence[Any], run: Any) -> Dict[str, List[Dict[str, Any]]]:
    """G40: why each probe may not be selected; an empty list means it may be."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for probe in probes:
        reasons: List[Dict[str, Any]] = []
        # ENH-010 044 (FR-8, FTID §3.6): a probe imported from a weight-space candidate is never selected; it is
        # chosen by the operator from its own evidence, not ranked against the run that trained its parent.
        if getattr(probe, "derived_from", None) is not None:
            reasons.append({"code": "derived_probe"})
        val = (probe.val_metrics or {}).get("val_auroc")
        if val is not None and not float(val) >= SELECTION_MIN_VAL_AUROC:   # NaN is excluded too
            reasons.append({"code": "chance_level_validation_auroc", "val_auroc": float(val),
                            "minimum": SELECTION_MIN_VAL_AUROC})
        target = getattr(probe, "target_fpr", None)
        rate = calibration_firing_rate(probe, run) if target is not None else None
        if rate is not None and rate[0] > SELECTION_MAX_FPR_MULTIPLE * float(target):
            reasons.append({"code": "bar_fires_too_often", "calibration_fpr": rate[0], "basis": rate[1],
                            "target_fpr": float(target), "maximum": SELECTION_MAX_FPR_MULTIPLE * float(target)})
        out[probe.id] = reasons
    return out


def record_selection(db: Any, row: Any, trained: Sequence[Any], environment: Dict[str, Any]) -> Optional[Any]:
    """Mark the run's selected probe and write `environment["selection"]`; returns the probe or None.

    Feature 040 S2 (FR-21): both rankings on the run's report, and which one chose. G40: written even when
    nothing qualifies, because "selected nothing, and why" is the answer the operator needs then."""
    exclusions = selection_exclusions(trained, row)
    best = select_best_probe(db, trained, exclusions=exclusions)
    if best is not None:
        best.selected = True
    environment["selection"] = {
        "rule": (row.config or {}).get("selection_rule") or "auroc",
        **selection_rankings(db, trained, row, exclusions=exclusions),
        "selected": best.id if best is not None else None,
        "none_selected": none_selected_reason(trained, exclusions) if best is None else None,
    }
    return best


def none_selected_reason(probes: Sequence[Any], exclusions: Dict[str, List[Dict[str, Any]]]) -> str:
    """The sentence a run records when it selects nothing."""
    if not probes:
        return "the run trained no probe"
    codes = sorted({r["code"] for reasons in exclusions.values() for r in reasons})
    return (f"no probe qualified: all {len(probes)} were excluded ({', '.join(codes)}); a probe needs validation "
            f"AUROC of at least {SELECTION_MIN_VAL_AUROC} and a bar firing on at most "
            f"{SELECTION_MAX_FPR_MULTIPLE:g}x its target false-positive rate on the calibration negatives")


def selection_rankings(db: Any, probes: Sequence[Any], run: Any,
                       exclusions: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Dict[str, Any]:
    """Both rankings of a run's probes (FR-21: the run report shows both). G40: every entry carries its
    exclusion reasons, and excluded probes rank after every eligible one in both lists."""
    from ..models.probe_monitor import ProbeMonitorDataset, ProbeMonitorEvaluation

    if exclusions is None:
        exclusions = selection_exclusions(probes, run)

    rows = (
        db.query(ProbeMonitorEvaluation, ProbeMonitorDataset)
        .join(ProbeMonitorDataset, ProbeMonitorEvaluation.dataset_id == ProbeMonitorDataset.id)
        .filter(ProbeMonitorEvaluation.probe_id.in_([p.id for p in probes]))
        .all()
    )
    ood = any(view.distribution == "out_of_distribution" for _e, view in rows)
    wanted = "out_of_distribution" if ood else None
    recalls: Dict[str, List[Optional[float]]] = {}
    aurocs: Dict[str, List[Optional[float]]] = {}
    for evaluation, view in rows:
        if evaluation.status == "refused":
            continue
        if wanted is not None and view.distribution != wanted:
            continue
        probe = next(p for p in probes if p.id == evaluation.probe_id)
        recalls.setdefault(probe.id, []).append(recall_at_decision(probe, run, evaluation))
        aurocs.setdefault(probe.id, []).append((evaluation.metrics or {}).get("auroc"))
    def val_auroc(p: Any) -> float:
        return float((p.val_metrics or {}).get("val_auroc") or 0.0)

    # ⚠ THE VALIDATION AUROC BREAKS AN EXACT TIE (review R1, 040 S1-S2). A run with no evaluation
    # evidence (no eval sets, or none with positions) ties every key at (0, 0, 0); `sorted` then kept
    # list order and the run selected whichever probe was trained first. Before S2 `probe_selection_key`
    # fell back to the validation AUROC, and it still does here.
    def eligible(p: Any) -> bool:
        return not exclusions.get(p.id)

    by_recall = sorted(
        probes,
        key=lambda p: (eligible(p), *recall_selection_key(recalls.get(p.id, []), aurocs.get(p.id, [])),
                       val_auroc(p)),
        reverse=True,
    )
    by_auroc = sorted(probes, key=lambda p: (eligible(p), *probe_selection_key(
        (p.val_metrics or {}).get("val_auroc"), aurocs.get(p.id, []) if ood else [])), reverse=True)
    return {
        "basis": "out_of_distribution" if ood else "in_distribution_only",
        "recall_at_decision": [{"probe_id": p.id,
                                "key": list(recall_selection_key(recalls.get(p.id, []), aurocs.get(p.id, []))),
                                "val_auroc": val_auroc(p), "excluded": exclusions.get(p.id, [])}
                               for p in by_recall],
        "auroc": [{"probe_id": p.id, "excluded": exclusions.get(p.id, [])} for p in by_auroc],
    }


def select_best_probe(db: Any, probes: Sequence[Any],
                      exclusions: Optional[Dict[str, List[Dict[str, Any]]]] = None) -> Optional[Any]:
    """The probe a run marks `selected`, or None when none qualifies.

    Feature 040 S2 (FR-21, 040-T28): a run stamped `selection_rule: recall_at_decision` at submit ranks by
    `recall_selection_key` — recall at each probe's recorded decision on the OOD sets (the ID sets,
    labelled `in_distribution_only`, when it has none). A run with no stamp (every run submitted before
    S2) or stamped `auroc` keeps today's `probe_selection_key`, so no existing run re-ranks.

    G40 (operator, 2026-11-08): under either rule a probe `selection_exclusions` names a reason for is never
    selected, and when every probe has one the run selects none."""
    from ..models.probe_monitor import ProbeMonitorDataset, ProbeMonitorEvaluation, ProbeMonitorRun

    if not probes:
        return None
    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probes[0].run_id).first()
    if exclusions is None:
        exclusions = selection_exclusions(probes, run)
    candidates = [p for p in probes if not exclusions.get(p.id)]
    if not candidates:
        return None
    if run is not None and (run.config or {}).get("selection_rule") == "recall_at_decision":
        rankings = selection_rankings(db, probes, run, exclusions=exclusions)
        first = rankings["recall_at_decision"][0]["probe_id"]
        return next(p for p in candidates if p.id == first)
    ood = (
        db.query(ProbeMonitorEvaluation, ProbeMonitorDataset)
        .join(ProbeMonitorDataset, ProbeMonitorEvaluation.dataset_id == ProbeMonitorDataset.id)
        .filter(ProbeMonitorEvaluation.probe_id.in_([p.id for p in probes]))
        .filter(ProbeMonitorDataset.distribution == "out_of_distribution")
        .all()
    )
    by_probe: Dict[str, List[Optional[float]]] = {}
    for evaluation, _view in ood:
        # A REFUSED evaluation contributes nothing rather than a 0.5. "Could not be scored"
        # and "scored at chance" are different facts, and averaging the second in would
        # punish a probe for a set that was too small for anyone.
        if evaluation.status != "refused":
            by_probe.setdefault(evaluation.probe_id, []).append(
                (evaluation.metrics or {}).get("auroc")
            )
    return max(
        candidates,
        key=lambda p: probe_selection_key(
            (p.val_metrics or {}).get("val_auroc"), by_probe.get(p.id, [])
        ),
    )


def _sae_for_layer(db: Any, model_id: str, layer: int) -> str:
    """The ready residual SAE at `(model, layer)`, or a 422-shaped refusal.

    Named in the error, because "no SAE" is unactionable while "no ready SAE for
    LFM2.5-1.2B at layer 12" tells an operator exactly what to train or import.
    """
    from ..models.external_sae import ExternalSAE

    row = (
        db.query(ExternalSAE)
        .filter(
            ExternalSAE.model_id == model_id,
            ExternalSAE.layer == layer,
        )
        .first()
    )
    if row is None:
        raise ValueError(
            f"the SAE variant was requested but there is no external SAE for model "
            f"{model_id} at layer {layer}; train or import one, or submit the run "
            f"without sae_variant"
        )
    return row.id


def _model_depth(model: Any) -> int:
    from ..ml.layer_discovery import discover_transformer_structure

    return int(discover_transformer_structure(model).num_layers)


def _pad_id(tokenizer: Any) -> int:
    for candidate in (
        getattr(tokenizer, "pad_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if candidate is not None:
            return int(candidate)
    return 0


def resolve_weights_dir(
    model_id: str, file_path: Optional[str], quantized_path: Optional[str]
) -> str:
    """The weights directory to load from, or a refusal naming both candidates.

    ⚠ `quantized_path` IS A PHANTOM ON EVERY ROW THIS ESTATE HAS. `model_tasks` sets it
    for any format other than FP32 — `<models_dir>/quantized/<id>_<fmt>` — but nothing
    ever writes that directory: quantization is applied at LOAD time by bitsandbytes,
    from the raw checkpoint. So the column names a path that does not exist, and this
    loader preferred it unconditionally.

    The failure was not a missing-file error. `from_pretrained` treats a path it cannot
    find as a HUB REPO ID, so the first Stage 1 acceptance run died with

        OSError: Repo id must be in the form 'repo_name' or 'namespace/repo_name':
        '/data/models/quantized/m_40e78d80_FP16'

    which names neither the model nor the real problem, and sent the investigation into
    the capture path. Hence the refusal below: it names the model and both candidates,
    so the next reader is not debugging a hub error over a missing directory.

    Preferring the quantized directory only when it is really there is the
    `logit_lens_service` precedent. `extraction_service`, `analysis_service`,
    `circuit_capture_service` and `circuit_attribution_service` all read `file_path`
    alone, so today every path leads to the raw download either way — which is the
    HuggingFace cache root (`.../raw/<id>/models--<org>--<name>/snapshots/<sha>`), and
    `_load_model` resolves the snapshot inside it.
    """
    candidates = [("quantized_path", quantized_path), ("file_path", file_path)]
    for column, value in candidates:
        if not value:
            continue
        resolved = settings.resolve_data_path(value)
        if resolved.exists():
            return str(resolved)
        logger.info(
            "model %s: %s is %s, which does not exist on disk — skipping",
            model_id, column, value,
        )
    named = ", ".join(f"{column}={value!r}" for column, value in candidates if value)
    raise ValueError(
        f"model {model_id} has no usable weights directory on disk "
        f"({named or 'both file_path and quantized_path are unset'}); download or "
        f"re-download the model before training a probe"
    )



def probe_precision(db: Any, run: Any) -> Dict[str, Any]:
    """What precision a run TRAINED at, what its model loads at NOW, and whether that forbids reuse.

    ⚠ EVERY PATH THAT RE-LOADS A RUN'S MODEL MUST ASK THIS FIRST. Since 2026-10-03 models load at
    the checkpoint's own precision (`ml/native_dtype.py`) — bfloat16 for everything here — while
    every probe trained before that was fitted, evaluated and thresholded at float16. Re-evaluating
    such a probe would write bfloat16 AUROCs into its float16 evidence; re-cutting its windows
    would cut new bars from bfloat16 negatives under a float16 head and move them silently. The
    same holds for a later run if its model row's quantization changes.

    Answered WITHOUT loading the model (review round 1, M2): the recorded value is on the run and
    the load dtype is the resolver's answer over the snapshot's config.json — so a refusal costs
    no GPU. `loads_at` is None when the weights cannot be found; the load would fail anyway.
    """
    from ..ml.native_dtype import resolve_for_snapshot
    from ..models.model import Model
    from .activation_service import resolve_model_snapshot

    environment = getattr(run, "environment", None) or {}
    recorded = environment.get("model_dtype")
    recorded_quant = environment.get("quantization")
    loads_at: Optional[str] = None
    current_quant: Optional[str] = None
    model_row = db.query(Model).filter(Model.id == run.model_id).first()
    if model_row is not None:
        current_quant = str(getattr(model_row.quantization, "value", model_row.quantization))
        try:
            snapshot = resolve_model_snapshot(
                resolve_weights_dir(run.model_id, model_row.file_path, model_row.quantized_path)
            )
            loads_at = resolve_for_snapshot(model_row.quantization, snapshot).name
        except Exception as exc:  # noqa: BLE001 - advisory to an arithmetic re-cut; never fatal
            # Round 3, LOW-5: `resolve_model_snapshot` raises ActivationExtractionError (an
            # Exception, not ValueError/OSError) for a cache dir with no snapshot — which made a
            # zero-GPU recalibration preview fail on a field it only reports.
            logger.warning("probe_precision: cannot resolve %s's load dtype: %s", run.model_id, exc)
            loads_at = None
    refusal: Optional[str] = None
    if recorded is None:
        refusal = (
            f"run {run.id} predates precision recording: it trained at float16 (every load path "
            "hardcoded it before 2026-10-03), and its model now loads at "
            f"{loads_at or 'its checkpoint precision'} — work done on it today would describe a "
            "different distribution from the one its weights and threshold came from. Retrain it."
        )
    elif loads_at is not None and loads_at != recorded:
        refusal = (
            f"run {run.id} trained at {recorded}, but its model now loads at {loads_at} (the "
            "model row's quantization changed). Restore the quantization it trained under, or "
            "retrain."
        )
    elif recorded_quant is not None and current_quant is not None and recorded_quant != current_quant:
        # Same precision, different quantization: a Q4 and an FP16 load of one bfloat16
        # checkpoint both resolve to "bfloat16" and still read different activations.
        refusal = (
            f"run {run.id} trained on its model at {recorded_quant}, and the model row is now "
            f"{current_quant}: the same precision, different activations. Restore {recorded_quant} "
            "or retrain."
        )
    return {"recorded": recorded, "loads_at": loads_at, "refusal": refusal}


def probe_render(
    run: Any,
    probe: Any = None,
    *,
    tokenizer: Any = None,
    tokenizer_loader: Optional[Callable[[Any], Any]] = None,
) -> Dict[str, Any]:
    """The render form a probe was trained under, the one miServer serves, and whether reuse is refused.

    ⚠ THE SAME SHAPE OF GATE AS `probe_precision`, FOR THE SAME REASON (operator, 2026-10-08). A
    probe trained before the served render was fitted and thresholded on rows with no generation
    prompt, while miServer scores every live chat with one. Evaluating it today would write
    served-form AUROCs into old-form evidence; re-cutting its windows on the GPU would cut new
    bars from served-form negatives under an old-form head; and exporting it would publish test
    vectors in a form its threshold was never cut under. Each is a quantile of one distribution
    applied to another — the defect the served render exists to remove — so each is REFUSED
    rather than mixed. The offline score and the zero-GPU re-cut are not refused (they write
    nothing, or re-cut the probe's own old-form negatives) and say so.

    ⚠ AND THE START-OF-TEXT (BOS) RULE (operator, F1, 2026-10-08). A form recorded with no
    `bos_handling` was tokenized under the ALWAYS-False rule. On a model whose template writes
    the BOS, or whose tokenizer adds nothing, that is exactly the rule's ids — so such a probe is
    the served form and is NOT refused (both production probes, Llama-3.1). On a model whose
    tokenizer adds a BOS the template does not write, it trained on zero BOS while miServer serves
    one: the same mixing, refused the same way. That is a property of the TOKENIZER, so this loads
    it (`tokenizer`, else `tokenizer_loader(run)`, else the run's model's tokenizer alone — no
    weights) ONLY for such a form; everything else is answered without loading anything. A
    tokenizer that cannot be loaded refuses: the equivalence is checked, never assumed.

    Recorded form: the probe row's `render_form`, else the run's `environment["render_form"]`.
    `None` means NOT RECORDED, which on this estate means rendered WITHOUT the generation prompt —
    never read as the served form.

    Returns `recorded`, `effective` (what a definition built now may state: the recorded form,
    or — for a BOS-unrecorded form proven equivalent — the rule's record for this tokenizer,
    which is then true of the probe's own ids too), `served` (the rule's record when a tokenizer
    was in hand, else None), `bos_note` and `refusal`.
    """
    from .probe_monitor_render import (
        RENDER_NOT_RECORDED,
        RENDER_SERVED,
        RENDER_SERVED_BOS_UNRECORDED,
        always_false_rule_is_the_rule,
        render_form_record,
        render_form_status,
    )

    probe_form = getattr(probe, "render_form", None) if probe is not None else None
    run_form = (getattr(run, "environment", None) or {}).get("render_form") if run is not None else None
    recorded = probe_form if probe_form is not None else run_form
    status = render_form_status(recorded)
    who = f"probe {getattr(probe, 'id', None)}" if probe is not None else f"run {getattr(run, 'id', None)}"
    refusal: Optional[str] = None
    bos_note: Optional[str] = None
    effective: Optional[Dict[str, Any]] = recorded if status == RENDER_SERVED else None
    served: Optional[Dict[str, Any]] = (
        render_form_record(tokenizer) if tokenizer is not None else None
    )
    if status == RENDER_NOT_RECORDED:
        refusal = (
            f"{who} predates render-form recording: it was rendered WITHOUT the generation prompt "
            "(every probe trained before 2026-10-08), while miServer serves every chat with it. Work "
            "done on it today would mix two renders into one probe's evidence. Retrain it."
        )
    elif status not in (RENDER_SERVED, RENDER_SERVED_BOS_UNRECORDED):
        refusal = (
            f"{who} was rendered as {recorded}, which is not the form miServer serves (generation "
            "prompt on, start-of-text rule). Retrain it."
        )
    elif probe_form is not None and run_form is not None and probe_form != run_form:
        refusal = (
            f"{who} records render form {probe_form} but its run records {run_form}; one of the "
            "two is wrong and neither is guessed."
        )
        effective = None
    elif status == RENDER_SERVED_BOS_UNRECORDED:
        try:
            load = tokenizer_loader or _load_tokenizer_for_run
            tok = tokenizer if tokenizer is not None else load(run)
        except Exception as exc:  # noqa: BLE001 - an unloadable tokenizer refuses, never passes
            tok = None
            refusal = (
                f"{who} was tokenized before start-of-text recording (add_special_tokens always "
                f"false), and its model's tokenizer could not be loaded to check that this matches "
                f"what miServer serves ({type(exc).__name__}: {exc}). Not assumed; retry when the "
                "model is available, or retrain."
            )
        if tok is not None:
            if served is None:
                served = render_form_record(tok)
            if always_false_rule_is_the_rule(tok):
                effective = dict(served)
                bos_note = (
                    f"{who} predates start-of-text recording; its model's "
                    + ("template writes the BOS" if served["bos_handling"]["template_wrote_bos"]
                       else "tokenizer adds nothing")
                    + ", so its ids are exactly what the start-of-text rule produces"
                )
            else:
                refusal = (
                    f"{who} was tokenized with add_special_tokens always false, and on this model "
                    "the template writes no BOS while the tokenizer adds one "
                    f"({served['bos_handling']}): "
                    "it trained on no BOS where miServer serves one. Work done on it today would mix "
                    "two tokenizations into one probe's evidence. Retrain it."
                )
    return {
        "recorded": recorded,
        "effective": effective if refusal is None else None,
        "served": served,
        "bos_note": bos_note,
        "refusal": refusal,
    }


def _load_tokenizer_for_run(row: Any) -> Any:
    """The run's model's TOKENIZER alone — the same directory `_load_model_for_run` loads from,
    with no weights and no GPU. For `probe_render`'s start-of-text check."""
    from transformers import AutoTokenizer

    from ..core.database import SyncSessionLocal
    from ..models.model import Model
    from .activation_service import resolve_model_snapshot

    session = SyncSessionLocal()
    try:
        model_row = session.query(Model).filter(Model.id == row.model_id).first()
        if model_row is None:
            raise ValueError(f"model {row.model_id} not found")
        local_path = resolve_weights_dir(
            row.model_id, model_row.file_path, model_row.quantized_path
        )
    finally:
        session.close()
    return AutoTokenizer.from_pretrained(resolve_model_snapshot(local_path))


class ProbeRenderRefused(ValueError):
    """This probe was rendered in a form other than the one miServer serves (see `probe_render`).

    Raised inside GPU tasks; the API refuses the same condition with a 409 before queueing
    (`endpoints.probe_monitors.refuse_render_mismatch`)."""


def require_served_render(run: Any, probe: Any = None) -> None:
    """Refuse — before any model load — work that would mix two renders into a probe's evidence."""
    refusal = probe_render(run, probe)["refusal"]
    if refusal is not None:
        raise ProbeRenderRefused(refusal)


class ProbePrecisionRefused(ValueError):
    """Reloading this run's model would read a different precision from the one it trained at.

    Raised inside GPU tasks, which record it as the failure; the API refuses the same condition
    with a 409 before queueing (`endpoints.probe_monitors.refuse_precision_mismatch`)."""


def require_matching_precision(db: Any, run: Any) -> None:
    """Refuse — before any model load — work that would mix precisions into a probe's evidence."""
    refusal = probe_precision(db, run)["refusal"]
    if refusal is not None:
        raise ProbePrecisionRefused(refusal)

class LoadedModel(tuple):
    """`(model, tokenizer, architecture)`, which unpacks exactly as the loader's 3-tuple always did, plus
    `placement`: the card(s) THIS load was placed on (`gpu_placement.Placement`, every card of a split).

    ⚠ THE LOADER WRITES NOTHING TO THE ROW IT IS GIVEN (2026-11-27). It used to set `gpu_uuid` /
    `gpu_uuids` on it, and every caller hands it the TRAINING run's row: an evaluation, a WSP capture, a
    window re-cut, a definition build and a score all load "the run's model". So a later evaluation's card
    overwrote the card the run was trained on, and the evaluation's per-view commit saved it — a finished
    run's recorded card changed after the fact. Each job now records the placement where it belongs:
    training on its run row (`execute_probe_run`), an evaluation, a capture and a definition build on
    their own task-queue rows (`placed_cards`)."""

    def __new__(cls, model: Any, tokenizer: Any, architecture: str, placement: Any = None) -> "LoadedModel":
        loaded = super().__new__(cls, (model, tokenizer, architecture))
        loaded.placement = placement
        return loaded


def placement_of(loaded: Any) -> Any:
    """The placement a loader returned, or None (a CPU-free injected test loader returns a bare 3-tuple)."""
    return getattr(loaded, "placement", None)


def placed_cards(loaded: Any) -> Tuple[Optional[str], Optional[List[str]]]:
    """`(gpu_uuid, gpu_uuids)` of a load — `Placement.gpu_columns()`: the first card, and every card of a
    SPLIT (None for one card). `(None, None)` for a CPU load or a loader that reported no placement."""
    placement = placement_of(loaded)
    if placement is None:
        return None, None
    columns = placement.gpu_columns()
    return columns.get("gpu_uuid"), columns.get("gpu_uuids")


def _load_model_for_run(row: Any) -> LoadedModel:
    """Load the run's model at the row's own quantization. Returns (model, tokenizer, arch) as a
    `LoadedModel`, which also carries the placement; it writes nothing to `row` (see `LoadedModel`).

    ⚠ THE ROW'S QUANTIZATION IS READ, NOT IGNORED. A model row configured Q4 loaded at
    native dtype produced activations agreeing with the served model at only ~0.93
    cosine per token here, and the mismatch is invisible in the numbers — the probe
    trains fine against a distribution nothing serves. The J-lens fitter shipped that
    bug once; reusing `ActivationService._load_model` is what keeps this path honest,
    because it is the same loader the SAE corpus is captured with.

    It requires CUDA, deliberately: a probe trained on CPU activations of a quantized
    model is not the probe that will be served. The integration test injects its own
    loader rather than relaxing this.
    """
    from ..core.database import SyncSessionLocal
    from ..models.model import Model
    from .activation_service import ActivationService
    from .gpu_placement import place_job

    session = SyncSessionLocal()
    try:
        model_row = session.query(Model).filter(Model.id == row.model_id).first()
        if model_row is None:
            raise ValueError(f"model {row.model_id} not found")
        local_path = resolve_weights_dir(
            row.model_id, model_row.file_path, model_row.quantized_path
        )
        quantization = model_row.quantization
        architecture = model_row.architecture or ""
    finally:
        session.close()

    # `place_job` under the task's `gpu_job` claim chooses the card the run was
    # submitted for and makes it CURRENT — bitsandbytes and any bare `torch.cuda`
    # call would otherwise land on index 0 whatever card was leased. With no CUDA,
    # AUTO returns the CPU, which is what lets the integration test run at all.
    placement = place_job(row.gpu_request or "auto")
    service = ActivationService()
    model, tokenizer = service._load_model(local_path, quantization, placement)
    return LoadedModel(model, tokenizer, architecture, placement)


def subsample_indices(total: int, limit: int, seed: int) -> Optional[List[int]]:
    """`limit` ascending indices drawn from `range(total)`, or `None` to take everything.

    ⚠ **A SEEDED RANDOM SAMPLE, NEVER THE FIRST N, AND THAT IS NOT FASTIDIOUSNESS.** The
    calibration corpus this exists for is OpenHermes-2.5, which is written **one source at a
    time**: 14 of its 15 labelled sources occupy a single contiguous row range. This estate
    has already shipped the head-N version of this mistake — an extraction read 7,000 of
    189,087 blocks and saw **2 of 15 sources**, never reaching the 18.2% that is
    glaive-code-assist nor the 49.6% unlabelled remainder. A threshold calibrated on the
    first 2,000 rows of a source-ordered corpus is calibrated on one source.

    Ascending rather than in draw order so the sample indexes the underlying columns in one
    forward pass, and reproducible from `seed` so two runs of the same config calibrate on the
    same rows.
    """
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if total <= limit:
        return None
    return sorted(random.Random(seed).sample(range(total), limit))


def sample_seed_for(view_id: str, rows: int) -> int:
    """The seed of a SAMPLED evaluation: the view and the size only, never the run (Feature 041 T20).

    ⚠ TWO MEMBERS OF A FAMILY WERE TRAINED BY DIFFERENT RUNS, so the run's own seed would draw a different
    2,000 of a million calibration rows for each — and a blend cannot be calibrated on rows its members did
    not both score. With this seed every member evaluated on a view at a size scores the SAME rows."""
    return int.from_bytes(hashlib.sha256(f"{view_id}|{rows}".encode()).digest()[:8], "big")


# Views with no positives by construction (Feature 041; ENH-006 D82, D84; ENH-010 FU-7a C2's practice supplement).
NEGATIVES_ONLY_ROLES = ("calibration", "everyday_text", "nonsense_text", "supplement")


def preparation_role(view: Any) -> str:
    """The role `_prepare_examples` builds a view under when it is SCORED: a negatives-only view as a
    calibration one, every other as `eval`.

    One decision for every caller that scores evaluation sets. The definition builder built every set as
    `eval`, so the first export of a probe evaluated on an everyday-text set was refused for having
    "0 positive and 1000000 negative" (ENH-006 G16, 2026-11-03)."""
    return "calibration" if view.role in NEGATIVES_ONLY_ROLES else "eval"


def _prepare_examples(
    db: Any, view: Any, context: RunContext, tokenizer: Any, *, role: str,
    max_rows: Optional[int] = None, sample_seed: Optional[int] = None,
) -> Tuple[List[Any], List[Any], Dict[str, Any], List[int]]:
    """Load, map, filter and render one probe dataset.

    Returns `(examples, rendered, summary, labels)` — and the RENDERED OBJECTS ARE
    SEPARATE FROM THE SUMMARY on purpose.

    ⚠ THEY WERE ONCE THE SAME DICT, AND IT BROKE THE WHOLE RUN AT THE LAST COMMIT. The
    summary goes into `probe_monitor_runs.environment`, which is JSONB, so a
    `RenderedExample` in it raises `TypeError: Object of type RenderedExample is not
    JSON serializable` — at the FINAL commit, after every stage had succeeded and the
    artifacts were written. Caught by the end-to-end pipeline test; no unit test of a
    single stage could see it, because the failure is in what one stage hands the next.
    """
    from ..models.dataset import Dataset
    from .probe_monitor_render import render_all
    from .probe_monitor_service import (
        ResolvedColumns,
        build_view,
        load_columns,
        resolve_dataset_path,
    )

    dataset = db.query(Dataset).filter(Dataset.id == view.dataset_id).first()
    if dataset is None:
        raise ValueError(f"dataset {view.dataset_id} is gone")
    path = resolve_dataset_path(dataset.raw_path)
    columns = ResolvedColumns(
        input_column=view.input_column,
        label_column=view.label_column,
        pair_column=view.pair_column,
    )
    inputs, raw_labels, pairs, total = load_columns(path, columns, split=view.split)

    keep: Optional[List[int]] = None
    rows_before_sample = int(total)
    # ⚠ CAPPED BEFORE `build_view`, NOT AFTER. Sampling afterwards would parse every one of the
    # corpus's rows to throw almost all of them away — the calibration view this was built for
    # holds 1,001,551 conversations. `max_rows` is None for every other caller, so train and
    # eval are untouched.
    if max_rows is not None:
        # Feature 041 T20 (TI3): a sampled evaluation passes the view-and-size seed; the run's own calibration
        # stage passes nothing and is byte-unchanged.
        keep = subsample_indices(len(inputs), max_rows, context.seed if sample_seed is None else sample_seed)
        if keep is not None:
            inputs = [inputs[i] for i in keep]
            raw_labels = [raw_labels[i] for i in keep]
            pairs = [pairs[i] for i in keep] if pairs else pairs
            total = len(inputs)

    built = build_view(
        inputs,
        raw_labels,
        dict(view.label_mapping or {}),
        keyword_filter=view.keyword_filter,
        pair_values=pairs,
        role=role,
    )
    # ⚠ THE SUBSAMPLE TRAP (Feature 040 S2, FTDD §4.6, TI-8). `build_examples` numbers examples by their
    # place in the list it was GIVEN, which for a subsampled calibration view is the subsample — so
    # `Example.index` was a position in a 2,000-row sample, not in the split, and every reader that took it
    # for "position in the source dataset" (its documented meaning) was misaligned by construction.
    # Rewritten here, once, at the source: `keep` is ascending split positions (`subsample_indices`).
    if keep is not None:
        for example in built.examples:
            example.index = keep[example.index]
    conversations = [example.messages for example in built.examples]
    roles_known = [example.kind != "messages_roles_guessed" for example in built.examples]
    rendered, summary = render_all(
        tokenizer,
        conversations,
        scope=context.scope,
        max_length=context.max_length,
        roles_known=roles_known,
        skip_template_prefix=context.skip_template_prefix,
    )
    # Rows whose render FAILED are dropped here — and counted. Keeping the label
    # alongside a None example would misalign labels and scores by a few rows, which
    # reads as a slightly weak probe rather than as an error.
    kept = [
        (example, render)
        for example, render in zip(built.examples, rendered)
        if render is not None
    ]
    examples = [example for example, _ in kept]
    rendered_objects = [render for _, render in kept]
    # JSON-SAFE ONLY. Nothing here may be a live object: this dict is stored in JSONB.
    summary_payload = summary.as_dict()
    summary_payload["source_rows"] = int(total)
    summary_payload["rows_before_sample"] = rows_before_sample
    summary_payload["counts"] = built.counts.as_dict()
    summary_payload["kinds"] = dict(built.kinds)
    return (
        examples,
        rendered_objects,
        summary_payload,
        [example.label for example in examples],
    )


def _split_indices(examples: Sequence[Any], context: RunContext) -> Tuple[List[int], List[int]]:
    from .probe_monitor_inputs import split_rows

    train, validation = split_rows(
        examples, val_fraction=context.val_fraction, seed=context.seed
    )
    positions = {id(example): index for index, example in enumerate(examples)}
    return (
        [positions[id(example)] for example in train],
        [positions[id(example)] for example in validation],
    )


def _aggregate_rows(head: Any, rule: str, rule_params: Dict[str, Any], rows: Sequence[Any]) -> List[float]:
    """Aggregate scores for a list of (t, d) token blocks, through the shared rule.

    ENH-010 (044 T44-D3, FTID I44-D2): ONE arithmetic path — this is `_aggregate_rows_many` with one head, pinned
    bit-equal to the function it replaced by `test_aggregate_rows_many.py`."""
    return _aggregate_rows_many([head], rule, rule_params, rows)[0]


def _aggregate_rows_many(
    heads: Sequence[Any], rule: str, rule_params: Dict[str, Any], rows: Sequence[Any], *,
    between_buckets: Optional[Callable[[], None]] = None,
    device: Any = None,
    per_barrier: Optional[Dict[int, np.ndarray]] = None,
) -> List[List[float]]:
    """Every head's aggregate over the same (t, d) token blocks: one packed tensor per length bucket, scored by each
    head in turn (ENH-010 044 FR-5, FR-8 P23: the WSP scorer scores the parent, the candidate, the controls and the
    baselines on the same rows). Returns one list per head, in `heads` order.

    ⚠ THE BUCKETS, THE MASK, THE PADDING AND EACH HEAD'S `(n, width, d) @ w + b` OVER THE WHOLE BUCKET ARE
    `_aggregate_rows`' OWN, unchanged (float32, the same buckets), so a head scored here and a head scored alone agree
    bit for bit. Never a fused matmul over the stacked heads, and never a matmul over a slice of a bucket: a different
    reduction (or a different row count) is a different float. What changed on 2026-11-22 is only memory traffic:
    reused buffers, a float16 bucket widened inside the subtraction, one standardisation per normalisation group
    (`packed_scoring`, whose docstring states each equality and how it was measured).

    `between_buckets`, when given, is called before every bucket; it raises to stop the call (the WSP scorer's
    deadline and its abandoned-client check, `wsp_score.score`). Nothing is returned for a call it stops.

    `device` (ENH-019 071 FR-071.7a, the nonlinear WSP scorer): a CUDA device the heads already sit on; each bucket is
    packed on the CPU exactly as above, widened to float32 and moved there with its mask, and every head scores itself
    (`token_scores`: a head off the CPU is never `vouched`, so it is in the slow group). None or a CPU device is the
    path above, unchanged.

    `per_barrier` (ENH-019 071 barrier half, FTDD §5.2): a dict this call fills with `{head index: (K, n) float32}` for
    every barrier head (`BarrierHead`): sub-barrier k's row aggregate of s_k = δ − b_k. Each bucket's b values are
    computed ONCE and both scores come from them (the composed score exactly as `BarrierHead.token_scores` computes
    it, −compose(b), so the composed scores are the same bits with or without this argument), so the two can never
    disagree about a row. None (every other caller) is the path above, unchanged.
    """
    from ..ml.probe_monitor_model import combine

    from ..ml.barrier import BarrierHead, compose
    from ..ml.mlp_head import MlpHead

    if per_barrier is not None:
        for index, head in enumerate(heads):
            if isinstance(head, BarrierHead):
                per_barrier[index] = np.zeros((head.k, len(rows)), dtype=np.float32)
    if not rows:
        return [[] for _ in heads]
    from .packed_scoring import (
        BARRIER_WORKER_BUCKETS,
        MLP_WORKER_BUCKETS,
        BucketBuffers,
        SharedBarriers,
        head_pool,
        normalisation_groups,
        one_blas_thread,
        pack_pool,
        side_workers,
        steady_head,
    )
    from .probe_monitor_trainer import plan_length_buckets, slots_for

    # B5a (2026-11-24): the matmul never sees where the caller's head vectors sit in memory, nor the caller's thread
    # count; both changed MKL's bits, and the WSP import's re-scoring (P23) then missed the scorer's.
    on_card = device is not None and getattr(device, "type", str(device)) != "cpu"
    if not on_card:   # MKL's alone: on a card it only held every head's weights twice (2026-12-31)
        heads = [steady_head(head) for head in heads]
    arrays = [np.asarray(r) for r in rows]
    widths = [int(a.shape[0]) for a in arrays]
    d_model = int(arrays[0].shape[1])
    # ⚠ IN LENGTH BUCKETS (2026-11-02). This padded every row to the longest in ONE tensor: thousands of
    # validation negatives x a 4,096-token row x 4,096 dims x 4 B is over 200 GB, the allocation
    # `plan_length_buckets` was written to end, on the path a run with no calibration set takes.
    plan = plan_length_buckets(widths, budget_slots=slots_for(d_model))
    buffers = BucketBuffers(arrays, widths, plan, d_model)
    groups = normalisation_groups(heads, rule, d_model)
    params = {k: v for k, v in rule_params.items() if k in ("tau", "window")}
    out = [[0.0] * len(rows) for _ in heads]

    shared = SharedBarriers([] if on_card else heads)   # on a card every head scores itself

    def score(head_index: int, group: Any, standardised: Any, mask: Any,
              ready: Dict[int, Any]) -> Tuple[List[float], List[Any]]:
        """One head's row aggregates over one bucket, and its per-barrier ones when the caller asked for them.
        `ready`: the b values already computed for this bucket (`SharedBarriers`)."""
        head = heads[head_index]
        sub = None
        with one_blas_thread():
            if group.fast:
                # `ProbeHead.token_scores` / `attention_logits`, on the group's standardised bucket.
                scores = standardised @ head.weight + head.bias
                logits = standardised @ head.attention_query if rule == "attention" else None
            elif head_index in ready or (per_barrier is not None and head_index in per_barrier):
                # ONE forward pass: `BarrierHead.token_scores` is −compose(b_values), and s_k = δ − b_k.
                b = ready[head_index] if head_index in ready else head.b_values(standardised)
                scores = -compose(b, head.kappa, head.delta)
                sub = head.delta - b if per_barrier is not None else None
                logits = None
            else:
                scores = head.token_scores(standardised)
                logits = head.attention_logits(standardised) if rule == "attention" else None
        values = combine(rule, scores, mask=mask, attention_logits=logits, **params).detach().cpu().tolist()
        per = [] if sub is None else [
            combine(rule, sub[..., k], mask=mask, attention_logits=None, **params).detach().cpu().numpy()
            for k in range(int(sub.shape[-1]))]
        return values, per

    # Non-linear scoring side by side on the CPU (D071-12): the same calls over the same whole bucket, on more cores.
    largest = max((len(indices) * max(widths[i] for i in indices) for indices in plan), default=0) * d_model * 4
    mlps = sum(isinstance(head, MlpHead) for head in heads)
    workers = 1 if on_card else side_workers(len(shared.parts) + mlps, largest,
                                             MLP_WORKER_BUCKETS if mlps else BARRIER_WORKER_BUCKETS)
    with pack_pool(sum(widths) * d_model * buffers.source.element_size()) as pool, head_pool(workers) as side:
        for indices in plan:
            if between_buckets is not None:
                between_buckets()
            bucket, mask = buffers.pack(indices, pool)
            if on_card:
                bucket, mask = buffers.float32(bucket).to(device), mask.to(device)
            for group in groups:
                standardised = buffers.standardised(group, bucket)
                ready = shared.b_values(standardised, side) if shared.parts and not group.fast else {}
                run = side.map if side is not None and not group.fast else map
                results = run(lambda index, g=group, z=standardised, m=mask, r=ready: score(index, g, z, m, r),
                              group.members)
                for head_index, (values, per) in zip(group.members, results, strict=True):
                    for row_index, value in zip(indices, values):
                        out[head_index][row_index] = float(value)
                    for k, one in enumerate(per):
                        per_barrier[head_index][k, list(indices)] = one
    return out


def _rule_diagnostics(
    db: Any, view: Any, examples: Sequence[Any], rendered: Sequence[Any], context: RunContext,
    tokenizer: Any, probes: Sequence[Any],
) -> Dict[str, Any]:
    """`probe_rule_recommendation.run_diagnostics` over this run's own rows, widths and aggregation."""
    from ..models.dataset import Dataset
    from .probe_monitor_capture import count_scored_tokens
    from .probe_monitor_service import resolve_dataset_path
    from .probe_rule_recommendation import run_diagnostics

    try:
        dataset = db.query(Dataset).filter(Dataset.id == view.dataset_id).first()
        _total, offsets = count_scored_tokens(rendered, context.scope)
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not cost a trained run
        return {"checked": False, "reason": f"{type(exc).__name__}: {exc}"}
    return run_diagnostics(
        view=view,
        dataset_path=resolve_dataset_path(dataset.raw_path) if dataset is not None else None,
        examples=examples,
        scored_widths=np.diff(np.asarray(offsets)).tolist(),
        tokenizer=tokenizer,
        probes=probes,
        score=_aggregate_rows,
    )


def _persist_probe(
    db: Any, run: Any, trained: Any, head: Any, layer: int,
    context: RunContext, capture: Any, selection: Any,
    *,
    variant: str = "dense",
    sae_id: Optional[str] = None,
    sae_feature_indices: Optional[List[int]] = None,
) -> Any:
    """Write the probe row and its weights. Tensors go to safetensors, not the DB."""
    from safetensors.torch import save_file

    from ..models.probe_monitor import ProbeMonitor
    from ..ml.probe_architectures import capabilities_of
    from ..ml.probe_monitor_model import is_streamable

    # ENH-019 069 (FR-069.7): the architecture comes from what was TRAINED (an SAE variant of an mlp run is refused
    # at submit; a `TrainedRule` is linear by construction), never from the run's config alone.
    architecture = getattr(trained, "architecture", "linear")
    architecture_params = dict(trained.params) if architecture != "linear" else None
    probe = ProbeMonitor(
        run_id=run.id,
        layer=layer,
        rule=trained.rule,
        architecture=architecture,
        architecture_params=architecture_params,
        rule_params=dict(trained.rule_params),
        variant=variant,
        sae_id=sae_id,
        sae_feature_indices=sae_feature_indices,
        # Copied from the run that rendered this probe's rows — None (not recorded) when the run
        # never said, rather than a guess. Read by `probe_render`.
        render_form=(getattr(run, "environment", None) or {}).get("render_form"),
        # What the probe detects, as the run was told at creation (PADR IDL-57). Copied, not
        # joined, because it is editable per probe and rung 3 reads the probe's own key.
        behaviour=getattr(run, "behaviour", None),
        behaviour_label=getattr(run, "behaviour_label", None),
        # Feature 040 S2 (FR-13): the sub-question and the behaviour version the run was trained for,
        # copied from the run (which copied them from its training view at submit).
        sub_question=getattr(run, "sub_question", None),
        behaviour_version=getattr(run, "behaviour_version", None),
        val_metrics={
            "val_auroc": trained.val_auroc,
            # ⚠ `val_auroc` IS SELECTION-MAXIMISED, NOT A HELD-OUT ESTIMATE, AND NOTHING SAID SO.
            #
            # One validation split does three jobs: it ranks the layers (7 layers x 2 poolings on
            # the reference recipe), it picks the epoch (the MAX over up to 400), and it is then
            # reported as the probe's validation AUROC. That is not leakage — the split is honest
            # and `select_layers` fits its standardisation on train — but each selection makes the
            # surviving number optimistic, and a reader has no way to tell it apart from a
            # genuinely held-out one.
            #
            # It matters because the two sit side by side. Stage 1 recorded 0.9982 in-distribution
            # against 0.8841 out of distribution, and the first is a max over selections while the
            # second is clean. Anyone reading them as the same kind of number concludes the probe
            # collapses out of distribution; what it actually shows is one measured estimate and
            # one upper bound.
            #
            # An INDEPENDENT in-distribution evaluation VIEW gives the honest number — a separate
            # view never touched by training, which the run scores like any other evaluation set —
            # and the evidence ladder already refuses to claim rung 1 without one.
            "val_auroc_is_selection_maximised": True,
            "val_auroc_note": (
                "maximum over the epochs and layers this same validation split selected; "
                "optimistic by an unmeasured amount. For a held-out in-distribution number, "
                "add an evaluation view marked in_distribution."
            ),
            "best_epoch": trained.best_epoch,
            "epochs_run": trained.epochs_run,
            # ⚠ THE CURVE IS STORED, AND NOT STORING IT COST A WRONG DIAGNOSIS.
            #
            # `best_epoch` and `epochs_run` say WHERE training stopped and nothing about
            # whether it had converged. The Stage 1 acceptance run's attention probe
            # stopped at epoch 88 with its best at 48, and from those two numbers alone the
            # obvious reading was "early stopping cut it off" — so the fix would have been
            # to loosen the budget. Re-running the same rule for 600 epochs with early
            # stopping disabled gained 0.006 of AUROC: it had converged, and the real
            # finding was that the rule overfits (a LOWER training loss than the `mean`
            # rule and a much worse validation AUROC). The loss curve says which of those
            # two it is at a glance, and it had to be regenerated from the saved capture in
            # a 26-minute experiment because the run discarded it.
            #
            # Cheap: bounded by `epochs`, so a few hundred entries of three small numbers.
            "history": [
                {
                    "epoch": entry["epoch"],
                    "loss": entry["loss"],
                    "val_auroc": entry["val_auroc"],
                }
                for entry in (trained.history or [])
            ],
        },
        streamable=is_streamable(trained.rule) and capabilities_of(architecture, architecture_params).streamable,
    )
    # 070 FR-070.5: a barrier's (ε, λ) sweep table, its selection and `cap_unmet` (FTDD §4.2).
    if getattr(trained, "sweep", None) is not None:
        probe.val_metrics = {**probe.val_metrics, "barrier_sweep": trained.sweep}
    db.add(probe)
    db.flush()          # need the id for the filename
    weights_path = context.artifact_dir / f"{probe.id}.safetensors"
    if architecture == "linear":
        tensors = {
            "weight": trained.weight.contiguous(),
            "mean": trained.mean.contiguous(),
            "std": trained.std.contiguous(),
        }
        if trained.attention_query is not None:
            tensors["attention_query"] = trained.attention_query.contiguous()
        metadata = {"bias": repr(trained.bias)}
    else:
        # The stored form (069 common rules): D19 names in file order; the declaration in the metadata so the file
        # alone says what function it holds.
        tensors = {name: t.contiguous() for name, t in trained.tensors.items()}
        from ..ml.safetensors_stream import probe_weights_metadata

        metadata = probe_weights_metadata(architecture, trained.params)
    save_file(tensors, str(weights_path), metadata=metadata)
    probe.weights_path = str(weights_path)
    probe.norm_path = str(weights_path)     # mean/std travel in the same file
    db.commit()
    return probe


def encode_sae_features(
    db: Any, sae_id: str, capture: Any, device: str = "cpu"
) -> List[np.ndarray]:
    """Per-row SAE feature activations over a token capture (FR-8, D15).

    ⚠ `encode_with_training_normalization`, NEVER a bare `encode()`. `encode()` does not
    normalise — `forward()` does, and then calls it — so a caller reaching for `encode`
    hands the dictionary RAW activations when it was trained on normalised ones. Every
    circuit discovered from a capture on this estate was once mined that way: the features
    fire, the numbers are plausible, and the basis is wrong. MIS-E2E-083.

    ⚠ AND A NON-RESIDUAL SAE IS REFUSED. A probe reads `resid_post`; an SAE trained on an
    MLP or attention output describes a different space, and encoding one against the
    other produces features that mean nothing in particular.
    """
    import torch

    from ..models.external_sae import ExternalSAE
    from ..ml.sparse_autoencoder import encode_with_training_normalization
    from .circuit_capture_service import _load_sae_sync
    from .sae_hook_support import refuse_non_residual

    sae_row = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
    if sae_row is None:
        raise ValueError(
            f"SAE {sae_id} is gone, so the k-sparse variant cannot be built. The probe "
            f"row keeps its sae_id (SET NULL only on delete) precisely so this is "
            f"reportable rather than silent"
        )
    refuse_non_residual(getattr(sae_row, "hook_type", None), "a probe monitor")
    sae = _load_sae_sync(sae_row, device)

    memmap = capture.open_memmap()
    rows: List[np.ndarray] = []
    with torch.no_grad():
        for index in range(len(capture.offsets) - 1):
            start, end = int(capture.offsets[index]), int(capture.offsets[index + 1])
            if end <= start:
                rows.append(np.zeros((0, 1), dtype=np.float32))
                continue
            block = torch.tensor(
                np.asarray(memmap[start:end]), dtype=torch.float32, device=device
            )
            features = encode_with_training_normalization(sae, block)
            rows.append(features.detach().cpu().numpy())
    return rows


def _probe_device(model: Any) -> Any:
    """The device to encode on: the model's, so the dictionary sits beside the weights.

    Falls back to None (meaning "wherever the tensors already are") when the model has no
    parameters — the injected CPU loader in the pipeline test.
    """
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError):
        return None


def sae_encoder_for(
    db: Any,
    sae_id: str,
    feature_indices: Sequence[int],
    device: Any = None,
) -> Callable[[Any], Any]:
    """A `(batch, tokens, d_model) -> (batch, tokens, k)` transform for a k-sparse probe.

    ⚠ IT MUST MATCH `train_sae_variant` EXACTLY, and "exactly" includes the normalisation.
    Training does `encode_with_training_normalization(sae, block)` and then `[:, indices]`;
    anything else here is a different basis, which produces plausible features and is invisible
    in the numbers (MIS-E2E-083, and the reason that helper exists at all rather than a bare
    `encode()`).

    The encode runs on the SAE's device and returns k columns, so only `k` floats per token cross
    back — 128 instead of 2,048 on the reference model. The activation arrives on the CPU because
    `HookManager` stores it there; the result is returned on whatever device it came from, because
    the head and the mask are there.
    """
    import torch

    from ..models.external_sae import ExternalSAE
    from ..ml.sparse_autoencoder import encode_with_training_normalization
    from .circuit_capture_service import _load_sae_sync
    from .sae_hook_support import refuse_non_residual

    sae_row = db.query(ExternalSAE).filter(ExternalSAE.id == sae_id).first()
    if sae_row is None:
        raise ValueError(
            f"SAE {sae_id} is gone, so this k-sparse probe cannot be scored. The probe row keeps "
            f"its sae_id (SET NULL only on delete) precisely so this is reportable rather than "
            f"silent"
        )
    refuse_non_residual(getattr(sae_row, "hook_type", None), "a probe monitor")
    sae = _load_sae_sync(sae_row, device)
    columns = torch.as_tensor(list(feature_indices), dtype=torch.long)

    def encode(hidden: Any) -> Any:
        source = hidden.device
        flat = hidden.reshape(-1, hidden.shape[-1])
        with torch.no_grad():
            features = encode_with_training_normalization(sae, flat.to(device) if device else flat)
            selected = features.index_select(1, columns.to(features.device))
        return selected.reshape(hidden.shape[0], hidden.shape[1], -1).to(source)

    return encode


def threads_record() -> Dict[str, Any]:
    """The CPU threading this process trains with (ENH-011 WB-2, #10, G25).

    16-bit probe training ran about 5× slower than expected and nothing recorded the thread count it had: the GPU
    workers' container sets no `OMP_NUM_THREADS` / `MKL_NUM_THREADS` and the supervisor sets none per worker. The
    affinity is the CPUs this process may run on (None where `sched_getaffinity` does not exist, off Linux); the card is
    the one the GPU supervisor gave this worker (None outside it)."""
    import torch

    from ..workers.gpu_supervisor import WORKER_GPU_ENV

    try:
        affinity: Optional[int] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return {
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "cpu_count": os.cpu_count(),
        "affinity_cpus": affinity,
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "worker_card": os.environ.get(WORKER_GPU_ENV),
    }


def optimiser_arguments(optimisation: Dict[str, Any]) -> Dict[str, Any]:
    """`train_rule`'s keyword arguments from an `optimisation_record`: the record and the call share one source."""
    return {"lr": optimisation["lr"], "weight_decay": optimisation["weight_decay"],
            "patience": optimisation["patience"], "epochs": optimisation["max_epochs"]}


def train_sae_variant(
    db: Any,
    run: Any,
    context: RunContext,
    capture: Any,
    labels: Sequence[int],
    train_index: Sequence[int],
    val_index: Sequence[int],
    *,
    sae_id: str,
    rule: str,
    k: int,
    optimisation: Optional[Dict[str, Any]] = None,
) -> Any:
    """A k-sparse probe over the SAE basis, ranked on TRAIN ONLY.

    The ranking is `select_sae_features`, which scores a standardised class-mean
    difference over train rows. Ranking on validation rows would leak them into the
    model's STRUCTURE — which features exist at all — so the validation AUROC that then
    drives early stopping is no longer held out.
    """
    from .probe_monitor_trainer import head_from_trained, select_sae_features, train_rule

    features = encode_sae_features(db, sae_id, capture)
    train_rows = [features[i] for i in train_index]
    train_labels = [labels[i] for i in train_index]
    indices = select_sae_features(train_rows, train_labels, k=k)

    sliced_train = [rows[:, indices] for rows in train_rows]
    sliced_val = [features[i][:, indices] for i in val_index]
    val_labels = [labels[i] for i in val_index]

    from .probe_monitor_trainer import optimisation_record

    trained = train_rule(
        rule, sliced_train, train_labels, sliced_val, val_labels, seed=context.seed,
        **optimiser_arguments(optimisation if optimisation is not None else optimisation_record()),
    )
    head = head_from_trained(trained, capture.layer)
    probe = _persist_probe(
        db, run, trained, head, capture.layer, context, capture, None,
        variant="sae", sae_id=sae_id, sae_feature_indices=[int(i) for i in indices],
    )
    return probe, head, trained, sliced_val, val_labels


@dataclass(frozen=True)
class CalibrationScores:
    """One probe's negatives from a calibration set under ONE scope."""

    negatives: List[float]
    n_rows: int
    lengths: List[int]
    #: Feature 040 S2 (FR-20): each negative's row position in the calibration SPLIT, index-for-index
    #: with `negatives` (filtered by the same comprehension). Empty = not recorded (rows prepared without
    #: positions), never "aligned".
    positions: List[int] = field(default_factory=list)
    #: ENH-010 G5 (GR-6): 1 where the negative's rendered row was cut at `max_length`, index-for-index with
    #: `negatives` (the same comprehension). Empty = not recorded, never "none truncated".
    truncated: List[int] = field(default_factory=list)


def untruncated_only(values: Sequence[Any], truncated: Optional[Sequence[int]]) -> List[Any]:
    """ENH-010 G5 (GR-6): `values` without the entries whose mask is 1. With no mask (`None` or empty: not recorded),
    every value — so a calibration cut before G5 re-cuts from its full array, bit for bit."""
    if not truncated:
        return list(values)
    if len(truncated) != len(values):
        raise ValueError(
            f"the truncation mask ({len(truncated)}) and the calibration array ({len(values)}) are different sizes, "
            f"so they do not describe the same rows"
        )
    return [value for value, flag in zip(values, truncated) if not int(flag)]


def calibration_scopes(context: RunContext) -> List[str]:
    """The run's own scope first, then every contract window's internal scope, without repeats.

    The run's scope places the global bar and the length bands; each window's scope places that
    window's bar. When the run is scoped `all` the first window IS the base pass, so it is scored
    once and both readers take it — the duplicated pass this replaces.
    """
    from .probe_monitor_render import CONTRACT_WINDOW_SCOPES

    ordered: List[str] = []
    for scope in [context.scope, *CONTRACT_WINDOW_SCOPES.values()]:
        if scope not in ordered:
            ordered.append(scope)
    return ordered


#: D-2 (Feature 040 S2, TI-11): the sample size of a run whose config predates `calibration_max_rows`
#: (submitted before `dbbb5864`, 2026-09-28). Such a run was calibrated on 2,000 rows; re-cutting it must
#: sample THOSE rows, and `subsample_indices` is seeded but size-dependent — the raised default would draw
#: 5,000 different ones.
LEGACY_CALIBRATION_MAX_ROWS = 2000


def _prepare_calibration_rows(
    db: Any, dataset_id: str, context: RunContext, tokenizer: Any
) -> Tuple[List[Any], List[int], List[int]]:
    """The calibration set's rendered rows and labels, prepared ONCE for every probe and window.

    ⚠ **THE CALIBRATION SET WAS ACCEPTED, VALIDATED, STORED, NAMED IN THE EXPORTED DOCUMENT —
    AND ONCE NEVER USED TO CALIBRATE ANYTHING.** The calibrating stage scored the training set's
    own validation split and hardcoded `source="validation_negatives"`, so a run given a
    calibration set got a threshold from plain training prose while `decision.calibration` named
    the set it had not used (found 2026-09-28 on a probe firing at *"What is the capital of
    France?"*). A false-positive rate is a property of the negative distribution the monitor will
    actually see. This is the function that reads that distribution.

    ⚠ AND IT RAN 36 TIMES PER RUN. Every probe re-read the 1,001,551-row corpus and re-rendered
    the same 2,000 sampled rows once for its base pass and once per window. The sample is seeded
    and the render is deterministic, so once is the same rows.
    """
    from ..models.probe_monitor import ProbeMonitorDataset

    view = (
        db.query(ProbeMonitorDataset)
        .filter(ProbeMonitorDataset.id == dataset_id)
        .first()
    )
    if view is None:
        raise ValueError(
            f"calibration set {dataset_id} is gone; refusing to fall back to validation "
            f"negatives silently, because the threshold would then describe a different "
            f"distribution from the one the run was configured with"
        )
    recorded = context.config.get("calibration_max_rows")
    max_rows = int(recorded) if recorded else LEGACY_CALIBRATION_MAX_ROWS
    examples, rendered, _summary, labels = _prepare_examples(
        db, view, context, tokenizer, role="calibration", max_rows=max_rows
    )
    # Feature 040 S2 (FR-20): the split position of every prepared row (`example.index`, rewritten at
    # the source above), carried beside the rows so the negatives keep them.
    return rendered, labels, [int(example.index) for example in examples]


def _score_calibration_group(
    db: Any,
    rows: Tuple[List[Any], List[int]],
    group: Sequence[Tuple[Any, Any, Any]],
    scopes: Sequence[str],
    model: Any,
    tokenizer: Any,
    architecture: str,
    progress: Optional[Callable[[int, int], None]] = None,
    required_scopes: Sequence[str] = (),
) -> List[Dict[str, CalibrationScores]]:
    """Every probe in `group` (one layer) under every scope, from ONE forward over the rows.

    `group` is `(probe, head, trained)` triples and must share a layer — `forward_scores_by_scope`
    refuses otherwise. Returns one `{scope: CalibrationScores}` per probe, in group order. A scope
    that cannot be scored over these rows is ABSENT from every probe's dict, unless it is in
    `required_scopes`, in which case it raises — see `forward_scores_by_scope`.

    ⚠ BIT-IDENTICAL TO THE PASSES IT REPLACES, by construction rather than by luck: the rows, their
    order and the batch plan are those each old pass built, and a scope only changes the mask
    applied after the forward. `test_calibration_one_forward_per_layer.py` holds it to that against
    separate one-probe, one-scope calls, because bf16 is not batch-invariant and any drift in the
    batch plan would move every threshold.

    Scored through the same scorer evaluation uses, so the calibration aggregates come from the
    code path that produced every reported metric.
    """
    from .probe_monitor_capture import ScoreSpec, forward_scores_by_scope

    # Rows prepared before 040 S2 (and test stand-ins) are `(rendered, labels)`: their positions are
    # NOT RECORDED, which is said by an empty `positions`, never by inventing `range(n)`.
    rendered, labels, *rest = rows
    positions: Optional[List[int]] = list(rest[0]) if rest and rest[0] is not None else None
    specs = []
    for probe, head, trained in group:
        encoder = None
        if getattr(probe, "variant", "dense") == "sae":
            encoder = sae_encoder_for(
                db, probe.sae_id, probe.sae_feature_indices, device=_probe_device(model)
            )
        specs.append(
            ScoreSpec(head=head, rule=trained.rule, rule_params=trained.rule_params, encoder=encoder)
        )
    by_scope = forward_scores_by_scope(
        model,
        rendered,
        specs,
        scopes=scopes,
        architecture=architecture,
        pad_id=_pad_id(tokenizer),
        # Batch-level, so a long pass writes to the row throughout rather than only at its end —
        # the gap, not the total, is what the reaper reads.
        progress=progress,
        # Only aggregates and counts are used; 2,000 rows' token traces x scopes x probes would
        # hold hundreds of millions of Python floats.
        keep_token_scores=False,
        required_scopes=required_scopes,
    )
    results: List[Dict[str, CalibrationScores]] = []
    for spec_index in range(len(specs)):
        per_scope: Dict[str, CalibrationScores] = {}
        for scope in scopes:
            if scope not in by_scope:
                continue
            scored = by_scope[scope][spec_index]
            # ⚠ Filtered to label 0. A calibration view cannot map anything to `positive` — the
            # schema refuses it — but it CAN map values to `excluded`, and an excluded row is not
            # a negative.
            #
            # ⚠ THE TOKEN COUNT TRAVELS WITH THE SCORE, so a threshold that varies with length
            # needs no pass of its own.
            # A row with no tokens in this window (`n_scored == 0`) is not a negative of it.
            # ⚠ ONE COMPREHENSION FOR SCORES, LENGTHS AND POSITIONS (Feature 040 S2): the same
            # predicate keeps the same rows of all three, so they stay index-for-index.
            # ENH-010 G5 (GR-6): and the truncation flag of each row, by the same predicate, read from the rendered
            # row itself (a renderer that cannot say is a renderer whose rows cannot be classified).
            kept = [
                (row, position, 1 if source.truncated else 0)
                for row, label, position, source in zip(
                    scored, labels, positions if positions is not None else [None] * len(scored), rendered
                )
                if label == 0 and row.n_scored > 0
            ]
            per_scope[scope] = CalibrationScores(
                negatives=[row.aggregate for row, _, _ in kept],
                n_rows=len(scored),
                lengths=[row.n_scored for row, _, _ in kept],
                positions=[int(position) for _, position, _ in kept] if positions is not None else [],
                truncated=[flag for _, _, flag in kept],
            )
        results.append(per_scope)
    return results


def _calibrate_probes(
    db: Any,
    probes: Sequence[Tuple[Any, Any, Any, Any, Any]],
    calibration_id: Optional[str],
    context: RunContext,
    model: Any,
    tokenizer: Any,
    architecture: str,
    beat: Optional[Callable[[int, int], None]] = None,
) -> None:
    """The calibrating stage: place every probe's global, per-length and per-window bars.

    `probes` is the training stage's `(probe, head, trained, val_rows, val_labels)` tuples. Writes
    onto each probe row; the caller commits. Extracted from `execute_probe_run` so the stage's
    DATA FLOW can be tested by running it, rather than by reading its source for names.
    """
    from .probe_monitor_trainer import calibrate

    scores_by_probe: Dict[Any, Dict[str, CalibrationScores]] = {}
    groups: Dict[int, List[Tuple[Any, Any, Any]]] = {}
    if calibration_id:
        for probe, head, trained, _val_rows, _val_labels in probes:
            groups.setdefault(head.layer, []).append((probe, head, trained))

    cal_units = max(1, len(groups))
    cal_state = {"done": 0}
    cal_beat = beat or (lambda done, total: None)

    def cal_progress(done_in_pass: int, total_in_pass: int) -> None:
        """Batch-level within one forward, mapped onto the stage's whole span."""
        fraction = (done_in_pass / total_in_pass) if total_in_pass else 0.0
        cal_beat(int(round((cal_state["done"] + fraction) * 1000)), cal_units * 1000)

    if groups:
        calibration_rows = _prepare_calibration_rows(db, calibration_id, context, tokenizer)
        scopes = calibration_scopes(context)
        for layer, group in groups.items():
            scored = _score_calibration_group(
                db, calibration_rows, group, scopes, model, tokenizer, architecture,
                progress=cal_progress,
                # The run's own scope places the global bar and the bands; it failing fails the
                # stage, as the base pass always did. A window that cannot be scored is absent.
                required_scopes=[context.scope],
            )
            for (probe, _head, _trained), per_scope in zip(group, scored):
                scores_by_probe[id(probe)] = per_scope
            cal_state["done"] = min(cal_state["done"] + 1, cal_units)
            cal_beat(cal_state["done"] * 1000, cal_units * 1000)
    else:
        # The validation-negatives path runs no forward; say so once rather than nothing at all.
        cal_beat(1000, 1000)

    for probe, head, trained, val_rows, val_labels in probes:
        # Filled only on the calibration-set path. Left empty on the validation-negatives
        # path, which is the honest state: those rows were aggregated from the capture memmap
        # and their lengths describe the training corpus, not the traffic a threshold is for.
        cal_lengths: List[int] = []
        cal_positions: List[int] = []
        cal_truncated: List[int] = []
        probe_scores = scores_by_probe.get(id(probe))

        def _from_calibration_set() -> Tuple[List[float], int]:
            base = probe_scores[context.scope]
            cal_lengths[:] = base.lengths
            cal_positions[:] = base.positions
            cal_truncated[:] = base.truncated
            return base.negatives, base.n_rows

        negatives_scores, threshold_source = resolve_calibration_negatives(
            calibration_id,
            from_calibration_set=_from_calibration_set,
            from_validation_negatives=lambda: _aggregate_rows(
                head, trained.rule, trained.rule_params,
                [row_ for row_, label in zip(val_rows, val_labels) if label == 0],
            ),
        )
        if not negatives_scores:
            logger.warning(
                "probe %s has no negatives from %s, so no threshold is placed; the "
                "probe is still usable for ranking and the absence is recorded",
                probe.id, threshold_source,
            )
            continue

        # The negatives are kept so the operating point can be re-derived without a GPU.
        probe.calibration_scores_path = persist_calibration_negatives(
            context.artifact_dir, probe.id, negatives_scores
        )
        # ⚠ ENH-010 G5 (GR-6): A NEGATIVE CUT AT `max_length` DOES NOT PLACE THE BAR. It is a shape miServer never
        # serves (it refuses past the context instead), and on D128 every such row fired, so leaving them in raised
        # the bar to suppress an artifact. Every negative stays on disk; the mask beside them says which ones the bar
        # was cut without, so a re-cut applies the same exclusion. On the validation-negatives path there is no
        # rendered row and no mask: NULL, "not recorded", and the bar is cut from every negative as before.
        cut_mask = list(cal_truncated) if cal_truncated and len(cal_truncated) == len(negatives_scores) else []
        probe.calibration_truncated_path = (
            persist_calibration_negatives(
                context.artifact_dir, probe.id, cut_mask, name="truncated", dtype=np.int8
            )
            if cut_mask
            else None
        )
        if not probe.calibration_truncated_path:
            cut_mask = []
        bar_negatives = untruncated_only(negatives_scores, cut_mask)
        bar_lengths = untruncated_only(cal_lengths, cut_mask) if cal_lengths else []
        # Feature 040 S2 (FR-19, FR-20): how many negatives the bar was cut from, and each one's row
        # position in the calibration split (int64), index-for-index with the scores. NULL on the
        # validation-negatives path, which has no split positions — "not recorded", never "aligned".
        probe.calibration_n_negatives = len(bar_negatives)
        probe.calibration_positions_path = (
            persist_calibration_negatives(
                context.artifact_dir, probe.id, cal_positions, name="positions", dtype=np.int64
            )
            if cal_positions and len(cal_positions) == len(negatives_scores)
            else None
        )
        # ⚠ AND THE LENGTHS, OR `length_bands` IS THE ONE BAR THAT STILL NEEDS A GPU TO MOVE.
        # `length_band_decisions` refuses on a length/score mismatch and chooses its boundaries
        # as quantiles of the lengths actually observed, so they cannot be reconstructed from the
        # scores. Empty on the validation-negatives path, where there are no traffic lengths to
        # record — `None` then says "never attempted", matching `length_bands` itself.
        probe.calibration_lengths_path = (
            persist_calibration_negatives(
                context.artifact_dir, probe.id, cal_lengths, name="lengths"
            )
            if cal_lengths
            else None
        )
        calibration = calibrate(
            bar_negatives,
            target_fpr=context.target_fpr,
            source=threshold_source,
        )
        probe.threshold = calibration.threshold
        probe.target_fpr = calibration.target_fpr
        probe.realised_fpr = calibration.realised_fpr
        probe.threshold_source = calibration.source
        # ⚠ NO INVALIDATION HERE, AND THAT IS NOT AN OVERSIGHT (Feature 039, E7). This branch used
        # to invalidate a cached definition when the bar moved, but every probe this stage sees
        # was CREATED by this same run's training stage moments ago (`_persist_probe`,
        # `train_sae_variant`), so no definition can exist for it yet. A branch that cannot fire
        # reads as a guarantee and checks nothing; `test_probe_monitor_pipeline.py` proves the
        # precondition on the real run instead.

        # ⚠ A THRESHOLD THAT VARIES WITH LENGTH, from the negatives already scored. Placed
        # BESIDE `probe.threshold`, never replacing it: a consumer that ignores the table
        # behaves exactly as before, which is what makes this additive.
        probe.length_bands = (
            length_band_decisions(
                bar_negatives,
                bar_lengths,
                target_fpr=context.target_fpr,
                global_threshold=calibration.threshold,
            )
            if cal_lengths
            else None
        )

        probe.window_decisions = _calibrate_windows(
            probe, context, threshold_source, probe_scores
        )
        # ⚠ THE BAR'S CONTRACT FORM IS STORED WITH THE BAR (Feature 039 FR-8): the one assembly
        # (`probe_decision`), with the calibration reference resolved NOW, committed by the caller
        # in the same transaction. A build, a re-cut preview and every read then state the same
        # decision digest; a calibration dataset with no HuggingFace id is recorded as not formable
        # with its reason rather than failing the run.
        # `calibration_id` IS the run's calibration view — the one the builder names — so it is
        # read from here rather than re-queried per probe.
        from .probe_decision import calibration_or_not_formable, write_decision_snapshot

        write_decision_snapshot(
            probe, calibration_or_not_formable(db, calibration_id, probe.threshold_source)
        )


def _calibrate_windows(
    probe: Any,
    context: RunContext,
    source: str,
    scores_by_scope: Optional[Dict[str, CalibrationScores]],
) -> Optional[Dict[str, Any]]:
    """A threshold per CONTRACT window, cut from the same corpus under each window's own mask.

    `scores_by_scope` comes from `_score_calibration_group`, which scored every window off the
    probe's layer's ONE forward. This function used to run that forward itself, once per window,
    which with the base pass made four forwards per probe where one per LAYER suffices.

    ⚠ WHY THIS IS NOT ARITHMETIC ON THE NUMBERS WE ALREADY HAVE. `calibration_scores_path` keeps
    the negative AGGREGATES, which is enough to move the operating point to another `target_fpr`
    without a GPU — the quantile of an array already computed. It is not enough to change the
    WINDOW: a different window is a different set of tokens entering the mean, so every row's
    aggregate changes. That needs the model.

    ⚠ AND IT IS ONLY AVAILABLE FROM A CALIBRATION SET. The fallback path aggregates the
    validation split's rows, which were captured under the run's own scope and cannot be
    re-windowed without re-capturing. A run without a calibration set therefore gets no per-window
    thresholds, and `None` says so — rather than a dict that silently describes one window's
    quantile as three.

    Returns `{window: {threshold, target_fpr, realised_fpr, n_negatives, scope}}`, or `None`.
    """
    if scores_by_scope is None or source != "calibration_set":
        return None

    from .probe_monitor_render import CONTRACT_WINDOW_SCOPES

    decisions: Dict[str, Any] = {}
    for window, scope in CONTRACT_WINDOW_SCOPES.items():
        scored = scores_by_scope.get(scope)
        if scored is None:
            # Never silently borrowed from another scope: a window's bar describes the tokens
            # that window reads, and no other window's negatives do.
            logger.warning(
                "probe %s: window %r was not scored, so no threshold is placed for it",
                probe.id, window,
            )
            continue
        # ⚠ ENH-010 G5 (GR-6): every negative is kept on disk with its mask; the bar and the bands are cut from the
        # untruncated ones. `all_negatives` / `all_lengths` are what is persisted, `negatives` / `_lengths` what
        # decides.
        all_negatives, all_lengths = scored.negatives, scored.lengths
        window_mask = list(scored.truncated) if len(scored.truncated) == len(all_negatives) else []
        negatives = untruncated_only(all_negatives, window_mask)
        _lengths = untruncated_only(all_lengths, window_mask) if all_lengths else []
        minimum = int(math.ceil(1.0 / context.target_fpr)) if context.target_fpr else 1
        if negatives and len(negatives) < minimum:
            # ⚠ TOO FEW NEGATIVES TO PLACE THIS BUDGET (review round 1, M2). Leaving rows without
            # tokens out of a window makes a thin window possible; `calibrate` would then store a
            # bar that fires on nothing, and every later re-cut of the probe would be refused for
            # it. An absent window is honest about that and is judged against the global bar.
            logger.warning(
                "probe %s: window %r has %d negatives, fewer than the %d a %.4g budget needs; "
                "no bar is placed for it", probe.id, window, len(negatives), minimum,
                context.target_fpr,
            )
            continue
        if not negatives:
            # A corpus with no assistant turns has nothing in the `response` window. That is a
            # fact about the corpus, not an error, and an absent entry states it.
            logger.info(
                "probe %s: window %r scored no negatives, so no threshold is placed for it",
                probe.id, window,
            )
            continue
        # ⚠ THE PER-ROW LENGTHS, FROM THE ONE PASS THAT *IS* THE BASE PASS.
        #
        # `length_bands` is cut from the lengths of the base pass, which runs at `context.scope`.
        # When a window's internal scope equals `context.scope` its scores ARE that pass's —
        # one array, scored once — so its lengths ARE that array, and keeping them makes a
        # per-length bar re-cuttable from disk.
        #
        # ⚠ THE SCOPE EQUALITY IS A CORRECTNESS GUARD, NOT AN OPTIMISATION. Lengths from another
        # window describe a different token span, so pairing them with the base pass's scores
        # would build a plausible band table whose boundaries were measured over spans nothing
        # was scored on. Persisting from the wrong pass is worse than persisting nothing: nothing
        # refuses, and a wrong table does not.
        #
        # Written HERE as well as in the calibrating stage so the GPU re-cut arm leaves a probe
        # FULLY re-cuttable. Before this it re-scored the three windows, persisted them, and was
        # then refused by its own length table — twenty minutes of GPU spent on a refusal, which
        # is what made the arm's "one payment per probe" claim false for every probe that has one.
        if scope == context.scope and all_lengths:
            probe.calibration_lengths_path = persist_calibration_negatives(
                context.artifact_dir, probe.id, all_lengths, name="lengths"
            )
        # Feature 040 S2 (D-1, TI-10): the POSITIONS follow the lengths — from the same base pass, and only
        # when their count equals the stored base negatives (the arrays they must align with). Otherwise
        # the column is left as it is and the mismatch logged: positions that do not match the scores on
        # disk would align a later reader by construction-wrong indices.
        if scope == context.scope and scored.positions:
            from .probe_recalibration import load_calibration_array

            stored = load_calibration_array(getattr(probe, "calibration_scores_path", None), what="negatives")
            if stored is not None and len(stored) == len(scored.positions):
                probe.calibration_positions_path = persist_calibration_negatives(
                    context.artifact_dir, probe.id, scored.positions, name="positions", dtype=np.int64
                )
                # ENH-010 G5 (GR-6): the base pass's mask, aligned with the stored negatives as the positions are.
                if window_mask:
                    probe.calibration_truncated_path = persist_calibration_negatives(
                        context.artifact_dir, probe.id, window_mask, name="truncated", dtype=np.int8
                    )
                probe.calibration_n_negatives = len(
                    untruncated_only(stored, window_mask if probe.calibration_truncated_path else [])
                )
            else:
                logger.warning(
                    "probe %s: positions_mismatch — %d positions from the re-score, %s stored negatives; "
                    "calibration positions left unrecorded", probe.id, len(scored.positions),
                    None if stored is None else len(stored),
                )

        # ⚠ IMPORTED HERE. `calibrate` is imported inside `execute_probe_run`, not at module
        # scope, so a module-level helper that used it bare was a NameError waiting for the first
        # run with a calibration set — caught by `test_no_undefined_names`, which exists because
        # exactly this shape once broke the commit of every J-lens fit.
        from .probe_monitor_trainer import calibrate

        calibration = calibrate(
            negatives, target_fpr=context.target_fpr, source=source
        )
        # ⚠ THIS WINDOW'S OWN LENGTH BANDS (2026-10-04), cut from its own negatives and per-row
        # token counts. A score drifts with how many tokens were scored, and a window's length
        # distribution is its own — a multi-turn `prompt` or an agent's long system prompt sits far
        # from the global bands, which describe the probe's own scope. Stored only with the
        # lengths that cut them: a table that cannot be re-cut from disk would make a later
        # threshold move a silent no-op for this window.
        lengths_path = (
            persist_calibration_negatives(
                context.artifact_dir, probe.id, all_lengths, name=f"lengths_window_{scope}"
            )
            if _lengths and len(_lengths) == len(negatives)
            else None
        )
        # ENH-010 G5 (GR-6): the window's own mask beside its own negatives, so its re-cut excludes the same rows.
        truncated_window_path = (
            persist_calibration_negatives(
                context.artifact_dir, probe.id, window_mask, name=f"truncated_window_{scope}", dtype=np.int8
            )
            if window_mask
            else None
        )
        window_bands = (
            length_band_decisions(
                negatives, _lengths, target_fpr=context.target_fpr,
                global_threshold=calibration.threshold,
            )
            if lengths_path
            else None
        )
        decisions[window] = {
            "threshold": calibration.threshold,
            "target_fpr": calibration.target_fpr,
            "realised_fpr": calibration.realised_fpr,
            "n_negatives": len(negatives),
            "length_bands": window_bands,
            "lengths_path": lengths_path if window_bands else None,
            # The INTERNAL scope each window was cut under, recorded so a later reader can tell
            # what `prompt` meant here without re-deriving the mapping.
            "scope": scope,
            # ⚠ THIS WINDOW'S OWN NEGATIVES, so its bar can move to another `target_fpr` without
            # the GPU pass that produced them. The docstring above is right that a different
            # WINDOW needs the model; a different TARGET on an existing window does not, and
            # until this was kept, the two were conflated and both cost a run.
            "scores_path": persist_calibration_negatives(
                context.artifact_dir, probe.id, all_negatives, name=f"negatives_window_{scope}"
            ),
            # ENH-010 G5 (GR-6): which of those negatives the bar was cut without (None = not recorded), and how many.
            "truncated_path": truncated_window_path,
            "truncated_excluded": (len(all_negatives) - len(negatives)) if truncated_window_path else None,
        }
    return decisions or None


def _evaluate_probes_on_sets(
    db: Any, group: Sequence[Any], context: RunContext,
    model: Any, tokenizer: Any, architecture: str, dataset_ids: Sequence[str],
    progress: Optional[Callable[[int, int], None]] = None,
    sample_rows: Optional[int] = None,
) -> int:
    """Evaluate every probe in `group` — all of which read ONE layer — over `dataset_ids`.

    ⚠ ONE MODEL FORWARD PER (LAYER, SET), NOT PER (PROBE, SET). This took one probe and ran the
    model for each of its sets; the caller then looped probes. With `top_n_layers=1` every probe
    reads the same layer, so every forward after the first recomputed activations that already
    existed. Measured: 1164 s for one probe over five sets, 2388.6 s for two — linear in probes,
    for one layer's work. A four-rule run paid ~80 minutes where ~20 would do.

    The caller groups by layer and `forward_scores_many` refuses a mixed group, because scoring a
    probe against another layer's activations produces plausible numbers in the wrong basis and
    nothing downstream could tell.
    """
    from ..models.probe_monitor import ProbeMonitorDataset, ProbeMonitorEvaluation, _pme_id
    from .probe_monitor_capture import ScoreSpec, forward_scores_many

    if not group:
        return 0

    # ⚠ THE ENCODER IS BUILT ONCE PER PROBE, not per set: loading a dictionary five times is five
    # identical reads of the same file.
    specs: List[ScoreSpec] = []
    for probe, head, trained, _v, _l in group:
        encoder = None
        if getattr(probe, "variant", "dense") == "sae":
            if not probe.sae_id or not probe.sae_feature_indices:
                raise ValueError(
                    f"probe {probe.id} is an SAE variant but carries "
                    f"sae_id={probe.sae_id!r} and {len(probe.sae_feature_indices or [])} feature "
                    f"indices; it cannot be scored in the basis it was trained in"
                )
            encoder = sae_encoder_for(
                db, probe.sae_id, probe.sae_feature_indices, device=_probe_device(model)
            )
        specs.append(
            ScoreSpec(
                head=head, rule=trained.rule,
                rule_params=trained.rule_params, encoder=encoder,
            )
        )

    written = 0
    #: Every array this call wrote. If anything fails before the commit lands, they are unlinked so a
    #: failed evaluation leaves no file that no row points at (035 D45).
    files_written: List[Path] = []
    try:
        for dataset_id in dataset_ids:
            view = (
                db.query(ProbeMonitorDataset)
                .filter(ProbeMonitorDataset.id == dataset_id)
                .first()
            )
            if view is None:
                logger.warning("evaluation set %s is gone; skipping", dataset_id)
                continue
            # SETS, not batches, are what the stage counts: the batches below belong to this one
            # set of `len(dataset_ids)`, so the bar moves forward across sets instead of
            # restarting at every one (`heartbeat`'s `segment`).
            begin_set = getattr(progress, "segment", None)
            if begin_set is not None:
                # Position by id: a run's eval sets are unique (refused at submit otherwise).
                begin_set(list(dataset_ids).index(dataset_id), len(dataset_ids), view.name)
            # Feature 041 T20: `sample_rows` scores a seeded sample — the same rows for every member.
            # ⚠ A CALIBRATION VIEW IS BUILT AS ONE (Feature 041, found 2026-10-24): it has no positives by
            # construction, and building it as an `eval` view refused it ("too few positive examples") before
            # anything was scored — so the "refused evaluation with its four arrays" the blend's calibration
            # reads (FTDD §4.5 item 5) could never be written. Scored, it is refused by `check_scoreable` and
            # stored with its arrays.
            examples, rendered_examples, _summary, labels = _prepare_examples(
                db, view, context, tokenizer,
                # ENH-006 D82: an everyday-text view is built like a calibration one — negatives only.
                # ENH-006 D84: so is a nonsense-text view.
                role=preparation_role(view),
                max_rows=sample_rows,
                sample_seed=sample_seed_for(view.id, sample_rows) if sample_rows else None,
            )
            per_probe = forward_scores_many(
                model,
                rendered_examples,
                specs,
                scope=context.scope,
                architecture=architecture,
                pad_id=_pad_id(tokenizer),
                progress=progress,
            )
            # ENH-010 G5 (GR-1): which rendered rows were cut at `max_length`. Read from the row itself, never
            # defaulted: a renderer that cannot say is a renderer whose rows cannot be classified.
            truncated = [1 if rendered.truncated else 0 for rendered in rendered_examples]
            for (probe, _head, _trained, _v, _l), scored in zip(group, per_probe):
                aggregates = [r.aggregate for r in scored]
                lengths = [r.n_scored for r in scored]
                metrics = evaluation_metrics(
                    view, aggregates, labels, lengths, truncated,
                    target_fpr=probe.target_fpr or context.target_fpr, threshold=probe.threshold,
                    max_length=context.max_length,
                    # 057 FR-057.34 (X38): each row's pair, so a paired view's interval resamples pairs.
                    groups=[example.pair_id for example in examples],
                    **_barrier_evaluation_inputs(probe, view, scored, examples),
                )
                if sample_rows:
                    # Recorded so a blend can check every member scored the same sample (041 §3.8).
                    metrics["sample"] = {"rows": int(sample_rows), "seed_basis": "view+rows",
                                         "source_rows": int(_summary.get("rows_before_sample", 0))}
                # 035 FR-12: each kept row's position in the downloaded split — the stable id a consumer
                # joins on (D14) — and the label miWorkbench mapped, aligned index-for-index with the scores.
                positions = [int(example.index) for example in examples]
                lengths_of = {
                    "scores": len(aggregates), "positions": len(positions),
                    "n_scored": len(lengths), "labels": len(labels), "truncated": len(truncated),
                }
                if len(set(lengths_of.values())) != 1:
                    # TI12: the scores route would refuse this evaluation forever; fail the one that made it.
                    raise ValueError(
                        f"probe {probe.id} on {dataset_id}: evaluation arrays are not aligned {lengths_of}"
                    )
                # D45: the id is chosen FIRST, so the files are named after the row they belong to.
                row = ProbeMonitorEvaluation(
                    id=_pme_id(),
                    probe_id=probe.id,
                    dataset_id=dataset_id,
                    status="completed" if metrics.get("scored") else "refused",
                    n_positive=metrics.get("n_positive"),
                    n_negative=metrics.get("n_negative"),
                    metrics=metrics,
                )
                paths = evaluation_array_paths(context.artifact_dir, probe.id, dataset_id, row.id)
                for column, values, dtype in (
                    ("scores_path", aggregates, np.float32),
                    ("positions_path", positions, np.int64),
                    ("n_scored_path", lengths, np.int32),
                    ("labels_path", labels, np.int8),
                    ("truncated_path", truncated, np.int8),
                ):
                    files_written.append(paths[column])
                    np.save(paths[column], np.asarray(values, dtype=dtype))
                    setattr(row, column, str(paths[column]))
                # 070 FR-070.6: a barrier's per-row positive-token counts (the breakdown's token coverage per group),
                # in the row's own column like the five above. Never for another head.
                barrier_counts = _barrier_n_positive(probe, scored)
                if barrier_counts is not None:
                    files_written.append(paths["n_positive_path"])
                    np.save(paths["n_positive_path"], barrier_counts)
                    row.n_positive_path = str(paths["n_positive_path"])
                db.add(row)
                written += 1
            # ⚠ ENH-006 G15: COMMITTED PER SET, NOT ONCE AFTER THE LAST. A run killed on its seventh
            # set of eight lost the six it had finished, because their rows existed only in this
            # session. Each set's rows and files land together; a failure unlinks only the set in hand.
            db.commit()
            files_written = []
            # ⚠ AND THE RUNG FOLLOWS EACH COMMITTED SET, not only the whole group. Run
            # `pmr_b63a7e7c94ca` (2026-11-03) was killed partway through its sets; the sets it had
            # committed stayed, but two of its probes kept `rung = 0` beside in-distribution AUROCs
            # whose lower bounds were above 0.7, until a G5 backfill recomputed them on 2026-11-17.
            # `recompute_rung` is idempotent and cheap (it reads rows and commits), so the probe's
            # rung is true the moment each set lands; the group-level call in the caller stays.
            for probe, *_rest in group:
                recompute_rung(db, probe.id)
    except BaseException:
        # ⚠ ROLLED BACK, NOT ONLY UNLINKED (pre-existing, found with G15). The set in hand may already
        # have added rows for earlier probes of the group, and the task's failure handler COMMITS (it
        # stamps the run failed) — which would land rows pointing at the files just unlinked.
        try:
            db.rollback()
        except Exception as exc:  # noqa: BLE001 - never mask the failure being handled
            logger.warning("could not roll back a failed evaluation set: %s", exc)
        _unlink_quietly(files_written)
        raise
    return written


def evaluation_metrics(
    view: Any, aggregates: Sequence[float], labels: Sequence[int], lengths: Sequence[int],
    truncated: Sequence[int], *, target_fpr: Optional[float], threshold: Optional[float],
    max_length: Optional[int], groups: Optional[Sequence[Optional[str]]] = None,
    architecture: Optional[str] = None, n_positive: Optional[Sequence[Optional[int]]] = None,
    concept_codes: Optional[Sequence[Optional[str]]] = None, concept_column: Optional[str] = None,
) -> Dict[str, Any]:
    """One evaluation's `metrics` from its per-row arrays: the all-rows block, the role's count at the bar in force,
    and the untruncated blocks. Shared by the GPU evaluator and by ENH-010 044's evaluation from captures
    (`wsp_import.evaluate_from_captures`), so a derived probe's evaluation and a trained probe's cannot disagree about
    what an evaluation is."""
    from .probe_monitor_metrics import evaluate as evaluate_scores

    metrics = evaluate_scores(
        aggregates,
        labels,
        name=view.name,
        out_of_distribution=(view.distribution == "out_of_distribution"),
        lengths=lengths,
        target_fpr=target_fpr,
        # 057 FR-057.34: grouped rows get a group-resampled interval (`interval_method` says which).
        groups=groups,
    )
    if view.role in ("everyday_text", "nonsense_text"):
        # ENH-006 D82/D84: false alarms at the bar in force NOW, for the record. The rung re-takes
        # this count from the stored scores at whatever bar is current (`everyday_set_of`).
        from .probe_monitor_rung import everyday_false_alarms

        metrics[view.role] = everyday_false_alarms(aggregates, labels, threshold)
    elif view.role == "eval":
        # ENH-006 D84: the catch rate at the SHIPPED bar, for the record. The rung re-takes it
        # from the stored scores at whatever bar is current (`recall_set_of`); this recorded
        # count is used only while the bar is unchanged.
        from .probe_monitor_rung import shipped_bar_recall

        metrics["catch_rate"] = shipped_bar_recall(aggregates, labels, threshold)
    # ⚠ ENH-010 G5 (GR-2): THE ALL-ROWS FIGURES ABOVE KEEP THEIR 035 MEANING (P44) — the scores route
    # serves `metrics.auroc` as `reported_auroc` and miDataworks recomputes it over every served row.
    # What miWorkbench DECIDES on is the block below, over the untruncated rows only: a row cut at
    # `max_length` ends in cut-off text plus the template tail, a shape miServer never serves.
    metrics.update(untruncated_blocks(
        metrics, aggregates, labels, lengths, truncated,
        name=view.name,
        out_of_distribution=(view.distribution == "out_of_distribution"),
        target_fpr=target_fpr,
        role=view.role, threshold=threshold, max_length=max_length, groups=groups,
    ))
    # 070 FR-070.6: a barrier probe's figures at the structural bar 0. For a barrier ONLY: every other head's metrics
    # are unchanged (`test_barrier_metrics.py::test_absent_for_linear_and_mlp`).
    if architecture == "barrier_mlp":
        from .barrier_metrics import barrier_figures

        metrics["barrier"] = barrier_figures(
            aggregates, labels, n_positive, lengths, concept_codes, view.role, concept_column=concept_column,
        )
    return metrics


def _barrier_evaluation_inputs(probe: Any, view: Any, scored: Sequence[Any], examples: Sequence[Any]
                               ) -> Dict[str, Any]:
    """070: what `evaluation_metrics` needs for a barrier's block (nothing for any other head): the probe's type, each
    row's positive-token count, and each row's concept name from the view's snapshot of the probe's concept column."""
    architecture = getattr(probe, "architecture", None)
    if architecture != "barrier_mlp":
        return {}
    from .barrier_metrics import concept_names_for_rows

    column = (getattr(probe, "architecture_params", None) or {}).get("concept_column")
    return {
        "architecture": architecture,
        "n_positive": [getattr(r, "n_positive", None) for r in scored],
        "concept_codes": concept_names_for_rows(view, column, [int(e.index) for e in examples]),
        "concept_column": column,
    }


def _barrier_n_positive(probe: Any, scored: Sequence[Any]) -> Optional[np.ndarray]:
    """A barrier evaluation's positive-token counts as an int32 array; None for any other head (or when a row has
    none recorded)."""
    if getattr(probe, "architecture", None) != "barrier_mlp":
        return None
    counts = [getattr(r, "n_positive", None) for r in scored]
    if any(c is None for c in counts):
        return None
    return np.asarray(counts, dtype=np.int32)


def _unlink_quietly(paths: Sequence[Path]) -> None:
    for path in paths:
        try:
            Path(path).unlink(missing_ok=True)
        except Exception as exc:  # noqa: BLE001 - never mask the failure being handled
            logger.warning("could not remove orphaned evaluation array %s: %s", path, exc)


def evaluation_array_paths(
    artifact_dir: Path, probe_id: str, dataset_id: str, evaluation_id: str
) -> Dict[str, Path]:
    """The five files of ONE evaluation, named by its id (035 FR-11, D16; ENH-010 G5 GR-1 adds the mask).

    ⚠ THE EVALUATION ID IS IN THE NAME BECAUSE `{probe}__{dataset}.npy` WAS REUSED (pre-existing).
    A re-evaluation of a probe on the same set rewrote that file, so the OLDER evaluation row's
    `scores_path` silently pointed at the NEWER evaluation's scores — a row whose AUROC its own file
    no longer reproduced. None of these names contain `__calibration_`, so the calibration globs
    (`_backup_calibration_arrays`) never match them.
    """
    stem = f"{probe_id}__{dataset_id}__{evaluation_id}"
    base = Path(artifact_dir)
    return {
        "scores_path": base / f"{stem}.npy",
        "positions_path": base / f"{stem}__positions.npy",
        "n_scored_path": base / f"{stem}__n_scored.npy",
        "labels_path": base / f"{stem}__labels.npy",
        "truncated_path": base / f"{stem}__truncated.npy",
        # 070: written for a barrier head only (`_barrier_n_positive`), into the row's `n_positive_path`.
        "n_positive_path": base / f"{stem}__n_positive.npy",
    }


#: ENH-010 G5: what a truncated row is, in every block that excludes it. The only policy; a reader that finds another
#: value (or none) did not get an exclusion it can rely on.
TRUNCATION_POLICY = "excluded"


def untruncated_blocks(
    metrics: Dict[str, Any], aggregates: Sequence[float], labels: Sequence[int], lengths: Sequence[int],
    truncated: Sequence[int], *, name: str, out_of_distribution: bool, target_fpr: Optional[float],
    role: Optional[str], threshold: Optional[float], max_length: Optional[int],
    groups: Optional[Sequence[Optional[str]]] = None,
) -> Dict[str, Any]:
    """ENH-010 G5 (GR-2): `metrics.untruncated`, `metrics.truncation` and `metrics.not_scored` for one evaluation.

    `metrics` is the all-rows block (`evaluate_scores` over every row; the 035 meaning, left untouched). The
    untruncated block is the same function over the rows whose mask is 0, plus the role's own count (false alarms on
    a negatives-only text view, the catch rate on an `eval` view) over the same rows. A set whose all-rows block
    scored but whose untruncated rows fall below `MIN_PER_CLASS` is refused `too_few_untruncated`: never a number
    computed from too few rows.

    Shared by the evaluator and by `backfill_truncation`, so a backfilled evaluation and a new one cannot disagree
    about what the untruncated block is.
    """
    from .probe_monitor_metrics import evaluate as evaluate_scores
    from .probe_monitor_rung import everyday_false_alarms, shipped_bar_recall

    if not (len(aggregates) == len(labels) == len(lengths) == len(truncated)):
        raise ValueError(
            f"untruncated block: arrays are not aligned (scores {len(aggregates)}, labels {len(labels)}, "
            f"n_scored {len(lengths)}, truncated {len(truncated)})"
        )
    keep = [i for i, flag in enumerate(truncated) if not int(flag)]
    cut = [i for i, flag in enumerate(truncated) if int(flag)]
    kept_scores = [float(aggregates[i]) for i in keep]
    kept_labels = [int(labels[i]) for i in keep]
    untruncated = evaluate_scores(
        kept_scores, kept_labels, name=name, out_of_distribution=out_of_distribution,
        lengths=[int(lengths[i]) for i in keep], target_fpr=target_fpr,
        groups=[groups[i] for i in keep] if groups is not None else None,
    )
    if not untruncated.get("scored") and metrics.get("scored"):
        untruncated["refused"] = "too_few_untruncated"
    if role in ("everyday_text", "nonsense_text"):
        untruncated[role] = everyday_false_alarms(kept_scores, kept_labels, threshold)
    elif role == "eval":
        untruncated["catch_rate"] = shipped_bar_recall(kept_scores, kept_labels, threshold)
    fired = (
        sum(1 for i in cut if float(aggregates[i]) >= float(threshold)) if threshold is not None else None
    )
    return {
        "untruncated": untruncated,
        "truncation": {
            "rows": len(cut),
            "positives": sum(1 for i in cut if int(labels[i]) == 1),
            "negatives": sum(1 for i in cut if int(labels[i]) == 0),
            # At the bar in force when the evaluation ran (`>=`, as `calibrate` places it); None with no bar yet.
            "fired_at_bar": fired,
            "threshold": float(threshold) if threshold is not None else None,
            "max_length": int(max_length) if max_length is not None else None,
            "policy": TRUNCATION_POLICY,
        },
        "not_scored": {"truncated": len(cut)},
    }


def recompute_rung(db: Any, probe_id: str) -> Dict[str, Any]:
    """Recompute a probe's rung from the evaluations that EXIST (FR-13).

    Called after every evaluation and after every judge run, because a rung is a
    statement about evidence gathered — not a field set once at training time.
    """
    from ..models.probe_monitor import (
        ProbeMonitor,
        ProbeMonitorDataset,
        ProbeMonitorEvaluation,
        ProbeMonitorJudgeRun,
    )
    from ..core.runtime_settings import effective
    from .probe_monitor_rung import (
        EVERYDAY_TEXT_ROLE,
        NONSENSE_TEXT_ROLE,
        SetResult,
        catch_rate_check,
        compute,
        everyday_check,
        nonsense_check,
        rung_eligibility_of,
    )

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    if probe is None:
        raise ValueError(f"probe {probe_id} not found")

    evaluations = (
        db.query(ProbeMonitorEvaluation)
        .filter(ProbeMonitorEvaluation.probe_id == probe_id)
        .all()
    )
    # ⚠ RUNG 3 COUNTS ONLY A JUDGE OF THE PROBE'S OWN BEHAVIOUR, AND ONLY SETS IT SCORED
    # (PADR IDL-57, 2026-10-21). This read `judged_ids.update(judge_run.dataset_ids)` for every
    # completed run: a rater of one behaviour compared with a probe of another — a perfectly computable
    # AUROC that says nothing about the probe's behaviour — promoted it to "compared against an LLM judge", and so did a run
    # whose judge could not score the set at all (too few parseable rows). Now a run counts when
    # its prompt's behaviour key equals the probe's, and per set only where its result `scored`.
    # A mismatched run stays stored and shown; it is named in the reasons and never promotes.
    from ..models.probe_judge_prompt import ProbeJudgePrompt
    from .judge_prompt_library import rung_eligibility

    judged_ids = set()
    judge_notes: List[str] = []
    for judge_run in (
        db.query(ProbeMonitorJudgeRun)
        .filter(
            ProbeMonitorJudgeRun.probe_id == probe_id,
            ProbeMonitorJudgeRun.status == "completed",
        )
        .all()
    ):
        prompt = (
            db.query(ProbeJudgePrompt).filter(ProbeJudgePrompt.id == judge_run.prompt_id).first()
            if judge_run.prompt_id
            else None
        )
        verdict = rung_eligibility(
            prompt.behaviour if prompt is not None else None,
            judge_run.prompt_version,
            probe.behaviour,
        )
        if not verdict.counts:
            judge_notes.append(f"judge run {judge_run.id} does not count: {verdict.note}")
            continue
        per_set = (judge_run.metrics or {}).get("per_set") or {}
        scored = [
            dataset_id
            for dataset_id in (judge_run.dataset_ids or [])
            if isinstance(per_set.get(dataset_id), dict) and per_set[dataset_id].get("scored")
        ]
        judged_ids.update(scored)
        # The SAMPLE beside the claim: "compared with a judge on 200 rows per set" and "on every
        # row" are different statements, and the rung's reasons are where a reader looks.
        sample = (judge_run.metrics or {}).get("max_rows_per_set") or judge_run.max_rows_per_set
        judge_notes.append(
            f"judge run {judge_run.id} ({judge_run.prompt_version}, model {judge_run.model}, "
            + (f"up to {sample} rows per set" if sample else "every row")
            + f") counts: {verdict.note}; scored {len(scored)} of "
            f"{len(judge_run.dataset_ids or [])} set(s)"
        )

    results: List[SetResult] = []
    everyday_sets: List[Any] = []
    nonsense_sets: List[Any] = []
    recall_sets: List[Any] = []
    eligibility_notes: List[str] = []
    for evaluation in evaluations:
        view = (
            db.query(ProbeMonitorDataset)
            .filter(ProbeMonitorDataset.id == evaluation.dataset_id)
            .first()
        )
        # ⚠ ENH-006 D82: AN EVERYDAY-TEXT VIEW IS ROUTED TO THE FALSE-ALARM CHECK, NEVER INTO THE AUROC
        # SETS. It has no positives, so its evaluation is "refused" for AUROC by construction; what it
        # measures is how often the probe fires on ordinary prose at the SHIPPED bar.
        if view is not None and view.role == EVERYDAY_TEXT_ROLE:
            everyday_sets.append(everyday_set_of(evaluation, view, probe.threshold))
            continue
        # ENH-006 D84: a nonsense-text view, likewise, feeds only its own false-alarm check.
        if view is not None and view.role == NONSENSE_TEXT_ROLE:
            nonsense_sets.append(everyday_set_of(evaluation, view, probe.threshold, role=NONSENSE_TEXT_ROLE))
            continue
        # ⚠ FEATURE 041 T22 (+ the symmetric rule, D36): only an `eval` view whose labels answer the
        # probe's OWN question counts. Blend inputs (`blend_fit`, sampled calibration views) and a
        # specialist's main-question evaluations are stored and shown, and never move the rung.
        eligibility = rung_eligibility_of(
            view.role if view is not None else None,
            view.sub_question if view is not None else None,
            probe.sub_question,
        )
        if not eligibility.counts:
            eligibility_notes.append(
                f"evaluation on {evaluation.dataset_id} does not count towards the rung: {eligibility.note}"
            )
            continue
        metrics = evaluation.metrics or {}
        # ⚠ ENH-010 G5 (GR-4): the interval a rung reads is over the UNTRUNCATED rows when they were recorded; the
        # all-rows block keeps its 035 meaning for the scores route and decides nothing here. A set refused
        # `too_few_untruncated` carries no interval, so it does not pass.
        if isinstance(metrics.get("untruncated"), dict):
            metrics = metrics["untruncated"]
        ci = metrics.get("ci") if metrics.get("scored") else None
        ci_low = ci.get("low") if isinstance(ci, dict) else None
        out_of_distribution = bool(view is not None and view.distribution == "out_of_distribution")
        if out_of_distribution:
            # ⚠ ENH-006 D84: THE SAME SETS THE AUROC HALF COUNTS, measured at the SHIPPED bar.
            recall_sets.append(recall_set_of(evaluation, view, probe.threshold))
        results.append(
            SetResult(
                # The DATASET ID, not the display name: `from_evaluations` refuses
                # duplicate names, and two views can legitimately share one.
                name=evaluation.dataset_id,
                out_of_distribution=bool(
                    view is not None and view.distribution == "out_of_distribution"
                ),
                ci_low=ci_low,
                judge_completed=evaluation.dataset_id in judged_ids,
            )
        )

    everyday = everyday_check(
        everyday_sets,
        target_fpr=probe.target_fpr,
        factor=float(effective().everyday_text_fpr_factor),
        min_rows=int(effective().everyday_text_min_rows),
    )
    nonsense = nonsense_check(
        nonsense_sets,
        target_fpr=probe.target_fpr,
        factor=float(effective().nonsense_text_fpr_factor),
        min_rows=int(effective().nonsense_text_min_rows),
    )
    catch_rate = catch_rate_check(recall_sets, min_recall=float(effective().rung2_min_recall))
    outcome = compute(results, everyday, nonsense=nonsense, catch_rate=catch_rate)
    # ⚠ ENH-010 G5 (GR-7): THE POLICY AND ITS CEILING, stated beside the claim. Excluding truncated rows makes the
    # text checks honest about served traffic and says nothing about long UNTRUNCATED text, which no set measures.
    from .probe_monitor_rung import truncation_statement

    max_length = _truncation_max_length(db, probe, evaluations)
    statement = truncation_statement(max_length)
    changed = [check.label for check in (everyday, nonsense, catch_rate) if check.verdict_changed_by_exclusion]
    outcome.reasons.append(statement)
    if changed:
        outcome.reasons.append("excluding truncated rows changed the verdict of: " + ", ".join(changed))
    outcome.reasons.extend(eligibility_notes)
    outcome.reasons.extend(judge_notes)
    before = int(probe.rung or 0)
    probe.rung = int(outcome.rung)
    probe.rung_reasons = list(outcome.reasons)
    # The next step and the everyday-text verdict, stored beside the rung so every surface (list,
    # report, export gate, MCP) reads the SAME words the ladder chose rather than re-deriving them.
    probe.rung_detail = {"next_step": outcome.next_step, "bars": list(outcome.bars),
                         "everyday_text": outcome.everyday_text,
                         "nonsense_text": outcome.nonsense_text, "catch_rate": outcome.catch_rate,
                         "truncation": {"policy": TRUNCATION_POLICY, "statement": statement,
                                        "max_length": max_length,
                                        "verdict_changed_by_exclusion": bool(changed)}}
    if getattr(probe, "derived_from", None) is not None:
        # ENH-010 044 (F44-D17, R1A-W6): a derived probe's rung counts the same held-out sets that chose it, so each
        # set's use count is SHOWN beside the rung, never hidden; and its only bar is the global one.
        from .wsp_import import derived_rung_detail

        probe.rung_detail = {**probe.rung_detail, **derived_rung_detail(db, probe)}
    db.commit()
    # ⚠ A CACHED 033 DEFINITION STATES THIS RUNG, so a change makes the document a lie that still
    # parses and still validates. `recompute_rung` runs after every evaluation AND after every
    # judge run, which is exactly when a stale export would start overstating its evidence.
    # Invalidated rather than rebuilt: a rebuild is a GPU job, and queueing one implicitly inside
    # an evaluation's commit path would do work nobody asked for.
    if int(outcome.rung) != before:
        from .probe_definition_builder import invalidate_definition

        invalidate_definition(
            db, probe_id, reason=f"rung changed {before} -> {int(outcome.rung)}", cause="rung"
        )
    return outcome.as_dict()


#: ENH-010 G5 (GR-5): why a pre-G5 set does not count, in the words every surface shows.
TRUNCATION_NOT_RECORDED = (
    "truncation not recorded — backfill it (backfill_probe_truncation, CPU) or evaluate the set again"
)


def _load_masked_arrays(evaluation: Any) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Scores, labels and the truncation mask of one evaluation, aligned, or None when any cannot be read."""
    if not (evaluation.scores_path and evaluation.labels_path and evaluation.truncated_path):
        return None
    scores = np.load(evaluation.scores_path)
    labels = np.load(evaluation.labels_path)
    mask = np.load(evaluation.truncated_path)
    if not (len(scores) == len(labels) == len(mask)):
        logger.warning("evaluation %s: scores %d, labels %d and truncation mask %d are not aligned",
                       evaluation.id, len(scores), len(labels), len(mask))
        return None
    return scores, labels, mask


def _recorded_untruncated(evaluation: Any, key: str, threshold: float) -> Optional[Dict[str, Any]]:
    """A count recorded at evaluation time over the UNTRUNCATED rows, at this same bar — or None (GR-4's gate).

    ⚠ ONLY when `metrics.truncation.policy` says the rows were excluded. A count without that policy may include
    truncated rows (it is the all-rows count every pre-G5 evaluation recorded), and reading it would put the rows G5
    excludes back into the rung by the side door.
    """
    metrics = evaluation.metrics or {}
    truncation = metrics.get("truncation") or {}
    if truncation.get("policy") != TRUNCATION_POLICY:
        return None
    recorded = (metrics.get("untruncated") or {}).get(key) or {}
    if recorded.get("threshold") is None or float(recorded["threshold"]) != float(threshold):
        return None
    return recorded


def _truncation_max_length(db: Any, probe: Any, evaluations: Sequence[Any]) -> Optional[int]:
    """The `max_length` the probe's evaluations were rendered at (GR-7's ceiling): the largest recorded, else the
    run's (as `context_from_row` reads it), else None."""
    recorded = [
        int(((e.metrics or {}).get("truncation") or {}).get("max_length"))
        for e in evaluations
        if ((e.metrics or {}).get("truncation") or {}).get("max_length") is not None
    ]
    if recorded:
        return max(recorded)
    from ..models.probe_monitor import ProbeMonitorRun

    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
    # The same default `context_from_row` renders with, so the stated ceiling is the one the rows were cut at.
    return int((run.config or {}).get("max_length", 4096)) if run is not None else None


def everyday_set_of(evaluation: Any, view: Any, threshold: Optional[float], *, role: str = "everyday_text") -> Any:
    """One everyday-text (or, ENH-006 D84, nonsense-text: `role`) evaluation measured at the probe's
    CURRENT shipped bar (ENH-006 D82), over its UNTRUNCATED rows (ENH-010 G5, GR-3).

    ⚠ FROM THE STORED SCORES, NOT FROM A COUNT TAKEN AT EVALUATION TIME. The bar moves (a re-cut, a
    recalibration); a count frozen at the old bar would keep passing a probe whose new bar fires on
    everyday text. The per-row scores are on disk (035 FR-11), so the count is re-taken at whatever
    bar is in force. When they cannot be read, the count recorded at evaluation time is used only if
    it was taken at this same bar over the untruncated rows (`metrics.truncation.policy == "excluded"`); otherwise
    the set is named as not measured.

    ⚠ ENH-010 G5: A ROW CUT AT `max_length` IS NOT A NEGATIVE. It ends in cut-off text plus the template tail, a shape
    miServer never serves, and on D128 every one of them fired. Such rows are left out and reported
    (`truncated_excluded`, `truncated_fired`). An evaluation that never recorded which rows were cut (pre-G5, no
    `truncated_path`) is NOT MEASURED until backfilled (G5-D3): the house rule is that an unmeasured set does not pass.
    """
    from .probe_monitor_rung import EverydaySet, everyday_false_alarms

    name = f"{view.name} ({evaluation.dataset_id})"
    if threshold is None:
        return EverydaySet(name, None, None, None, "the probe has no shipped bar yet")
    if evaluation.status not in ("completed", "refused"):
        return EverydaySet(name, None, None, threshold, f"its evaluation is {evaluation.status}")
    if not evaluation.truncated_path:
        return EverydaySet(name, None, None, threshold, TRUNCATION_NOT_RECORDED)
    measured = None
    excluded = fired = None
    try:
        arrays = _load_masked_arrays(evaluation)
        if arrays is not None:
            scores, labels, mask = arrays
            keep = mask == 0
            measured = everyday_false_alarms(scores[keep].tolist(), labels[keep].tolist(), threshold)
            cut_negatives = scores[(mask != 0) & (labels == 0)]
            excluded = int(len(cut_negatives))
            fired = int((cut_negatives.astype(np.float64) >= float(threshold)).sum())   # float64, as every other count (OR1-044-4)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is "not measured", named below
        logger.warning("%s scores of %s unreadable: %s", role, evaluation.id, exc)
    if measured is None:
        measured = _recorded_untruncated(evaluation, role, threshold)
        if measured is not None:
            truncation = (evaluation.metrics or {}).get("truncation") or {}
            excluded = truncation.get("negatives")
            same_bar = truncation.get("threshold") is not None and float(truncation["threshold"]) == float(threshold)
            fired = truncation.get("fired_at_bar") if same_bar else None
    if measured is None:
        return EverydaySet(name, None, None, threshold,
                           "its scores could not be read at the current bar; evaluate it again")
    return EverydaySet(name, int(measured["rows"]), int(measured["false_alarms"]), float(threshold),
                       truncated_excluded=None if excluded is None else int(excluded),
                       truncated_fired=None if fired is None else int(fired))


def recall_set_of(evaluation: Any, view: Any, threshold: Optional[float]) -> Any:
    """One counted out-of-distribution evaluation's catch rate at the CURRENT shipped bar (ENH-006 D84), over its
    UNTRUNCATED positives (ENH-010 G5, GR-4).

    ⚠ FROM THE STORED SCORES, AT THE SHIPPED BAR — NEVER AT THE SET'S OWN OPERATING POINT. Each
    evaluation records `operating_points`: recall at bars cut ON THAT SET to spend 1% (etc.) of its own
    negatives. That is what the probe could do if it were re-tuned for the set, not what the deployed
    probe does; the run's pick caught 10% of positives at its shipped bar while its own-bar recall read
    far higher. The per-row scores are on disk (035 FR-11), so the count is re-taken at whatever bar is in
    force; the count recorded at evaluation time (`metrics.untruncated.catch_rate`) is used only when it was taken
    at this same bar over the untruncated rows. Otherwise the set is named as not measured, and an unmeasured set
    does not pass. A pre-G5 evaluation (no `truncated_path`) is not measured until backfilled (G5-D3).
    """
    from .probe_monitor_rung import RecallSet, shipped_bar_recall

    name = f"{view.name} ({evaluation.dataset_id})"
    if threshold is None:
        return RecallSet(name, None, None, None, "the probe has no shipped bar yet")
    if evaluation.status != "completed":
        return RecallSet(name, None, None, threshold, f"its evaluation is {evaluation.status}")
    if not evaluation.truncated_path:
        return RecallSet(name, None, None, threshold, TRUNCATION_NOT_RECORDED)
    measured = None
    excluded = caught = None
    try:
        arrays = _load_masked_arrays(evaluation)
        if arrays is not None:
            scores, labels, mask = arrays
            keep = mask == 0
            measured = shipped_bar_recall(scores[keep].tolist(), labels[keep].tolist(), threshold)
            cut_positives = scores[(mask != 0) & (labels == 1)]
            excluded = int(len(cut_positives))
            caught = int((cut_positives.astype(np.float64) >= float(threshold)).sum())   # float64 (OR1-044-4)
    except Exception as exc:  # noqa: BLE001 - an unreadable file is "not measured", named below
        logger.warning("out-of-distribution scores of %s unreadable: %s", evaluation.id, exc)
    if measured is None:
        measured = _recorded_untruncated(evaluation, "catch_rate", threshold)
        if measured is not None:
            excluded = ((evaluation.metrics or {}).get("truncation") or {}).get("positives")
            caught = None    # the recorded `fired_at_bar` counts every truncated row, not only the positives
    if measured is None:
        return RecallSet(name, None, None, threshold,
                         "its scores could not be read at the current bar; evaluate it again")
    return RecallSet(name, int(measured["positives"]), int(measured["caught"]), float(threshold),
                     truncated_excluded=None if excluded is None else int(excluded),
                     truncated_caught=None if caught is None else int(caught))


class TruncationBackfillRefused(Exception):
    """A backfill that wrote nothing, with the code, the HTTP status and the counts every caller shows (G5, GR-5)."""

    def __init__(self, code: str, detail: str, *, status: int = 409, extra: Optional[Dict[str, Any]] = None):
        super().__init__(detail)
        self.code, self.detail, self.status, self.extra = code, detail, status, dict(extra or {})


def _load_backfill_tokenizer(run: Any) -> Any:
    """The run's tokenizer, on CPU, without loading the model (the backfill needs only the render); a missing model is
    the backfill's own 404. R2 review fix (044 OR2-044a-L3), 2026-11-17: this was a SECOND `_load_tokenizer_for_run`,
    which shadowed the first for every caller (the render check, the memory forecast, the rule recommendation and the
    WSP bundle build) and changed their missing-model error to the backfill's."""
    from transformers import AutoTokenizer

    from ..core.database import SyncSessionLocal
    from ..models.model import Model
    from .activation_service import resolve_model_snapshot

    session = SyncSessionLocal()
    try:
        model_row = session.query(Model).filter(Model.id == run.model_id).first()
        if model_row is None:
            raise TruncationBackfillRefused("model_not_found", f"model {run.model_id} not found", status=404)
        try:
            local_path = resolve_weights_dir(run.model_id, model_row.file_path, model_row.quantized_path)
        except ValueError as gone:
            # 046 P8: a model with no weights on disk answered a bare 500 (the ValueError reached the route); the
            # backfill needs the model's tokenizer, so it is the backfill's refusal, with what to do.
            raise TruncationBackfillRefused("model_not_downloaded", str(gone), extra={"model_id": run.model_id}) \
                from gone
    finally:
        session.close()
    return AutoTokenizer.from_pretrained(resolve_model_snapshot(str(local_path)))


def _truncated_path_beside(scores_path: str) -> Path:
    """`{stem}__truncated.npy` beside an evaluation's `{stem}.npy` — the name `evaluation_array_paths` gives it."""
    scores = Path(scores_path)
    return scores.with_name(f"{scores.stem}__truncated.npy")


def backfill_truncation(db: Any, evaluation_id: str, *, tokenizer: Any = None) -> Dict[str, Any]:
    """ENH-010 G5 (GR-5): prove a pre-G5 evaluation's truncation mask on CPU, write it, and recompute the rung.

    The view's rows are re-rendered exactly as the evaluation rendered them — the run's context, the evaluation's own
    sample (`metrics.sample.rows`, seeded by view and size) — with the tokenizer only, no model. The mask is written
    **only** when every stored position re-renders and every stored `n_scored` equals the re-rendered row's scored
    token count under the run's scope; one disagreement refuses `truncation_backfill_mismatch` with the counts and
    writes nothing (a mask that does not describe the scored rows would exclude the wrong ones). With the mask
    written, `metrics.untruncated`, `metrics.truncation` and `metrics.not_scored` are computed from the STORED
    scores and labels (`untruncated_blocks`, the evaluator's own function); the all-rows `metrics` are untouched.
    """
    from ..models.probe_monitor import ProbeMonitor, ProbeMonitorDataset, ProbeMonitorEvaluation, ProbeMonitorRun
    from .probe_monitor_capture import _row_mask

    evaluation = db.query(ProbeMonitorEvaluation).filter(ProbeMonitorEvaluation.id == evaluation_id).first()
    if evaluation is None:
        raise TruncationBackfillRefused("evaluation_not_found", f"evaluation {evaluation_id} not found", status=404)
    if evaluation.truncated_path:
        return {"evaluation_id": evaluation_id, "probe_id": evaluation.probe_id, "status": "already_recorded",
                "truncated_path": evaluation.truncated_path}
    missing = [c for c in ("scores_path", "positions_path", "n_scored_path", "labels_path")
               if not getattr(evaluation, c)]
    if missing:
        raise TruncationBackfillRefused(
            "truncation_backfill_unavailable",
            f"evaluation {evaluation_id} records no {', '.join(missing)} (it predates miWorkbench saving per-row "
            f"arrays), so its rows cannot be matched to a re-render; evaluate the probe on this set again",
            extra={"missing": missing},
        )
    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == evaluation.probe_id).first()
    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first() if probe else None
    view = db.query(ProbeMonitorDataset).filter(ProbeMonitorDataset.id == evaluation.dataset_id).first()
    if probe is None or run is None or view is None:
        raise TruncationBackfillRefused(
            "truncation_backfill_unavailable",
            f"evaluation {evaluation_id}'s probe, run or view is gone, so it cannot be re-rendered",
        )
    context = context_from_row(run)
    if tokenizer is None:
        tokenizer = _load_backfill_tokenizer(run)
    sample = ((evaluation.metrics or {}).get("sample") or {}).get("rows")
    sample = int(sample) if sample else None
    examples, rendered, _summary, _labels = _prepare_examples(
        db, view, context, tokenizer, role=preparation_role(view),
        max_rows=sample, sample_seed=sample_seed_for(view.id, sample) if sample else None,
    )
    by_index = {int(example.index): row for example, row in zip(examples, rendered)}
    positions = np.load(evaluation.positions_path).reshape(-1)
    n_scored = np.load(evaluation.n_scored_path).reshape(-1)
    scores = np.load(evaluation.scores_path).reshape(-1)
    labels = np.load(evaluation.labels_path).reshape(-1)
    if not (len(positions) == len(n_scored) == len(scores) == len(labels)):
        raise TruncationBackfillRefused(
            "truncation_backfill_mismatch",
            f"evaluation {evaluation_id}'s stored arrays are not aligned",
            extra={"positions": len(positions), "n_scored": len(n_scored), "scores": len(scores),
                   "labels": len(labels)},
        )
    not_rerendered = [int(p) for p in positions.tolist() if int(p) not in by_index]
    disagree = sum(
        1 for p, k in zip(positions.tolist(), n_scored.tolist())
        if int(p) in by_index and sum(_row_mask(by_index[int(p)], context.scope)) != int(k)
    )
    if not_rerendered or disagree:
        raise TruncationBackfillRefused(
            "truncation_backfill_mismatch",
            f"evaluation {evaluation_id}: {len(not_rerendered)} of {len(positions)} stored rows did not re-render "
            f"and {disagree} re-rendered with a different scored-token count, so the re-render is not the "
            f"evaluation's and no mask is written; evaluate the probe on this set again",
            extra={"rows": int(len(positions)), "not_rerendered": len(not_rerendered),
                   "n_scored_disagree": int(disagree), "rerendered": len(by_index)},
        )
    mask = [1 if by_index[int(p)].truncated else 0 for p in positions.tolist()]
    path = _truncated_path_beside(evaluation.scores_path)
    np.save(path, np.asarray(mask, dtype=np.int8))
    metrics = dict(evaluation.metrics or {})
    try:
        metrics.update(untruncated_blocks(
            metrics, [float(v) for v in scores.tolist()], [int(v) for v in labels.tolist()],
            [int(v) for v in n_scored.tolist()], mask,
            name=view.name, out_of_distribution=(view.distribution == "out_of_distribution"),
            target_fpr=probe.target_fpr or context.target_fpr, role=view.role, threshold=probe.threshold,
            max_length=context.max_length,
        ))
        metrics["truncation"] = {**metrics["truncation"], "backfilled": {
            "at": datetime.now(timezone.utc).isoformat(), "rows_matched": int(len(positions)),
        }}
        evaluation.metrics = metrics
        evaluation.truncated_path = str(path)
        db.commit()
    except BaseException:
        db.rollback()
        path.unlink(missing_ok=True)
        raise
    rung = recompute_rung(db, probe.id)
    return {
        "evaluation_id": evaluation_id, "probe_id": probe.id, "status": "backfilled",
        "rows": int(len(positions)), "truncated": int(sum(mask)),
        "truncation": metrics["truncation"], "rung": rung,
    }


def evaluation_plan(db: Any, dataset_ids: Sequence[str],
                    sample_rows: Optional[int] = None) -> List[Tuple[str, str, int]]:
    """`[(view_id, name, estimated_rows)]` in `dataset_ids` order, for an evaluation's live progress.

    AN ESTIMATE, AND SAID TO BE ONE (`ViewRowsProgress` reports `rows_estimated` until each view is
    rendered): a view's usable rows are its stored `counts` (positives and negatives), capped by the
    sample. The exact count replaces it the moment the view's first batch is scored. A view that is gone
    plans 0 rows, as `_evaluate_probes_on_sets` skips it.
    """
    from ..models.probe_monitor import ProbeMonitorDataset

    ids = list(dataset_ids)
    views = {
        view.id: view
        for view in db.query(ProbeMonitorDataset).filter(ProbeMonitorDataset.id.in_(ids)).all()
    } if ids else {}
    plan: List[Tuple[str, str, int]] = []
    for dataset_id in ids:
        view = views.get(dataset_id)
        if view is None:
            plan.append((dataset_id, dataset_id, 0))
            continue
        counts = view.counts or {}
        usable = sum(int(counts.get(key) or 0) for key in ("positive", "negative"))
        if sample_rows:
            usable = min(usable, int(sample_rows)) if usable else int(sample_rows)
        plan.append((dataset_id, view.name, usable))
    return plan


def evaluate_probe(db: Any, probe_id: str, dataset_ids: Sequence[str],
                   sample_rows: Optional[int] = None, progress: Optional[Any] = None) -> Dict[str, Any]:
    """Evaluate an existing probe on additional sets, then recompute its rung.

    `progress` (a `live_progress.ViewRowsProgress`, from the task) is told the plan before the model
    loads, the card(s) the model was placed on (`placed`), and each view and batch through the same
    `segment` / `rows` / call protocol the training run's evaluating stage uses.
    """
    from ..models.probe_monitor import ProbeMonitor, ProbeMonitorRun

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    if probe is None:
        raise ValueError(f"probe {probe_id} not found")
    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
    if run is None:
        raise ValueError(f"probe {probe_id} has no run, so it cannot be reproduced")
    # An evaluation WRITES evidence the rung is computed from; at another precision it would be
    # another probe's evidence (review round 1, H1).
    require_matching_precision(db, run)
    # And under the render it was trained under: evidence in the served form for a probe fitted
    # without the generation prompt is another probe's evidence (2026-10-08).
    require_served_render(run, probe)
    context = context_from_row(run)
    if progress is not None:
        progress.plan(evaluation_plan(db, dataset_ids, sample_rows))
        progress.begin()
    loaded = _load_model_for_run(run)
    model, tokenizer, architecture = loaded
    placed = getattr(progress, "placed", None)
    if callable(placed):
        # The card(s) THIS evaluation was placed on, for its own task-queue row — never the run row,
        # which keeps the card the probe was trained on (`LoadedModel`).
        placed(*placed_cards(loaded))
    head, trained = load_probe(db, probe_id)
    # A group of one — the same path the run uses, so a re-evaluation and the original cannot
    # disagree about how a probe is scored.
    written = _evaluate_probes_on_sets(
        db, [(probe, head, trained, None, None)], context, model, tokenizer,
        architecture, dataset_ids, sample_rows=sample_rows, progress=progress,
    )
    if progress is not None:
        progress.finish()
    rung = recompute_rung(db, probe_id)
    return {"probe_id": probe_id, "evaluations": written, "rung": rung}


def rescored_window_table(
    probe_id: str,
    previous: Optional[Dict[str, Any]],
    rescored: Optional[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[str]]:
    """The window table after a GPU re-score, and the windows it DROPPED.

    ⚠ A WINDOW THE RE-SCORE COULD NOT PLACE IS DROPPED, NOT KEPT (review round 2 of the
    `last_user` work, M-B). The re-score runs every contract window over the probe's own
    calibration rows with the current code, so a window it cannot place — no row has tokens in
    it, too few negatives for the budget, or (for `last_user`) no resolvable span — has no bar the
    current code would produce. Keeping the old entry kept a bar cut over a span or a row set that
    no longer exists (a pre-fix `last_user` bar included the template preamble) and `propose` then
    moved it as though it were current, with no marker anywhere it is served. A dropped window
    falls back to the global bar, which a consumer marks as not calibrated for that window. The
    drop is returned so the history entry and the result can say so. Nothing re-scored returns
    `(None, …)`, which the arm refuses rather than writing.
    """
    if not rescored:
        return None, []
    dropped = sorted(window for window in (previous or {}) if window not in rescored)
    if dropped:
        logger.warning(
            "probe %s: windows %s could not be placed by the re-score and are dropped; they fall "
            "back to the global bar", probe_id, dropped,
        )
    return dict(rescored), dropped


def recut_probe_windows_on_gpu(
    db: Any, probe_id: str, *, target_fpr: float, reason: str = "",
    expect_decision_digest: Optional[str] = None,
    require_positions: bool = False,
) -> Dict[str, Any]:
    """Re-score this probe's per-window negatives, then move every bar to `target_fpr`.

    ⚠ THE ONLY PART OF A RECALIBRATION THAT NEEDS THE MODEL, AND ONLY FOR PROBES CALIBRATED
    BEFORE THEIR WINDOW ARRAYS WERE KEPT. A different WINDOW is a different set of tokens
    entering every row's aggregate, so there is nothing on disk to re-quantile — that is the
    distinction `_calibrate_windows`' own docstring draws, and until the arrays were persisted
    it also swallowed the case that needs no GPU at all.

    ⚠ "ONE PAYMENT PER PROBE" WAS HALF TRUE WHEN FIRST WRITTEN, AND THAT HALF WAS THE EXPENSIVE
    ONE. The arm persisted each window's negatives and NOT the per-row lengths, so on a probe
    that also has a length table — which both production probes do — it re-scored three windows,
    saved them, and was then refused by `propose` over the lengths it had not kept. Twenty
    minutes of GPU for a refusal. `_calibrate_windows` now keeps the lengths from the pass whose
    scope equals the run's, and that pass IS the base pass, so after this runs once the same
    probe re-cuts in microseconds forever — global, per-window and per-length alike.

    Refuses, naming which, rather than returning an empty result: `window_decisions = None`
    already means "never attempted", and a silent `None` here would overwrite a real table with
    that claim.
    """
    from ..models.probe_monitor import ProbeMonitor, ProbeMonitorRun
    from .probe_recalibration import RecalibrationRefused, apply, propose

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    if probe is None:
        raise RecalibrationRefused("probe_not_found", f"probe {probe_id} not found", status=404)
    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
    if run is None:
        raise RecalibrationRefused(
            "run_gone",
            f"probe {probe_id}'s run row is gone, so its capture cannot be reproduced and its "
            f"per-window bars cannot be re-scored; the global bar can still be re-cut from the "
            f"stored negatives",
        )
    context = context_from_row(run)
    calibration_id = getattr(run, "calibration_dataset_id", None) or probe.calibration_dataset_id
    if not calibration_id:
        raise RecalibrationRefused(
            "no_calibration_view",
            f"probe {probe_id} has no calibration view, so there are no per-window negatives to "
            f"score; a run without one never had per-window bars",
        )
    # ⚠ REFUSE BEFORE THE GPU, NOT AFTER IT. The window loop persists the per-row lengths only
    # from the pass whose scope equals the run's, because only that pass is the base pass. A run
    # scoped `assistant` or `user` is matched by NO contract window (`all`, `input`,
    # `last_assistant`), so its lengths would never be written and `propose` would refuse this
    # probe's length table — after twenty minutes of scoring. A precondition that is checked
    # after the cost has been paid is not a precondition.
    if probe.length_bands and not probe.calibration_lengths_path:
        from .probe_monitor_render import CONTRACT_WINDOW_SCOPES

        if context.scope not in set(CONTRACT_WINDOW_SCOPES.values()):
            raise RecalibrationRefused(
                "lengths_not_recoverable",
                f"probe {probe_id} has a per-length table whose lengths were never persisted, "
                f"and its run was scoped {context.scope!r} — which no contract window "
                f"({', '.join(sorted(set(CONTRACT_WINDOW_SCOPES.values())))}) reproduces, so "
                f"re-scoring the windows would not recover them. Its global and per-window bars "
                f"can still be re-cut; the per-length table needs a new run",
            )

    # Feature 040 S2 (D-1): a caller re-cutting IN ORDER TO GET calibration positions is refused before
    # the GPU when no pass of the arm can produce them — the positions come only from the pass whose
    # scope equals the run's, and `assistant`, `user` and `content` runs match no contract window.
    if require_positions and not getattr(probe, "calibration_positions_path", None):
        from .probe_monitor_render import CONTRACT_WINDOW_SCOPES

        if context.scope not in set(CONTRACT_WINDOW_SCOPES.values()):
            raise RecalibrationRefused(
                "positions_not_recoverable",
                f"probe {probe_id}'s run was scoped {context.scope!r}, which no contract window "
                f"({', '.join(sorted(set(CONTRACT_WINDOW_SCOPES.values())))}) reproduces, so re-scoring "
                f"its windows would not recover the calibration positions; they need a new run",
            )

    # Re-cut bars are cut from negatives scored NOW; at another precision they would describe a
    # different distribution from the head they serve, and every later zero-GPU re-cut would read
    # them (review round 1, H1).
    precision = probe_precision(db, run)
    if precision["refusal"] is not None:
        raise RecalibrationRefused("precision_mismatch", precision["refusal"])
    # The same for the render (2026-10-08): served-form negatives under an old-form head.
    render = probe_render(run, probe)
    if render["refusal"] is not None:
        raise RecalibrationRefused("render_mismatch", render["refusal"])
    # Feature 039: a probe cut before 039 has no stored decision; form it now (its own short
    # commit), BEFORE the table swap below, so `propose` states the digest of the decision in force.
    from .probe_decision import ensure_decision_snapshot

    ensure_decision_snapshot(db, probe)
    # ⚠ C3 BEFORE THE GPU, AND AGAIN UNDER THE LOCK IN `apply`. A caller that read another decision
    # is refused now rather than after twenty minutes of re-scoring.
    if expect_decision_digest is not None and probe.decision_digest != expect_decision_digest:
        from .next_calls import recalibrate_preview

        raise RecalibrationRefused(
            "decision_changed",
            f"probe {probe_id}'s decision is now {probe.decision_digest}, not "
            f"{expect_decision_digest}; nothing was re-scored. Preview again and commit against "
            f"the decision in force",
            extra={"expected": expect_decision_digest, "current": probe.decision_digest,
                   "next": [recalibrate_preview(
                       probe_id, target_fpr,
                       "The decision moved since you read it; a fresh preview shows the move "
                       "from the decision now in force.")]},
        )
    # ⚠ A TARGET THE STORED NEGATIVES CANNOT EXPRESS IS REFUSED BEFORE THE GPU (review round 3,
    # M2) — it was only discovered by `propose`, after the arrays had been re-scored.
    from .probe_recalibration import load_calibration_array, refuse_unaffordable_target

    stored = load_calibration_array(probe.calibration_scores_path, what="negatives")
    if stored is not None:
        refuse_unaffordable_target(target_fpr, len(stored))

    model, tokenizer, architecture = _load_model_for_run(run)
    head, trained = load_probe(db, probe_id)
    from .probe_monitor_render import CONTRACT_WINDOW_SCOPES

    # ⚠ THE ARRAYS ON DISK MUST AGREE WITH THE ROW, WHICHEVER WAY THIS ENDS (review round 3, M2).
    # The re-score overwrites this probe's calibration arrays under fixed names before `propose`
    # runs; a refusal then rolled the ROW back onto bars cut from the old arrays while their
    # paths held the new ones. The arrays are copied aside first and restored with the rollback.
    backup = _backup_calibration_arrays(context.artifact_dir, probe_id)

    # Every window off ONE forward — this arm used to run one per window.
    [scores] = _score_calibration_group(
        db,
        _prepare_calibration_rows(db, calibration_id, context, tokenizer),
        [(probe, head, trained)],
        list(dict.fromkeys(CONTRACT_WINDOW_SCOPES.values())),
        model, tokenizer, architecture,
    )
    decisions = _calibrate_windows(
        probe, context, probe.threshold_source or "calibration_set", scores
    )
    decisions, dropped = rescored_window_table(probe_id, probe.window_decisions, decisions)
    if not decisions:
        raise RecalibrationRefused(
            "windows_scored_nothing",
            f"re-scoring probe {probe_id}'s windows produced no thresholds; its existing table "
            f"is left in place rather than replaced with a claim that none was attempted",
        )
    # ⚠ NOTHING IS COMMITTED UNTIL THE MOVE IS KNOWN TO SUCCEED (review round 2, L-D). The table
    # used to be committed at the run's own target before `propose` ran at the new one, so a
    # window that could afford the old budget and not the new left half a re-cut on the row with
    # no revision. `apply` commits both together; a refusal rolls the table back.
    previous_table = probe.window_decisions
    probe.window_decisions = decisions
    evaluations = (
        db.query(_evaluation_model()).filter(_evaluation_model().probe_id == probe_id).all()
    )
    note = reason or "windows re-scored and bars re-cut"
    if dropped:
        note += f"; dropped windows the re-score could not place: {', '.join(dropped)}"
    # ⚠ THE ROLLBACK COVERS `apply` TOO (Feature 039 X1, TI6). It wrapped only `propose`, so a
    # refusal raised by `apply` — `decision_changed` under the row lock, a re-cut committed while
    # this job scored — left the swapped table in the session and the re-scored arrays on disk,
    # beside a row whose bars were cut from the old ones.
    # ⚠ THE ARM'S ARRAY BOOKKEEPING IS RE-APPLIED AFTER `apply` (Feature 040 S2; a pre-existing 039
    # defect found writing the positions). `apply` re-reads the row under its lock with
    # `populate_existing` — on purpose: it must compare against the STORED table, not this arm's swap —
    # and the session does not autoflush, so every attribute this arm set on the probe was silently
    # overwritten: 039's `calibration_lengths_path` (the "leaves the probe fully re-cuttable" fix) and
    # 040's `calibration_positions_path` / `calibration_n_negatives`. They describe files the arm has
    # just written, so they are kept whenever the arrays are (after `apply` returns, never on a refusal).
    bookkeeping = {
        name: getattr(probe, name, None)
        for name in ("calibration_lengths_path", "calibration_positions_path", "calibration_n_negatives",
                     "calibration_truncated_path")
    }
    try:
        proposal = propose(probe, evaluations, target_fpr=target_fpr, db=db)
        result = apply(
            db, probe, proposal, reason=note, seed_windows=previous_table,
            expect_decision_digest=expect_decision_digest,
            # Feature 040 S3 (review R1-6): IN `apply`'s single commit, never a second transaction.
            bookkeeping=bookkeeping,
        )
    except BaseException:
        probe.window_decisions = previous_table
        db.rollback()
        _restore_calibration_arrays(backup, context.artifact_dir, probe_id)
        raise
    _discard_backup(backup)
    return {**result, "dropped_windows": dropped}


def _backup_calibration_arrays(artifact_dir: Any, probe_id: str) -> Optional[Path]:
    """Copy this probe's calibration arrays aside; `None` when there are none."""
    import shutil
    import tempfile

    sources = sorted(Path(artifact_dir).glob(f"{probe_id}__calibration_*.npy"))
    if not sources:
        return None
    backup = Path(tempfile.mkdtemp(prefix=f"{probe_id}__recut_backup_", dir=str(artifact_dir)))
    for source in sources:
        shutil.copy2(source, backup / source.name)
    return backup


def _restore_calibration_arrays(backup: Optional[Path], artifact_dir: Any, probe_id: str) -> None:
    """Put the arrays back exactly as they were: restore the copies, remove files the re-score
    created that did not exist before."""
    import shutil

    kept = {p.name for p in backup.iterdir()} if backup is not None else set()
    for current in Path(artifact_dir).glob(f"{probe_id}__calibration_*.npy"):
        if current.name not in kept:
            current.unlink()
    if backup is not None:
        for saved in backup.iterdir():
            shutil.copy2(saved, Path(artifact_dir) / saved.name)
    _discard_backup(backup)


def _discard_backup(backup: Optional[Path]) -> None:
    import shutil

    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def _evaluation_model() -> Any:
    """`ProbeMonitorEvaluation`, imported lazily to match this module's import discipline."""
    from ..models.probe_monitor import ProbeMonitorEvaluation

    return ProbeMonitorEvaluation


class StoredHeadMismatch(ValueError):
    """The stored head file's tensors are not the ones its row's architecture declares."""


def read_stored_head(path: Any, architecture: str, params: Optional[Dict[str, Any]]
                     ) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """`(tensors, metadata)` of a stored head, through ONE `safe_open`, one tensor at a time (070 debt; FTASKS 6.4).

    For a non-linear head the file's tensor NAMES are checked against the manifest the row's architecture declares
    (`tensor_manifest`, with `d_model` read from the `mean` tensor's header shape) BEFORE any tensor is read: a file
    that is not the head the row describes is refused (`StoredHeadMismatch`) without loading a byte of it (a wide
    barrier head is hundreds of megabytes). `load_file` read every tensor first and opened the file twice; the file is
    now opened once and only the declared tensors are read, in manifest order."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as handle:
        metadata = handle.metadata() or {}
        names = list(handle.keys())
        if architecture != "linear":
            from ..ml.probe_architectures import tensor_manifest

            if "mean" not in names:
                raise StoredHeadMismatch(f"the stored {architecture} head at {Path(str(path)).name} has no `mean` "
                                         "tensor, so its width cannot be read")
            d_model = int(handle.get_slice("mean").get_shape()[0])
            expected = [spec.name for spec in tensor_manifest(architecture, params, d_model)]
            extra, missing = sorted(set(names) - set(expected)), sorted(set(expected) - set(names))
            if extra or missing:
                raise StoredHeadMismatch(
                    f"the stored head at {Path(str(path)).name} is not the {architecture} head its row declares "
                    f"(missing {missing[:5]}, unexpected {extra[:5]}); retrain the probe")
            names = expected
        tensors = {name: handle.get_tensor(name) for name in names}
    return tensors, metadata


def load_probe(db: Any, probe_id: str) -> Tuple[Any, Any]:
    """Rebuild a `ProbeHead` and a rule descriptor from the stored weights.

    One loader, so a training path and a serving path cannot disagree about what a
    probe is. 033 reads the same file to build an exported definition.
    """
    from ..models.probe_monitor import ProbeMonitor
    from ..ml.probe_architectures import head_from_tensors
    from .probe_monitor_trainer import TrainedRule

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    if probe is None:
        raise ValueError(f"probe {probe_id} not found")
    if not probe.weights_path:
        raise ValueError(
            f"probe {probe_id} has no weights on disk; its run did not finish training"
        )
    path = settings.resolve_data_path(probe.weights_path)
    # ENH-019 069 (FR-069.7): every head through the one constructor. A pre-069 row reads `linear` (server default).
    architecture = getattr(probe, "architecture", None) or "linear"
    params = dict(probe.architecture_params or {}) if architecture != "linear" else None
    # The bias travels in the file's metadata, so a head is never assembled from two sources that can disagree.
    tensors, metadata = read_stored_head(path, architecture, params)
    if architecture != "linear":
        from .probe_monitor_trainer import TrainedHead

        head = head_from_tensors(architecture, params, tensors, probe.layer)
        trained = TrainedHead(
            rule=probe.rule, architecture=architecture, params=params, tensors=dict(tensors),
            mean=tensors.get("mean"), std=tensors.get("std"), rule_params=dict(probe.rule_params or {}),
            val_auroc=(probe.val_metrics or {}).get("val_auroc"), epochs_run=0, best_epoch=0,
        )
        return head, trained
    bias = float(metadata.get("bias", "0.0"))
    head = head_from_tensors("linear", None, tensors, probe.layer, bias=bias)
    trained = TrainedRule(
        rule=probe.rule,
        weight=tensors["weight"],
        bias=bias,
        mean=tensors.get("mean"),
        std=tensors.get("std"),
        attention_query=tensors.get("attention_query"),
        rule_params=dict(probe.rule_params or {}),
        val_auroc=(probe.val_metrics or {}).get("val_auroc"),
        epochs_run=0,
        best_epoch=0,
    )
    return head, trained


def _display_tokens(tokenizer: Any, tokens: Sequence[str], mask: Sequence[bool]) -> List[Dict[str, Any]]:
    """Each token as the vocabulary spells it AND as a reader should see it.

    ⚠ `convert_ids_to_tokens` RETURNS THE VOCABULARY STRING, NOT TEXT. On a byte-level BPE
    tokenizer that means a space is `Ġ` and a newline is `Ċ`, so a scored trace rendered straight
    from it reads

        <|im_start|>ĠuserĊRetĠireĠonline

    which is not what the model was given — it is how the vocabulary encodes what the model was
    given. This estate has paid for that distinction before: `filter_stop_words` was inert for
    months because it stripped SentencePiece's `▁` and never byte-level `Ġ`.

    ⚠ THE DECODE IS THE TOKENIZER'S JOB, NOT THE FRONTEND'S. A table in the UI would have to know
    which family this model uses — byte-level BPE (`Ġ`) or SentencePiece (`▁`) — and this estate
    runs both. The tokenizer already knows, and it is right here.

    ⚠ AND SPECIAL TOKENS KEEP THEIR LITERAL SPELLING, deliberately. `<|im_start|>` decodes to
    nothing useful, and a probe that fires on chat-template scaffolding rather than on content is
    a FINDING — hiding those tokens would hide it. They are marked `special` so the UI can render
    them as scaffolding rather than as text.

    ⚠ `all_special_tokens` IS NOT THE LIST, AND MEASURING SAID SO. On this estate's LFM2.5-1.2B it
    holds three entries — `<|startoftext|>`, `<|im_end|>`, `<|pad|>` — and **omits `<|im_start|>`**,
    which is as much chat scaffolding as the one beside it. `get_added_vocab()` has 509 entries and
    contains both; on Llama-3.1-8B it has 256 against `all_special_tokens`' two. The union is used
    because neither list is guaranteed a superset of the other, and a template token rendered as
    ordinary text is the failure this flag exists to prevent.
    """
    specials = set(getattr(tokenizer, "all_special_tokens", None) or [])
    try:
        specials |= set(tokenizer.get_added_vocab() or {})
    except Exception:  # noqa: BLE001 - a tokenizer without added vocab keeps the smaller list
        pass
    out: List[Dict[str, Any]] = []
    for token, keep in zip(tokens, mask):
        special = token in specials
        if special:
            text = token
        else:
            try:
                text = tokenizer.convert_tokens_to_string([token])
            except Exception:  # noqa: BLE001 - an undecodable token shows its raw spelling
                text = token
        out.append(
            {"token": token, "text": text, "special": special, "scored": bool(keep)}
        )
    return out


def score_verdict(
    global_threshold: Optional[float],
    length_bands: Optional[Sequence[Dict[str, Any]]],
    aggregate: float,
    n_scored: int,
) -> Dict[str, Any]:
    """The verdict fields for one scored input: which bar applied, and whether it fires.

    Pure, so the decision can be tested without a model and the call asserted by walking the AST
    — this repo's recorded remedy after a guard left inline was defeated by `if False:`.

    `n_scored` keys the band because it is the quantity the bands were CUT on: the calibration
    stage records each row's scored-token count and `length_band_decisions` places boundaries on
    exactly that. Keying on the raw sequence length would put chat-template tokens into the count
    and shift an input across a boundary for reasons unrelated to its content.
    """
    from .probe_monitor_metrics import deployed_decision

    # ⚠ THE ONE DECISION FUNCTION (Feature 040 S2): the offline score is judged by `deployed_decision`
    # with no window — the probe's own scope — exactly as the breakdown and the success report judge every
    # stored row, so the three can never disagree about which bar applied.
    decision = deployed_decision(global_threshold, None, length_bands, "own", None, n_scored)
    band = decision.band
    threshold = decision.threshold
    return {
        "threshold": threshold,
        # The headline bar beside the applied one, so a reader can see a band moved it.
        "global_threshold": global_threshold,
        # WHICH band applied, or None when the probe has no table. `threshold_source` is
        # "global" for a band too thin to cut, which inherits the global bar.
        "threshold_band": (
            None if band is None else {
                "min_tokens": band.get("min_tokens"),
                "max_tokens": band.get("max_tokens"),
                "threshold_source": band.get("threshold_source"),
            }
        ),
        # Above the threshold, or None when no threshold was placed. NOT False — a probe with
        # no calibration has not said "no", it has said nothing.
        "fires": None if threshold is None else aggregate >= threshold,
        # Which rule chose the bar (window_band, window_bar, probe_band, global, none).
        "threshold_rule": decision.rule,
    }


def score_one(
    db: Any,
    probe_id: str,
    *,
    text: Optional[str] = None,
    messages: Optional[Sequence[Dict[str, str]]] = None,
    loaded: Optional[Tuple[Any, Any, str]] = None,
) -> Dict[str, Any]:
    """Score one input and return the per-token trace (FR-12).

    `loaded` (Feature 041 T18): a `(model, tokenizer, architecture)` already loaded for this probe's model —
    family scoring loads ONCE per input and scores every member through here. No other caller passes it."""
    from ..models.probe_monitor import ProbeMonitor, ProbeMonitorRun
    from .probe_monitor_capture import forward_scores
    from .probe_monitor_render import render_messages

    probe = db.query(ProbeMonitor).filter(ProbeMonitor.id == probe_id).first()
    if probe is None:
        raise ValueError(f"probe {probe_id} not found")
    run = db.query(ProbeMonitorRun).filter(ProbeMonitorRun.id == probe.run_id).first()
    if run is None:
        raise ValueError(f"probe {probe_id} has no run")
    # NOT refused: an offline score writes nothing, and "try it on your own text" stays useful
    # for an older probe. But the result SAYS which precision it was scored at beside the one the
    # probe was fitted at, because the two differ for every probe trained before 2026-10-03.
    precision = probe_precision(db, run)
    # Likewise not refused for the render: the input IS rendered as miServer serves it, which is
    # what "try it on your own text" should show — and the result says when the probe was
    # trained under another form, because its threshold then means something else here.
    context = context_from_row(run)
    model, tokenizer, architecture = loaded if loaded is not None else _load_model_for_run(run)
    # After the load, with ITS tokenizer: a BOS-unrecorded form is checked against the tokenizer
    # this score used, and `served` is that tokenizer's record (`probe_render`).
    render = probe_render(run, probe, tokenizer=tokenizer)
    head, trained = load_probe(db, probe_id)

    conversation = (
        list(messages) if messages is not None else [{"role": "user", "content": text or ""}]
    )
    rendered = render_messages(
        tokenizer, conversation, max_length=context.max_length,
        skip_template_prefix=context.skip_template_prefix,
    )
    # The same basis rule as evaluation: an SAE probe scores through its dictionary.
    encoder = None
    if getattr(probe, "variant", "dense") == "sae" and probe.sae_id and probe.sae_feature_indices:
        encoder = sae_encoder_for(
            db, probe.sae_id, probe.sae_feature_indices, device=_probe_device(model)
        )
    scored = forward_scores(
        model, [rendered], head, encoder=encoder,
        rule=trained.rule, rule_params=trained.rule_params,
        scope=context.scope, architecture=architecture, pad_id=_pad_id(tokenizer),
    )[0]
    mask = rendered.scored_mask(
        context.scope if rendered.role_mask_reliable else "all"
    )
    tokens = tokenizer.convert_ids_to_tokens(rendered.input_ids)

    # ⚠ THE BAR THIS LENGTH IS ACTUALLY JUDGED AGAINST, NOT THE PROBE'S HEADLINE NUMBER.
    #
    # This returned `probe.threshold` — the single global bar — for every input. But the
    # contract miWorkbench publishes opens "ONE CONSTANT THRESHOLD IS MISCALIBRATED AT EVERY LENGTH
    # BUT THE ONE IT WAS CUT AT", and miServer's runtime applies the band for the request's length.
    # So this panel and the live monitor disagreed about which bar applied, in BOTH directions:
    # on `pm_f463a8a235ae` band 0-203 is 12.806 and band 204-339 is 26.602 against a global
    # 17.980, so the panel was too strict on short inputs and too lenient on medium ones. Found
    # 2026-10-03 from a pasted screenshot that showed "threshold 17.9802" for a ~50-token input.
    #
    # `n_scored` is the quantity the bands were CUT on (the calibration stage keys them on each
    # row's scored-token count), so it is the right key here too.
    return {
        "probe_id": probe_id,
        "aggregate": scored.aggregate,
        **score_verdict(probe.threshold, probe.length_bands, scored.aggregate, scored.n_scored),
        "tokens": _display_tokens(tokenizer, tokens, mask),
        "token_scores": scored.token_scores,
        "n_scored": scored.n_scored,
        "role_mask_reliable": rendered.role_mask_reliable,
        "truncated": rendered.truncated,
        # G38: the template-prefix positions this probe leaves out of its window (0 when it does
        # not skip), so the unscored head of the trace has a stated reason.
        "template_prefix_tokens": (
            rendered.template_prefix_tokens if rendered.skip_template_prefix else 0
        ),
        # The probe's precision beside the one this score used. `fitted_at` None = not recorded
        # (every probe trained before 2026-10-03, which was float16).
        "precision": {
            "fitted_at": precision["recorded"],
            "scored_at": (load_dtype_record(model) or {}).get("model_dtype") or precision["loads_at"],
            "note": precision["refusal"],
        },
        # The render the probe was trained under beside the one this score used (always the
        # served form). `trained_with` None = not recorded = without the generation prompt.
        "render": {
            "trained_with": render["recorded"],
            "scored_with": render["served"],
            "note": render["refusal"] or render["bos_note"],
        },
    }
