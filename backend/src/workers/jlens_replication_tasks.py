"""
A replication run as a background task (050 FR-050.24, FR-050.25; FTDD 6.5; FTASKS 5.4).

WHAT IT MEASURES. For each evaluation set the run names (the reference's six, `jlens_replication.EVALUATION_SETS`),
the normalised pass@k area for intermediate-concept recovery, through the logit lens and through the J-lens, with the
formulas `services/jlens_replication_run.py` writes down from the reference (`anthropics/jacobian-lens` at the commit
the report records). The tuned lens is `not_available` (Q8).

WHAT IT DOES NOT MEASURE, AND SAYS SO. The reference computes neither ablation KL nor coordinate-swap success over
the six evaluation sets (050 controls file §P0 0.3: its swap is a separate experiment with its own prompts). A report
from this task records both as null, "not measured", never zero, and its `notes` say why (debt D-050-5).

A REPORT IS WRITTEN WHETHER THE FIGURES ARE GOOD OR NOT, AND WHETHER EVERY SET RAN (BR-001). A set that fails (its rows
cannot be read, its items are malformed) is recorded `failed` with the reason and stays in `missing`; the run goes on
with the next set. The report is written in a `finally` once the lens and at least one set were attempted, so a run
that dies part-way still leaves what it measured.

ON THE CARD THE CALLER CHOSE (or the one with most free memory), released at the end, as the band report does.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..core.cancellation import refuses_terminal_row
from ..core.celery_app import celery_app
from ..services.gpu_placement import AUTO
from . import jlens_progress
from .gpu_job import gpu_job
from .task_heartbeat import beat

logger = logging.getLogger(__name__)

#: The lens names a report uses, by the transport's wire `lens_type`.
LENS_NAMES = {"LOGIT_LENS": "logit", "JACOBIAN_LENS": "jlens"}

#: Sets read out at the LAST NEWLINE token (the end of the couplet's first line); every other set reads out at the final
#: prompt token, which for multihop, multilingual and order-ops is "the token immediately preceding `target`", because
#: their prompts end where the target would begin (reference `data/evaluations/README.md`).
NEWLINE_READOUT_SETS = frozenset({"poetry"})

_NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
                 "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = {2: "twenty", 3: "thirty", 4: "forty", 5: "fifty", 6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety"}

#: order-ops' operation keys, each with its symbol and word forms. The reference names the expansion ("numbers -> digit
#: and word forms; operations -> symbol and word forms") but ships no table; this one is miWorkbench's reading,
#: recorded with the report's notes.
OPERATION_SYNONYMS: Dict[str, tuple] = {
    "addition": ("addition", "+", "plus", "add", "sum"),
    "subtraction": ("subtraction", "-", "minus", "subtract", "difference"),
    "multiplication": ("multiplication", "*", "×", "times", "multiply", "product"),
    "division": ("division", "/", "÷", "divided", "divide", "quotient"),
    "mod": ("mod", "%", "modulo", "remainder"),
    "squared": ("squared", "²", "square", "^"),
}

NOTES = ("ablation_kl and swap_success_rate are not measured: the reference implementation computes neither over its "
         "six evaluation sets (its coordinate swap is a separate experiment). Normalised pass@k AUC is miWorkbench's "
         "reading (the reference defines pass@k only): the area under pass@k against ln k for k = 1..k_max, divided "
         "by ln k_max. An intermediate with no single-token form under this tokenizer counts as not recovered.")


def _number_word(n: int) -> Optional[str]:
    if 0 <= n < 20:
        return _NUMBER_WORDS[n]
    if 20 <= n < 100:
        tens, ones = divmod(n, 10)
        return _TENS[tens] if ones == 0 else f"{_TENS[tens]}-{_NUMBER_WORDS[ones]}"
    return None


def synonyms(set_name: str, intermediate: str) -> tuple:
    """The forms one intermediate is read under: itself, and for order-ops its number or operation synonyms."""
    if set_name != "order_ops":
        return (intermediate,)
    key = intermediate.strip()
    if key in OPERATION_SYNONYMS:
        return OPERATION_SYNONYMS[key]
    if re.fullmatch(r"-?\d+", key):
        word = _number_word(int(key))
        return (key,) if word is None else (key, word)
    return (key,)


def single_token_ids(tokenizer: Any, forms: Sequence[str]) -> List[int]:
    """Each form's token id where the form is ONE token, bare or after a space (a word mid-sentence is usually the
    spaced form). Forms the tokenizer splits are left out (the reference's "single-token synonyms")."""
    out: List[int] = []
    for form in forms:
        for text in (form, " " + form):
            ids = tokenizer.encode(text, add_special_tokens=False)
            if len(ids) == 1 and int(ids[0]) not in out:
                out.append(int(ids[0]))
    return out


def readout_position(set_name: str, tokenizer: Any, ids: Sequence[int]) -> int:
    """The one position a set is read at (reference README, per set)."""
    if not ids:
        raise ValueError("the prompt tokenized to nothing")
    if set_name in NEWLINE_READOUT_SETS:
        for position in range(len(ids) - 1, -1, -1):
            if "\n" in tokenizer.decode([int(ids[position])]):
                return position
        raise ValueError("a poetry item needs a newline token (the end of the couplet's first line); none was found")
    return len(ids) - 1


def measure_set(readout: Any, transports: Sequence[Any], layers: Sequence[int], set_name: str,
                items: Sequence[Dict[str, Any]],
                cancel_check: Optional[Callable[[str], None]] = None) -> Dict[str, List[List[int]]]:
    """Each lens's item ranks for one set: `out[lens][i]` holds item i's intermediates' ranks, each the min over the
    layers that lens covers and over the intermediate's single-token forms. An intermediate with no single-token form
    counts as not recovered (rank past the vocabulary), never dropped: dropping it would shrink the denominator.

    `cancel_check(detail)` runs BEFORE EACH ITEM and raises `OperatorCancelled` once the operator cancels: one item is
    the finest unit the run can abandon cleanly, so cancel_jlens_task stops it within one forward pass."""
    import torch

    tokenizer = readout.tokenizer
    miss = int(readout.n_vocab) + 1
    out: Dict[str, List[List[int]]] = {LENS_NAMES.get(t.lens_type, t.lens_type): [] for t in transports}
    for index, item in enumerate(items):
        if cancel_check is not None:
            cancel_check(f"cancelled in set {set_name} at item {index + 1} of {len(items)}")
        prompt, intermediates = item.get("prompt"), item.get("intermediates")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError(f"item {index} has no text prompt")
        if not isinstance(intermediates, list) or not intermediates:
            raise ValueError(f"item {index} has no intermediates")
        ids = tokenizer(prompt, return_tensors="pt")["input_ids"][0]
        position = readout_position(set_name, tokenizer, [int(i) for i in ids])
        forms = [single_token_ids(tokenizer, synonyms(set_name, str(x))) for x in intermediates]
        flat = sorted({t for f in forms for t in f})
        ranks = readout.token_ranks(torch.as_tensor(ids).unsqueeze(0), position, transports, layers, flat)
        for transport in transports:
            name = LENS_NAMES.get(transport.lens_type, transport.lens_type)
            by_layer = ranks.get(transport.lens_type, {})
            item_ranks: List[int] = []
            for token_ids in forms:
                best = miss
                for layer_ranks in by_layer.values():
                    for t in token_ids:
                        best = min(best, layer_ranks[flat.index(t)])
                item_ranks.append(best)
            out[name].append(item_ranks)
    return out


def load_set_items(dataset_id: str) -> List[Dict[str, Any]]:
    """The rows of a pinned evaluation set: a miWorkbench dataset on disk with `prompt` and `intermediates`."""
    from uuid import UUID

    from datasets import load_from_disk

    from ..core.database import get_sync_db
    from ..models.dataset import Dataset

    with get_sync_db() as db:
        row = db.get(Dataset, UUID(str(dataset_id)))
        if row is None or not row.raw_path:
            raise ValueError(f"dataset {dataset_id} has no readable rows")
        raw_path = row.raw_path
    ds = load_from_disk(raw_path)
    if hasattr(ds, "keys"):
        ds = ds[list(ds.keys())[0]]
    missing = {"prompt", "intermediates"} - set(ds.column_names)
    if missing:
        raise ValueError(f"dataset {dataset_id} lacks the column(s) {sorted(missing)} an evaluation set needs")
    return [dict(r) for r in ds]


def set_items(record: Any) -> List[Dict[str, Any]]:
    """A pinned set's rows: the vendored copy (ENH-016 B3, digest-checked against its manifest) or a dataset."""
    if getattr(record, "source", None) == "vendored":
        from ..services import jlens_eval_sets

        return jlens_eval_sets.load_items(record.name)
    return load_set_items(record.dataset_id)


def _raising_cancel_check(task_id: Optional[str]) -> Optional[Callable[[str], None]]:
    """The per-item cancel check of a replication or pass@k run: raises `OperatorCancelled` (a BaseException, so no
    per-set `except Exception` records it as a failed set) once cancel_jlens_task has marked the row. The task's
    `owns_its_failure` turns it into the canonical cancelled result and leaves the row as the operator set it."""
    if task_id is None:
        return None
    checker = jlens_progress.cancel_checker(task_id)
    return checker.raise_if_cancelled


def _gpu_record(placement: Any) -> Optional[Dict[str, Any]]:
    cards = list(getattr(placement, "all_cards", ()) or ())
    if not cards:
        return None
    return {"uuid": cards[0].uuid, "name": cards[0].name,
            "cards": [{"uuid": c.uuid, "name": c.name} for c in cards]}


@celery_app.task(
    name="src.workers.jlens_replication_tasks.run_replication",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_replication")
@jlens_progress.owns_its_failure
def run_replication_task(
    self,
    slug: str,
    model_id: str,
    sets: List[Dict[str, Any]],
    reference_commit: str,
    k_max: int = 100,
    gpu_request: str = AUTO,
    overlap_check_id: Optional[str] = None,
    overlap_acknowledgement: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Measure the lens of `slug` on each pinned set and write one stored report (FR-050.24).

    `sets` are the route's pinned `EvalSetRecord`s (`jlens_replication.pin_sets`): name, source, dataset id and
    commit. `max_retries=0` as the band report: every failure repeats on a retry and it holds a model on a card.
    """
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout

    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            placement = jlens_progress.place_on_card(self.request.id, gpu_request,
                                                     required_mb=estimate_weights_mb(record), allow_shard=True)
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
        result = replicate(self, loaded=loaded, slug=slug, sets=sets, reference_commit=reference_commit,
                           k_max=k_max, gpu=_gpu_record(placement), overlap_check_id=overlap_check_id,
                           overlap_acknowledgement=overlap_acknowledgement)
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)

    # NEVER OVER A TERMINAL ROW: a cancel that lands after the last item stays a cancel.
    jlens_progress.finish_row(self.request.id)
    return result


def recheck_overlap(directory: Any, *, slug: str, lens_sha256: str, sets: List[Dict[str, Any]],
                    overlap_acknowledgement: Optional[Dict[str, Any]], queued_check_id: Optional[str]) -> Optional[str]:
    """052 FR-052.9: the overlap check AGAIN at run time (a set or the lens can change between queue and run), with
    the acknowledgement the route recorded; a block refuses the run before anything is measured. Returns the id of
    the report written now (the queued one when no sets were given)."""
    from ..services import jlens_overlap_run

    if not sets:
        return queued_check_id
    # FR-052.10: miDataworks' block recorded here as the route records it (same reader, same version ids; None when
    # the lens was not fitted from a version, miDataworks is absent, or it cannot answer - logged, never a refusal).
    import asyncio

    block = asyncio.run(jlens_overlap_run.midataworks_report_for(directory, sets))
    report = jlens_overlap_run.run(slug=slug, directory=directory, lens_sha256=lens_sha256, records=sets,
                                   acknowledge=overlap_acknowledgement, midataworks_report=block)
    return report["id"]


def replicate(task: Any, *, loaded: Any, slug: str, sets: List[Dict[str, Any]], reference_commit: str, k_max: int,
              gpu: Optional[Dict[str, Any]] = None, overlap_check_id: Optional[str] = None,
              overlap_acknowledgement: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The measurement and the report, split out so the task can guarantee the card's release."""
    from ..api.v1.endpoints.jlens import _jacobian_transport, _service
    from ..services import jlens_replication as rep
    from ..services.jlens_identity import file_digest
    from ..services.jlens_readout_service import IdentityTransport, ReadoutService
    from ..services.jlens_replication_run import pass_at_k_auc

    from ..services.jlens_artifact_service import lens_key_for

    # ENH-016 B5: `slug` is a LENS ID of this model (its default or a variant); another model's id is refused below.
    try:
        ref = _service().find(lens_key_for(loaded.name, slug))
    except ValueError:
        ref = None
    if ref is None or ref.slug != slug:
        raise ValueError(f"No J-lens artifact {slug!r} for {loaded.name}: the report is stored beside the lens it "
                         "measured")
    lens_sha256 = file_digest(ref.lens_path)
    overlap_check_id = recheck_overlap(ref.directory, slug=slug, lens_sha256=lens_sha256, sets=sets,
                                       overlap_acknowledgement=overlap_acknowledgement,
                                       queued_check_id=overlap_check_id)
    transport = _jacobian_transport(loaded, slug, use="replication")
    identity = getattr(loaded, "identity", None)
    identity_dict = identity.model_dump(mode="json") if hasattr(identity, "model_dump") else identity
    readout = ReadoutService(model=loaded.model, tokenizer=loaded.tokenizer, structure=loaded.structure,
                             unembedding=loaded.unembedding, model_name=loaded.name)
    transports = [IdentityTransport(), transport]
    layers = list(range(int(loaded.structure.num_layers)))

    records = [rep.EvalSetRecord(**{k: s.get(k) for k in ("name", "source", "commit", "dataset_id", "version_id",
                                                             "sha256", "rows")}) for s in sets]
    if not records:
        raise ValueError("A replication run names no evaluation set: there is nothing to measure or report")
    figures: Dict[str, Dict[str, Optional[float]]] = {"logit": {}, "jlens": {}}
    attempted = False
    report: Any = None
    report_id: Optional[str] = None
    task_id = getattr(getattr(task, "request", None), "id", None)
    cancel_check = _raising_cancel_check(task_id)
    try:
        for done, record in enumerate(records):
            attempted = True
            task.update_state(state="PROGRESS", meta=beat({"stage": "measuring", "set": record.name,
                                                           "set_index": done + 1, "of": len(records)}))
            jlens_progress.update_row(task_id, status="running", progress=100.0 * done / max(len(records), 1))
            try:
                items = set_items(record)
                ranks = measure_set(readout, transports, layers, record.name, items, cancel_check=cancel_check)
                for lens, item_ranks in ranks.items():
                    figures.setdefault(lens, {})[record.name] = pass_at_k_auc(item_ranks, k_max)
                record.rows = len(items)
            except Exception as exc:  # noqa: BLE001 - a failed set is RECORDED with its reason (FR-050.25)
                record.status, record.reason = "failed", f"{type(exc).__name__}: {exc}"
                logger.warning("Replication set %s of %s failed: %s", record.name, slug, record.reason)
    finally:
        if attempted:
            # A STOPPED RUN (an operator's cancel, a lost lease) still writes its partial report, but a set it never
            # finished must not read `measured` (the record's default): mark it, with why (053 review).
            for record in records:
                if record.status == "measured" and record.name not in figures.get("jlens", {}):
                    record.status, record.reason = "failed", "not measured: the run stopped before this set finished"
            report = rep.ReplicationReport(
                model_id=loaded.name, reference_commit=reference_commit,
                results=[rep.LensResult(lens=lens, pass_at_k_auc=dict(figures.get(lens, {})))
                         for lens in ("logit", "jlens")],
                notes=NOTES)
            path, report_id = rep.save_report(ref.directory, report, slug=slug, lens_sha256=lens_sha256,
                                              identity=identity_dict, sets=records, task_id=task_id, gpu=gpu,
                                              overlap_check_id=overlap_check_id)
            logger.info("Wrote replication report %s for %s to %s", report_id, slug, path)
    return {"slug": slug, "report_id": report_id, "complete": report.is_complete, "missing": report.missing,
            "sets": [r.to_dict() for r in records], "identity_check": getattr(transport, "identity_check", None),
            "identity_warning": getattr(transport, "identity_warning", None), "overlap_check_id": overlap_check_id}


# ── ENH-016 B3: pass@k over the vendored six, for the logit lens and the J-lens ─────────────────────────────────────


@celery_app.task(
    name="src.workers.jlens_replication_tasks.run_pass_at_k",
    bind=True,
    max_retries=0,
)
@refuses_terminal_row("jlens_task", None)
@gpu_job("jlens_pass_at_k")
@jlens_progress.owns_its_failure
def run_pass_at_k_task(
    self,
    slug: str,
    model_id: str,
    sets: Optional[List[str]] = None,
    gpu_request: str = AUTO,
) -> Dict[str, Any]:
    """pass@1/5/10 and the AUC per vendored set, for JACOBIAN_LENS and the LOGIT_LENS baseline, stored beside the lens
    (`pass-at-k.json`) with the multihop gate verdict. Written whether the figures are good or not."""
    from ..core.database import get_sync_db
    from ..models.model import Model
    from ..services.jlens_model_registry import ModelNotAvailable, estimate_weights_mb, load_for_readout

    placement = None
    loaded = None
    try:
        with get_sync_db() as db:
            record = db.query(Model).filter(Model.id == model_id).first()
            if record is None:
                raise ValueError(f"No model with id {model_id!r}")
            self.update_state(state="PROGRESS", meta=beat({"stage": "loading_model"}))
            placement = jlens_progress.place_on_card(self.request.id, gpu_request,
                                                     required_mb=estimate_weights_mb(record), allow_shard=True)
            try:
                loaded = load_for_readout(record, placement=placement)
            except ModelNotAvailable as exc:
                raise ValueError(str(exc)) from exc
        result = pass_at_k_run(self, loaded=loaded, slug=slug, sets=sets, gpu=_gpu_record(placement))
    finally:
        loaded = None  # noqa: F841 - the assignment IS the release
        jlens_progress.release_card(placement)

    # NEVER OVER A TERMINAL ROW: a cancel that lands after the last item stays a cancel.
    jlens_progress.finish_row(self.request.id)
    return result


def pass_at_k_run(task: Any, *, loaded: Any, slug: str, sets: Optional[List[str]] = None,
                  gpu: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The measurement and the stored report, split out so the task can guarantee the card's release."""
    from ..api.v1.endpoints.jlens import _jacobian_transport, _service
    from ..services import jlens_pass_at_k as pk
    from ..services.jlens_identity import file_digest
    from ..services.jlens_readout_service import IdentityTransport, ReadoutService

    from ..services.jlens_artifact_service import lens_key_for

    # ENH-016 B5: `slug` is a LENS ID of this model (its default or a variant); another model's id is refused below.
    try:
        ref = _service().find(lens_key_for(loaded.name, slug))
    except ValueError:
        ref = None
    if ref is None or ref.slug != slug:
        raise ValueError(f"No J-lens artifact {slug!r} for {loaded.name}: the report is stored beside the lens it "
                         "measured")
    transport = _jacobian_transport(loaded, slug, use="replication")
    readout = ReadoutService(model=loaded.model, tokenizer=loaded.tokenizer, structure=loaded.structure,
                             unembedding=loaded.unembedding, model_name=loaded.name)
    layers = list(range(int(loaded.structure.num_layers)))
    fitted = transport.covers(layers)
    task_id = getattr(getattr(task, "request", None), "id", None)

    def on_set(index: int, total: int, name: str) -> None:
        task.update_state(state="PROGRESS", meta=beat({"stage": "measuring", "set": name, "set_index": index + 1,
                                                       "of": total}))
        jlens_progress.update_row(task_id, status="running", progress=100.0 * index / max(total, 1))

    # BOTH LENSES OVER THE LENS'S FITTED LAYERS, as the gate reads them: a logit lens read over layers the J-lens was
    # never fitted at would compare two different layer sets.
    results = pk.evaluate(readout, [IdentityTransport(), transport], fitted, sets=sets, on_set=on_set,
                          cancel_check=_raising_cancel_check(task_id))
    body = pk.report_body(slug=slug, lens_sha256=file_digest(ref.lens_path), layers=fitted, sets=results,
                          task_id=task_id, gpu=gpu)
    path = pk.save_report(ref.directory, body)
    logger.info("Wrote pass@k report for %s to %s", slug, path)
    if body.get("gate") is not None:
        # 057 FTDD section 3: the gate verdict comes from the paired interval (FR-057.27).
        from ..services import math_fix_stamps

        math_fix_stamps.stamp_artifact_sync("jlens_gate", slug, ["057.jlens_gate"])
    return {"slug": slug, "gate": body.get("gate"), "sets": {k: v.get("status") for k, v in results.items()}}
