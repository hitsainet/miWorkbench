"""The GPU-start preflight: the deterministic preconditions a GPU job's worker checks at start, read BEFORE an
approval is filed (operator directive 2026-12-21, "fix the gap comprehensively").

Why. On 2026-12-21 `manage_feature_extraction start` filed a GPU approval, the operator approved it, and the job
failed 18 s later: "No ready tokenization found for dataset … with model …". The precondition was knowable before the
operator was asked, and the approval was spent on a run that could never start.

What. One registry, `PREFLIGHTS`, keyed by the approval ACTION (`require_consumed_approval(action)`; the MCP-layer
`tool_name`). Each entry reads a call's flat arguments (path parameters, query and JSON body; the same keys as the
approval's canonical payload) and answers a `PreflightResult`: refusals (named codes, each with `next`) and warnings.

Where it runs (every caller, one function):
* `core.approval_gate.require_consumed_approval`: at the TOP of the gate, before an approval is filed and before one
  is consumed. A refused re-call leaves its approval APPROVED and unspent (it names that, and how to retry);
* `POST /mcp/approvals`: before the MCP-layer gates (probe GPU starts, steering) file a request;
* `POST /gpu-starts/preflight`: the UI's and the MCP tools' read of the same answer before submitting.

Memory is the one precondition that legitimately varies: a job that cannot fit the TOTAL memory of any card it may use
is refused (`gpu_memory_exceeds_card`); a job that fits a card but not its free memory NOW is a warning
(`gpu_memory_short_now`), because what holds the card may finish before the operator approves.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Iterable, Optional

from sqlalchemy import select

logger = logging.getLogger(__name__)

#: The refusal codes this module sends (all 409, family "gpu starts"; registered in `core.error_codes`).
TOKENIZATION_MISSING = "tokenization_missing"
TOKENIZATION_NOT_READY = "tokenization_not_ready"
MODEL_NOT_READY = "model_not_ready"
DATASET_NOT_READY = "dataset_not_ready"
SAE_NOT_READY = "sae_not_ready"
SAE_MODEL_MISMATCH = "sae_model_mismatch"
LAYER_OUT_OF_RANGE = "layer_out_of_range"
REFERENCED_ID_MISSING = "referenced_id_missing"
GPU_MEMORY_EXCEEDS_CARD = "gpu_memory_exceeds_card"
LABELING_MODEL_UNAVAILABLE = "labeling_model_unavailable"
#: A warning: the local labeling model is not on disk, and the job's first step downloads it.
LABELING_MODEL_DOWNLOADS_AT_START = "labeling_model_downloads_at_start"
#: A warning, never a refusal.
GPU_MEMORY_SHORT_NOW = "gpu_memory_short_now"

REFUSAL_CODES = frozenset({TOKENIZATION_MISSING, TOKENIZATION_NOT_READY, MODEL_NOT_READY, DATASET_NOT_READY,
                           SAE_NOT_READY, SAE_MODEL_MISMATCH, LAYER_OUT_OF_RANGE, REFERENCED_ID_MISSING,
                           GPU_MEMORY_EXCEEDS_CARD, LABELING_MODEL_UNAVAILABLE})
STATUS = 409


@dataclass
class Finding:
    code: str
    message: str
    next: list[dict[str, Any]] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreflightResult:
    action: str
    refusals: list[Finding] = field(default_factory=list)
    warnings: list[Finding] = field(default_factory=list)
    #: What was read, in words (the UI shows it).
    checked: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.refusals

    def refuse_start(self, code: str, message: str, next_: Optional[list[dict[str, Any]]] = None, **details: Any) -> None:
        # The `{"code": ...}` origin the error-code guard resolves (`tests/support/error_code_sites.py`): each caller
        # passes one of this module's constants, so every refusal code is held to `core.error_codes`.
        self.refusals.append(Finding(**{"code": code, "message": message, "next": list(next_ or []),
                                        "details": details}))

    def warn(self, code: str, message: str, next_: Optional[list[dict[str, Any]]] = None, **details: Any) -> None:
        self.warnings.append(Finding(code, message, list(next_ or []), details))

    def to_dict(self) -> dict[str, Any]:
        return {"action": self.action, "ok": self.ok, "refusals": [asdict(f) for f in self.refusals],
                "warnings": [asdict(f) for f in self.warnings], "checked": list(self.checked)}


Preflight = Callable[[Any, dict[str, Any], PreflightResult], Awaitable[None]]
PREFLIGHTS: dict[str, Preflight] = {}


def preflight(*actions: str) -> Callable[[Preflight], Preflight]:
    def register(fn: Preflight) -> Preflight:
        for action in actions:
            if action in PREFLIGHTS:
                raise ValueError(f"two preflights for {action!r}")
            PREFLIGHTS[action] = fn
        return fn
    return register


def has_preflight(action: str) -> bool:
    return action in PREFLIGHTS


async def run_preflight(action: str, args: dict[str, Any], db: Any = None) -> Optional[PreflightResult]:
    """`action`'s preflight over `args`, or None when the action has none. Opens its own session without `db`."""
    fn = PREFLIGHTS.get(action)
    if fn is None:
        return None
    if db is None:
        from ..core.database import AsyncSessionLocal

        async with AsyncSessionLocal() as own:
            return await run_preflight(action, args, db=own)
    result = PreflightResult(action)
    await fn(db, dict(args or {}), result)
    return result


def refusal_detail(result: PreflightResult, approval_id: Optional[str] = None) -> dict[str, Any]:
    """The 409's `detail`: the first refusal's code, message and `next`, every refusal and warning, and, on a re-call
    that carried an approval, that the approval was NOT spent and how to retry (FR item 4)."""
    first = result.refusals[0]
    message = first.message
    if len(result.refusals) > 1:
        message += f" ({len(result.refusals) - 1} more precondition(s) fail: see `refusals`.)"
    detail: dict[str, Any] = {**asdict(first), "message": message, "action": result.action,
                              "refusals": [asdict(f) for f in result.refusals],
                              "warnings": [asdict(f) for f in result.warnings]}
    if approval_id:
        detail["approval"] = {
            "id": approval_id, "spent": False,
            "retry": ("The approval was NOT spent: nothing ran. Fix the precondition, then send the same call again "
                      "with the same approval id; it runs once the precondition holds."),
        }
    else:
        detail["approval"] = {"id": None, "spent": False,
                              "retry": "No approval was filed. Fix the precondition, then call again."}
    return detail


def refusal_exception(result: PreflightResult, approval_id: Optional[str] = None):
    from fastapi import HTTPException

    return HTTPException(STATUS, refusal_detail(result, approval_id))


# ── argument helpers ──────────────────────────────────────────────────────────────────────────────────────────────


def _value(v: Any) -> str:
    return str(getattr(v, "value", v) or "").lower()


def _ready(v: Any) -> bool:
    return _value(v) == "ready"


def _ids(*values: Any) -> list[str]:
    out: list[str] = []
    for v in values:
        if v is None or v == "":
            continue
        items = v if isinstance(v, (list, tuple)) else [v]
        for item in items:
            if isinstance(item, str) and item and item not in out:
                out.append(item)
    return out


def _body(args: dict[str, Any], key: str) -> Any:
    """A value at the top level, or inside a nested `config` object (some routes embed it)."""
    if key in args:
        return args[key]
    config = args.get("config")
    if isinstance(config, dict):
        return config.get(key)
    return None


def _is_uuid(value: str) -> bool:
    import uuid

    try:
        uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return False
    return True


def model_depth(model: Any) -> Optional[int]:
    """The model's layer count from its recorded architecture, None when the row does not say."""
    config = getattr(model, "architecture_config", None)
    if not isinstance(config, dict):
        return None
    for source in (config, config.get("text_config") if isinstance(config.get("text_config"), dict) else {}):
        for key in ("num_hidden_layers", "n_layer", "num_layers", "n_layers"):
            value = source.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    return None


# ── the shared checks ─────────────────────────────────────────────────────────────────────────────────────────────


async def check_model(db: Any, model_id: Optional[str], result: PreflightResult, *, role: str = "model",
                      required: bool = True) -> Any:
    """The model row, READY. `required=False`: a missing row is not refused (a route that falls back to a name)."""
    from ..models.model import Model

    if not model_id:
        return None
    row = (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none()
    result.checked.append(f"{role} {model_id} exists and is ready")
    if row is None:
        if not required:
            return None
        result.refuse_start(REFERENCED_ID_MISSING, f"No model has the id {model_id!r}.",
                      [{"tool": "list_models", "arguments": {}, "why": "find the model's id"}], model_id=model_id)
        return None
    if not _ready(row.status):
        result.refuse_start(MODEL_NOT_READY, f"Model {model_id} is {_value(row.status)}, not ready: a GPU job cannot load it.",
                      [{"tool": "get_model", "arguments": {"model_id": model_id},
                        "why": "read its status; wait for the download, or redownload it"}],
                      model_id=model_id, status=_value(row.status))
    return row


async def check_dataset(db: Any, dataset_id: str, result: PreflightResult) -> Any:
    """A dataset row, READY. A probe dataset VIEW id (`pmd_…`, what every probe start names in `dataset_id(s)`) is
    resolved to the view, and the dataset under it must be ready (2026-12-28: this check read only the `datasets`
    table, so every probe evaluation, judge run and batch score was refused "No dataset has the id 'pmd_…'")."""
    from ..models.dataset import Dataset
    from ..models.probe_monitor import ProbeMonitorDataset

    result.checked.append(f"dataset {dataset_id} exists and is ready")
    row = None
    if _is_uuid(dataset_id):
        row = (await db.execute(select(Dataset).where(Dataset.id == dataset_id))).scalar_one_or_none()
    elif dataset_id.startswith("pmd_"):
        view = (await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == dataset_id))
                ).scalar_one_or_none()
        if view is None:
            result.refuse_start(REFERENCED_ID_MISSING, f"No probe dataset view has the id {dataset_id!r}.",
                                [{"tool": "list_probe_datasets", "arguments": {}, "why": "find the view's id"}],
                                dataset_id=dataset_id)
            return None
        row = (await db.execute(select(Dataset).where(Dataset.id == view.dataset_id))).scalar_one_or_none()
        if row is None:
            result.refuse_start(REFERENCED_ID_MISSING,
                                f"Probe dataset view {dataset_id} reads dataset {view.dataset_id}, which no longer "
                                "exists.",
                                [{"tool": "list_datasets", "arguments": {}, "why": "find or re-download the dataset"}],
                                dataset_id=dataset_id, underlying_dataset_id=str(view.dataset_id))
            return None
    if row is None:
        result.refuse_start(REFERENCED_ID_MISSING, f"No dataset has the id {dataset_id!r}.",
                      [{"tool": "list_datasets", "arguments": {}, "why": "find the dataset's id"}],
                      dataset_id=dataset_id)
        return None
    if not _ready(row.status):
        result.refuse_start(DATASET_NOT_READY, f"Dataset {dataset_id} is {_value(row.status)}, not ready.",
                      [{"tool": "get_dataset", "arguments": {"dataset_id": dataset_id},
                        "why": "read its status; wait for the download to finish"}],
                      dataset_id=dataset_id, status=_value(row.status))
    return row


async def check_tokenization(db: Any, dataset_id: str, model_id: str, result: PreflightResult,
                             *, max_length: Optional[int] = None) -> Any:
    """A tokenization of `dataset_id` with `model_id`'s tokenizer that the worker would pick, and READY.

    Mirrors `workers.model_tasks.select_tokenization_for_model`: rows for (dataset, model) with a tokenized path; the
    longest `max_length` wins (or exactly `max_length` when the job names one)."""
    from ..models.dataset_tokenization import DatasetTokenization

    result.checked.append(f"dataset {dataset_id} is tokenized for model {model_id}"
                          + (f" at {max_length} tokens" if max_length else ""))
    rows = list((await db.execute(select(DatasetTokenization).where(
        DatasetTokenization.dataset_id == dataset_id, DatasetTokenization.model_id == model_id))).scalars())
    if max_length:
        rows = [r for r in rows if r.max_length == max_length]
    create = {"tool": "manage_tokenization",
              "arguments": {"action": "create", "dataset_id": dataset_id, "model_id": model_id,
                            **({"max_length": max_length} if max_length else {})},
              "why": "tokenize the dataset with this model's tokenizer (CPU work, no approval)"}
    if not rows:
        length = f" at {max_length} tokens" if max_length else ""
        result.refuse_start(TOKENIZATION_MISSING,
                      f"Dataset {dataset_id} has no tokenization for model {model_id}{length}. Tokenize it first "
                      "(manage_tokenization create, or the dataset's Tokenize action in the UI).",
                      [create], dataset_id=dataset_id, model_id=model_id, max_length=max_length)
        return None
    usable = [r for r in rows if r.tokenized_path]
    chosen = max(usable or rows, key=lambda t: (t.max_length or 0, t.id))
    if not usable or not _ready(chosen.status):
        status = _value(chosen.status)
        busy = status in {"queued", "processing"}
        result.refuse_start(TOKENIZATION_NOT_READY,
                      f"Dataset {dataset_id}'s tokenization for model {model_id} (max_length {chosen.max_length}, "
                      f"{chosen.id}) is {status}, not ready" + ("; wait for it to finish." if busy else
                                                                 "; tokenize it again."),
                      [{"tool": "get_dataset", "arguments": {"dataset_id": dataset_id},
                        "why": "watch the tokenization's progress"}] if busy else [create],
                      dataset_id=dataset_id, model_id=model_id, tokenization_id=chosen.id,
                      max_length=chosen.max_length, status=status)
        return None
    return chosen


async def check_sae(db: Any, sae_id: str, result: PreflightResult, *, model_id: Optional[str] = None) -> Any:
    from ..models.external_sae import ExternalSAE

    result.checked.append(f"SAE {sae_id} exists and is ready")
    row = (await db.execute(select(ExternalSAE).where(ExternalSAE.id == sae_id))).scalar_one_or_none()
    if row is None:
        result.refuse_start(REFERENCED_ID_MISSING, f"No SAE has the id {sae_id!r}.",
                      [{"tool": "list_saes", "arguments": {}, "why": "find the SAE's id"}], sae_id=sae_id)
        return None
    if not _ready(row.status):
        result.refuse_start(SAE_NOT_READY, f"SAE {sae_id} is {_value(row.status)}, not ready.",
                      [{"tool": "get_sae", "arguments": {"sae_id": sae_id}, "why": "read its status"}],
                      sae_id=sae_id, status=_value(row.status))
    if model_id and row.model_id and row.model_id != model_id:
        result.refuse_start(SAE_MODEL_MISMATCH, f"SAE {sae_id} belongs to model {row.model_id}, not {model_id}.",
                      sae_id=sae_id, sae_model_id=row.model_id, model_id=model_id)
    return row


def check_layers(model: Any, layers: Iterable[Any], result: PreflightResult) -> None:
    depth = model_depth(model)
    wanted = [int(x) for x in layers if isinstance(x, int) and not isinstance(x, bool)]
    if depth is None or not wanted:
        return
    result.checked.append(f"layers {sorted(set(wanted))} are inside model {model.id}'s depth ({depth})")
    bad = sorted({x for x in wanted if x < 0 or x >= depth})
    if bad:
        result.refuse_start(LAYER_OUT_OF_RANGE, f"Layers {bad} are outside model {model.id}'s depth (0..{depth - 1}).",
                      model_id=model.id, layers=bad, depth=depth)


def check_memory(required_mb: Optional[float], gpu_request: Any, result: PreflightResult, *, what: str) -> None:
    """Refuse when no card the job may use has the TOTAL memory it needs; warn when none has it FREE now."""
    if not required_mb:
        return
    from . import gpu_placement

    cards = gpu_placement.list_cards()
    if not cards:
        return
    requested = str(gpu_request or "auto")
    eligible = cards
    if not gpu_placement.is_auto(requested) and not gpu_placement.is_all(requested):
        try:
            eligible = [gpu_placement.find_card(requested, cards)]
        except Exception:  # noqa: BLE001 — an unknown card is the route's own 400; size against every card
            eligible = cards
    need = int(round(required_mb))
    result.checked.append(f"{what} needs ~{need:,} MB on one card")
    best_total = max(c.total_mb for c in eligible)
    best_free = max(c.free_mb for c in eligible)
    cards_out = [c.to_dict() if hasattr(c, "to_dict") else asdict(c) for c in eligible]
    if need > best_total:
        result.refuse_start(GPU_MEMORY_EXCEEDS_CARD,
                      f"{what} needs ~{need:,} MB on one card, more than the largest card it may use holds in total "
                      f"({best_total:,} MB). It can never start there.",
                      [{"tool": "list_gpus", "arguments": {}, "why": "see the cards and their memory"}],
                      required_mb=need, requested=requested, cards=cards_out)
    elif need > best_free:
        result.warn(GPU_MEMORY_SHORT_NOW,
                    f"{what} needs ~{need:,} MB; no card it may use has that free right now (most free: "
                    f"{best_free:,} MB). It may wait or be refused at start unless memory is freed first.",
                    [{"tool": "list_active_jobs", "arguments": {}, "why": "see the jobs holding GPU memory now"},
                     {"tool": "list_gpus", "arguments": {}, "why": "see the cards and their free memory"}],
                    required_mb=need, requested=requested, cards=cards_out)


def _model_mb(model: Any) -> Optional[float]:
    from .base_model_budget import base_model_mb

    if model is None:
        return None
    return base_model_mb(getattr(model, "params_count", None), getattr(model, "quantization", None),
                         getattr(model, "architecture_config", None))


# ── the per-action preflights ─────────────────────────────────────────────────────────────────────────────────────


async def _extraction_for_sae(db: Any, sae_id: str, dataset_ids: list[str], gpu: Any,
                              result: PreflightResult, *, size: bool = True) -> None:
    from ..models.model import Model
    from .base_model_budget import encoding_sae_card_mb

    sae = await check_sae(db, sae_id, result)
    if sae is None:
        return
    model = None
    if sae.model_id:
        model = await check_model(db, sae.model_id, result, required=False)
    if model is None and sae.model_name:
        model = (await db.execute(select(Model).where(Model.name.ilike(sae.model_name)))).scalars().first()
    for ds in dataset_ids:
        if await check_dataset(db, ds, result) is not None and model is not None:
            await check_tokenization(db, ds, model.id, result)
    if size and model is not None:
        mb = _model_mb(model)
        if mb is not None:
            check_memory(mb + encoding_sae_card_mb(sae.d_model, sae.n_features), gpu, result,
                         what=f"Feature extraction of SAE {sae_id}")


@preflight("extract_features")
async def _extract_features(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    dataset_ids = _ids(args.get("dataset_ids")) or _ids(args.get("dataset_id"))
    if args.get("sae_id"):
        await _extraction_for_sae(db, args["sae_id"], dataset_ids, args.get("gpu"), result)


@preflight("batch_extract_features")
async def _batch_extract_features(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    dataset_ids = _ids(args.get("dataset_ids")) or _ids(args.get("dataset_id"))
    for sae_id in _ids(args.get("sae_ids")):
        await _extraction_for_sae(db, sae_id, dataset_ids, args.get("gpu"), result)


@preflight("extract_activations")
async def _extract_activations(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    model = await check_model(db, args.get("model_id"), result)
    for ds in _ids(args.get("dataset_id")):
        if await check_dataset(db, ds, result) is not None and model is not None:
            await check_tokenization(db, ds, model.id, result)
    if model is not None:
        check_layers(model, args.get("layer_indices") or [], result)
        check_memory(_model_mb(model), args.get("gpu"), result, what=f"Activation extraction on model {model.id}")


@preflight("retry_extraction")
async def _retry_extraction(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    from ..models.activation_extraction import ActivationExtraction

    model = await check_model(db, args.get("model_id"), result)
    extraction_id = args.get("extraction_id")
    if model is None or not extraction_id:
        return
    row = (await db.execute(select(ActivationExtraction).where(
        ActivationExtraction.id == extraction_id))).scalar_one_or_none()
    if row is None:
        return  # the route answers its own 404
    if await check_dataset(db, row.dataset_id, result) is not None:
        await check_tokenization(db, row.dataset_id, model.id, result)
    check_memory(_model_mb(model), None, result, what=f"Activation extraction on model {model.id}")


@preflight("train_sae")
async def _train_sae(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    from ..models.activation_extraction import ActivationExtraction

    model = await check_model(db, args.get("model_id"), result)
    extraction_ids = _ids(args.get("extraction_ids"), args.get("extraction_id"))
    for extraction_id in extraction_ids:
        result.checked.append(f"activation extraction {extraction_id} exists and is completed")
        row = (await db.execute(select(ActivationExtraction).where(
            ActivationExtraction.id == extraction_id))).scalar_one_or_none()
        if row is None:
            result.refuse_start(REFERENCED_ID_MISSING, f"No activation extraction has the id {extraction_id!r}.",
                          extraction_id=extraction_id)
        elif _value(row.status) != "completed":
            result.refuse_start(REFERENCED_ID_MISSING,
                          f"Activation extraction {extraction_id} is {_value(row.status)}, not completed.",
                          extraction_id=extraction_id, status=_value(row.status))
    if extraction_ids:
        return  # trains from stored activations: the datasets are not re-read
    for ds in _ids(args.get("dataset_ids"), args.get("dataset_id")):
        if await check_dataset(db, ds, result) is not None and model is not None:
            await check_tokenization(db, ds, model.id, result)
    if model is not None:
        check_layers(model, _body(args, "training_layers") or [], result)


@preflight("steer_compare", "steer_sweep", "steer_combined")
async def _steering(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    from .base_model_budget import inference_sae_card_mb

    sae_ids = _ids(args.get("sae_id"))
    for feature in args.get("features") or []:
        if isinstance(feature, dict):
            sae_ids = _ids(sae_ids, feature.get("sae_id"))
    model = await check_model(db, args.get("model_id"), result, required=False) if args.get("model_id") else None
    saes = [s for s in [await check_sae(db, sid, result, model_id=args.get("model_id")) for sid in sae_ids] if s]
    if model is None and saes and saes[0].model_id:
        model = await check_model(db, saes[0].model_id, result, required=False)
    if model is not None:
        mb = _model_mb(model)
        if mb is not None:
            mb += sum(inference_sae_card_mb(s.d_model, s.n_features) for s in saes)
        check_memory(mb, args.get("gpu"), result, what=f"Steering on model {model.id}")


@preflight("start_circuit_capture")
async def _circuit_capture(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    layers = [x for x in (args.get("layers") or []) if isinstance(x, dict)]
    saes = [s for s in [await check_sae(db, sid, result) for sid in _ids([x.get("sae_id") for x in layers])] if s]
    model_id = args.get("model_id") or next((s.model_id for s in saes if s.model_id), None)
    model = await check_model(db, model_id, result) if model_id else None
    for ds in _ids(args.get("dataset_id")):
        if await check_dataset(db, ds, result) is not None and model is not None:
            await check_tokenization(db, ds, model.id, result)
    if model is not None:
        check_layers(model, [x.get("layer") for x in layers], result)


@preflight("fit_jlens_artifact", "jlens_readout", "jlens_probe", "jlens_decompose", "build_jlens_template_lens",
           "run_jlens_intervention", "revalidate_jlens_artifact")
async def _jlens_model(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    model_id = args.get("model_id")
    if not isinstance(model_id, str):
        return  # a refit (bundle path) or a lens-named call: the route resolves the model itself
    model = await check_model(db, model_id, result)
    if model is not None:
        layers = args.get("layers")
        check_layers(model, layers if isinstance(layers, list) else [], result)


async def model_id_of_lens_id(db: Any, ref: str) -> Optional[str]:
    """The model id a lens id (`<model-slug>` or `<model-slug>@<variant>`, any case) names, when exactly one model's
    repository has that slug; None otherwise. Mirrors the band-report route's `_model_and_lens_id` (which also
    refuses an unknown variant and an ambiguous slug, after the approval)."""
    from ..models.model import Model
    from .jlens_artifact_service import slug_for

    wanted = (ref or "").strip().lower().partition("@")[0]
    if not wanted:
        return None
    matches = []
    for candidate in (await db.execute(select(Model))).scalars().all():
        try:
            if candidate.repo_id and slug_for(candidate.repo_id) == wanted:
                matches.append(candidate.id)
        except ValueError:
            continue
    return matches[0] if len(matches) == 1 else None


@preflight("compute_jlens_band_report")
async def _jlens_band_report(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    """2026-12-25: `model_id` may be a lens id (the tool's documented contract); live, `<slug>@neuronpedia` was refused
    `referenced_id_missing` here, before the route that resolves it ever ran. An id naming no model still refuses."""
    model_id = args.get("model_id")
    if not isinstance(model_id, str):
        return
    from ..models.model import Model

    if (await db.execute(select(Model).where(Model.id == model_id))).scalar_one_or_none() is None:
        model_id = await model_id_of_lens_id(db, model_id) or model_id
    model = await check_model(db, model_id, result)
    if model is not None:
        layers = args.get("layers")
        check_layers(model, layers if isinstance(layers, list) else [], result)


@preflight("run_jlens_steering_comparison")
async def _jlens_steering_comparison(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    model_id = args.get("model_id")
    model = await check_model(db, model_id, result) if isinstance(model_id, str) else None
    for sae_id in _ids(args.get("sae_id")):
        await check_sae(db, sae_id, result, model_id=model.id if model is not None else None)


@preflight("compute_dashboard_data")
async def _dashboard(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    if args.get("include_logit_lens") and args.get("sae_id"):
        await check_sae(db, args["sae_id"], result)


@preflight("start_probe_training_run")
async def _probe_training(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    model = await check_model(db, args.get("model_id"), result)
    if model is not None:
        config = args.get("config") if isinstance(args.get("config"), dict) else {}
        check_layers(model, config.get("layers") or [], result)
        check_memory(_model_mb(model), args.get("gpu"), result, what=f"Probe training on model {model.id}")
        await _architecture_refusal_before_approval(model, config, db=db, view_id=args.get("train_dataset_id"))


async def _architecture_refusal_before_approval(model: Any, config: dict[str, Any], *, db: Any = None,
                                                view_id: Any = None) -> None:
    """069 review (debt "submit_probe_run spends its approval before architecture_refusal"): the route's own
    architecture refusal, raised HERE, inside the approval dependency, before an approval is filed or consumed. Its
    422 and detail are exactly the route's (`endpoints.probe_monitors.architecture_refusal`); a config that does not
    parse is left to the route's own validation."""
    from pydantic import ValidationError
    from starlette.concurrency import run_in_threadpool

    from ..api.v1.endpoints.probe_monitors import architecture_refusal
    from ..schemas.probe_monitor import ProbeRunConfig

    try:
        parsed = ProbeRunConfig.model_validate(config)
    except ValidationError:
        return
    await run_in_threadpool(architecture_refusal, parsed, model)
    # 070 FR-070.2: a barrier's concept column too, so a refused concept never files an approval.
    if db is not None and view_id and parsed.architecture.type == "barrier_mlp":
        from sqlalchemy import select

        from ..api.v1.endpoints.probe_monitors import barrier_concept_refusal
        from ..models.probe_monitor import ProbeMonitorDataset

        view = (await db.execute(select(ProbeMonitorDataset).where(ProbeMonitorDataset.id == str(view_id))))\
            .scalar_one_or_none()
        if view is not None and view.role == "train":
            await barrier_concept_refusal(db, parsed, view, model)


@preflight("start_barrier_acceptance")
async def _barrier_acceptance(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    """ENH-019 070 (PR #19 CI fold-in, 2026-12-28): a barrier probe's steering acceptance generates with the model of
    the probe's training run, so the probe must exist and that model be ready (the worker loads it first). Then the
    route's own refusals (`endpoints.probe_monitors.barrier_acceptance_refusal`: not a barrier probe, a view that is not
    an unarchived eval view, a missing limit, a bad alpha grid, a bad judge endpoint, a missing judge prompt, an
    acceptance of this probe still live), raised here with the route's own status and detail, before an approval is
    filed or consumed. A body that does not parse is left to the route's own validation. No memory check: the job may
    split the model across cards (D37), and a one-card total would refuse it wrongly."""
    from pydantic import ValidationError

    from ..models.probe_monitor import ProbeMonitor, ProbeMonitorRun
    from ..schemas.probe_monitor import BarrierAcceptanceCreate

    probe_id = args.get("probe_id")
    if not isinstance(probe_id, str) or not probe_id:
        return
    probe = await _exists(db, ProbeMonitor, "probe_id", probe_id, "probe", "list_probe_monitors", result)
    if probe is None:
        return
    run = (await db.execute(select(ProbeMonitorRun).where(ProbeMonitorRun.id == probe.run_id))).scalar_one_or_none()
    if run is not None:
        await check_model(db, run.model_id, result)
    if not result.ok:
        return
    try:
        request = BarrierAcceptanceCreate.model_validate(
            {key: value for key, value in args.items() if key in BarrierAcceptanceCreate.model_fields})
    except ValidationError:
        return
    from ..api.v1.endpoints.probe_monitors import barrier_acceptance_refusal

    await barrier_acceptance_refusal(db, probe_id, request)


#: 2026-12-23 (debt "uncovered preflight paths"): the GPU starts that had no preflight of their own. Each runs the
#: shared reference checks over the ids its request names (`_references`); `test_every_gpu_start_runs_a_preflight`
#: derives the GPU routes from the live app and goes red when one is added without a preflight.
_REFERENCE_ONLY_ACTIONS = (
    "confirm_circuit_capture", "run_attribution_pass", "validate_circuit_edges", "reproduce_calibration",
    "record_steering_samples", "calibrate_circuit_strength", "run_circuit_faithfulness", "trigger_nlp_analysis",
    "run_enhanced_labeling_batch", "run_enhanced_labeling", "acquire_jlens_artifact", "run_jlens_consumer_checks",
    "build_jlens_wsp_bundle", "export_jlens_handoff", "start_jlens_pass_at_k", "start_jlens_replication_run",
    "calibrate_jlens_watchlist", "capture_jlens_wsp_heldout", "import_jlens_wsp_candidate", "run_labeling_trial",
    "start_labeling_resume_sweep", "neuronpedia_export", "push_to_neuronpedia_local", "score_probe_family_batch",
    "start_probe_judge_run", "build_probe_definition", "evaluate_probe_monitor", "recalibrate_probe_monitor",
    "score_probe_monitor", "score_probe_monitor_batch", "retry_task", "resume_training", "evaluate_training",
    "reproduce_validation", "capture_wsp_heldout",
)
#: Starts that make or remake the model they name: its row need only exist (a failed download is redownloaded).
_MODEL_MAY_BE_UNREADY = ("download_model", "redownload_model")


async def _exists(db: Any, table: Any, key: str, value: str, what: str, tool: str,
                  result: PreflightResult) -> Any:
    result.checked.append(f"{what} {value} exists")
    row = (await db.execute(select(table).where(table.id == value))).scalar_one_or_none()
    if row is None:
        result.refuse_start(REFERENCED_ID_MISSING, f"No {what} has the id {value!r}.",
                            [{"tool": tool, "arguments": {}, "why": f"find the {what}'s id"}], **{key: value})
    return row


async def _references(db: Any, args: dict[str, Any], result: PreflightResult, *,
                      model_must_be_ready: bool = True) -> None:
    """The checks every GPU start shares, over the ids its request names: the model (exists, ready), each SAE and
    dataset (exist, ready), the extraction and training (exist). No memory check here: some of these jobs split a
    model across cards, and a one-card total would refuse them wrongly."""
    from ..models.extraction_job import ExtractionJob
    from ..models.training import Training

    model = None
    model_id = _body(args, "model_id")
    if isinstance(model_id, str) and model_id:
        if model_must_be_ready:
            model = await check_model(db, model_id, result)
        else:
            from ..models.model import Model

            await _exists(db, Model, "model_id", model_id, "model", "list_models", result)
    for sae_id in _ids(_body(args, "sae_id"), _body(args, "sae_ids")):
        await check_sae(db, sae_id, result, model_id=model.id if model is not None else None)
    for dataset_id in _ids(_body(args, "dataset_id"), _body(args, "dataset_ids")):
        await check_dataset(db, dataset_id, result)
    for extraction_id in _ids(_body(args, "extraction_id"), _body(args, "extraction_job_id")):
        await _exists(db, ExtractionJob, "extraction_id", extraction_id, "extraction", "list_extractions", result)
    for training_id in _ids(_body(args, "training_id")):
        await _exists(db, Training, "training_id", training_id, "training", "list_trainings", result)


@preflight(*_REFERENCE_ONLY_ACTIONS)
async def _reference_only(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    await _references(db, args, result)


@preflight("start_labeling")
async def _labeling(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    """The shared reference checks, and for local labeling the labeling model itself (debt 2026-12-23): on disk, or
    fetchable from the Hub with the worker's credentials. A model neither on disk nor fetchable failed only after the
    job had loaded its extraction; it is refused here instead. Not on disk but fetchable is a warning."""
    import asyncio

    from .local_labeling_service import labeling_model_availability

    await _references(db, args, result)
    if str(_body(args, "labeling_method") or "").lower() != "local":
        return
    name, on_disk, reason = await asyncio.to_thread(labeling_model_availability, _body(args, "local_model"))
    result.checked.append(f"labeling model {name} is on disk or fetchable")
    if on_disk:
        return
    if reason is not None:
        result.refuse_start(LABELING_MODEL_UNAVAILABLE,
                            f"The local labeling model {name!r} is not on disk and cannot be fetched from the Hub: "
                            f"{reason}. Choose a model that is on disk or that this server can download (a gated "
                            "repository needs an accepted licence and a Hub token).",
                            [{"tool": "list_labeling_templates", "arguments": {},
                              "why": "see the labeling settings other runs used"}],
                            local_model=name, reason=reason)
        return
    result.warn(LABELING_MODEL_DOWNLOADS_AT_START,
                f"The local labeling model {name!r} is not on disk: the job downloads it before labeling starts.",
                [{"tool": "get_gpu_status", "arguments": {}, "why": "watch the job start"}], local_model=name)


@preflight(*_MODEL_MAY_BE_UNREADY)
async def _model_download(db: Any, args: dict[str, Any], result: PreflightResult) -> None:
    await _references(db, args, result, model_must_be_ready=False)


__all__ = ["PREFLIGHTS", "PreflightResult", "Finding", "REFUSAL_CODES", "GPU_MEMORY_SHORT_NOW", "has_preflight",
           "run_preflight", "refusal_detail", "refusal_exception", "preflight", "model_depth"]
