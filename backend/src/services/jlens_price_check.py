"""The price check before a decomposition or a template-lens build (ENH-016 055 FR-2, D13; PD-055-1, PD-055-9).

Both operations are vocabulary-sized or forward-pass heavy, and on a large-vocabulary model a few cells cost minutes of
CPU. `check_price` prices the request with `estimate_cost` from the model's OWN shape (its row's
`architecture_config`, else its checkpoint's `config.json`; never a default) and compares the price with the runtime
budget (`jlens_decomposition_budget_seconds`, `jlens_template_lens_budget_seconds`, read through
`runtime_settings.effective()`).

* price > budget → `jlens_over_budget` (price, budget, the setting's key, `next`). Equal passes (I55-D1).
* no price (the shape cannot be read, or `estimate_cost` raises) → `jlens_unpriced` (the reason).

The route dependency `require_within_budget` (in `api/v1/endpoints/jlens.py`) runs this FIRST in the route's
dependencies, before the gate and the approval, so a refused request queues nothing and spends no approval.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .jlens_gate import JLensRefusal
from .jlens_watchlist import OperationClass, estimate_cost

#: The runtime setting that budgets each priced operation.
BUDGET_SETTING: Dict[OperationClass, str] = {
    OperationClass.DECOMPOSITION: "jlens_decomposition_budget_seconds",
    OperationClass.TEMPLATE_LENS_BUILD: "jlens_template_lens_budget_seconds",
}


@dataclass(frozen=True)
class ModelShape:
    d_model: int
    n_vocab: int
    n_layers: int


@dataclass(frozen=True)
class Price:
    operation: OperationClass
    price_seconds: float
    budget_seconds: float
    setting: str
    basis: str

    def as_dict(self) -> Dict[str, Any]:
        return {"operation": self.operation.value, "price_seconds": self.price_seconds,
                "budget_seconds": self.budget_seconds, "setting": self.setting, "basis": self.basis}


def _positive_int(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def model_shape(model_record: Any) -> Optional[ModelShape]:
    """The model's `hidden_size`, `vocab_size` and `num_hidden_layers` from its row, else its checkpoint (a nested
    `text_config` counts). None when either source cannot say: a dimension is never invented."""
    from .jlens_model_registry import _dims_from_checkpoint

    arch = getattr(model_record, "architecture_config", None)
    arch = arch if isinstance(arch, dict) else {}
    nested = arch.get("text_config") if isinstance(arch.get("text_config"), dict) else {}

    def dim(name: str) -> Optional[int]:
        return _positive_int(nested.get(name)) or _positive_int(arch.get(name))

    d, v, n = dim("hidden_size"), dim("vocab_size"), dim("num_hidden_layers")
    if not (d and v and n):
        disk = _dims_from_checkpoint(model_record)
        d, v, n = d or disk.get("hidden_size"), v or disk.get("vocab_size"), n or disk.get("num_hidden_layers")
    if not (d and v and n):
        return None
    return ModelShape(d_model=int(d), n_vocab=int(v), n_layers=int(n))


def budget_for(operation: OperationClass) -> float:
    from ..core import runtime_settings

    settings = runtime_settings.effective()
    # Named reads (not getattr), so the settings-reader scan sees each budget's reader.
    if operation is OperationClass.DECOMPOSITION:
        return float(settings.jlens_decomposition_budget_seconds)
    return float(settings.jlens_template_lens_budget_seconds)


def unpriced(model_id: str, reason: str) -> JLensRefusal:
    return JLensRefusal(
        409, "jlens_unpriced",
        f"No price can be stated for this request on {model_id!r}, so it is not started: {reason}",
        {"model_id": model_id, "reason": reason}, next=[])


def over_budget(model_id: str, price: Price) -> JLensRefusal:
    from .next_calls import NextCall

    nxt: list[NextCall] = [{
        "tool": "get_environment_settings", "arguments": {},
        "why": (f"The budget is the runtime setting {price.setting!r} (Settings → Environment → J-Lens); only the "
                "operator changes it. Or narrow the request (fewer layers or positions, a smaller k, fewer contexts)."),
    }]
    return JLensRefusal(
        409, "jlens_over_budget",
        (f"This {price.operation.value.replace('_', ' ')} is priced at about {price.price_seconds:,.0f} s, over the "
         f"budget of {price.budget_seconds:,.0f} s ({price.setting}); it was not queued and no approval was spent."),
        price.as_dict() | {"model_id": model_id}, next=nxt)


def price_of(operation: OperationClass, body: Dict[str, Any], shape: ModelShape, weights_bytes: int = 0) -> Price:
    """The request's price. Raises `ValueError` when `estimate_cost` cannot state one."""
    layers = body.get("layers") or []
    if operation is OperationClass.DECOMPOSITION:
        positions = body.get("positions") or [None]  # omitted: the last position only
        k = int(body.get("k") or 8)
        # `estimate_cost` prices up to 4k pursuit iterations per cell, the decomposer's default; a request that names
        # `max_iterations` runs up to that many instead (up to 512 at k=1, 128x the default), so the price follows it.
        iterations = body.get("max_iterations")
        k_priced = max(k, -(-int(iterations) // 4)) if iterations else k
        est = estimate_cost(operation, d_model=shape.d_model, n_layers=len(layers), n_positions=len(positions),
                            n_vocab=shape.n_vocab, k=k_priced, weights_bytes=weights_bytes,
                            lens_type="jacobian" if body.get("artifact_id") else "logit")
    elif operation is OperationClass.TEMPLATE_LENS_BUILD:
        vocabulary = body.get("vocabulary") or {}
        contexts = sum(len(c or []) for c in vocabulary.values()) + len(body.get("baseline_contexts") or [])
        est = estimate_cost(operation, d_model=shape.d_model, n_layers=len(layers), n_prompts=contexts,
                            n_vocab=shape.n_vocab, weights_bytes=weights_bytes, lens_type="template")
    else:  # pragma: no cover - only the two budgeted operations are checked
        raise ValueError(f"{operation.value} has no budget")
    return Price(operation, float(est.order_of_magnitude_seconds), budget_for(operation), BUDGET_SETTING[operation],
                 est.basis)


def check_price(operation: OperationClass, model_record: Any, body: Dict[str, Any]) -> Price:
    """The price within budget, or a `JLensRefusal` (`jlens_unpriced`, `jlens_over_budget`)."""
    model_id = str(getattr(model_record, "id", body.get("model_id")))
    shape = model_shape(model_record)
    if shape is None:
        raise unpriced(model_id, "the model's hidden size, vocabulary size or layer count is recorded neither on its "
                                 "row nor in its checkpoint's config.json (download the model first)")
    try:
        price = price_of(operation, body, shape)
    except ValueError as exc:
        raise unpriced(model_id, str(exc)) from exc
    if price.price_seconds > price.budget_seconds:  # equal passes (I55-D1)
        raise over_budget(model_id, price)
    return price
