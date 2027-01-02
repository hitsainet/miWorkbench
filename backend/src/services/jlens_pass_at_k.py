"""pass@k over the reference's six evaluation sets, and the lens ACCEPTANCE GATE built on it (ENH-016 B3).

WHY THIS REPLACED THE SINGLE CASE. The SEMANTIC check used to be one item, the "spider" prompt in
`docs/schemas/jlens-readout-cases.json`. Measured 2026-12-12 with an independent readout, NO lens for
Llama-3.1-8B-Instruct surfaces 'spider' (ranks 206 to 693) — not ours, not a published lens fitted with the reference
code — while both put the hidden intermediate at rank 0 on the reference's own multihop items. One item refused good
lenses. The reference (`anthropics/jacobian-lens`, `data/evaluations/README.md`) validates on six distributions with
pass@k = the mean over items of the fraction of `intermediates` whose MIN-OVER-LAYERS lens rank is <= k, each read at
its set's stated position; the J-lens beats the logit lens on every set.

THE GATE RULE (`GATE_RULE`, recorded verbatim in `validation.json`; 057 FR-057.27, finding T3): the lens PASSES iff
the LOWER BOUND of the 95% paired percentile bootstrap interval (`services.paired_interval`, 2000 resamples, seed 0)
of the per-item multihop pass@10 difference, lens minus logit lens, is above 0; both lenses read through the same
readout, over the same layers (the layers the lens was fitted at), at the same position (the token before `target`).
The rule it replaced, "lens pass@10 > logit pass@10", passed two EQUAL lenses 45-47% of the time on 93 items. The
record stores the interval, its method and the rule; the figures over all six sets are reported beside it. The spider
case is kept as an INFORMATIONAL row only; its outcome never decides the verdict.

ONE READOUT. Every rank here comes from `ReadoutService.token_ranks` (the same `W_U . norm(J . h)` as `_rank_at` and
`stream`), through `workers.jlens_replication_tasks.measure_set` (read position, single-token forms, order-ops
synonyms) and `services.jlens_replication_run.pass_at_k` / `pass_at_k_auc`. No second readout implementation.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional, Sequence

from . import jlens_eval_sets
from .jlens_eval_sets import GATE_K, GATE_SET

logger = logging.getLogger(__name__)

#: The k values every report shows.
K_VALUES = (1, 5, 10)
#: The AUC's k_max (the replication run's default).
AUC_K_MAX = 100
#: The stored report beside a lens.
PASS_AT_K_FILE = "pass-at-k.json"

GATE_RULE = (f"PASS iff the lower bound of the 95% paired percentile bootstrap interval (2000 resamples, seed 0) of the "
             f"per-item {GATE_SET} pass@{GATE_K} difference, lens minus logit lens, is above 0; both from one readout "
             "over the same layers (the lens's fitted layers), read at the token before `target`; an intermediate's "
             "rank is the min over those layers")

#: The per-item figure the gate's interval is drawn over (each item's fraction of intermediates in the top k).
PER_ITEM_KEY = f"per_item_pass_at_{GATE_K}"


def figures(item_ranks: Sequence[Sequence[int]], k_max: int = AUC_K_MAX) -> Dict[str, Any]:
    """pass@1/5/10 and the normalised pass@k AUC of one lens over one set."""
    from .jlens_replication_run import pass_at_k, pass_at_k_auc

    out: Dict[str, Any] = {f"pass_at_{k}": pass_at_k(item_ranks, k) for k in K_VALUES}
    out["auc"] = pass_at_k_auc(item_ranks, k_max)
    out["items"] = len(item_ranks)
    # 057 FR-057.27: the per-item values the paired interval resamples (their mean is pass@GATE_K).
    out[PER_ITEM_KEY] = [sum(1 for r in ranks if r <= GATE_K) / len(ranks) for ranks in item_ranks]
    return out


def gate_interval(lens: Dict[str, Any], logit: Dict[str, Any]) -> Dict[str, Any]:
    """The paired interval of per-item pass@GATE_K, lens minus logit lens, over the same items."""
    from .paired_interval import paired_bootstrap_interval

    claim, control = lens.get(PER_ITEM_KEY), logit.get(PER_ITEM_KEY)
    if claim is None or control is None:
        raise ValueError(f"the figures carry no {PER_ITEM_KEY}; the paired interval needs the per-item values")
    return paired_bootstrap_interval(claim, control)


def gate_passes(interval: Dict[str, Any]) -> bool:
    """THE acceptance rule (057 FR-057.27): the paired interval's lower bound is above 0."""
    return bool(interval["excludes_zero"])


def six_set_figures(sets: Dict[str, Any]) -> Dict[str, Any]:
    """Every measured set's pass@GATE_K for both lenses and its paired interval, reported BESIDE the gate (never
    deciding it). A set that failed or carries no per-item values reads with its status only."""
    out: Dict[str, Any] = {}
    for name, entry in sets.items():
        lenses = (entry or {}).get("lenses") if isinstance(entry, dict) else None
        if (entry or {}).get("status") != "measured" or not lenses:
            out[name] = {"status": (entry or {}).get("status", "absent")}
            continue
        key = f"pass_at_{GATE_K}"
        row: Dict[str, Any] = {"status": "measured", f"jlens_{key}": lenses["jlens"][key],
                               f"logit_{key}": lenses["logit"][key], "items": lenses["jlens"].get("items")}
        try:
            row["interval"] = gate_interval(lenses["jlens"], lenses["logit"])
        except ValueError:
            row["interval"] = None
        out[name] = row
    return out


def measure(readout: Any, transports: Sequence[Any], layers: Sequence[int], set_name: str,
            cancel_check: Optional[Callable[[str], None]] = None) -> Dict[str, Dict[str, Any]]:
    """Each lens's figures on one vendored set, keyed `jlens` / `logit`."""
    from ..workers.jlens_replication_tasks import measure_set

    items = jlens_eval_sets.load_items(set_name)
    ranks = measure_set(readout, transports, layers, set_name, items, cancel_check=cancel_check)
    return {lens: figures(r) for lens, r in ranks.items()}


def evaluate(readout: Any, transports: Sequence[Any], layers: Sequence[int],
             sets: Optional[Sequence[str]] = None,
             on_set: Optional[Callable[[int, int, str], None]] = None,
             cancel_check: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Every named set (default: all six), each `{"status", "record", "lenses" | "reason"}`. A set that fails is recorded
    with its reason and the rest still run: a partial table must read as partial, never as complete."""
    names = list(sets) if sets else jlens_eval_sets.set_names()
    out: Dict[str, Any] = {}
    for index, name in enumerate(names):
        if on_set is not None:
            on_set(index, len(names), name)
        entry: Dict[str, Any] = {"record": jlens_eval_sets.record(name)}
        try:
            # `cancel_check` raises OperatorCancelled, a BaseException: it passes this `except Exception` and stops
            # the run rather than being recorded as a failed set.
            entry["lenses"] = measure(readout, transports, layers, name, cancel_check=cancel_check)
            entry["status"] = "measured"
        except Exception as exc:  # noqa: BLE001 - recorded with its reason, never dropped
            entry["status"], entry["reason"] = "failed", f"{type(exc).__name__}: {exc}"
            logger.warning("pass@k set %s failed: %s", name, entry["reason"])
        out[name] = entry
    return out


def gate_block(multihop: Dict[str, Dict[str, Any]], layers: Sequence[int]) -> Dict[str, Any]:
    """The gate's record: the rule, both numbers and the verdict, from one set's figures."""
    key = f"pass_at_{GATE_K}"
    lens, logit = float(multihop["jlens"][key]), float(multihop["logit"][key])
    interval = gate_interval(multihop["jlens"], multihop["logit"])
    return {"rule": GATE_RULE, "set": GATE_SET, "k": GATE_K, f"jlens_{key}": lens, f"logit_{key}": logit,
            "interval": interval, "method": interval["method"],
            "passed": gate_passes(interval), "layers": list(layers),
            "eval_set": jlens_eval_sets.record(GATE_SET), "jlens": multihop["jlens"], "logit": multihop["logit"]}


def informational_semantic(readout: Any, transport: Any, layers: Sequence[int],
                           probe: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The old single-case check (spider by default), run and RECORDED, never deciding the verdict."""
    if not probe:
        return None
    from ..schemas.jlens import LensTokenMessage
    from .jlens_validation import check_semantic

    def top_at(text: str, at_layers: Sequence[int], k: int) -> Dict[int, List[str]]:
        ordered, last = list(at_layers), None
        for message in readout.stream(text, [transport], layers=ordered, top_n=k):
            if isinstance(message, LensTokenMessage):
                last = message
        if last is None:
            raise ValueError("readout produced no tokens")
        rows = last.results[0].top_tokens
        return {layer: rows[i] for i, layer in enumerate(ordered) if i < len(rows)}

    layer = probe.get("layer")
    scan = [int(layer)] if layer is not None else list(layers)
    try:
        result = check_semantic(top_at, str(probe.get("prompt", "")), scan, str(probe.get("expected_intermediate", "")),
                                top_k=int(probe.get("top_k", 8)), control_prompt=probe.get("control_prompt"))
        status, detail = result.status.value, result.detail
    except Exception as exc:  # noqa: BLE001 - informational: recorded, never fatal
        status, detail = "error", f"{type(exc).__name__}: {exc}"
    return {"informational": True, "prompt": probe.get("prompt"),
            "expected_intermediate": probe.get("expected_intermediate"), "status": status, "detail": detail}


def gate_check(readout: Any, transport: Any, layers: Sequence[int],
               informational_probe: Optional[Dict[str, Any]] = None) -> Any:
    """The SEMANTIC class's result: the multihop pass@k gate, with the single case as an informational row.

    `readout` is a `ReadoutService`, `transport` the lens's `JacobianTransport`, `layers` the lens's fitted layers."""
    from .jlens_readout_service import IdentityTransport
    from .jlens_validation import CheckClass, CheckResult, CheckStatus

    layers = sorted(int(l) for l in layers)
    info = informational_semantic(readout, transport, layers, informational_probe)
    if not layers:
        return CheckResult(CheckClass.SEMANTIC, CheckStatus.FAIL, "the lens has no fitted layers to read out through",
                           {"rule": GATE_RULE, "informational_case": info})
    try:
        multihop = measure(readout, [IdentityTransport(), transport], layers, GATE_SET)
    except Exception as exc:  # noqa: BLE001 - a gate that could not run FAILS, with the reason
        return CheckResult(CheckClass.SEMANTIC, CheckStatus.FAIL,
                           f"the {GATE_SET} pass@{GATE_K} gate could not run: {type(exc).__name__}: {exc}",
                           {"rule": GATE_RULE, "informational_case": info})
    block = gate_block(multihop, layers)
    block["informational_case"] = info
    key = f"pass_at_{GATE_K}"
    lens, logit = block[f"jlens_{key}"], block[f"logit_{key}"]
    verdict = "beats" if block["passed"] else "does not beat"
    interval = block["interval"]
    detail = (f"{GATE_SET} pass@{GATE_K}: lens {lens:.3f} {verdict} the logit lens {logit:.3f} "
              f"(paired difference {interval['diff']:+.3f}, 95% interval [{interval['low']:+.3f}, "
              f"{interval['high']:+.3f}]; {multihop['jlens']['items']} items, layers {layers[0]}..{layers[-1]})")
    return CheckResult(CheckClass.SEMANTIC, CheckStatus.PASS if block["passed"] else CheckStatus.FAIL, detail, block)


def gate_numbers(stored_validation: Optional[Dict[str, Any]]) -> Optional[float]:
    """The lens's multihop pass@10 recorded in a stored `validation.json`, or None (no gate recorded: a lens validated
    before this gate, or an unreadable file)."""
    if not isinstance(stored_validation, dict):
        return None
    block = stored_validation.get("acceptance")
    if not isinstance(block, dict):
        return None
    value = block.get(f"jlens_pass_at_{GATE_K}")
    return float(value) if isinstance(value, (int, float)) else None


def report_gate_value(report: Any) -> Optional[float]:
    """The same figure from a live `ValidationReport` (its SEMANTIC result's evidence)."""
    for result in getattr(report, "results", []) or []:
        evidence = getattr(result, "evidence", None)
        if getattr(getattr(result, "check", None), "value", None) == "semantic" and isinstance(evidence, dict):
            value = evidence.get(f"jlens_pass_at_{GATE_K}")
            if isinstance(value, (int, float)):
                return float(value)
    return None


# ── the stored report (`pass-at-k.json` beside the lens) ────────────────────────────────────────────────────────────


def report_body(*, slug: str, lens_sha256: str, layers: Sequence[int], sets: Dict[str, Any],
                task_id: Optional[str] = None, gpu: Optional[Dict[str, Any]] = None,
                now: Optional[Any] = None) -> Dict[str, Any]:
    """One stored report: every set's figures per lens, the gate verdict when multihop was measured, and what the report
    is bound to (the lens file's SHA-256, the vendored sets' commit and digests)."""
    from datetime import datetime, timezone

    measured = sets.get(GATE_SET) or {}
    gate = gate_block(measured["lenses"], layers) if measured.get("status") == "measured" else None
    if gate is not None:
        gate["six_sets"] = six_set_figures(sets)
    return {"kind": "miworkbench.jlens-pass-at-k/v1", "slug": slug, "lens_sha256": lens_sha256,
            "eval_sets_commit": jlens_eval_sets.commit(), "k_values": list(K_VALUES), "auc_k_max": AUC_K_MAX,
            "lenses": {"jlens": "JACOBIAN_LENS", "logit": "LOGIT_LENS"}, "layers": list(layers), "sets": sets,
            "gate": gate, "created_at": (now or datetime.now(timezone.utc)).isoformat(), "task_id": task_id,
            "gpu": gpu}


def save_report(directory: Any, body: Dict[str, Any]) -> Any:
    """Atomic write (temporary file, then replace); one report per lens, the newest."""
    import json
    import os
    import tempfile
    from pathlib import Path

    folder = Path(directory)
    fd, tmp = tempfile.mkstemp(dir=folder, prefix=".tmp-passk-", suffix=".json")
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(json.dumps(body, indent=2))
        os.replace(tmp, folder / PASS_AT_K_FILE)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return folder / PASS_AT_K_FILE


def load_report(directory: Any, lens_sha256: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The stored report, or None when there is none, it is unreadable, or it describes another lens file."""
    import json
    from pathlib import Path

    path = Path(directory) / PASS_AT_K_FILE
    if not path.is_file():
        return None
    try:
        body = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        logger.warning("Unreadable pass@k report at %s: %s", path, exc)
        return None
    if lens_sha256 is not None and body.get("lens_sha256") != lens_sha256:
        return None
    return body
