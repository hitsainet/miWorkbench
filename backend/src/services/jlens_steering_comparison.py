"""The J-lens against SAE steering comparison (ENH-016 055 FR-4, BR-125; PD-055-5 to PD-055-8, PD-055-10).

Per concept (a token and an SAE feature index), THREE ARMS on one footing (PD-055-6):

* ``jlens``: the J-lens direction `J_L^T u / ||J_L^T u||` (`token_direction(..., "jacobian_pullback")`, the corrected
  method on main: B1's pullback through the lens's transport, which applies the artifact's layer scale);
* ``sae``: the SAE feature's DECODER row (`sae_surfaces(sae)["decoder"][feature_index]`), unit-normalised;
* ``unembedding``: the logit-lens reference, the mean unembedding row of the token's pieces, unit-normalised.

Every arm is added by the SAME hook (the output of `layers_module[L]`, resid_post) at every position, over ONE strength
grid expressed in multiples of the mean residual norm at L on the same prompts. Each arm at each strength runs
against its NORM-MATCHED CONTROL: a seeded random unit direction (`build_control`) added at the same strength (PD-055-5,
BR-018). Effect (PD-055-7): the concept token's top-1 and top-5 rates at the next position over the prompts, with
Wilson intervals (`CausalReport`); separation = disjoint top-1 intervals against the control. Fluency: the increase in
teacher-forced cross-entropy on a neutral text set with the same steer at every position, for the arm and its control.

The comparison is stated only when all three arms ran; otherwise `comparison: null` with `reason: "arm_missing:<arm>"`
(BR-125). Nothing here picks a winner where an arm is missing.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch

from .jlens_causal import CausalReport, Trial
from .jlens_intervention import apply_additive, build_control, token_direction

ARMS = ("jlens", "sae", "unembedding")
HOOK_SITE = "layers_module[L] output (resid_post), every position"


class ComparisonRefused(ValueError):
    """The request cannot produce a comparison at all (no concepts, an empty grid, too few prompts)."""


@dataclass(frozen=True)
class Concept:
    token: str
    feature_index: int


def digest(texts: Sequence[str]) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def arm_directions(
    *, W_U: torch.Tensor, token_ids: Sequence[int], layer: int, transport: Any, sae_decoder: Optional[torch.Tensor],
    feature_index: int,
) -> Dict[str, Dict[str, Any]]:
    """`{arm: {"direction": unit tensor | None, "missing": reason | None}}` for the three arms."""
    out: Dict[str, Dict[str, Any]] = {}
    try:
        if transport is None or not hasattr(transport, "pullback"):
            raise ValueError("no Jacobian lens was named")
        covers = getattr(transport, "covers", None)
        if covers is not None and layer not in list(covers([layer])):
            raise ValueError(f"the lens is not fitted at layer {layer}")
        out["jlens"] = {"direction": token_direction(W_U, token_ids, "jacobian_pullback", layer, transport),
                        "missing": None}
    except ValueError as exc:
        out["jlens"] = {"direction": None, "missing": str(exc)}
    if sae_decoder is None:
        out["sae"] = {"direction": None, "missing": "the SAE has no decoder surface"}
    elif not 0 <= feature_index < int(sae_decoder.shape[0]):
        out["sae"] = {"direction": None,
                      "missing": f"feature {feature_index} is outside the SAE's {int(sae_decoder.shape[0])} features"}
    else:
        row = sae_decoder[feature_index].to(torch.float32)
        norm = torch.linalg.norm(row)
        out["sae"] = ({"direction": row / norm, "missing": None} if float(norm) > 0
                      else {"direction": None, "missing": f"feature {feature_index}'s decoder row is zero"})
    out["unembedding"] = {"direction": token_direction(W_U, token_ids, "unembedding", layer), "missing": None}
    return out


def sae_decoder_of(sae: Any) -> Optional[torch.Tensor]:
    """The SAE arm's surface: the DECODER rows `[d_sae, d_model]` (what SAE steering adds), never the encoder."""
    from .jlens_annotation_store import sae_surfaces

    return sae_surfaces(sae)["decoder"]


def first_separating(per_strength: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The smallest grid strength at which the arm separates from its control, with its CE increase."""
    for row in sorted(per_strength, key=lambda r: r["strength"]):
        if row["separated_from_control"]:
            return {"strength": row["strength"], "ce_increase": row["ce_increase"],
                    "control_ce_increase": row["control_ce_increase"]}
    return None


def compare(arms: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """The comparison, or `comparison: None` with the first missing arm (BR-125)."""
    for name in ARMS:
        if arms.get(name, {}).get("status") != "ran":
            return {"comparison": None, "reason": f"arm_missing:{name}"}
    reach = {name: arms[name]["first_separating"] for name in ARMS}
    ranked = sorted((r["strength"], name) for name, r in reach.items() if r is not None)
    return {
        "comparison": {
            "first_separating_strength": {n: (r["strength"] if r else None) for n, r in reach.items()},
            "ce_increase_at_first_separation": {n: (r["ce_increase"] if r else None) for n, r in reach.items()},
            "lowest_separating_arm": ranked[0][1] if ranked and (len(ranked) == 1 or ranked[0][0] < ranked[1][0])
            else None,
            "note": ("Strengths are multiples of the mean residual norm at the layer; a lower first separating "
                     "strength reaches the concept with less push, and the CE increase there is its fluency cost. "
                     "An arm that never separates reads null: not demonstrated at this grid and trial count."),
        },
        "reason": None,
    }


def run_comparison(
    *,
    model: Any,
    layers_module: Sequence[Any],
    tokenizer: Any,
    W_U: torch.Tensor,
    transport: Any,
    sae_decoder: Optional[torch.Tensor],
    layer: int,
    prompts: Sequence[str],
    neutral: Sequence[str],
    concepts: Sequence[Concept],
    grid: Sequence[float],
    seed: int,
    input_device: Any = None,
    trace: Optional[List[Dict[str, Any]]] = None,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """The per-concept record (FTID §2 `run_comparison`). `trace`, when given, receives one entry per steered
    forward: arm, layer, strength and the added vector, so a test can pin what each arm applied."""
    if not concepts:
        raise ComparisonRefused("no concepts: name (token, feature_index) pairs, or read the proposals")
    if not grid or any((not math.isfinite(g)) or g <= 0 for g in grid):
        raise ComparisonRefused("the strength grid needs at least one positive, finite multiple")
    if not prompts or not neutral:
        raise ComparisonRefused("prompts and neutral texts are both required")
    if not 0 <= layer < len(layers_module):
        raise ComparisonRefused(f"layer {layer} is outside 0..{len(layers_module) - 1}")
    grid = sorted(float(g) for g in grid)
    module = layers_module[layer]
    if input_device is None:
        input_device = next(model.parameters()).device
    d_model = int(W_U.shape[-1])
    control_unit = build_control(k=1, seed=int(seed), d_model=d_model)[0]

    def ids_of(text: str) -> torch.Tensor:
        return tokenizer(text, return_tensors="pt")["input_ids"].to(input_device)

    prompt_ids = [ids_of(t) for t in prompts]
    neutral_ids = [ids_of(t) for t in neutral]

    # The mean residual norm at L over every position of the prompts (PD-055-6).
    norms: List[torch.Tensor] = []

    def measure(_m, _i, output):
        hidden = output[0] if isinstance(output, tuple) else output
        norms.append(torch.linalg.norm(hidden.detach().float(), dim=-1).flatten().cpu())
        return output

    handle = module.register_forward_hook(measure)
    try:
        with torch.no_grad():
            for ids in prompt_ids:
                model(input_ids=ids)
    finally:
        handle.remove()
    mean_norm = float(torch.cat(norms).mean())

    def steered(vector: Optional[torch.Tensor], fn: Callable[[], Any], record: Optional[Dict[str, Any]]) -> Any:
        if vector is None:
            with torch.no_grad():
                return fn()

        def hook(_m, _i, output):
            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            moved = apply_additive(hidden.float(), vector.to(hidden.device, torch.float32), 1.0).to(hidden.dtype)
            return (moved,) + tuple(output[1:]) if is_tuple else moved

        if trace is not None and record is not None:
            trace.append({**record, "vector": vector.detach().cpu().clone()})
        h = module.register_forward_hook(hook)
        try:
            with torch.no_grad():
                return fn()
        finally:
            h.remove()

    def rank_of(ids: torch.Tensor, target: int, vector: Optional[torch.Tensor], record=None) -> int:
        logits = steered(vector, lambda: model(input_ids=ids).logits, record)[0, -1].float()
        return int((logits > logits[target]).sum())

    def mean_ce(vector: Optional[torch.Tensor], record=None) -> float:
        total, count = 0.0, 0
        for ids in neutral_ids:
            if ids.shape[-1] < 2:
                continue
            logits = steered(vector, lambda ids=ids: model(input_ids=ids).logits, record)[0, :-1].float()
            nll = torch.nn.functional.cross_entropy(logits, ids[0, 1:].to(logits.device), reduction="sum")
            total += float(nll)
            count += int(ids.shape[-1] - 1)
        if count == 0:
            raise ComparisonRefused("the neutral texts are all shorter than two tokens")
        return total / count

    clean_ce = mean_ce(None)
    results: List[Dict[str, Any]] = []
    for concept in concepts:
        token_ids = [int(i) for i in tokenizer.encode(concept.token, add_special_tokens=False)]
        if not token_ids:
            results.append({"token": concept.token, "feature_index": concept.feature_index, "arms": {},
                            "comparison": None, "reason": "token_empty"})
            continue
        target = token_ids[0]
        baseline = [rank_of(ids, target, None) for ids in prompt_ids]
        dirs = arm_directions(W_U=W_U, token_ids=token_ids, layer=layer, transport=transport,
                              sae_decoder=sae_decoder, feature_index=concept.feature_index)
        arms: Dict[str, Dict[str, Any]] = {}
        for arm in ARMS:
            unit = dirs[arm]["direction"]
            if unit is None:
                arms[arm] = {"status": "missing", "reason": dirs[arm]["missing"], "per_strength": [],
                             "first_separating": None}
                continue
            if progress:
                progress(f"{concept.token}:{arm}")
            per: List[Dict[str, Any]] = []
            for s in grid:
                magnitude = s * mean_norm
                v_arm = unit.to(torch.float32) * magnitude
                v_ctl = control_unit.to(torch.float32) * magnitude  # the SAME norm, a random direction
                rec = {"arm": arm, "layer": layer, "strength": s, "concept": concept.token}
                trials = [Trial(prompt=prompts[i], baseline_rank=baseline[i],
                                intervened_rank=rank_of(ids, target, v_arm, {**rec, "role": "arm"}),
                                control_rank=rank_of(ids, target, v_ctl, {**rec, "role": "control"}))
                          for i, ids in enumerate(prompt_ids)]
                summary = CausalReport(trials=trials, target_token=concept.token, primitive="additive",
                                       layers=[layer], strength=s).summary()
                ce = mean_ce(v_arm, {**rec, "role": "arm_ce"}) - clean_ce
                ce_ctl = mean_ce(v_ctl, {**rec, "role": "control_ce"}) - clean_ce
                per.append({
                    "strength": s, "added_norm": magnitude,
                    "effect": {"top1": summary["intervened_top1"], "top5": summary["intervened_top5"]},
                    "control": {"top1": summary["control_top1"], "top5": summary["control_top5"]},
                    "baseline": {"top1": summary["baseline_top1"], "top5": summary["baseline_top5"]},
                    "excess_top1_over_control": summary["excess_top1_over_control"],
                    "excess_top5_over_control": summary["excess_top5_over_control"],
                    "separated_from_control": summary["separated_from_control"],
                    "separation_attainable": summary["separation_attainable"],
                    "ce_increase": ce, "control_ce_increase": ce_ctl,
                })
            arms[arm] = {"status": "ran", "reason": None, "per_strength": per, "first_separating": first_separating(per)}
        results.append({"token": concept.token, "token_ids": token_ids, "feature_index": concept.feature_index,
                        "arms": arms, **compare(arms)})
    return {
        "hook": HOOK_SITE, "layer": layer, "grid": grid, "mean_residual_norm": mean_norm, "clean_ce": clean_ce,
        "control": {"construction": "build_control(k=1, seed) unit direction at the arm's norm", "seed": int(seed)},
        "n_prompts": len(prompts), "n_neutral": len(neutral), "concepts": results,
    }
