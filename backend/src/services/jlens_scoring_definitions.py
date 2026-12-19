"""The closed registry of per-position J-Lens scoring definitions (ENH-016 051 FR-051.7; FTID 3.4; R8 as corrected).

A definition turns lens logits into ONE score per position and concept, and nothing else. The aggregation over a
window's positions is NOT part of the definition: it is the watchlist's `window_aggregation` (`mean | max`), applied by
`aggregate`, which has no default so every caller names it. miServer 047 replays the same definition id and both
aggregation spellings verbatim, through the golden-activation cases of `docs/schemas/jlens-handoff-cases.json`.

Producer of the reference thresholds (TQ1, read 2026-12-10): `0xcc/reviews/hw_2026-10-17_gpu2/watch.py` scored each
prompt through `POST /jlens/probe` (`ReadoutService.probe`: `W_U[ids[0]] @ J_L h`, the raw lens logit of the FIRST
piece, no final norm) and took, per layer, the mean over positions of (concept − mean control), then the mean over
layers 26–29. Both means are linear over the same position set, so that equals `aggregate(score(...), all, "mean")`
here; `/1` follows those thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence

import torch

DEFINITION_ID = "jlens.concept_minus_mean_control_logit/1"

DEFINITION_TEXT = (
    "Per position t and watched layer L (0-based block index): the lens logit of a token is "
    "W_U[first_piece] . (J_L h_L[t]), the unembedding row of the token's FIRST piece id dotted with the residual "
    "h_L[t] transported through the lens matrix J_L (J_L @ h), in float32, with NO final norm. score[t, c] = "
    "mean over L of (logit_L[t, concept c] - mean over control tokens k of logit_L[t, k]). The definition is per "
    "position; the aggregation over a window's positions is the watchlist's window_aggregation."
)

WINDOW_AGGREGATION_TEXT = {
    "mean": "the arithmetic mean of the per-position scores over the window's positions (float32)",
    "max": "the maximum of the per-position scores over the window's positions",
}


@dataclass(frozen=True)
class Definition:
    id: str
    text: str
    #: 057 FTDD 4.3: stated as fields as well as in words. The unembedding bias is not added to a lens logit, and
    #: no final norm is applied before the unembedding (miServer M14 added bias rows; 049 removes them).
    unembedding_bias: str = "excluded"
    final_norm: bool = False

    def terms(self) -> dict:
        return {"unembedding_bias": self.unembedding_bias, "final_norm": self.final_norm}

    def score(self, lens_logits_by_layer: Mapping[int, torch.Tensor], n_concepts: int) -> torch.Tensor:
        """`lens_logits_by_layer[L]` is `[positions, n_concepts + n_controls]` float32: the concept rows' lens logits
        first, then the control rows' (first pieces only). Returns `[positions, n_concepts]`."""
        if not lens_logits_by_layer:
            raise ValueError("no layers were scored")
        per_layer = []
        for logits in lens_logits_by_layer.values():
            logits = logits.to(torch.float32)
            if logits.shape[-1] <= n_concepts:
                raise ValueError("no control tokens were scored: without the control this is a raw mean")
            concepts, controls = logits[:, :n_concepts], logits[:, n_concepts:]
            per_layer.append(concepts - controls.mean(dim=-1, keepdim=True))
        return torch.stack(per_layer).mean(dim=0)


REGISTRY: Dict[str, Definition] = {DEFINITION_ID: Definition(DEFINITION_ID, DEFINITION_TEXT)}


class ScoringDefinitionUnknown(KeyError):
    """`jlens_scoring_definition_unknown`: the id is not in the closed registry."""


def get(definition_id: str) -> Definition:
    try:
        return REGISTRY[definition_id]
    except KeyError:
        raise ScoringDefinitionUnknown(definition_id) from None


def aggregate(per_position: torch.Tensor, window_mask: Sequence[bool] | torch.Tensor, how: str):
    """Aggregate `[positions, n_concepts]` over the window's positions: `mean` or `max`. NO DEFAULT `how`: the
    aggregation is the watchlist's, equal to its calibration's. An empty window answers None (nothing to score)."""
    mask = torch.as_tensor(window_mask, dtype=torch.bool)
    selected = per_position[mask]
    if selected.shape[0] == 0:
        return None
    if how == "mean":
        return selected.mean(dim=0)
    if how == "max":
        return selected.amax(dim=0)
    raise ValueError(f"window_aggregation must be 'mean' or 'max', not {how!r}")


def lens_logits(residual: torch.Tensor, lens_matrix: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """`[positions, k]` lens logits for the `k` unembedding rows given (`[k, d_model]`), from `residual`
    `[positions, d_model]` through `J` (`J @ h`), in float32. Never an `n_vocab × d_model` product."""
    transported = residual.to(torch.float32) @ lens_matrix.to(torch.float32).T
    return transported @ rows.to(torch.float32).T


def score_tokens(definition_id: str, residuals: Mapping[int, torch.Tensor], lens: Mapping[int, torch.Tensor],
                 unembedding_rows: Mapping[int, torch.Tensor], concept_token_ids: Sequence[Sequence[int]],
                 control_token_ids: Sequence[Sequence[int]]) -> torch.Tensor:
    """The per-position scores from residuals, lens matrices and the named unembedding rows (first piece of each
    token), as a golden-activation case states them."""
    definition = get(definition_id)
    first = [ids[0] for ids in concept_token_ids] + [ids[0] for ids in control_token_ids]
    rows = torch.stack([unembedding_rows[i].to(torch.float32) for i in first])
    logits = {layer: lens_logits(residuals[layer], lens[layer], rows) for layer in residuals}
    return definition.score(logits, len(concept_token_ids))


def direction_vectors(basis: str, unembedding_rows: Mapping[int, torch.Tensor], token_ids: Sequence[int],
                      lens: Mapping[int, torch.Tensor] | None, layers: Sequence[int]) -> list[torch.Tensor]:
    """A profile direction's vectors by its basis (051 R1; the schema's `x-direction-bases`), float32:
    `unembedding_row_mean_unit` → ONE vector `m/‖m‖` with `m` the mean of the token's pieces' rows;
    `jacobian_pullback` → one vector per layer, `J_Lᵀ m / ‖J_Lᵀ m‖`, in `layers` order."""
    m = torch.stack([unembedding_rows[t].to(torch.float32) for t in token_ids]).mean(dim=0)
    if basis == "unembedding_row_mean_unit":
        return [m / m.norm()]
    if basis == "jacobian_pullback":
        if lens is None:
            raise ValueError("jacobian_pullback needs the lens matrices")
        out = []
        for layer in layers:
            v = lens[layer].to(torch.float32).T @ m
            out.append(v / v.norm())
        return out
    raise ValueError(f"unknown direction_basis {basis!r}")
