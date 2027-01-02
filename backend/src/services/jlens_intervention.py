"""
Intervention primitives over lens directions (BR-016, BR-017, BR-018).

THE ONLY PLACE IN THE J-SPACE ARC THAT PRODUCES A CAUSAL CLAIM. Everything else
observes; this intervenes, and that is why the control requirement below is
absolute rather than advisory.

A RUN WITHOUT ITS CONTROL IS INVALID (BR-018), and that is enforced by making
the result IMPOSSIBLE TO CONSTRUCT without one. `InterventionResult` takes its
control positionally: no default, no Optional, no `validate()` to remember.

The reason is that the failure mode here is social rather than technical. Under
time pressure the control is the step that gets skipped, and a validating check
is the step that gets bypassed with a flag. An object that cannot be built
without its control cannot be reported without it either.

Every interpretation of an intervention rests on the comparison: moving the
output tells you nothing until you know what moving a RANDOM direction of the
same size does. Making the control optional makes the finding optional.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch

logger = logging.getLogger(__name__)


class Primitive(str, Enum):
    """The four primitives (BR-017). Recorded with every result.

    A run whose primitive is unrecorded cannot be reproduced or compared to
    another run — the parameters are as much a part of the finding as the
    numbers are.
    """

    ADDITIVE = "additive"
    PROJECTIVE_ABLATION = "projective_ablation"
    DYNAMIC_TOPK_ABLATION = "dynamic_topk_ablation"
    COORDINATE_SWAP = "coordinate_swap"


@dataclass(frozen=True)
class ControlSpec:
    """A size-matched random-direction control.

    "A random direction" is not a control; "k random directions from seed s" is.
    Both fields are required: without `k` the control is not size-matched, and
    without `seed` nobody else can reconstruct it.
    """

    k: int
    seed: int
    #: 057 FR-057.29 (T5): orthonormal by QR, not independent Gaussian rows (`ml/random_controls.py`).
    construction: str = "qr_gaussian/1"

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError("a control must be size-matched to the intervention (k > 0)")


@dataclass(frozen=True)
class ClampSpec:
    """Lens coordinates held at their clean-pass values (BR-016).

    Keyed by (position, layer) DELIBERATELY. Clamping a coordinate at some
    positions and not others produces a mediation result that is not about the
    thing it names — the effect leaks through the unclamped positions and is
    reported as the clamped quantity.
    """

    coordinates: Dict[Tuple[int, int], Sequence[int]] = field(default_factory=dict)

    def held_at(self, position: int, layer: int) -> Sequence[int]:
        return self.coordinates.get((position, layer), ())

    @property
    def is_empty(self) -> bool:
        return not self.coordinates


@dataclass
class InterventionResult:
    """An intervention and the control it is meaningless without.

    `control_outcome` is POSITIONAL and has no default. That is the enforcement
    of BR-018: a caller who has not run the control cannot construct a result to
    report. See the module docstring for why this is structural rather than a
    validation step.
    """

    primitive: Primitive
    parameters: Dict[str, object]
    control: ControlSpec
    intervened_outcome: float
    control_outcome: float
    layers: List[int]
    positions: List[int]
    clamp: Optional[ClampSpec] = None

    @property
    def excess_over_control(self) -> float:
        """THE finding. The raw intervened outcome is not one.

        An intervention that moves the output says nothing until compared with
        what a random direction of the same size does.
        """
        return self.intervened_outcome - self.control_outcome


def apply_additive(
    activation: torch.Tensor, direction: torch.Tensor, strength: float
) -> torch.Tensor:
    """Steer along a named direction."""
    return activation + strength * direction


def apply_projective_ablation(
    activation: torch.Tensor, direction: torch.Tensor
) -> torch.Tensor:
    """Remove the activation's component along `direction`.

    Normalised inside rather than assuming a unit vector: an unnormalised
    direction silently scales the ablation by its own magnitude, which looks
    like a stronger effect rather than a bug.
    """
    norm = torch.linalg.norm(direction)
    if norm == 0:
        return activation
    unit = direction / norm
    # `[..., d]`: the component is kept as a trailing axis so a batch of rows
    # ablates row by row.
    return activation - (activation @ unit).unsqueeze(-1) * unit


class DirectionsTooSimilar(ValueError):
    """Raised rather than "swapping" two directions that are the same direction."""


#: Above this cosine the two directions are the same direction for practical
#: purposes, and exchanging their coordinates is a no-op dressed as an
#: intervention. Refused rather than run: a swap that cannot move anything would
#: report a null and invite the reading that the concept does not steer.
MAX_SWAP_COSINE = 0.99


#: The swap's formula, recorded in every `steering_recipe` (ENH-016 B1). Records
#: without `swap_formula` were made with the older unit-projection exchange
#: below, which is exact only for orthogonal pairs.
SWAP_FORMULA = "pseudoinverse"
#: What the offline evidence measured, in the handoff contract's Evidence vocabulary (ENH-016 train fix a).
MEASURED_POSITIONS = "last-per-prompt"


def apply_coordinate_swap(
    activation: torch.Tensor,
    direction_a: torch.Tensor,
    direction_b: torch.Tensor,
    alpha: float = 1.0,
) -> torch.Tensor:
    """EXCHANGE the activation's coordinates along two directions (the paper's swap).

    This is the primitive acting on the RESIDUAL STREAM; `coordinate_swap`
    below acts on a vector of lens coordinates and is a different, unwired
    thing. `activation` is `[..., d]`: one vector, or every row of a batch at
    once.

    THE PSEUDOINVERSE EXCHANGE ('Verbalizable Representations Form a Global
    Workspace', Anthropic 2026). With `V = [a b]` (`d x 2`, columns unit-norm):

        c  = V^+ h                  the coordinates of h in span(V)
        h' = h + V (alpha * sigma(c) - c)

    where `sigma` exchanges the two coordinates. The displacement lies in
    span(V), so the ORTHOGONAL COMPLEMENT OF span(V) IS UNCHANGED, and the new
    coordinates `V^+ h'` are exactly `alpha * (c_b, c_a)` FOR ANY NON-PARALLEL
    PAIR. The earlier unit-projection form, `h + (c_b-c_a) a + (c_a-c_b) b`,
    left cross-talk proportional to `a . b`; lens vectors `J^T u` for related
    tokens are far from orthogonal, so the exact form matters here.

    The directions are unit-normalised first, so their scale never changes the
    result: the coordinates are in units of the unit directions.

    Near-parallel directions are REFUSED: `V` is then ill-conditioned and
    there is nothing to exchange.
    """
    a = direction_a.to(torch.float32)
    b = direction_b.to(torch.float32)
    norm_a = torch.linalg.norm(a)
    norm_b = torch.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        raise ValueError("a zero direction has no coordinate to swap")
    unit_a = a / norm_a
    unit_b = b / norm_b

    cosine = float(torch.abs(unit_a @ unit_b))
    if cosine > MAX_SWAP_COSINE:
        raise DirectionsTooSimilar(
            f"the two directions have cosine {cosine:.4f}; exchanging their "
            "coordinates would move almost nothing. Pick two tokens that "
            "differ."
        )

    V = torch.stack([unit_a, unit_b], dim=1)  # [d, 2]
    V_pinv = torch.linalg.pinv(V)  # [2, d]
    h = activation.to(torch.float32)
    c = h @ V_pinv.T  # [..., 2]
    swapped = alpha * c.flip(-1)
    return (h + (swapped - c) @ V.T).to(activation.dtype)


def control_displacement(
    activation: torch.Tensor, intervened: torch.Tensor, direction: torch.Tensor
) -> torch.Tensor:
    """The NORM-MATCHED CONTROL for any primitive (BR-018).

    For each row, move `activation` along the random unit `direction` by
    exactly the distance the intervention would have moved THAT row:
    `h + r_hat * ||intervened - h||`. Computed on the control arm's own hidden
    state at the same layer and position, with the same basis, primitive and
    formula, so the arms differ only in WHICH way the residual moves, never in
    how far. For an additive steer this is `|strength| * r_hat`, the old
    control exactly; for a swap or an ablation it replaces a random-direction
    swap/ablation whose displacement had nothing to do with the intervention's.
    """
    r = direction.to(torch.float32)
    r = r / torch.linalg.norm(r)
    h = activation.to(torch.float32)
    distance = torch.linalg.norm(intervened.to(torch.float32) - h, dim=-1, keepdim=True)
    return (h + distance * r).to(activation.dtype)


#: Accepted `positions` keywords (ENH-016 B1). "all" is the paper's default.
POSITION_MODES = ("all", "prompt", "last")


def resolve_positions(
    spec, n_tokens: int, special_mask: Optional[Sequence[int]] = None
) -> List[int]:
    """The token positions a perturbation acts at, for one prompt of `n_tokens`.

    * `"all"` (default, the paper's setting): every position.
    * `"prompt"`: the positions of the caller's own text, i.e. every position
      the tokenizer did not add as a special token (a BOS, say). Without a
      special-token mask it is every position.
    * `"last"`: the final position, the one that is scored.
    * a list of ints: those positions; negative indices count from the end.
      An index outside the prompt raises rather than being skipped.
    """
    if spec is None or spec == "all":
        return list(range(n_tokens))
    if spec == "last":
        return [n_tokens - 1]
    if spec == "prompt":
        if special_mask is None:
            return list(range(n_tokens))
        return [i for i in range(n_tokens) if not int(special_mask[i])]
    if isinstance(spec, str):
        raise ValueError(f"positions {spec!r}: one of {list(POSITION_MODES)} or a list of ints")
    out = [int(q) if int(q) >= 0 else n_tokens + int(q) for q in spec]
    bad = [q for q in out if q < 0 or q >= n_tokens]
    if bad:
        raise ValueError(f"positions {list(spec)} fall outside a {n_tokens}-token prompt")
    return out


#: The two bases a token's direction can be built in (ENH-016 B1). Names match
#: what the direction IS; miServer's profile names the unembedding one
#: `unembedding_row_mean_unit` (same vector).
DIRECTION_BASES = ("jacobian_pullback", "unembedding")


def token_direction(
    W_U: torch.Tensor,
    token_ids: Sequence[int],
    basis: str,
    layer: int,
    transport=None,
) -> torch.Tensor:
    """A token's unit direction at `layer`.

    `u` is the MEAN of the unembedding rows over the token's pieces (miServer's
    `jlens_directions.mean_row`, so profiles agree). `unembedding`: `u/||u||`.
    `jacobian_pullback`: the paper's lens vector `v = J_l^T u`, normalised —
    `transport.pullback(u, layer)`, which applies the artifact's recorded
    layer scale (irrelevant after normalising, but the transport is the one
    place that knows the stored matrix is `J/alpha`).
    """
    u = W_U[list(token_ids)].to(torch.float32).mean(dim=0)
    if basis == "unembedding":
        v = u
    elif basis == "jacobian_pullback":
        if transport is None or not hasattr(transport, "pullback"):
            raise ValueError("jacobian_pullback needs a Jacobian lens (artifact_id)")
        v = transport.pullback(u, layer).to(torch.float32)
    else:
        raise ValueError(f"direction_basis {basis!r}: one of {list(DIRECTION_BASES)}")
    norm = torch.linalg.norm(v)
    if norm == 0:
        raise ValueError("the direction is the zero vector; it has no orientation to intervene along")
    # Computed on W_U's device (the readout's); a direction is d_model numbers that are
    # serialised and hooked, so it is returned on the CPU.
    return (v / norm).cpu()


def default_layers_from_band(band_report: Optional[Dict[str, object]]) -> Optional[List[int]]:
    """The workspace band `[workspace_start, motor_start)` from a stored band report.

    None when there is no report or it derived no boundaries: the caller must
    then name `layers` — there is no fallback count (the published bands do not
    transfer between models, BR-002).
    """
    if not band_report:
        return None
    b = band_report.get("boundaries") if isinstance(band_report, dict) else None
    if not b or "workspace_start" not in b or "motor_start" not in b:
        return None
    layers = list(range(int(b["workspace_start"]), int(b["motor_start"])))
    return layers or None


def dynamic_topk_ablation(
    coordinates: torch.Tensor, k: int, clean_pass_topk: Set[int]
) -> torch.Tensor:
    """Ablate the top-k J-space coordinates, EXCLUDING the clean pass's.

    The exclusion is the whole point. Without it this ablates the model's
    ordinary behaviour at that position and reports the consequence as an
    intervention effect — a finding about the technique rather than the model.
    """
    if k <= 0:
        return coordinates
    out = coordinates.clone()
    ranked = torch.argsort(coordinates.abs(), descending=True).tolist()
    ablated = 0
    for idx in ranked:
        if ablated >= k:
            break
        if idx in clean_pass_topk:
            continue
        out[idx] = 0.0
        ablated += 1
    return out


def coordinate_swap(
    coordinates: torch.Tensor, source: int, target: int
) -> torch.Tensor:
    """Replace one coordinate's value with another's."""
    out = coordinates.clone()
    out[target] = coordinates[source]
    return out


def default_swap_layers(n_layers: int) -> int:
    """How many layers a coordinate swap touches by default.

    DERIVED, never a constant (BR-017 v0.2). Swaps oversteer at small scale, so
    a default tuned on a large model applies far too much of the stack to a
    small one — which is the amendment's whole reason for existing. A quarter of
    the stack, floored at one.
    """
    if n_layers <= 0:
        raise ValueError("n_layers must be positive")
    return max(1, n_layers // 4)


def build_control(k: int, seed: int, d_model: int) -> torch.Tensor:
    """`k` size-matched random UNIT directions, mutually orthogonal, reconstructible from `seed`.

    057 FR-057.29 (T5): `random_subspace_same_norm` with unit-norm rows. Independent Gaussian rows were only nearly
    orthogonal (two control rows measured cos −0.165), so a k-direction control was not a random k-subspace."""
    from ..ml.random_controls import random_subspace_same_norm

    spec = ControlSpec(k=k, seed=seed)
    unit_rows = torch.ones(spec.k, d_model) / float(d_model) ** 0.5
    return random_subspace_same_norm(unit_rows, spec.seed)
