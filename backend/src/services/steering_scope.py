"""Steering scope, sign and range rules (057, ENH-018; FTDD sections 4.2 and 8, FTID section 5).

One function per rule (057 IC-3). Push 057-A publishes the steering documents and their case file, so the rules
the documents state live here first: `effective_signed_strength` (the sign rule) and `check_range` (the bound).
Phase C (FTASKS 8.0) wires them into the seven entry points of FR-057.17 (`check_members_range`, the one place
an entry point asks) and the steering hooks, and adds the scope mask (`ScopeTracker`), the control arms
(`control_arm_vector`), the relative push (`HNormMeter`, `relative_push`) and the layout refusal (`check_layout`).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

#: Scopes a document may name. `image_token` is reserved for 065 (ENH-007) and refused until then.
SCOPES = ("all", "generated", "image_token")
SERVED_SCOPES = ("all", "generated")
#: The one strength unit served in this version; `residual_norm_relative` is reserved for 065.
STRENGTH_UNITS = ("raw_decoder_absolute", "residual_norm_relative")
SERVED_STRENGTH_UNITS = ("raw_decoder_absolute",)
#: The bound on |strength| x intensity_range[1] (BRD E3; to be measured by `relative-strength-study`).
EFFECTIVE_BOUND = 300.0
BOUND_SOURCE = {"kind": "to_be_measured", "ref": "relative-strength-study"}
#: Name of the sign rule the documents state (`steering.sign_rule`). Built from parts: the frozen kind prefix.
SIGN_RULE = "mi" + "studio.steering-sign/1"


class SteeringRefusal(ValueError):
    """A steering document or request refused with one of the `math fixes` codes (core/error_codes.py)."""

    def __init__(self, code: str, message: str, **facts):
        # The code leads the text, so a task that fails with it (a steering hook's refusal) reports the code.
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message
        self.facts = facts

    def detail(self) -> dict:
        return {"code": self.code, "message": self.message, **self.facts}


def effective_signed_strength(strength: float, sign: int, *, version: int) -> float:
    """The signed strength a member steers with.

    * v2 (`mistudio.steering-sign/1`): the strength carries its own sign and `sign` must agree with it (0 counts
      as +1); a disagreement refuses `steering_sign_conflict`.
    * v1 (directional reading, finding N-4): `sign = -1` means "push the other way", so the effective value is
      `-|strength|`; `sign = 1` keeps the strength as stored. Before 057, `sign x strength` turned a member stored
      as (-50, -1) into +50.
    """
    s = float(strength)
    if version >= 2:
        declared = 1 if s >= 0 else -1
        if int(sign) != declared:
            raise SteeringRefusal(
                "steering_sign_conflict",
                f"member sign {int(sign)} disagrees with the sign of its strength {s}",
                strength=s, sign=int(sign),
            )
        return s
    return -abs(s) if int(sign) == -1 else s


@dataclass
class RangeCheck:
    hi: float
    bound: float
    effective: list = field(default_factory=list)


def check_range(strengths: Sequence[float], intensity_range: Optional[Sequence[float]],
                *, bound: float = EFFECTIVE_BOUND) -> RangeCheck:
    """Refuse when any member's |strength| x hi exceeds `bound`; exactly `bound` passes.

    `hi` is `intensity_range[1]`, or 1.0 when the document has no range. Nothing is clamped: a clamp of one
    member of a cluster turns the cluster's direction.
    """
    hi = float(intensity_range[1]) if intensity_range else 1.0
    over = [(i, float(s)) for i, s in enumerate(strengths) if abs(float(s)) * hi > bound]
    if over:
        raise SteeringRefusal(
            "steering_strength_out_of_range",
            f"{len(over)} member(s) exceed |strength| x {hi} <= {bound}",
            members=[{"index": i, "strength": s, "effective": abs(s) * hi} for i, s in over],
            bound=bound, hi=hi,
        )
    return RangeCheck(hi=hi, bound=bound, effective=[float(s) for s in strengths])


def check_scope(scope: object, *, version: int = 2) -> str:
    """The scope a document or request names, refused when unknown or reserved."""
    if scope not in SERVED_SCOPES:
        raise SteeringRefusal("steering_scope_not_supported", f"steering scope {scope!r} is not served",
                              scope=scope, served=list(SERVED_SCOPES))
    if version < 2 and scope != "all":
        raise SteeringRefusal("steering_scope_not_expressible_in_v1",
                              f"a v1 document cannot carry scope {scope!r}", scope=scope)
    return scope  # type: ignore[return-value]


def check_unit(unit: object) -> str:
    if unit not in SERVED_STRENGTH_UNITS:
        raise SteeringRefusal("steering_unit_not_supported", f"strength unit {unit!r} is not served",
                              unit=unit, served=list(SERVED_STRENGTH_UNITS))
    return unit  # type: ignore[return-value]


#: Sensing threshold defaults the steering cases carry (miServer 049 owns the rule, miServer F-11; to be measured by
#: `sensing-floor-study`). The capture worker reads them through this function from phase B (FTASKS 6.9).
SENSING_EPSILON = 0.1
SENSING_FLOOR = 0.01
SENSING_SOURCE = {"kind": "to_be_measured", "ref": "sensing-floor-study"}


def sensing_threshold(max_activation: Optional[float], *, epsilon: float = SENSING_EPSILON,
                      floor: float = SENSING_FLOOR) -> float:
    """theta = max(floor, epsilon * max). A missing or non-positive maximum refuses `sensing_threshold_missing`
    (FR-057.49): the floor is not a stand-in for a maximum nobody measured."""
    if max_activation is None or not float(max_activation) > 0:
        raise SteeringRefusal("sensing_threshold_missing", "no positive probe maximum to set the threshold from",
                              max_activation=max_activation)
    return max(float(floor), float(epsilon) * float(max_activation))


# ── Range at the entry points (FR-057.17) ──────────────────────────────────────────────────────────────────────────


def member_pairs(members) -> list[tuple[float, int]]:
    """(strength, sign) of each stored member: a profile's members, or a circuit's (`feature`, `expanded_members`)."""
    out: list[tuple[float, int]] = []
    for m in members or []:
        m = m if isinstance(m, dict) else (m.model_dump() if hasattr(m, "model_dump") else dict(m))
        if "member_kind" in m or "feature" in m or "expanded_members" in m:
            inner = [m.get("feature")] if (m.get("member_kind") or "feature_ref") == "feature_ref" \
                else list(m.get("expanded_members") or [])
            out.extend(member_pairs([x for x in inner if x]))
            continue
        out.append((float(m.get("strength") or 0.0), int(m.get("sign", 1) or 1)))
    return out


def intensity_range_of(budget) -> Optional[Sequence[float]]:
    if budget is None:
        return None
    b = budget if isinstance(budget, dict) else (budget.model_dump() if hasattr(budget, "model_dump") else {})
    return b.get("intensity_range") or None


def check_members_range(members, budget, *, version: int = 1) -> RangeCheck:
    """The range rule for stored members under the sign rule of their document version. Every entry point of
    FR-057.17 calls this once; it calls `check_range` once."""
    eff = [effective_signed_strength(s, sg, version=version) for s, sg in member_pairs(members)]
    return check_range(eff, intensity_range_of(budget))


def http_refusal(exc: SteeringRefusal):
    """The HTTP answer of a refusal: its registered status and `{code, message, facts}`."""
    from fastapi import HTTPException

    from ..core.error_codes import CODES

    entry = CODES.get(exc.code)
    status = entry.statuses[0] if entry else 422
    return HTTPException(status_code=status, detail=exc.detail())


# ── Layout (FR-057.23) ─────────────────────────────────────────────────────────────────────────────────────────────


def check_layout(hidden) -> None:
    """A steering hook steers a [batch, seq, d_model] hidden state and nothing else: anything else refuses instead of
    returning the output unsteered (X47)."""
    if getattr(hidden, "dim", None) is None or hidden.dim() != 3:
        raise SteeringRefusal("layout_not_supported",
                              f"the steering hook received a hidden state of shape {tuple(getattr(hidden, 'shape', ()))};"
                              " it steers [batch, seq, d_model] only",
                              shape=list(getattr(hidden, "shape", ())))


# ── Scope (FR-057.16; FTID section 5, trap T5) ─────────────────────────────────────────────────────────────────────


def scope_positions(scope: str, positions, prompt_len):
    """bool [batch, seq]: which absolute positions the scope steers. `generated` = at or after the prompt length."""
    import torch

    if scope == "all":
        return torch.ones_like(positions, dtype=torch.bool)
    if scope == "generated":
        return positions >= prompt_len[:, None]
    raise SteeringRefusal("steering_scope_not_supported", f"steering scope {scope!r} is not served",
                          scope=scope, served=list(SERVED_SCOPES))


class ScopeTracker:
    """Absolute positions of each forward a hook sees during one generation.

    A prefill (or an uncached forward, which recomputes the whole sequence) starts at position 0; a cached decode
    step (one token) continues where the last forward ended. `begin(prompt_len)` is called by the caller at the
    start of every generation (trap T5: without it a second prompt under `generated` would use the first prompt's
    length). Without a `begin`, the first forward's length is taken as the prompt length.
    """

    def __init__(self, scope: str = "all"):
        self.scope = check_scope(scope)
        self.prompt_len: Optional[int] = None
        self.next_pos = 0

    def begin(self, prompt_len: Optional[int]) -> None:
        self.prompt_len = None if prompt_len is None else int(prompt_len)
        self.next_pos = 0

    def advance(self, seq_len: int) -> int:
        """The absolute start of this forward, and move past it."""
        start = self.next_pos if (seq_len == 1 and self.next_pos > 0) else 0
        if self.prompt_len is None:
            self.prompt_len = int(seq_len)
        self.next_pos = start + int(seq_len)
        return start

    def mask(self, hidden):
        """None under `all` (the caller keeps today's exact expression, IC-4), else bool [batch, seq]."""
        import torch

        batch, seq_len = int(hidden.shape[0]), int(hidden.shape[1])
        start = self.advance(seq_len)
        if self.scope == "all":
            return None
        pos = torch.arange(start, start + seq_len, device=hidden.device).unsqueeze(0).expand(batch, -1)
        plen = torch.full((batch,), int(self.prompt_len or 0), device=hidden.device)
        return scope_positions(self.scope, pos, plen)


def add_scoped(hidden, delta, mask) -> None:
    """`hidden += delta` at the scoped positions, in place. `mask` None (scope `all`) keeps today's expression."""
    if mask is None:
        hidden.add_(delta)
    else:
        hidden.add_(mask.unsqueeze(-1).to(hidden.dtype) * delta)


def begin_scope_trackers(model, prompt_len: int) -> int:
    """Call `begin(prompt_len)` on every tracker a registered hook of `model` carries (attribute `scope_tracker`).
    Returns how many it reset. The generation helpers call it before each `generate` (trap T5)."""
    n = 0
    modules = model.modules() if hasattr(model, "modules") else []
    for module in modules:
        for fn in list(getattr(module, "_forward_hooks", {}).values()):
            tracker = getattr(fn, "scope_tracker", None)
            if tracker is None:
                continue
            begin = getattr(fn, "begin", None)
            (begin if callable(begin) else tracker.begin)(prompt_len)
            n += 1
    return n


# ── Control arms (FR-057.22; Q12) ──────────────────────────────────────────────────────────────────────────────────

REVERSED = "reversed_direction"
RANDOM_SAME_NORM = "random_direction_same_norm"
#: Seeds of the random arm (arXiv 2612.08118: "at least two").
CONTROL_SEEDS = (0, 1)
#: The arms a run with controls on adds, in order: (name, seed).
DEFAULT_ARMS: tuple[tuple[str, Optional[int]], ...] = ((REVERSED, None),) + tuple(
    (RANDOM_SAME_NORM, s) for s in CONTROL_SEEDS)


def reversed_direction(v):
    return -v


def random_direction_same_norm(v, seed: int, layer: int):
    """‖v‖ times a seeded unit Gaussian direction (seed and layer fix the generator)."""
    import torch

    gen = torch.Generator().manual_seed(int(seed) * 1_000_003 + int(layer))
    g = torch.randn(tuple(v.shape), generator=gen, dtype=torch.float64)
    out = g * (v.detach().to(torch.float64).norm() / g.norm())
    return out.to(device=v.device, dtype=v.dtype)


def control_arm_vector(arm: str, seed: Optional[int], v, layer: int):
    if arm == REVERSED:
        return reversed_direction(v)
    if arm == RANDOM_SAME_NORM:
        return random_direction_same_norm(v, int(seed or 0), layer)
    raise ValueError(f"unknown control arm {arm!r}")


def arms_for(controls: bool) -> list[tuple[str, Optional[int]]]:
    return list(DEFAULT_ARMS) if controls else []


# ── Relative push (FR-057.20, .21; FTDD 4.5) ───────────────────────────────────────────────────────────────────────

#: A decoder column whose norm is off unit by more than this is flagged (display flag, not a gate).
NONUNIT_TOLERANCE = 0.1
NONUNIT_FLAG = "nonunit_decoder"


class HNormMeter:
    """Mean ‖h_p‖ at a hook over the positions a scope selects, on the UNSTEERED arm. Each absolute position counts
    once (an uncached generation recomputes earlier positions on every step)."""

    def __init__(self, scope: str = "all", layer: int = 0):
        self.scope_tracker = ScopeTracker(scope)
        self.layer = int(layer)
        self.total = 0.0
        self.count = 0
        self._seen_upto = 0

    def __call__(self, module, inp, output):
        import torch

        hidden = output[0] if isinstance(output, tuple) else output
        if getattr(hidden, "dim", lambda: 0)() != 3:
            return output
        t = self.scope_tracker
        seq_len = int(hidden.shape[1])
        start = t.advance(seq_len)
        if start == 0 and seq_len < self._seen_upto and seq_len > 1:
            self._seen_upto = 0  # a new generation without begin()
        with torch.no_grad():
            pos = torch.arange(start, start + seq_len, device=hidden.device)
            keep = pos >= self._seen_upto
            if t.scope == "generated":
                keep = keep & (pos >= int(t.prompt_len or 0))
            if bool(keep.any()):
                norms = hidden[:, keep, :].detach().to(torch.float64).norm(dim=-1)
                self.total += float(norms.sum())
                self.count += int(norms.numel())
        self._seen_upto = max(self._seen_upto, start + seq_len)
        return output

    def begin(self, prompt_len: Optional[int]) -> None:
        self.scope_tracker.begin(prompt_len)
        self._seen_upto = 0

    @property
    def mean(self) -> Optional[float]:
        return self.total / self.count if self.count else None


def relative_push(features: Sequence[tuple[int, float, Any]], h_norm_mean: Optional[float], *, layer: int,
                  scope: str, n_positions: int) -> dict:
    """`features` = (feature_idx, coefficient, decoder column). The coefficient is the one the hook applies
    (dial x signed strength; the service hook's `multiplier - 1`, trap T7).

    relative_push = ‖Σ c_i d_i‖ / h_norm_mean; per feature |c_i|·‖d_i‖ / h_norm_mean; a column with
    |‖d‖ − 1| > 0.1 is flagged `nonunit_decoder`, and the true norm is used either way."""
    import torch

    v = None
    rows = []
    flags: list[str] = []
    for idx, coeff, col in features:
        col64 = col.detach().to(torch.float64)
        dnorm = float(col64.norm())
        v = coeff * col64 if v is None else v + coeff * col64
        nonunit = round(abs(dnorm - 1.0), 6) > NONUNIT_TOLERANCE  # 1.1 is inside
        if nonunit and NONUNIT_FLAG not in flags:
            flags.append(NONUNIT_FLAG)
        rows.append({"feature_idx": int(idx), "coefficient": float(coeff), "decoder_norm": dnorm,
                     "delta_norm": abs(float(coeff)) * dnorm,
                     "relative_push": (abs(float(coeff)) * dnorm / h_norm_mean) if h_norm_mean else None,
                     "nonunit_decoder": nonunit})
    vnorm = float(v.norm()) if v is not None else 0.0
    return {"layer": int(layer), "scope": scope, "h_norm_mean": h_norm_mean, "n_positions": int(n_positions),
            "delta_norm": vnorm, "relative_push": (vnorm / h_norm_mean) if h_norm_mean else None,
            "features": rows, "flags": flags,
            "source": "unsteered_arm" if h_norm_mean else "not_measured"}
