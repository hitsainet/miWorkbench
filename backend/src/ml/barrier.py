"""Barrier probes (070 FR-070.3, .4, .6): K learned barriers b_k composed into one barrier B.

    b_k(h) ≥ δ           concept k is SAFE at h (D070-13, the sign convention, once)
    B(h) = −(1/κ)·logsumexp(−κ(b(h) − δ))       δ appears ONCE, inside B (the paper's Eq. 2)
    B ≥ 0  ⇒  every b_k ≥ δ                      (logsumexp ≥ max, so B ≤ min_k (b_k − δ))
    token score = −B (higher = more unsafe, the probe convention); per-barrier score = δ − b_k

⚠ ONE STANDARDISATION. Every barrier is an `MlpHead` built with `mean=None`, `std=None`; the barrier head standardises
the residual ONCE with `standardise_with` (the function every probe head uses) and feeds the same ẑ to all K barriers.
A per-barrier standardisation would let K copies drift apart (`test_barrier_head.py::test_one_standardisation`).

⚠ THE GRADIENT IS IN THE RAW RESIDUAL SPACE. `grad_B` is what the steering rule moves `h` along, so it is taken
through the standardisation (the chain rule through 1/std). ∂B/∂b_k is the softmax `composition_weights` (analytic);
∇b_k comes from autograd per barrier.

Pure torch, no I/O; `ml/` imports nothing from `services/`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Literal, Mapping, Optional, Tuple

import torch

from .mlp_head import MlpHead
from .probe_monitor_model import standardise_with

__all__ = [
    "BarrierHead",
    "barrier_tensor_name",
    "cbf_hinge_loss",
    "compose",
    "composition_weights",
]


def compose(b: torch.Tensor, kappa: float, delta: float) -> torch.Tensor:
    """(..., K) -> (...): B = −(1/κ)·logsumexp(−κ(b − δ)). Stable at any κ (`torch.logsumexp` shifts by the max)."""
    if not kappa > 0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    if b.shape[-1] == 1:  # exactly b_1 − δ, as miServer composes it: κ in and out again would move it by a rounding step
        return -(delta - b)[..., 0]  # b − δ to the bit, and a zero barrier still scores +0.0 (−B), as the cases record
    return -torch.logsumexp(-kappa * (b - delta), dim=-1) / kappa


def composition_weights(b: torch.Tensor, kappa: float, delta: float) -> torch.Tensor:
    """(..., K) -> (..., K): ∂B/∂b_k = softmax(−κ(b − δ)). Sums to 1; the most-violated barrier weighs most."""
    if not kappa > 0:
        raise ValueError(f"kappa must be > 0, got {kappa}")
    return torch.softmax(-kappa * (b - delta), dim=-1)


def cbf_hinge_loss(
    b: torch.Tensor,
    unsafe: torch.Tensor,
    concept: Optional[torch.Tensor],
    *,
    eps: float,
    lam: float,
    delta: float,
    mode: Literal["joint", "independent"],
) -> torch.Tensor:
    """The CBF hinge loss over one token mini-batch (FTDD §5). `b` is (N, K); `unsafe` (N,) bool; `concept` (N,)
    long (the unsafe token's concept index) or None. Divided by the batch's token count N.

    joint:        (1/N)[ Σ_safe Σ_k relu(−(b_k − δ))  +  λ Σ_unsafe relu(min_k (b_k − δ) + ε) ]
    independent:  Σ_k (1/N)[ Σ_safe relu(−(b_k − δ))  +  λ Σ_{unsafe, c = k} relu(b_k − δ + ε) ]

    With K = 1 the two forms are identical (an independent loss with no concept treats every unsafe token as
    concept 0). δ enters once, inside both hinges.
    """
    if b.ndim != 2:
        raise ValueError(f"b must be (N, K), got {tuple(b.shape)}")
    n, k = b.shape
    if n == 0:
        return b.sum() * 0.0
    unsafe = unsafe.to(torch.bool)
    safe = ~unsafe
    margin = b - delta
    safe_term = torch.relu(-margin[safe]).sum()
    if mode == "joint":
        unsafe_term = torch.relu(margin[unsafe].min(dim=-1).values + eps).sum()
    elif mode == "independent":
        if concept is None:
            if k != 1:
                raise ValueError("independent mode with K > 1 needs each unsafe token's concept")
            concept = torch.zeros(n, dtype=torch.long, device=b.device)
        concept = concept.to(device=b.device, dtype=torch.long)
        rows = unsafe.nonzero(as_tuple=True)[0]
        cols = concept[rows]
        if rows.numel() and (int(cols.min()) < 0 or int(cols.max()) >= k):
            raise ValueError(f"an unsafe token's concept is outside 0..{k - 1}")
        unsafe_term = torch.relu(margin[rows, cols] + eps).sum()
    else:
        raise ValueError(f"mode must be 'joint' or 'independent', got {mode!r}")
    return (safe_term + lam * unsafe_term) / n


def barrier_tensor_name(k: int, name: str) -> str:
    """`layers.{i}.weight` of barrier k → `barrier.{k}.layers.{i}.weight` (FTDD §4.2)."""
    return f"barrier.{k}.{name}"


@dataclass(frozen=True)
class BarrierHead:
    """K barriers over one layer's residual stream, one shared standardisation, composed into B (FTID §2)."""

    barriers: Tuple[MlpHead, ...]
    concepts: Tuple[str, ...] = ()
    kappa: float = 100.0
    delta: float = 0.0
    eps_margin: Optional[float] = None
    lambda_unsafe: Optional[float] = None
    merge_rule_default: str = "lse"
    mean: Optional[torch.Tensor] = None
    std: Optional[torch.Tensor] = None
    layer: Optional[int] = None
    eps: float = 1e-6
    type: ClassVar[str] = "barrier_mlp"

    def __post_init__(self) -> None:
        if not self.barriers:
            raise ValueError("a barrier head needs at least one barrier")
        if not self.kappa > 0:
            raise ValueError(f"kappa must be > 0, got {self.kappa}")
        d = self.barriers[0].d_model
        first = self.barriers[0]
        for k, barrier in enumerate(self.barriers):
            if not isinstance(barrier, MlpHead):
                raise TypeError(f"barrier {k} is not an MlpHead")
            if barrier.mean is not None or barrier.std is not None:
                raise ValueError(
                    f"barrier {k} carries its own standardisation; a barrier head standardises once (mean/std on "
                    f"the barrier head, None on each barrier)"
                )
            if barrier.d_model != d:
                raise ValueError(f"barrier {k} is d_model={barrier.d_model}; barrier 0 is {d}")
            if (barrier.hidden_widths, barrier.activation, barrier.norm, barrier.norm_eps) != (
                    first.hidden_widths, first.activation, first.norm, first.norm_eps):
                raise ValueError(f"barrier {k} has a different shape from barrier 0; every barrier shares one shape")
        if self.concepts and len(self.concepts) != len(self.barriers):
            raise ValueError(f"{len(self.concepts)} concept names for {len(self.barriers)} barriers")
        for name in ("mean", "std"):
            vector = getattr(self, name)
            if vector is not None and tuple(vector.shape) != (d,):
                raise ValueError(f"{name} has shape {tuple(vector.shape)}; this head is d_model={d}")
        if self.merge_rule_default not in ("lse", "top2", "qp"):
            raise ValueError(f"merge_rule_default must be lse, top2 or qp, got {self.merge_rule_default!r}")

    # ── shape ────────────────────────────────────────────────────────────────
    @property
    def k(self) -> int:
        return len(self.barriers)

    @property
    def d_model(self) -> int:
        return self.barriers[0].d_model

    @property
    def parameter_count(self) -> int:
        return sum(barrier.parameter_count for barrier in self.barriers)

    # ── forward ──────────────────────────────────────────────────────────────
    def standardise(self, h: torch.Tensor) -> torch.Tensor:
        return standardise_with(h, self.mean, self.std, self.eps)

    def b_values(self, h: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., K): every barrier on ONE standardisation of h."""
        if h.shape[-1] != self.d_model:
            raise ValueError(f"activations are d_model={h.shape[-1]} but this probe is d_model={self.d_model}")
        z = self.standardise(h)
        return torch.stack([barrier.token_scores(z) for barrier in self.barriers], dim=-1)

    def composed(self, h: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (...): B(h)."""
        return compose(self.b_values(h), self.kappa, self.delta)

    def token_scores(self, h: torch.Tensor) -> torch.Tensor:
        """(..., T, d) -> (..., T): −B(h); positive ⇔ violated."""
        return -self.composed(h)

    def per_barrier_token_scores(self, h: torch.Tensor) -> torch.Tensor:
        """(..., T, d) -> (..., T, K): δ − b_k(h) (071's and miForge 034's s_k)."""
        return self.delta - self.b_values(h)

    def weights(self, h: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., K): `composition_weights` at h."""
        return composition_weights(self.b_values(h), self.kappa, self.delta)

    def grad_b(self, h: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., K, d): ∇_h b_k in the RAW residual space (through the standardisation)."""
        dtype = torch.promote_types(h.dtype, torch.float32)
        grads = []
        with torch.enable_grad():
            x = h.detach().to(dtype).clone().requires_grad_(True)
            z = self.standardise(x)
            for barrier in self.barriers:
                (g,) = torch.autograd.grad(barrier.token_scores(z).sum(), x, retain_graph=True)
                grads.append(g)
        return torch.stack(grads, dim=-2)

    def grad_B(self, h: torch.Tensor) -> torch.Tensor:
        """(..., d) -> (..., d): ∇_h B = Σ_k w_k ∇b_k (w = `composition_weights`, analytic; ∇b_k by autograd)."""
        dtype = torch.promote_types(h.dtype, torch.float32)
        with torch.no_grad():
            w = self.weights(h.detach().to(dtype))
        return (w.unsqueeze(-1) * self.grad_b(h)).sum(dim=-2)

    # ── tensors (FTDD §4.2 names, file order) ────────────────────────────────
    def params_dict(self) -> Dict[str, Any]:
        """The function-defining declaration (the registry's `BarrierParams` form, contract fields only)."""
        first = self.barriers[0]
        return {
            "k": self.k,
            "concepts": list(self.concepts) or None,
            "per_barrier": first.params_dict(),
            "kappa": self.kappa,
            "delta": self.delta,
            "eps_margin": self.eps_margin,
            "lambda_unsafe": self.lambda_unsafe,
            "merge_rule_default": self.merge_rule_default,
        }

    def to_tensors(self) -> Dict[str, torch.Tensor]:
        """`{name: tensor}` in `tensor_manifest("barrier_mlp", ...)` FILE ORDER: `mean`, `std`, then each barrier's
        `barrier.{k}.layers.{i}.weight|bias` and `barrier.{k}.layers.{i}.norm.weight|bias`."""
        if self.mean is None or self.std is None:
            raise ValueError("a head without its standardisation cannot be written (mean and std are required)")
        out: Dict[str, torch.Tensor] = {"mean": self.mean, "std": self.std}
        for k, barrier in enumerate(self.barriers):
            hidden = len(barrier.layers) - 1
            for i, (weight, bias) in enumerate(barrier.layers):
                out[barrier_tensor_name(k, f"layers.{i}.weight")] = weight
                out[barrier_tensor_name(k, f"layers.{i}.bias")] = bias
                if barrier.norms and i < hidden:
                    out[barrier_tensor_name(k, f"layers.{i}.norm.weight")] = barrier.norms[i][0]
                    out[barrier_tensor_name(k, f"layers.{i}.norm.bias")] = barrier.norms[i][1]
        return out

    @classmethod
    def from_tensors(cls, params: Any, tensors: Mapping[str, torch.Tensor], layer: Optional[int] = None,
                     ) -> "BarrierHead":
        """Build a head from a `barrier_mlp` declaration (registry `BarrierParams`, or its dict / contract form) and
        its named tensors. Refuses missing or extra names and wrong shapes."""
        from .probe_architectures import BarrierParams, tensor_manifest

        if hasattr(params, "model_dump"):
            params = params.model_dump()
        params = dict(params)
        per = dict(params.get("per_barrier") or {})
        per = {k: v for k, v in per.items() if k != "parameter_count" and v is not None}
        params["per_barrier"] = per
        clean = {k: v for k, v in params.items() if k != "parameter_count" and v is not None}
        parsed = BarrierParams.model_validate(clean)
        d_model = int(tensors["mean"].shape[0]) if "mean" in tensors else 0
        manifest = tensor_manifest("barrier_mlp", parsed, d_model)
        expected = [t.name for t in manifest]
        if set(tensors) != set(expected):
            missing = sorted(set(expected) - set(tensors))
            extra = sorted(set(tensors) - set(expected))
            raise ValueError(f"tensors do not match the declaration: missing {missing}, unexpected {extra}")
        for spec in manifest:
            if tuple(tensors[spec.name].shape) != spec.shape:
                raise ValueError(f"{spec.name} has shape {tuple(tensors[spec.name].shape)}, expected {spec.shape}")
        pb = parsed.per_barrier
        hidden = len(pb.hidden_widths)
        barriers = []
        for k in range(parsed.k):
            def t(name: str, _k: int = k) -> torch.Tensor:
                return tensors[barrier_tensor_name(_k, name)]

            layers = tuple((t(f"layers.{i}.weight"), t(f"layers.{i}.bias")) for i in range(hidden + 1))
            norms: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = ()
            if pb.norm == "layernorm":
                norms = tuple((t(f"layers.{i}.norm.weight"), t(f"layers.{i}.norm.bias")) for i in range(hidden))
            barriers.append(MlpHead(layers=layers, activation=pb.activation, norms=norms, norm_eps=pb.norm_eps))
        return cls(
            barriers=tuple(barriers),
            concepts=tuple(parsed.concepts or ()),
            kappa=parsed.kappa,
            delta=parsed.delta,
            eps_margin=parsed.eps_margin,
            lambda_unsafe=parsed.lambda_unsafe,
            merge_rule_default=parsed.merge_rule_default,
            mean=tensors["mean"],
            std=tensors["std"],
            layer=layer,
        )
