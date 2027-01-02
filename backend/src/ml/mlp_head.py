"""The MLP probe head (069 FR-069.5): standardise, hidden blocks, one output unit per token.

    ẑ = standardise_with(h, μ, σ, ε)                      (the SAME function ProbeHead uses)
    a_0 = ẑ;  a_{i+1} = φ(LN_i(W_i a_i + b_i))            (LN_i only when norm == "layernorm")
    s = W_L a_L + b_L                                      (width 1; squeezed to a per-token score)

`φ` is one of `ACTIVATIONS`; `gelu` is the EXACT (erf) form and `gelu_tanh` the approximation. LayerNorm uses the
biased variance, as PyTorch does, with `norm_eps`. The rule that combines per-token scores into a row score is the
unchanged `probe_monitor_model.combine`.

⚠ ONE STANDARDISATION. The head calls `standardise_with`, the function `ProbeHead.standardise` returns, never a
copy: a copied standardisation is how the clamp-vs-zero defect (ProbeHead's docstring) would come back for one head
type only. `test_mlp_head.py::test_training_and_scoring_standardise_identically` pins the identity.

The tensor names and file order are D19's, from `probe_architectures.tensor_manifest`: `to_tensors` and
`from_tensors` follow it exactly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Dict, Mapping, Optional, Tuple

import torch
import torch.nn.functional as F

from .probe_architectures import ACTIVATIONS, C1_ACTIVATIONS, tensor_manifest
from .probe_monitor_model import standardise_with

__all__ = ["ACTIVATIONS", "C1_ACTIVATIONS", "MlpHead", "activation_fn"]


def _gelu_exact(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="none")


def _gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    return F.gelu(x, approximate="tanh")


_FUNCTIONS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "relu": torch.relu,
    "gelu": _gelu_exact,
    "gelu_tanh": _gelu_tanh,
    "silu": F.silu,
}
assert set(_FUNCTIONS) == set(ACTIVATIONS), "every registered activation needs a function"


def activation_fn(name: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """The hidden activation named `name`. Raises on an unknown name rather than defaulting to one."""
    try:
        return _FUNCTIONS[name]
    except KeyError:
        raise ValueError(f"unknown activation {name!r}; known: {', '.join(ACTIVATIONS)}") from None


@dataclass(frozen=True)
class MlpHead:
    """A per-token MLP readout over one layer's residual stream, with its training standardisation."""

    layers: Tuple[Tuple[torch.Tensor, torch.Tensor], ...]   # ((W0 (w1,d), b0 (w1,)), ..., (WL (1,wL), bL (1,)))
    activation: str
    norms: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = ()   # per hidden block (γ, β), or () for no norm
    norm_eps: float = 1e-5
    mean: Optional[torch.Tensor] = None
    std: Optional[torch.Tensor] = None
    layer: Optional[int] = None
    eps: float = 1e-6
    type: ClassVar[str] = "mlp"

    def __post_init__(self) -> None:
        activation_fn(self.activation)
        if len(self.layers) < 2:
            raise ValueError("an mlp head needs at least one hidden layer and an output layer")
        fan_in = None
        for i, (weight, bias) in enumerate(self.layers):
            if weight.ndim != 2 or bias.ndim != 1 or bias.shape[0] != weight.shape[0]:
                raise ValueError(
                    f"layer {i}: weight must be (out, in) and bias (out,), got {tuple(weight.shape)} and "
                    f"{tuple(bias.shape)}"
                )
            if fan_in is not None and weight.shape[1] != fan_in:
                raise ValueError(f"layer {i}: input width {weight.shape[1]} does not chain from {fan_in}")
            fan_in = weight.shape[0]
        if fan_in != 1:
            raise ValueError(f"the last layer must have width 1, got {fan_in}")
        hidden = len(self.layers) - 1
        if self.norms:
            if len(self.norms) != hidden:
                raise ValueError(f"{len(self.norms)} norms given for {hidden} hidden blocks")
            for i, (gamma, beta) in enumerate(self.norms):
                width = self.layers[i][0].shape[0]
                if gamma.shape != (width,) or beta.shape != (width,):
                    raise ValueError(f"norm {i}: gamma and beta must be ({width},)")
        d = self.d_model
        for name in ("mean", "std"):
            vector = getattr(self, name)
            if vector is not None and tuple(vector.shape) != (d,):
                raise ValueError(f"{name} has shape {tuple(vector.shape)}; this head is d_model={d}")
        if not self.norm_eps > 0:
            raise ValueError(f"norm_eps must be > 0, got {self.norm_eps}")

    # ── shape ────────────────────────────────────────────────────────────────
    @property
    def d_model(self) -> int:
        return int(self.layers[0][0].shape[1])

    @property
    def hidden_widths(self) -> Tuple[int, ...]:
        return tuple(int(w.shape[0]) for w, _ in self.layers[:-1])

    @property
    def norm(self) -> str:
        return "layernorm" if self.norms else "none"

    @property
    def parameter_count(self) -> int:
        """Learned parameters, excluding `mean`/`std` (as `probe_architectures.parameter_count`)."""
        count = sum(w.numel() + b.numel() for w, b in self.layers)
        count += sum(g.numel() + b.numel() for g, b in self.norms)
        return int(count)

    # ── forward ──────────────────────────────────────────────────────────────
    def _check(self, activations: torch.Tensor) -> None:
        if activations.shape[-1] != self.d_model:
            raise ValueError(
                f"activations are d_model={activations.shape[-1]} but this probe is d_model={self.d_model}"
            )

    def _blocks(self, activations: torch.Tensor, stop: Optional[int] = None) -> torch.Tensor:
        """Run the hidden blocks; return the output of hidden block `stop` (or of the last one)."""
        self._check(activations)
        phi = activation_fn(self.activation)
        out = standardise_with(activations, self.mean, self.std, self.eps)
        last = len(self.layers) - 1 if stop is None else stop + 1
        for i in range(last):
            weight, bias = self.layers[i]
            out = out @ weight.T + bias
            if self.norms:
                gamma, beta = self.norms[i]
                out = F.layer_norm(out, (out.shape[-1],), gamma, beta, self.norm_eps)
            out = phi(out)
        return out

    def hidden(self, activations: torch.Tensor, index: int) -> torch.Tensor:
        """(..., T, d) -> (..., T, w_index): the unit activations of hidden layer `index` (after φ)."""
        if not 0 <= index < len(self.layers) - 1:
            raise IndexError(f"hidden layer {index} out of range (0..{len(self.layers) - 2})")
        return self._blocks(activations, index)

    def token_scores(self, activations: torch.Tensor) -> torch.Tensor:
        """(..., T, d) -> (..., T). The per-token score, before any rule."""
        weight, bias = self.layers[-1]
        return (self._blocks(activations) @ weight.T + bias).squeeze(-1)

    def grad(self, activations: torch.Tensor) -> torch.Tensor:
        """(..., T, d) -> (..., T, d): ∂score_t/∂h_t in the RAW residual space (through the standardisation).

        Autograd on a detached copy (float32, or float64 when given float64), so a caller's graph and tensor are
        untouched. A degenerate channel gets a zero gradient: the standardisation zeroes it with `torch.where`.
        """
        dtype = torch.promote_types(activations.dtype, torch.float32)
        with torch.enable_grad():
            x = activations.detach().to(dtype).clone().requires_grad_(True)
            scores = self.token_scores(x)
            (grad,) = torch.autograd.grad(scores.sum(), x)
        return grad

    # ── tensors (D19 names, file order) ──────────────────────────────────────
    def params_dict(self) -> Dict[str, Any]:
        return {
            "hidden_widths": list(self.hidden_widths),
            "activation": self.activation,
            "norm": self.norm,
            "norm_eps": self.norm_eps,
        }

    def to_tensors(self) -> Dict[str, torch.Tensor]:
        """The weights as `{name: tensor}` in `tensor_manifest` FILE ORDER."""
        if self.mean is None or self.std is None:
            raise ValueError("a head without its standardisation cannot be written (mean and std are required)")
        out: Dict[str, torch.Tensor] = {"mean": self.mean, "std": self.std}
        hidden = len(self.layers) - 1
        for i, (weight, bias) in enumerate(self.layers):
            out[f"layers.{i}.weight"] = weight
            out[f"layers.{i}.bias"] = bias
            if self.norms and i < hidden:
                out[f"layers.{i}.norm.weight"] = self.norms[i][0]
                out[f"layers.{i}.norm.bias"] = self.norms[i][1]
        return out

    @classmethod
    def from_tensors(
        cls, params: Any, tensors: Mapping[str, torch.Tensor], layer: Optional[int] = None,
    ) -> "MlpHead":
        """Build a head from an `mlp` declaration and its D19-named tensors. Refuses missing or extra names."""
        if hasattr(params, "model_dump"):
            params = params.model_dump()
        # The v2 contract's block (`ArchitectureParamsV2`) carries `parameter_count` and a null `norm_eps` for
        # `norm: "none"`; the registry's `MlpParams` forbids the first and refuses the second (review 069-A m-2).
        params = {k: v for k, v in dict(params).items() if k != "parameter_count" and v is not None}
        d_model = int(tensors["mean"].shape[0]) if "mean" in tensors else 0
        manifest = tensor_manifest("mlp", params, d_model)
        expected = [t.name for t in manifest]
        if set(tensors) != set(expected):
            missing = sorted(set(expected) - set(tensors))
            extra = sorted(set(tensors) - set(expected))
            raise ValueError(f"tensors do not match the declaration: missing {missing}, unexpected {extra}")
        for spec in manifest:
            if tuple(tensors[spec.name].shape) != spec.shape:
                raise ValueError(f"{spec.name} has shape {tuple(tensors[spec.name].shape)}, expected {spec.shape}")
        hidden = len(params["hidden_widths"])
        layers = tuple((tensors[f"layers.{i}.weight"], tensors[f"layers.{i}.bias"]) for i in range(hidden + 1))
        norms: Tuple[Tuple[torch.Tensor, torch.Tensor], ...] = ()
        if params.get("norm", "none") == "layernorm":
            norms = tuple(
                (tensors[f"layers.{i}.norm.weight"], tensors[f"layers.{i}.norm.bias"]) for i in range(hidden)
            )
        return cls(
            layers=layers,
            activation=params.get("activation", "relu"),
            norms=norms,
            norm_eps=float(params.get("norm_eps", 1e-5)),
            mean=tensors["mean"],
            std=tensors["std"],
            layer=layer,
        )
