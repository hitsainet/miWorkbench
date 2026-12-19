"""One λ advice table for every L1 architecture (feature 057, FR-057.1; findings M2b, N1).

The framework default (``core/framework_defaults.resolve_training_defaults``), the validator
(``services/training_validator``), the route ``GET /api/v1/training/l1-advice`` and the MCP tool ``get_l1_advice`` all
read ``advice()``; the UI help reads the route. Nothing else may hold a λ number.

* ``standard_anthropic``: Templeton et al. 2024 use λ = 5 on a SUMMED squared error with inputs scaled so
  E‖x‖² = D. miWorkbench's loss is the element-MEAN squared error (``loss_convention`` ``l1_elementmean_mse``), which
  is that sum divided by D, so the paper's λ is ``5 / D`` here (BRD-ENH-018 E9). The old default 5.0 was D times too
  large: at D = 64 it trained to L0 0.02 of 256 (M2b).
* ``standard_saelens``, ``skip``, ``transcoder``: ``5e-4 · √(16384 / latent_dim)``, the SAELens baseline the framework
  default and the validator already used. The UI help's ``0.01 / √(latent_dim / 8192)`` was 14× higher (N1).

Warnings: below ``WARN_BELOW_FACTOR`` and above ``WARN_ABOVE_FACTOR`` times the default.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

#: Architectures whose sparsity is an L1 penalty (``FRAMEWORK_DEFAULTS[...]["sparsity_type"] == "l1"``).
L1_ARCHITECTURES: tuple[str, ...] = ("standard_saelens", "standard_anthropic", "skip", "transcoder")
#: Templeton et al. 2024's λ on the summed squared error; the element-mean form divides it by D.
ANTHROPIC_NUMERATOR = 5.0
#: SAELens baseline: λ at ``SAELENS_BASE_WIDTH`` latents, scaled by √(base / width).
SAELENS_BASE_ALPHA = 5e-4
SAELENS_BASE_WIDTH = 16384
WARN_BELOW_FACTOR = 0.1
WARN_ABOVE_FACTOR = 10.0


@dataclass(frozen=True)
class L1Advice:
    architecture: str
    d_model: int
    latent_dim: int
    default: float
    warn_below: float
    warn_above: float
    formula: str
    source: str

    def to_dict(self) -> dict:
        return asdict(self)


def advice(architecture: str, d_model: int, latent_dim: int) -> L1Advice:
    """The advised λ for an L1 architecture at this input width (``d_model``) and SAE width (``latent_dim``).

    Raises ``ValueError`` for an architecture without an L1 penalty, or a non-positive width."""
    if architecture == "standard":
        architecture = "standard_saelens"
    if architecture not in L1_ARCHITECTURES:
        raise ValueError(f"{architecture!r} has no L1 penalty; λ advice covers {', '.join(L1_ARCHITECTURES)}")
    if int(d_model) <= 0 or int(latent_dim) <= 0:
        raise ValueError("d_model and latent_dim must be positive")
    if architecture == "standard_anthropic":
        default = ANTHROPIC_NUMERATOR / int(d_model)
        formula = "5 / d_model"
        source = "Templeton et al. 2024 (λ = 5 on the summed error) over the element-mean MSE; BRD-ENH-018 E9"
    else:
        default = SAELENS_BASE_ALPHA * math.sqrt(SAELENS_BASE_WIDTH / int(latent_dim))
        formula = "5e-4 * sqrt(16384 / latent_dim)"
        source = "SAELens baseline (5e-4 at 16,384 latents, L1 summed over latents, mean over inputs)"
    return L1Advice(architecture=architecture, d_model=int(d_model), latent_dim=int(latent_dim), default=default,
                    warn_below=default * WARN_BELOW_FACTOR, warn_above=default * WARN_ABOVE_FACTOR,
                    formula=formula, source=source)
