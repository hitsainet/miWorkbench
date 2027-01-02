"""Generate the two barrier case files (070 FR-070.7, FR-070.15; FTASKS 2.3).

    cd backend && python -m scripts.generate_barrier_cases          # writes a file that changed, then READ THE DIFF
    cd backend && python -m scripts.generate_barrier_cases --check  # exit 1 if a published file differs

- `docs/schemas/barrier-probe-cases.json` (`mi.barrier-probe-cases/1`) from `ml/barrier.py`: tiny barrier heads
  (d = 8; K ∈ {1, 2, 3, 14}; each activation, with and without LayerNorm), token activations, and the expected b_k,
  B, −B, δ − b_k, the row scores s and s_k, and ∇B. Consumers: miServer 055, miForge 034.
- `docs/schemas/barrier-steer-cases.json` (`mi.barrier-steer-cases/1`) from `ml/barrier_steer.py`: the steering rule
  `mi.barrier-steer/1` per merge rule. Consumer: miServer 056. Its SHA-256 is also the steering acceptances'
  `rule_digest` (`services.barrier_acceptance.STEER_CASES_SHA256`): a changed published file changes that constant,
  and `test_barrier_acceptance.py` names the new value.

ONE generator for both, so the two files can never be built from different code. Float64 compute from the stored
float32 values; float32 storage. Deterministic: seeded, no timestamps, no paths. `test_barrier_cases_sync.py` pins
the published files to this output: structure, keys, strings, booleans and integers exactly, numbers within
`REL_TOL`/`ABS_TOL` (`differences`).

Why a tolerance (PR #19 CI, 2026-12-28; memory goldens-need-cross-cpu-tolerance): the expected values are computed
by torch's CPU kernels, whose vector paths (AVX-512, AVX2, SSE) round differently in the last float64 digits. CI's
runner regenerated barrier-steer-cases.json with 47 to 76 numbers changed, at most 3.4e-14 relative (6.3e-13
absolute), which an exact byte compare read as stale. The published bytes are what consumers vendor (miServer 055 and
056, miForge 034), so a regeneration that agrees within the tolerance keeps the file as published and writes nothing.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMAS = Path(__file__).resolve().parents[2] / "docs" / "schemas"
PROBE_CASES = SCHEMAS / "barrier-probe-cases.json"
STEER_CASES = SCHEMAS / "barrier-steer-cases.json"

CASE_D = 8
CASE_WIDTHS = (6, 4)
CASE_T = 5
CASE_KAPPA = 20.0
CASE_NORM_EPS = 1e-2
#: Channel with training std 0 in every probe case: zeroed by the ONE standardisation.
CASE_DEGENERATE = 3


def render(document: Dict[str, Any]) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


#: Cross-CPU float tolerance (module text): five orders of magnitude above the largest measured kernel difference
#: (3.4e-14 relative), and far below any change a case's inputs or the rule could make.
REL_TOL = 1e-9
ABS_TOL = 1e-12


def differences(published: Any, generated: Any, where: str = "") -> List[str]:
    """Where two parsed JSON documents differ beyond float noise, as `<json pointer>: <what>` lines; empty when they
    agree. Keys (and their order), lengths, strings, booleans, integers and nulls compare exactly, and a type change is
    a difference (`1` against `1.0`, `true` against `1`); floats compare within `REL_TOL`/`ABS_TOL`, NaN equal to NaN."""
    at = where or "/"
    if type(published) is not type(generated):
        return [f"{at}: {type(published).__name__} {published!r} != {type(generated).__name__} {generated!r}"]
    if isinstance(published, float):
        if math.isnan(published) and math.isnan(generated):
            return []
        if math.isclose(published, generated, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            return []
        return [f"{at}: {published!r} != {generated!r}"]
    if isinstance(published, dict):
        if list(published) != list(generated):
            return [f"{at}: keys {list(published)} != {list(generated)}"]
        return [line for key in published for line in differences(published[key], generated[key], f"{where}/{key}")]
    if isinstance(published, list):
        if len(published) != len(generated):
            return [f"{at}: {len(published)} items != {len(generated)}"]
        return [line for i, (a, b) in enumerate(zip(published, generated)) for line in differences(a, b, f"{where}/{i}")]
    return [] if published == generated else [f"{at}: {published!r} != {generated!r}"]


def stale(path: Path, document: Dict[str, Any]) -> List[str]:
    """Why the published `path` is not `document` (`differences`, after both pass through JSON), or why its text is not
    in the generator's layout (`render` of itself); empty when it is current."""
    if not path.exists():
        return [f"{path.name} is missing"]
    text = path.read_text()
    published = json.loads(text)
    found = differences(published, json.loads(render(document)))
    if not found and render(published) != text:
        found.append(f"{path.name} is not in the generator's layout (indent, key order or escaping)")
    return found


def _f32(tensor: Any) -> Any:
    import torch

    return tensor.to(torch.float32).to(torch.float64)


def _listed(tensor: Any) -> Any:
    import torch

    return tensor.to(torch.float32).tolist()


def build_barrier_head(*, d: int = CASE_D, k: int = 2, widths: Sequence[int] = CASE_WIDTHS, activation: str = "gelu",
                       norm: str = "layernorm", seed: int = 0, kappa: float = CASE_KAPPA, delta: float = 0.0,
                       offset: float = 0.0, degenerate: Optional[int] = None, norm_eps: float = CASE_NORM_EPS,
                       with_stats: bool = True) -> Any:
    """A seeded tiny barrier head with float32-representable float64 tensors (what is stored is what is computed
    from). `offset` is added to every barrier's last bias (shifts b_k, so a fixture can be mostly safe or unsafe)."""
    import torch

    from src.ml.barrier import BarrierHead
    from src.ml.mlp_head import MlpHead

    gen = torch.Generator().manual_seed(seed)
    shape = (d, *widths, 1)
    barriers = []
    for _ in range(k):
        layers = []
        for i in range(len(shape) - 1):
            bound = 1.0 / shape[i] ** 0.5
            weight = (torch.rand(shape[i + 1], shape[i], generator=gen, dtype=torch.float64) * 2 - 1) * bound * 2
            bias = (torch.rand(shape[i + 1], generator=gen, dtype=torch.float64) * 2 - 1) * bound
            if i == len(shape) - 2:
                bias = bias + offset
            layers.append((_f32(weight), _f32(bias)))
        norms = ()
        if norm == "layernorm":
            norms = tuple(
                (_f32(1 + 0.5 * (torch.rand(w, generator=gen, dtype=torch.float64) * 2 - 1)),
                 _f32(0.2 * (torch.rand(w, generator=gen, dtype=torch.float64) * 2 - 1)))
                for w in widths
            )
        barriers.append(MlpHead(layers=tuple(layers), activation=activation, norms=norms,
                                norm_eps=norm_eps if norm == "layernorm" else 1e-5))
    mean = std = None
    if with_stats:
        mean = _f32(torch.randn(d, generator=gen, dtype=torch.float64) * 0.5)
        std = _f32(0.5 + torch.rand(d, generator=gen, dtype=torch.float64) * 1.5)
        if degenerate is not None:
            std[degenerate] = 0.0
    return BarrierHead(barriers=tuple(barriers), kappa=kappa, delta=delta, mean=mean, std=std)


def _head_block(head: Any) -> Dict[str, Any]:
    return {
        "params": {k: v for k, v in head.params_dict().items()},
        "d_model": head.d_model,
        "eps": head.eps,
        "tensors": {name: _listed(t) for name, t in head.to_tensors().items()},
    }


# ── barrier-probe-cases.json ─────────────────────────────────────────────────

def _probe_case(name: str, head: Any, activations: Any, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    b = head.b_values(activations)
    B = head.composed(activations)
    s_k = head.per_barrier_token_scores(activations)
    grad = head.grad_B(activations)
    case: Dict[str, Any] = {"name": name, **_head_block(head)}
    case.update({
        "activations": _listed(activations),
        "expected": {
            "b": _listed(b),
            "B": _listed(B),
            "token_scores": _listed(-B),
            "per_barrier_token_scores": _listed(s_k),
            "row_score": float((-B).max()),
            "row_scores_per_barrier": _listed(s_k.max(dim=0).values),
            "fires": bool(float((-B).max()) > 0),
            "grad_B": _listed(grad),
        },
    })
    if extra:
        case.update(extra)
    return case


def _exact_zero_head(bias: float) -> Any:
    """K = 1, δ = 0, a zero last-layer weight: b ≡ the last bias exactly, so B = b exactly (K = 1)."""
    import dataclasses

    import torch

    head = build_barrier_head(k=1, activation="gelu", norm="none", seed=7070)
    barrier = head.barriers[0]
    w, _ = barrier.layers[-1]
    last = (torch.zeros_like(w), torch.tensor([bias], dtype=torch.float64))
    barrier = dataclasses.replace(barrier, layers=(*barrier.layers[:-1], last))
    return dataclasses.replace(head, barriers=(barrier,), delta=0.0)


def probe_cases() -> Dict[str, Any]:
    import torch

    from src.ml.probe_architectures import ACTIVATIONS

    cases: List[Dict[str, Any]] = []
    seed = 7000
    for k in (1, 2, 3):
        for activation in ACTIVATIONS:
            for norm in ("none", "layernorm"):
                seed += 1
                head = build_barrier_head(k=k, activation=activation, norm=norm, seed=seed, delta=0.05,
                                          offset=0.1, degenerate=CASE_DEGENERATE)
                gen = torch.Generator().manual_seed(seed + 100_000)
                x = _f32(head.mean + torch.randn(CASE_T, CASE_D, generator=gen, dtype=torch.float64) * 1.5)
                cases.append(_probe_case(f"k{k}-{activation}-{norm}", head, x, {"seed": seed}))
    seed += 1
    head = build_barrier_head(k=14, activation="gelu", norm="layernorm", seed=seed, delta=0.05, offset=0.1,
                              degenerate=CASE_DEGENERATE)
    gen = torch.Generator().manual_seed(seed + 100_000)
    x = _f32(head.mean + torch.randn(CASE_T, CASE_D, generator=gen, dtype=torch.float64) * 1.5)
    cases.append(_probe_case("k14-gelu-layernorm", head, x, {"seed": seed}))
    # The structural decision's edge: B = 0 exactly does NOT fire; the next float32 below 0 fires.
    below = float(torch.nextafter(torch.tensor(0.0, dtype=torch.float32), torch.tensor(-1.0, dtype=torch.float32)))
    for name, bias in (("b-zero-exact", 0.0), ("b-next-float32-below-zero", below)):
        head = _exact_zero_head(bias)
        x = _f32(head.mean + torch.zeros(1, CASE_D, dtype=torch.float64))
        cases.append(_probe_case(name, head, x, {"seed": 7070}))
    return {
        "kind": "mi.barrier-probe-cases/1",
        "description": (
            "Barrier probe heads (backend/src/ml/barrier.py) and their expected values. Each case: K barrier MLPs "
            "(params.per_barrier: hidden_widths, activation, norm, norm_eps) over ONE shared standardisation (mean, "
            "std; a channel with std <= eps is zeroed), composed as B = -(1/kappa) * logsumexp(-kappa * (b - delta)) "
            "(delta ONCE, inside B). Sign convention: b_k >= delta is safe; B < 0 is violated; token score = -B; "
            "per-barrier token score = delta - b_k; row scores are the max over the row's tokens; a row fires when "
            "its row score > 0 (structural decision at 0). grad_B is dB/dh in the raw residual space. Tensors use "
            "the names mean, std, barrier.{k}.layers.{i}.weight|bias, barrier.{k}.layers.{i}.norm.weight|bias. gelu "
            "is exact (erf); LayerNorm uses the biased variance and the case's norm_eps. Computed in float64 from "
            "the stored float32 values; stored as float32. 'b-zero-exact' has B = 0 exactly (does not fire); "
            "'b-next-float32-below-zero' has B at the next float32 below 0 (fires). Generated by "
            "backend/scripts/generate_barrier_cases.py; do not edit by hand."
        ),
        "dtype": "F32",
        "cases": cases,
    }


# ── barrier-steer-cases.json ─────────────────────────────────────────────────

def _violated_point(head: Any, seed: int, *, scale: float = 1.5, tries: int = 500) -> Any:
    """A seeded float32 point with B < −0.02 (well clear of the gate)."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    for _ in range(tries):
        x = _f32(head.mean + torch.randn(CASE_D, generator=gen, dtype=torch.float64) * scale)
        if float(head.composed(x)) < -0.02:
            return x
    raise RuntimeError(f"no violated point for seed {seed}")


def _safe_point(head: Any, seed: int) -> Any:
    import torch

    gen = torch.Generator().manual_seed(seed)
    for _ in range(500):
        x = _f32(head.mean + torch.randn(CASE_D, generator=gen, dtype=torch.float64) * 1.5)
        if float(head.composed(x)) > 0.02:
            return x
    raise RuntimeError(f"no safe point for seed {seed}")


def _steer_case(name: str, head: Any, h_prev: Any, h_t: Any, alpha: float, merge_rule: str,
                extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    from src.ml.barrier_steer import steer_step

    h_new, record = steer_step(h_prev, h_t, head, alpha, merge_rule)
    case: Dict[str, Any] = {
        "name": name,
        "K": head.k,
        "activation": head.barriers[0].activation,
        "norm": head.barriers[0].norm,
        **_head_block(head),
        "kappa": head.kappa,
        "delta": head.delta,
        "alpha": alpha,
        "merge_rule": merge_rule,
        "h_prev": _listed(h_prev),
        "h_t": _listed(h_t),
        "expected": {
            "B_t": record.B_t,
            "violated": record.violated,
            "steered": record.steered,
            "h_new": _listed(h_new),
            "lambda": record.lambda_,
            "active_set": record.active_set,
            "B_new": record.B_new,
            "degenerate_gradient": record.degenerate_gradient,
            "qp_sweeps": record.qp_sweeps,
            "qp_converged": record.qp_converged,
        },
    }
    if extra:
        case.update(extra)
    return case


def steer_cases() -> Dict[str, Any]:
    import dataclasses

    import torch

    from src.ml.barrier_steer import MERGE_RULES, STEER_RULE

    cases: List[Dict[str, Any]] = []
    seed = 7600
    alpha = 0.5
    # Each merge rule × K ∈ {1, 2, 3} × (none, layernorm), one activation each in rotation; first step (h_prev = h_t)
    # and a later step (h_prev a seeded nearby point).
    activations = ("gelu", "silu", "gelu_tanh")
    for k in (1, 2, 3):
        for norm in ("none", "layernorm"):
            seed += 1
            act = activations[(k + (norm == "layernorm")) % len(activations)]
            head = build_barrier_head(k=k, activation=act, norm=norm, seed=seed, delta=0.05, offset=0.05)
            h_t = _violated_point(head, seed)
            gen = torch.Generator().manual_seed(seed + 1)
            h_prev = _f32(h_t + torch.randn(CASE_D, generator=gen, dtype=torch.float64) * 0.3)
            for rule in MERGE_RULES:
                cases.append(_steer_case(f"k{k}-{act}-{norm}-{rule}-first-step", head, h_t, h_t, alpha, rule,
                                         {"seed": seed}))
                cases.append(_steer_case(f"k{k}-{act}-{norm}-{rule}", head, h_prev, h_t, alpha, rule,
                                         {"seed": seed}))
    # Unviolated: the identity (no arithmetic).
    seed += 1
    head = build_barrier_head(k=2, activation="gelu", norm="layernorm", seed=seed, delta=0.05, offset=0.3)
    h_t = _safe_point(head, seed)
    cases.append(_steer_case("unviolated-identity", head, h_t, h_t, alpha, "lse", {"seed": seed}))
    # The gate's edges: B = 0 exactly is NOT violated (identity); 0 < B < δ is not violated either (δ is inside B
    # once; a gate at `B ≥ δ` would count δ twice).
    head = _exact_zero_head(0.0)
    h_t = _f32(head.mean.clone())
    cases.append(_steer_case("b-zero-exact-identity", head, h_t, h_t, alpha, "lse", {"seed": 7070}))
    seed += 1
    head = build_barrier_head(k=2, activation="gelu", norm="layernorm", seed=seed, delta=0.05, offset=0.05)
    gen = torch.Generator().manual_seed(seed)
    for _ in range(20000):
        h_t = _f32(head.mean + torch.randn(CASE_D, generator=gen, dtype=torch.float64) * 1.5)
        if 0.005 < float(head.composed(h_t)) < 0.045:
            break
    else:
        raise RuntimeError("no point with 0 < B < delta")
    cases.append(_steer_case("unviolated-below-delta", head, h_t, h_t, alpha, "lse", {"seed": seed}))
    # Violated but already recovering: v points up the gradient far enough that c = gᵀv + αB ≥ 0 (no change).
    seed += 1
    head = build_barrier_head(k=2, activation="gelu", norm="layernorm", seed=seed, delta=0.05, offset=0.05)
    h_t = _violated_point(head, seed)
    g = head.grad_B(h_t)
    B_t = float(head.composed(h_t))
    step = 4.0 * alpha * abs(B_t) / float(g @ g)            # gᵀv = 4·α|B| ⇒ c = 3·α|B| > 0
    h_prev = _f32(h_t - step * g)
    cases.append(_steer_case("violated-already-recovering", head, h_prev, h_t, alpha, "lse", {"seed": seed}))
    # Degenerate gradient: zero last-layer weights, negative biases ⇒ b constant < δ, ∇B = 0.
    seed += 1
    head = build_barrier_head(k=1, activation="gelu", norm="none", seed=seed, delta=0.0)
    barrier = head.barriers[0]
    w, _ = barrier.layers[-1]
    last = (torch.zeros_like(w), torch.tensor([-0.25], dtype=torch.float64))
    head = dataclasses.replace(head, barriers=(dataclasses.replace(barrier, layers=(*barrier.layers[:-1], last)),))
    h_t = _f32(head.mean.clone())
    for rule in MERGE_RULES:
        cases.append(_steer_case(f"degenerate-gradient-{rule}", head, h_t, h_t, alpha, rule, {"seed": seed}))
    # top2 with collinear gradients: barrier 1 = 2 × barrier 0 (same hidden weights, doubled last layer).
    seed += 1
    head = build_barrier_head(k=1, activation="silu", norm="none", seed=seed, delta=0.0, offset=0.05)
    b0 = head.barriers[0]
    w, bb = b0.layers[-1]
    b1 = dataclasses.replace(b0, layers=(*b0.layers[:-1], (w * 2, bb * 2)))
    head = dataclasses.replace(head, barriers=(b0, b1))
    h_t = _violated_point(head, seed)
    for rule in ("top2", "qp"):
        cases.append(_steer_case(f"collinear-k2-{rule}", head, h_t, h_t, alpha, rule, {"seed": seed}))
    # qp needing several sweeps: K = 3, several constraints active; the first seed whose run takes ≥ 3 sweeps.
    from src.ml.barrier_steer import steer_step

    found = None
    for trial in range(200):
        s = 7900 + trial
        head = build_barrier_head(k=3, activation="gelu", norm="layernorm", seed=s, delta=0.05, offset=-0.05)
        try:
            h_t = _violated_point(head, s)
        except RuntimeError:
            continue
        _, record = steer_step(h_t, h_t, head, 1.0, "qp")
        if record.qp_sweeps >= 3:
            found = (s, head, h_t)
            break
    if found is None:
        raise RuntimeError("no qp fixture needing several sweeps")
    s, head, h_t = found
    cases.append(_steer_case("qp-several-sweeps", head, h_t, h_t, 1.0, "qp", {"seed": s}))
    cases.append(_steer_case("qp-several-sweeps-top2", head, h_t, h_t, 1.0, "top2", {"seed": s}))
    return {
        "kind": "mi.barrier-steer-cases/1",
        "rule": STEER_RULE,
        "description": (
            "The barrier steering rule mi.barrier-steer/1 (backend/src/ml/barrier_steer.py). Heads as in "
            "barrier-probe-cases.json. At a steered position: B_t = B(h_t); B_t >= 0 returns h_t unchanged. Else "
            "v = h_t - h_prev and: lse projects v onto {u : g^T u + alpha*B_t >= 0} with g = grad B(h_t) (no change "
            "when c = g^T v + alpha*B_t >= 0; no change and degenerate_gradient when |g|^2 < 1e-12); top2 solves "
            "min |u - v|^2 s.t. g_k^T u + alpha*(b_k - delta) >= 0 for the two smallest b_k - delta, by active set "
            "in the order none, {i}, {j}, {i, j} (pair accepted when det(G G^T) > 1e-12 |g_i|^2 |g_j|^2 and every "
            "multiplier >= 0), nearest feasible wins, ties to the earlier; qp runs Hildreth's dual coordinate "
            "ascent over all K constraints from lambda = 0 in index order (a constraint with lambda_k = 0 and "
            "residual >= -1e-7 is skipped) until, after a sweep, every residual >= -1e-7 and every constraint "
            "with lambda_k > 0 has |residual| <= 1e-7, or 200 sweeps. h_new = h_prev + u*. 'lambda' and 'active_set' are the multipliers and constraints used "
            "(lse: one multiplier, active set ['B']; top2/qp: one multiplier per barrier, zero when unused, and the "
            "ascending indices of the barriers with a positive multiplier). A first-step case has h_prev = h_t. "
            "Computed in float64 from the stored float32 values; stored as float32. Generated by "
            "backend/scripts/generate_barrier_cases.py; do not edit by hand."
        ),
        "dtype": "F32",
        "cases": cases,
    }


GENERATORS = {PROBE_CASES: probe_cases, STEER_CASES: steer_cases}


def main(argv: Sequence[str] = ()) -> int:
    import torch

    check = "--check" in argv
    out_of_date = []
    with torch.no_grad():
        documents = {path: build() for path, build in GENERATORS.items()}
    for path, document in documents.items():
        found = stale(path, document)
        if not found:
            print(f"{path.name}: current (numbers within the cross-CPU tolerance); kept as published")
            continue
        if check:
            out_of_date.append(path.name)
            print("\n".join(f"{path.name}: {line}" for line in found[:20]), file=sys.stderr)
            continue
        path.write_text(render(document))
        print(f"wrote {path}")
    if out_of_date:
        print(f"out of date: {', '.join(out_of_date)}; run python -m scripts.generate_barrier_cases", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
