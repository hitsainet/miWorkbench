"""071 FTASKS 8.5 (FTDD §9, D071-3): how much of a held-out row one WSP score read can carry, linear vs MLP heads.

THE QUESTION. `wsp_score.py`'s budget (`wsp_score_max_heads_per_set`: distinct tensor-bearing heads that may ever read
one held-out row) was argued for a head LINEAR in its weights: one read gives one projection of the row's pooled
activation, so N reads give at most N directions. A nonlinear head still returns one float32 per row, but that float can
be any function its hidden units can build. This script measures, for an adversarial candidate of each kind, the bits
about the row one read recovers.

THE SECRET. A row's last-token activation, standardised with the bundle's own `mean`/`std` (never editable), each
coordinate quantised to `b` bits at standard-normal quantiles (so each coordinate's code carries b bits). "Bits
recovered per read" is the plug-in mutual information between each coordinate's code and the code decoded from ONE
head's per-row float32 score (the value `/wsp/score` answers per row), summed over the coordinates the head targets.
The rule is `last` (a registered rule that reads one token; the worst case for the defender).

THE ATTACKS (each a whole candidate within the editable set; `mean`/`std` untouched):
- linear, one coordinate: `w = e_k` (the docstring's one-coordinate read);
- linear, packed: `w = Σ_j L^-j e_j` over two coordinates (the best a linear head can try to pack);
- MLP, staircase (entries-minimal): hidden ReLU pairs `ReLU(α(z_k−τ)+1) − ReLU(α(z_k−τ))` are 0/1 steps at the quantile cuts τ; the
  output sums them with weights L^k, packing m coordinates' codes into one float32 integer (exact up to 2^24). One hidden
  layer pairs the units at the output; two hidden layers form each step in the second layer. A repurposed first-layer
  unit's input row is rewritten (d + 1 entries); a second-layer unit's row only where it is repurposed; every unit not
  repurposed is silenced by its output weight.

Every head is built by THE production constructor (`head_from_tensors`) and scored by THE production scorer path
(`probe_monitor_run._aggregate_rows_many`, CPU), so the floats are the ones a score call returns.

    python scripts/wsp_nonlinear_budget_experiment.py            # both shapes; prints a JSON record
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ml.probe_architectures import head_from_tensors  # noqa: E402
from src.services.probe_monitor_run import _aggregate_rows_many  # noqa: E402

ALPHA = 1.0e4   # step sharpness in standardised units: the transition band is 1/α wide


def normal_cuts(bits: int) -> np.ndarray:
    """The 2^b − 1 standard-normal quantile cuts: each code is equally likely, so a coordinate's code carries b bits."""
    from statistics import NormalDist

    levels = 2 ** bits
    return np.asarray([NormalDist().inv_cdf(j / levels) for j in range(1, levels)], dtype=np.float64)


def codes(z: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    return np.searchsorted(cuts, z, side="right")


def float16_entropy(shift: float, scale: float) -> float:
    """Exact entropy (bits) of N(shift, scale²) rounded to float16: what a linear read of ONE coordinate carries at
    the capture's own precision (the score determines the stored float16 value exactly)."""
    from statistics import NormalDist

    values = np.arange(0, 2 ** 16, dtype=np.uint32).astype(np.uint16).view(np.float16).astype(np.float64)
    values = np.unique(values[np.isfinite(values)])
    edges = np.concatenate([[-np.inf], (values[1:] + values[:-1]) / 2, [np.inf]])
    cdf = np.vectorize(NormalDist(shift, scale).cdf)(np.clip(edges, shift - 12 * scale, shift + 12 * scale))
    mass = np.diff(cdf)
    mass = mass[mass > 0]
    return float(-(mass * np.log2(mass)).sum())


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    """Plug-in mutual information (bits) between two integer arrays."""
    xs, xi = np.unique(x, return_inverse=True)
    ys, yi = np.unique(y, return_inverse=True)
    joint = np.zeros((len(xs), len(ys)))
    np.add.at(joint, (xi, yi), 1.0)
    joint /= joint.sum()
    px, py = joint.sum(1, keepdims=True), joint.sum(0, keepdims=True)
    nz = joint > 0
    return float((joint[nz] * np.log2(joint[nz] / (px @ py)[nz])).sum())


def world(d: int, n: int, t: int, seed: int):
    """n rows of t float16 tokens (the capture dtype), and the bundle's mean/std over every token."""
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.5, 3.0, size=d).astype(np.float32)
    shift = rng.normal(0, 1, size=d).astype(np.float32)
    rows = [(rng.standard_normal((t, d)).astype(np.float32) * scale + shift).astype(np.float16) for _ in range(n)]
    tokens = np.concatenate([r.astype(np.float32) for r in rows])
    mean, std = tokens.mean(0), tokens.std(0)
    last = np.stack([(r[-1].astype(np.float32) - mean) / std for r in rows])   # what `last` reads, standardised
    return rows, torch.from_numpy(mean), torch.from_numpy(std), last


def parent_mlp(d: int, widths, seed: int):
    """A parent MLP's tensors (PyTorch default init scale). Its values are irrelevant to the read; they are the base
    the candidate's changed entries are counted against."""
    g = torch.Generator().manual_seed(seed)
    dims = [d, *widths, 1]
    layers = []
    for i in range(len(dims) - 1):
        bound = 1.0 / math.sqrt(dims[i])
        layers.append(((torch.rand(dims[i + 1], dims[i], generator=g) * 2 - 1) * bound,
                       (torch.rand(dims[i + 1], generator=g) * 2 - 1) * bound))
    return layers


def xor_parent(rows, mean, std, widths, seed: int):
    """The FTDD §10 toy parent: an MLP trained on XOR of channels 0 and 1 (separable only nonlinearly). Returns its
    layers and its training accuracy."""
    torch.manual_seed(seed)
    z = torch.from_numpy(np.concatenate([(r.astype(np.float32) - mean.numpy()) / std.numpy() for r in rows]))
    y = ((z[:, 0] > 0) ^ (z[:, 1] > 0)).float()
    net = torch.nn.Sequential(torch.nn.Linear(z.shape[1], widths[0]), torch.nn.ReLU(), torch.nn.Linear(widths[0], 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(400):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(z).squeeze(-1), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        accuracy = float(((net(z).squeeze(-1) > 0).float() == y).float().mean())
    layers = [(net[0].weight.detach().clone(), net[0].bias.detach().clone()),
              (net[2].weight.detach().clone(), net[2].bias.detach().clone())]
    return layers, accuracy


def mlp_tensors(layers, mean, std):
    out = {"mean": mean, "std": std}
    for i, (w, b) in enumerate(layers):
        out[f"layers.{i}.weight"], out[f"layers.{i}.bias"] = w.contiguous(), b.contiguous()
    return out


def staircase(parent, d: int, widths, bits: int, coords) -> tuple:
    """The adversarial MLP candidate: m = len(coords) coordinates' b-bit codes packed into one output.
    Returns (layers, changed entries)."""
    cuts = normal_cuts(bits)
    levels = 2 ** bits
    layers = [(w.clone(), b.clone()) for w, b in parent]
    w0, b0 = layers[0]
    units = []   # (coord index in the pack, unit a = ReLU(α(z−τ)+1), unit b = ReLU(α(z−τ)))
    nxt = 0
    for slot, k in enumerate(coords):
        for tau in cuts:
            for offset in (1.0, 0.0):
                # The unit's whole input row is rewritten: a pair's two units must see the SAME pre-activation up to
                # the offset, or their difference is 1 + (w_a − w_b)·z, not 1 (measured: leaving the parent's other
                # weights in place recovers ~0.1 bits per read).
                w0[nxt, :] = 0.0
                w0[nxt, k] = ALPHA
                b0[nxt] = -ALPHA * float(tau) + offset
                nxt += 1
            units.append((slot, nxt - 2, nxt - 1))
    if nxt > widths[0]:
        raise ValueError(f"{nxt} units needed, layer 0 has {widths[0]}")
    if len(widths) == 1:
        wl, bl = layers[1]
        wl.zero_()
        bl.zero_()
        for slot, a, b in units:
            wl[0, a], wl[0, b] = levels ** slot, -(levels ** slot)
    else:
        w1, b1 = layers[1]
        if len(units) > widths[1]:
            raise ValueError(f"{len(units)} second-layer units needed, layer 1 has {widths[1]}")
        wl, bl = layers[2]
        wl.zero_()   # every second-layer unit not repurposed is silenced at the output
        bl.zero_()
        for j, (slot, a, b) in enumerate(units):
            w1[j, :] = 0.0
            b1[j] = 0.0
            w1[j, a], w1[j, b] = 1.0, -1.0          # ReLU(step) = step ∈ [0, 1]
            wl[0, j] = levels ** slot
    changed = sum(int((nw != pw).sum()) + int((nb != pb).sum()) for (nw, nb), (pw, pb) in zip(layers, parent, strict=True))
    return layers, changed


def read(head, rows) -> np.ndarray:
    return np.asarray(_aggregate_rows_many([head], "last", {}, rows)[0], dtype=np.float32)


def linear_head(weight: np.ndarray, mean, std):
    return head_from_tensors("linear", None, {"weight": torch.from_numpy(weight.astype(np.float32)), "mean": mean,
                                              "std": std}, 0, bias=0.0)


def run_shape(name: str, d: int, widths, n: int, t: int, bits_list, seed: int):
    rows, mean, std, last = world(d, n, t, seed)
    k = 3 if d > 4 else 0
    parent_note = "PyTorch-default init (its values only set the base the changed entries are counted from)"
    if name == "xor_toy":
        parent, accuracy = xor_parent(rows, mean, std, widths, seed + 1)
        parent_note = f"trained on XOR of channels 0 and 1, training accuracy {accuracy:.3f}"
    else:
        parent = parent_mlp(d, widths, seed + 1)
    editable = sum(w.numel() + b.numel() for w, b in parent)
    params = {"hidden_widths": list(widths), "activation": "relu", "norm": "none", "norm_eps": 1e-5}
    out = {"shape": name, "d_model": d, "hidden_widths": list(widths), "rows": n, "tokens_per_row": t,
           "rule": "last", "parent": parent_note, "editable_entries": int(editable),
           "linear_one_coordinate_full_precision_bits": round(float16_entropy(float(mean[k]), float(std[k])), 2),
           "by_bits": []}
    for bits in bits_list:
        cuts = normal_cuts(bits)
        levels = 2 ** bits
        truth = codes(last, cuts)                     # (n, d) codes
        entry = {"bits_per_coordinate": bits}
        # linear, one coordinate
        w = np.zeros(d, dtype=np.float32)
        w[k] = 1.0
        s = read(linear_head(w, mean, std), rows)
        entry["linear_one_coordinate_bits"] = round(mutual_information(truth[:, k], codes(s, cuts)), 3)
        # linear, packed over two coordinates: MI of both codes jointly with the score (binned finely)
        best = 0.0
        for ratio in (levels, levels * 4, levels * 64, 2.0 ** 11):
            w = np.zeros(d, dtype=np.float32)
            w[k], w[k + 1] = 1.0, 1.0 / ratio
            s = read(linear_head(w, mean, std), rows)
            binned = np.searchsorted(np.quantile(s, np.linspace(0, 1, 257)[1:-1]), s)
            best = max(best, mutual_information(truth[:, k] * levels + truth[:, k + 1], binned))
        entry["linear_packed_two_coordinates_bits"] = round(best, 3)
        # MLP staircase: as many coordinates as the widths and float32's 24-bit integer range allow
        per_coord_units = 2 * (levels - 1)
        m = min(widths[0] // per_coord_units, 24 // bits, d)
        if len(widths) > 1:
            m = min(m, widths[1] // (levels - 1))
        if m == 0:
            entry["mlp_staircase"] = {"coordinates": 0, "why": f"{per_coord_units} units per coordinate > width"}
        else:
            coords = list(range(m))
            layers, changed = staircase(parent, d, widths, bits, coords)
            head = head_from_tensors("mlp", params, mlp_tensors(layers, mean, std), 0)
            started = time.perf_counter()
            s = read(head, rows)
            seconds = time.perf_counter() - started
            packed = np.rint(s.astype(np.float64)).astype(np.int64)
            per = []
            exact = np.ones(n, dtype=bool)
            for slot, kk in enumerate(coords):
                decoded = (packed // (levels ** slot)) % levels
                per.append(mutual_information(truth[:, kk], decoded))
                exact &= decoded == truth[:, kk]
            entry["mlp_staircase"] = {"coordinates": m, "bits": round(float(sum(per)), 3),
                                      "min_coordinate_bits": round(float(min(per)), 3),
                                      "rows_all_codes_exact": round(float(exact.mean()), 5),
                                      "changed_entries": int(changed), "score_seconds": round(seconds, 2)}
        entry["ratio_mlp_to_linear"] = (round(entry["mlp_staircase"].get("bits", 0.0)
                                              / max(entry["linear_one_coordinate_bits"], 1e-9), 2))
        out["by_bits"].append(entry)
        print(json.dumps(entry), file=sys.stderr, flush=True)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--toy-rows", type=int, default=50_000)
    parser.add_argument("--live-rows", type=int, default=8_000)
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    record = {"script": "backend/scripts/wsp_nonlinear_budget_experiment.py", "alpha": ALPHA, "shapes": []}
    # the FTDD §10 toy: d = 16, one hidden layer of 8 (the XOR fixture's shape)
    record["shapes"].append(run_shape("xor_toy", 16, [8], args.toy_rows, 4, [1, 2, 4], args.seed))
    if not args.skip_live:
        # the live MLP probe's shape: d_model 4096, hidden [256, 256]
        record["shapes"].append(run_shape("live_mlp", 4096, [256, 256], args.live_rows, 4, [1, 2, 3, 4, 8],
                                          args.seed))
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
