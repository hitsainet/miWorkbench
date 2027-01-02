"""071 FTASKS 8.6: time the scoring pass of ONE 16-head nonlinear WSP score call on the CPU, against
`wsp_score_timeout_seconds`.

What is timed is the call's dominant cost, `probe_monitor_run._aggregate_rows_many` over every held-out set, called as
`nonlinear_wsp_score._score_request` calls it: every head in one pass per set, inside `wsp_score.scorer_threads()` (the
`wsp_score_torch_threads` bound; the matmul itself runs on ONE BLAS thread by design, `packed_scoring.one_blas_thread`).
Not timed: the bundle and patch checks, the budget's database work, the response (small next to the pass), and — when a
bundle has no calibration set — the practice bars (`wsp_score.cut_practice_bar`), one more pass per head over the
practice validation negatives.

Heads are built by THE production constructor (`head_from_tensors`) from tensors of the registry's own shapes
(`tensor_manifest`), with random values: the time does not depend on them. Rows are float16 (the capture dtype) in
memory-mapped files under `--scratch`, as the scorer reads captures. The CPU path is the worst case (a host with a
fitting card scores there, FR-071.7a).

`--fraction` scores a deterministic prefix of every set and extrapolates the full call linearly in tokens (the pass is
one matmul per bucket per head, linear in the token count); the output says which figures are measured and which are
extrapolated.

    python scripts/bench_wsp_nonlinear_score.py --kind mlp --scratch /tmp/x
    python scripts/bench_wsp_nonlinear_score.py --kind barrier --scratch /tmp/x --fraction 0.02
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.runtime_settings import effective  # noqa: E402
from src.ml.probe_architectures import head_from_tensors, tensor_manifest  # noqa: E402
from src.services import wsp_score as ws  # noqa: E402
from src.services.probe_monitor_run import _aggregate_rows_many  # noqa: E402

#: The live MLP probe (069 defaults) and the barrier defaults `list_probe_architectures` answers (070).
PARAMS = {
    "mlp": ("mlp", {"hidden_widths": [256, 256], "activation": "relu", "norm": "none", "norm_eps": 1e-5}),
    "barrier": ("barrier_mlp", {"k": 4, "per_barrier": {"hidden_widths": [2048, 1024, 512, 256], "activation": "gelu",
                                                        "norm": "layernorm", "norm_eps": 1e-5},
                                "kappa": 100.0, "delta": 0.0}),
}
DTYPES = {"F32": torch.float32, "F16": torch.float16}


def make_head(kind: str, d_model: int, seed: int):
    type_, params = PARAMS[kind]
    g = torch.Generator().manual_seed(seed)
    tensors = {}
    for spec in tensor_manifest(type_, params, d_model):
        if spec.name == "std" or spec.name.endswith("norm.weight"):
            value = torch.ones(spec.shape)
        elif spec.name == "mean" or spec.name.endswith(("bias",)):
            value = torch.zeros(spec.shape)
        else:
            value = (torch.rand(spec.shape, generator=g) * 2 - 1) / max(1, spec.shape[-1]) ** 0.5
        tensors[spec.name] = value.to(DTYPES.get(spec.dtype, torch.float32))
    return head_from_tensors(type_, params, tensors, 0)


def make_set(scratch: Path, name: str, n: int, tokens: int, d_model: int, seed: int):
    """n rows of `tokens` float16 tokens, memory-mapped like a capture; returns the row views."""
    path = scratch / f"{name}.f16"
    shape = (n * tokens, d_model)
    if not path.exists() or path.stat().st_size != shape[0] * shape[1] * 2:
        rng = np.random.default_rng(seed)
        out = np.memmap(path, dtype=np.float16, mode="w+", shape=shape)
        step = 4096
        for start in range(0, shape[0], step):
            stop = min(shape[0], start + step)
            out[start:stop] = rng.standard_normal((stop - start, d_model), dtype=np.float32).astype(np.float16)
        out.flush()
        del out
    data = np.memmap(path, dtype=np.float16, mode="r", shape=shape)
    return [data[i * tokens:(i + 1) * tokens] for i in range(n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--kind", choices=sorted(PARAMS), required=True)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--sets", default="2984,540,1242,5000,2200", help="rows per held-out set (the live bundle)")
    parser.add_argument("--tokens", type=int, default=96, help="tokens per row (the live bundle's max_length)")
    parser.add_argument("--d-model", type=int, default=4096)
    parser.add_argument("--rule", default="max")
    parser.add_argument("--fraction", type=float, default=1.0, help="score this prefix of every set, extrapolate")
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    args.scratch.mkdir(parents=True, exist_ok=True)

    heads = [make_head(args.kind, args.d_model, seed) for seed in range(args.heads)]
    sizes = [int(s) for s in args.sets.split(",")]
    record = {"kind": args.kind, "params": PARAMS[args.kind][1], "heads": args.heads, "d_model": args.d_model,
              "tokens_per_row": args.tokens, "rule": args.rule, "fraction": args.fraction, "sets": [],
              "wsp_score_timeout_seconds": int(effective().wsp_score_timeout_seconds),
              "wsp_score_torch_threads": int(effective().wsp_score_torch_threads),
              "torch": torch.__version__, "cuda": torch.cuda.is_available()}
    measured = 0.0
    full_tokens = 0
    scored_tokens = 0
    with ws.scorer_threads() as threads:
        record["scorer_threads"] = threads
        for index, size in enumerate(sizes):
            n = max(1, int(round(size * args.fraction)))
            rows = make_set(args.scratch, f"set{index}_{n}x{args.tokens}", n, args.tokens, args.d_model, index)
            started = time.perf_counter()
            _aggregate_rows_many(heads, args.rule, {}, rows)
            seconds = time.perf_counter() - started
            measured += seconds
            scored_tokens += n * args.tokens
            full_tokens += size * args.tokens
            record["sets"].append({"rows": size, "rows_scored": n, "seconds": round(seconds, 2)})
            print(json.dumps(record["sets"][-1]), file=sys.stderr, flush=True)
    record["measured_seconds"] = round(measured, 2)
    record["tokens_scored"] = scored_tokens
    record["head_tokens_per_second"] = round(scored_tokens * args.heads / measured, 1)
    record["full_call_seconds"] = round(measured * full_tokens / scored_tokens, 1)
    record["full_call_is"] = "measured" if scored_tokens == full_tokens else "extrapolated linearly in tokens"
    record["over_timeout"] = record["full_call_seconds"] > record["wsp_score_timeout_seconds"]
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
