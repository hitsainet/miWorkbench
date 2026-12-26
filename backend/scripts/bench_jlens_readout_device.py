"""Time a JACOBIAN_LENS readout with its maths on the CPU vs on the placement's card.

The changed path (operator report 2026-12-13): `ReadoutService` used to compute on
the CPU whatever the placement; it now follows the placement. This times
`ReadoutService.stream` over every layer x position with a JacobianTransport, at a
realistic vocabulary and width, with a synthetic model (no checkpoint download).

  "before": model on the card, readout maths forced to the CPU (`compute_device="cpu"`)
  "after":  model on the card, readout maths where the placement put it (the default)

Without CUDA only the CPU baseline runs. Run locally ONLY, never on a node that is
serving or running GPU jobs:

    python scripts/bench_jlens_readout_device.py --vocab 131072 --d-model 4096 --layers 8 --positions 32
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.services.jlens_readout_service import JacobianTransport, ReadoutService  # noqa: E402


class _Block(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.lin = torch.nn.Linear(d, d, bias=False)

    def forward(self, x):
        return (x + 0.1 * self.lin(x),)


class _Model(torch.nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int):
        super().__init__()
        self.embed = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList([_Block(d) for _ in range(n_layers)])
        self.norm = torch.nn.LayerNorm(d)
        self.config = SimpleNamespace(hidden_size=d, num_hidden_layers=n_layers, vocab_size=vocab)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids=None, **_):
        x = self.embed(input_ids)
        for blk in self.layers:
            x = blk(x)[0]
        return SimpleNamespace(logits=x)


class _Tok:
    def __init__(self, vocab: int, positions: int):
        self.vocab, self.positions = vocab, positions

    def __call__(self, text, return_tensors=None):
        return {"input_ids": torch.arange(self.positions).remainder(self.vocab).unsqueeze(0)}

    def decode(self, ids):
        return f"t{int(ids[0])}"


def _time(service: ReadoutService, transport, n_layers: int, repeats: int) -> float:
    best = float("inf")
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _msg in service.stream("x", [transport], layers=list(range(n_layers)), top_n=8):
            pass
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - t0)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=131072)
    ap.add_argument("--d-model", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--repeats", type=int, default=2)
    args = ap.parse_args()

    torch.manual_seed(0)
    model = _Model(args.vocab, args.d_model, args.layers).eval()
    tok = _Tok(args.vocab, args.positions)
    structure = SimpleNamespace(layers_module=model.layers, num_layers=args.layers, attention_module=None)
    W_U = torch.randn(args.vocab, args.d_model) / args.d_model ** 0.5
    transport = JacobianTransport({layer: torch.randn(args.d_model, args.d_model) / args.d_model ** 0.5
                                   for layer in range(args.layers)})
    cells = args.layers * args.positions
    print(f"vocab={args.vocab} d_model={args.d_model} layers={args.layers} positions={args.positions} cells={cells}")

    cpu = ReadoutService(model=model, tokenizer=tok, structure=structure, unembedding=W_U, model_name="bench")
    t = _time(cpu, transport, args.layers, args.repeats)
    print(f"cpu placement, cpu maths       : {t:8.3f} s  ({1e3 * t / cells:.2f} ms/cell)")

    if not torch.cuda.is_available():
        print("no CUDA device: GPU rows not run")
        return
    model.to("cuda")
    before = ReadoutService(model=model, tokenizer=tok, structure=structure, unembedding=W_U,
                            model_name="bench", compute_device="cpu")
    t_before = _time(before, transport, args.layers, args.repeats)
    print(f"cuda placement, cpu maths (old): {t_before:8.3f} s  ({1e3 * t_before / cells:.2f} ms/cell)")
    after = ReadoutService(model=model, tokenizer=tok, structure=structure, unembedding=W_U, model_name="bench")
    t_after = _time(after, transport, args.layers, args.repeats)
    print(f"cuda placement, {after.compute_device} maths (new): {t_after:8.3f} s  "
          f"({1e3 * t_after / cells:.2f} ms/cell)  speedup x{t_before / t_after:.1f}")


if __name__ == "__main__":
    main()
