"""Generate the shared probe-architecture case files (069 FR-069.18, FR-069.22, FR-069.23; I69-D7).

    cd backend && python -m scripts.generate_mlp_cases        # writes every file, then READ THE DIFF

Each file is a contract miServer 055 (and miForge 034 for `mlp-probe-cases.json`) vendors byte for byte; a sync test
per file asserts the published bytes equal this generator's output:

- `probe-architecture-cases.json` (`mi.probe-architecture-cases/1`) from the live registry — `test_mlp_cases_sync.py`
- `mlp-probe-cases.json` (`mi.mlp-probe-cases/1`) from `ml/mlp_head.py` — `test_mlp_cases_sync.py`
- `probe-weights-header-cases.json` (`mi.probe-weights-header-cases/1`) through the real writer — `test_weights_header_cases_sync.py`
- `probe-head-ceiling-cases.json` (`mi.probe-head-ceiling-cases/1`) from `services/probe_size.resolve_ceiling` —
  `test_probe_head_ceiling_cases.py`

⚠ THE OUTPUT IS DETERMINISTIC. No timestamps, no machine paths, no unseeded randomness: a regeneration that changes
bytes without a code change is a defect in this script.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

SCHEMAS = Path(__file__).resolve().parents[2] / "docs" / "schemas"

ARCHITECTURE_CASES = SCHEMAS / "probe-architecture-cases.json"
MLP_CASES = SCHEMAS / "mlp-probe-cases.json"
HEADER_CASES = SCHEMAS / "probe-weights-header-cases.json"
CEILING_CASES = SCHEMAS / "probe-head-ceiling-cases.json"


def render(document: Dict[str, Any]) -> str:
    """The one serialisation every case file uses (indented, declaration order, trailing newline)."""
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


# ── probe-architecture-cases.json ────────────────────────────────────────────

#: The layouts published as worked examples. miServer 055's FTDD §4.2a table names the first two figures.
LAYOUT_EXAMPLES = (
    ("mlp", {}, 2048),
    ("mlp", {}, 4096),
    ("mlp", {"hidden_widths": [16, 8], "activation": "gelu", "norm": "layernorm"}, 8),
    ("mlp", {"hidden_widths": [4], "activation": "silu"}, 8),
    ("linear", {}, 8),
    # 070: K = 2 barriers of a small shape sharing ONE mean/std (`barrier.{k}.` prefixes).
    ("barrier_mlp", {"k": 2, "per_barrier": {"hidden_widths": [16, 8], "activation": "gelu", "norm": "layernorm"}}, 8),
)


def architecture_cases() -> Dict[str, Any]:
    from src.ml import probe_architectures as pa

    types = []
    for name, spec in pa.PROBE_ARCHITECTURES.items():
        contract = pa.contract_params(name, None)
        types.append({
            "type": name,
            "registered": True,
            "capabilities": pa.capabilities_of(name).as_dict(),
            "allowed_rules": sorted(spec.allowed_rules),
            "allowed_bases": sorted(spec.allowed_bases),
            "default_params": contract,
        })
    capability_rows = []
    for name in pa.PROBE_ARCHITECTURES:
        if name == "linear":
            capability_rows.append({"type": name, "params": {}, "capabilities": pa.capabilities_of(name).as_dict()})
            continue
        for activation in pa.ACTIVATIONS:
            # A barrier's activation is its per-barrier one (070 D25: a ReLU barrier is monitor-only).
            params = {"per_barrier": {"activation": activation}} if name == "barrier_mlp" else {"activation": activation}
            capability_rows.append({
                "type": name, "params": params, "capabilities": pa.capabilities_of(name, params).as_dict(),
            })
    refused = []
    for name, reason in pa.RESERVED_ARCHITECTURES.items():
        refused.append({"type": name, "refused": "architecture_not_available", "reason": reason})
    unknown = "not_an_architecture"
    try:
        pa.capabilities_of(unknown)
    except pa.ArchitectureNotAvailable as exc:
        refused.append({"type": unknown, "refused": exc.code, "reason": exc.reason})
    layouts = []
    for name, params, d_model in LAYOUT_EXAMPLES:
        layout = pa.weights_layout(name, params, d_model)
        layouts.append({
            "type": name,
            "params": pa.contract_params(name, params),
            "d_model": d_model,
            "tensors": [t.as_dict() for t in layout.tensors],
            "parameter_count": layout.parameter_count,
            "data_bytes": layout.data_bytes,
            "header_bound": layout.header_bound,
            "bytes_window": {"greater_than": layout.min_bytes, "at_most": layout.max_bytes},
        })
    return {
        "kind": "mi.probe-architecture-cases/1",
        "description": (
            "Probe architectures from miWorkbench's live registry (backend/src/ml/probe_architectures.py): the "
            "derived capabilities of each registered type (steerable needs a C1 activation), the rules and bases "
            "each admits, the refusal for every reserved or unknown name, and worked weights layouts (tensor "
            "names in file order, float32 shapes [out, in], parameter_count excluding mean/std, data_bytes = 4 x "
            "every number, header_bound = 4096 + 512 x tensor count, and the file-size window "
            "8 + data_bytes < bytes <= 8 + header_bound + data_bytes). Generated by "
            "backend/scripts/generate_mlp_cases.py; do not edit by hand."
        ),
        "dtype": "F32",
        "header_bound_rule": {"base": 4096, "per_tensor": 512},
        "types": types,
        "capabilities": capability_rows,
        "refused": refused,
        "layouts": layouts,
    }


# ── mlp-probe-cases.json ─────────────────────────────────────────────────────

#: Shape of every case head: d = 8, two hidden blocks.
MLP_CASE_D = 8
MLP_CASE_WIDTHS = (6, 4)
MLP_CASE_T = 6
#: The channel whose training std is 0 in every case: it must be ZEROED, exactly as the linear head does.
MLP_CASE_DEGENERATE = 3
#: LayerNorm epsilon used by the layernorm cases. Larger than the default so a consumer that ignores it misses the
#: expected scores by far more than float32 rounding (the pre-norm variance is scaled to the same order).
MLP_CASE_NORM_EPS = 1e-2
#: Rule parameters, recorded per case for the rules that use them.
MLP_CASE_TAU = 0.5
MLP_CASE_WINDOW = 3


def _f32(tensor: Any) -> Any:
    """Round to float32 and back to float64: what is stored is exactly what is computed from."""
    import torch

    return tensor.to(torch.float32).to(torch.float64)


def _listed(tensor: Any) -> Any:
    import torch

    return tensor.to(torch.float32).tolist()


def _mlp_case_head(activation: str, norm: str, seed: int) -> Any:
    import torch

    from src.ml.mlp_head import MlpHead

    gen = torch.Generator().manual_seed(seed)
    widths = (MLP_CASE_D, *MLP_CASE_WIDTHS, 1)
    layers = []
    for i in range(len(widths) - 1):
        bound = 1.0 / widths[i] ** 0.5
        weight = (torch.rand(widths[i + 1], widths[i], generator=gen, dtype=torch.float64) * 2 - 1) * bound * 2
        bias = (torch.rand(widths[i + 1], generator=gen, dtype=torch.float64) * 2 - 1) * bound
        if norm == "layernorm" and i < len(widths) - 2:
            weight, bias = weight * 0.1, bias * 0.1   # pre-norm variance ~ norm_eps, so the eps is visible
        layers.append((_f32(weight), _f32(bias)))
    norms = ()
    if norm == "layernorm":
        norms = tuple(
            (
                _f32(1 + 0.5 * (torch.rand(w, generator=gen, dtype=torch.float64) * 2 - 1)),
                _f32(0.2 * (torch.rand(w, generator=gen, dtype=torch.float64) * 2 - 1)),
            )
            for w in MLP_CASE_WIDTHS
        )
    mean = _f32(torch.randn(MLP_CASE_D, generator=gen, dtype=torch.float64) * 0.5)
    std = _f32(0.5 + torch.rand(MLP_CASE_D, generator=gen, dtype=torch.float64) * 1.5)
    std[MLP_CASE_DEGENERATE] = 0.0
    activations = _f32(mean + torch.randn(MLP_CASE_T, MLP_CASE_D, generator=gen, dtype=torch.float64) * 1.5)
    head = MlpHead(
        layers=tuple(layers), activation=activation, norms=norms,
        norm_eps=MLP_CASE_NORM_EPS if norm == "layernorm" else 1e-5, mean=mean, std=std,
    )
    return head, activations


def _place_on_relu_kink(head: Any, activations: Any, token: int, unit: int) -> Any:
    """Move hidden unit `unit` of block 0 to within one float32 ulp ABOVE its ReLU kink at token `token`.

    c = (W_0 ẑ_t)_unit in float64; b_0[unit] starts at float32(-c) and steps by float32 `nextafter` until
    c + b_0[unit] > 0. The pre-activation is then positive and smaller than one float32 ulp of b_0[unit], so a
    consumer computing in float32 may land on either side of the kink: the case pins the float64 answer.
    """
    import dataclasses

    import torch

    from src.ml.probe_monitor_model import standardise_with

    z = standardise_with(activations, head.mean, head.std, head.eps)
    weight, bias = head.layers[0]
    c = float((z[token] @ weight[unit]).item())
    b = torch.tensor(-c, dtype=torch.float32)
    inf = torch.tensor(float("inf"), dtype=torch.float32)
    while c + float(b) <= 0:
        b = torch.nextafter(b, inf)
    new_bias = bias.clone()
    new_bias[unit] = float(b)
    layers = ((weight, new_bias), *head.layers[1:])
    return dataclasses.replace(head, layers=layers), c + float(b)


def _mlp_case(name: str, head: Any, activations: Any, rule: str, extra: Dict[str, Any]) -> Dict[str, Any]:
    from src.ml.probe_monitor_model import combine, rule_parameters

    rule_params = rule_parameters(rule, tau=MLP_CASE_TAU, window=MLP_CASE_WINDOW)
    scores = head.token_scores(activations)
    row = combine(rule, scores, tau=MLP_CASE_TAU, window=MLP_CASE_WINDOW)
    case: Dict[str, Any] = {
        "name": name,
        "params": head.params_dict(),
        "rule": rule,
        "rule_params": rule_params,
        "d_model": head.d_model,
        "eps": head.eps,
        "degenerate_channels": [MLP_CASE_DEGENERATE],
        "tensors": {key: _listed(value) for key, value in head.to_tensors().items()},
        "activations": _listed(activations),
        "expected_token_scores": _listed(scores),
        "expected_row_score": float(row.to("cpu").float().item()),
    }
    case.update(extra)
    return case


def mlp_cases() -> Dict[str, Any]:
    import torch

    from src.ml import probe_architectures as pa

    rules = [rule for rule in pa.RULES if rule in pa.PROBE_ARCHITECTURES["mlp"].allowed_rules]
    cases = []
    seed = 6900
    with torch.no_grad():
        for activation in pa.ACTIVATIONS:
            for norm in ("none", "layernorm"):
                seed += 1
                head, activations = _mlp_case_head(activation, norm, seed)
                for rule in rules:
                    cases.append(_mlp_case(f"{activation}-{norm}-{rule}", head, activations, rule, {"seed": seed}))
        seed += 1
        head, activations = _mlp_case_head("relu", "none", seed)
        head, pre = _place_on_relu_kink(head, activations, token=2, unit=0)
        cases.append(_mlp_case("relu-none-mean-kink", head, activations, "mean", {
            "seed": seed,
            "kink": {"token": 2, "hidden_layer": 0, "unit": 0, "pre_activation": pre},
        }))
    return {
        "kind": "mi.mlp-probe-cases/1",
        "description": (
            "MLP probe heads (backend/src/ml/mlp_head.py) and their expected scores: per activation x norm "
            "(none, layernorm) x every rule the mlp type admits, a seeded tiny head (d = 8, hidden [6, 4]), "
            "token activations (one row, no padding), the expected per-token scores and the row score from "
            "probe_monitor_model.combine with the recorded rule_params. Computed in float64 from the stored "
            "float32 values; stored as float32. Channel 3 has std 0 and must be zeroed by the standardisation. "
            "gelu is the exact (erf) form, gelu_tanh the tanh approximation; LayerNorm uses the biased variance "
            "and the case's norm_eps. The '-kink' case places hidden unit 0 of block 0 within one float32 ulp "
            "above its ReLU kink at token 2. Tensors use the D19 names in file order. Generated by "
            "backend/scripts/generate_mlp_cases.py; do not edit by hand."
        ),
        "dtype": "F32",
        "cases": cases,
    }


# ── probe-weights-header-cases.json ──────────────────────────────────────────

#: The default shapes whose real headers are published (070-A adds the barrier defaults).
HEADER_EXAMPLES = (("mlp", {}, 2048), ("mlp", {}, 4096),
                   ("barrier_mlp", {"k": 1}, 4096), ("barrier_mlp", {"k": 4}, 4096))


def header_cases() -> Dict[str, Any]:
    """Real headers: each default written over zero tensors through the REAL writer in a temporary directory."""
    import tempfile

    import numpy as np

    from src.ml import probe_architectures as pa
    from src.ml.safetensors_stream import probe_weights_metadata, read_header, write_weights

    entries = []
    with tempfile.TemporaryDirectory() as scratch:
        for name, params, d_model in HEADER_EXAMPLES:
            layout = pa.weights_layout(name, params, d_model)
            metadata = probe_weights_metadata(name, params)
            path = Path(scratch) / f"{name}-{d_model}.safetensors"
            zeros = (np.zeros(t.shape, dtype=np.float32) for t in layout.tensors)
            written = write_weights(path, list(layout.tensors), zeros, metadata)
            length, _ = read_header(path, bound=layout.header_bound)
            with open(path, "rb") as handle:
                handle.seek(8)
                header_text = handle.read(length).decode("utf-8")
            entries.append({
                "architecture": name,
                "params": pa.contract_params(name, params),
                "d_model": d_model,
                "tensor_count": len(layout.tensors),
                "header_length": length,
                "header": header_text,
                "data_bytes": layout.data_bytes,
                "bytes": written.bytes,
                "header_bound": layout.header_bound,
                "file_sha256": written.sha256,
            })
    return {
        "kind": "mi.probe-weights-header-cases/1",
        "description": (
            "Real probe weights-file headers written by miWorkbench's streaming writer "
            "(backend/src/ml/safetensors_stream.py) over zero-valued float32 tensors: the header text exactly as "
            "stored after the 8-byte little-endian length (JSON, __metadata__ first, tensors in manifest order, "
            "compact separators, space-padded to a multiple of 8), header_length, tensor_count, data_bytes, the "
            "whole file's bytes and SHA-256, and header_bound = 4096 + 512 x tensor_count, which every header "
            "must not exceed. Generated by backend/scripts/generate_mlp_cases.py; do not edit by hand."
        ),
        "header_bound_rule": {"base": 4096, "per_tensor": 512},
        "entries": entries,
    }


# ── probe-head-ceiling-cases.json ────────────────────────────────────────────

def _checkpoint_fixtures(root: Path) -> Dict[str, Path]:
    """Small real checkpoints: library-written safetensors (float32, packed 4-bit, three quantizations of one model),
    a `.bin` file, safetensors beside a `.bin` (mixed) and a truncated header. Deterministic bytes; the paths never reach the published file."""
    import torch
    from safetensors.torch import save_file

    def st(directory: str, tensors: Dict[str, Any], shard: str = "model.safetensors") -> Path:
        folder = root / directory
        folder.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(folder / shard), metadata={"format": "pt"})
        return folder

    out: Dict[str, Path] = {}
    f32 = {"embed.weight": torch.zeros(64, 32), "layers.0.weight": torch.zeros(32, 32), "norm.weight": torch.zeros(32)}
    out["float32"] = st("float32", f32)
    out["four_bit"] = st("four_bit", {
        "layers.0.weight": torch.zeros(512, dtype=torch.uint8),  # 1,024 parameters packed two per byte
        "layers.0.weight.absmax": torch.zeros(16),
        "embed.weight": torch.zeros(64, 32, dtype=torch.bfloat16),
    })
    out["q_fp16"] = st("q_fp16", {k: v.to(torch.float16) for k, v in f32.items()})
    out["q_int8"] = st("q_int8", {k: v.to(torch.int8) for k, v in f32.items()})
    out["q_4bit"] = st("q_4bit", {"packed": torch.zeros(1584, dtype=torch.uint8), "absmax": torch.zeros(50)})
    binary = root / "bin"
    binary.mkdir()
    (binary / "pytorch_model.bin").write_bytes(bytes(range(256)) * 40)
    damaged = st("damaged", f32)
    shard = damaged / "model.safetensors"
    shard.write_bytes(shard.read_bytes()[:40])  # the header is cut short
    out["bin"] = binary
    # Both formats in one repository (D20, review 069-A m-3): measured by the safetensors headers only; the
    # `.bin` beside them is not counted again.
    mixed = st("mixed", f32)
    (mixed / "pytorch_model.bin").write_bytes(bytes(range(256)) * 40)
    out["mixed"] = mixed
    out["damaged"] = damaged
    return out


def _miserver_order(override, header, files, served) -> Dict[str, Any]:
    """miServer 055 FTDD §6.5a: override → checkpoint (headers, else files) → its served model, only when no
    checkpoint bytes are known → unknown."""
    if override is not None:
        return {"bytes": override, "basis": "override"}
    if header is not None:
        return {"bytes": header, "basis": "checkpoint_headers"}
    if files is not None:
        return {"bytes": files, "basis": "weight_files"}
    if served:
        return {"bytes": served, "basis": "served_model"}
    return {"bytes": None, "basis": "unknown"}


def ceiling_cases() -> Dict[str, Any]:
    import tempfile

    from src.services.probe_size import checkpoint_bytes, resolve_ceiling

    def ckpt(measured, params_count, native_dtype, quantization, served_dtype):
        header, files = measured
        return {
            "header_tensor_bytes": header,
            "weight_file_bytes": files,
            "params_count": params_count,
            "native_dtype": native_dtype,
            "quantization": quantization,
            "served_dtype": served_dtype,
        }

    with tempfile.TemporaryDirectory() as scratch:
        dirs = _checkpoint_fixtures(Path(scratch))
        m = {name: checkpoint_bytes(path) for name, path in dirs.items()}
    quant_rows = [
        {"quantization": q, "header_tensor_bytes": m[k][0], "weight_file_bytes": m[k][1]}
        for q, k in (("FP16", "q_fp16"), ("Q8", "q_int8"), ("Q4", "q_4bit"))
    ]
    largest = max(quant_rows, key=lambda r: r["header_tensor_bytes"])
    rows_in = [
        ("override_set_wins", 2_097_152,
         ckpt(m["float32"], 3_104, "float32", "FP32", "float32"), 12_416, None),
        ("float32_checkpoint_served_bfloat16", None,
         ckpt(m["float32"], 3_104, "float32", "FP32", "bfloat16"), 6_208, None),
        ("prequantized_4bit_checkpoint", None,
         ckpt(m["four_bit"], 3_088, "bfloat16", "Q4", "bfloat16"), 4_672, None),
        ("mixed_checkpoint", None,
         ckpt(m["mixed"], 3_104, "float32", "FP32", "float32"), None, None),
        ("bin_checkpoint_counts_weight_files", None,
         ckpt(m["bin"], 2_560, "float32", "FP32", "float32"), None, None),
        ("damaged_header_counts_weight_files", None,
         ckpt(m["damaged"], 3_104, "float32", "FP32", "float32"), None, None),
        ("several_quantization_rows_largest", None,
         ckpt((largest["header_tensor_bytes"], largest["weight_file_bytes"]), 3_104, "float16", "FP16", "float16"),
         None, quant_rows),
        ("null_dtype_no_bytes_no_served_model", None,
         ckpt((None, None), 1_000_000_000, None, "FP16", None), None, None),
        ("no_checkpoint_bytes_loaded_model", None,
         ckpt((None, None), 1_000_000_000, "bfloat16", "FP16", "bfloat16"), 2_000_000_000, None),
    ]
    rows = []
    for name, override, checkpoint, served, quantization_rows in rows_in:
        header, files = checkpoint["header_tensor_bytes"], checkpoint["weight_file_bytes"]
        ours = resolve_ceiling(override, header, files)
        rows.append({
            "name": name,
            "override_bytes": override,
            "checkpoint": checkpoint,
            "quantization_rows": quantization_rows,
            "served_parameter_bytes": served,
            "expected": _miserver_order(override, header, files, served),
            "expected_without_served_model": ours.as_dict(),
        })
    return {
        "kind": "mi.probe-head-ceiling-cases/1",
        "description": (
            "The probe-definition ceiling rule shared by miWorkbench 069 and miServer 055 (review M3): operator "
            "override if set; else the sum of tensor data bytes in the checkpoint's safetensors headers; else (no "
            "readable header: a .bin checkpoint or a damaged header) the sum of the weight files' sizes; else "
            "unknown (head_ceiling_unknown); never params_count x an assumed dtype width. `expected` is miServer's "
            "order, which adds its loaded model's tensor bytes (served_model) only when no checkpoint bytes are "
            "known; `expected_without_served_model` is miWorkbench's. `checkpoint` figures were measured from real "
            "fixture checkpoints by services/probe_size.checkpoint_bytes; where a model has several quantization "
            "rows (`quantization_rows`, null otherwise) `checkpoint` is the largest, as miServer reads them. "
            "Generated by backend/scripts/generate_mlp_cases.py; do not edit by hand."
        ),
        "bases": ["override", "checkpoint_headers", "weight_files", "served_model", "unknown"],
        "rows": rows,
    }


GENERATORS = {
    ARCHITECTURE_CASES: architecture_cases,
    MLP_CASES: mlp_cases,
    HEADER_CASES: header_cases,
    CEILING_CASES: ceiling_cases,
}


def main() -> None:
    for path, build in GENERATORS.items():
        try:
            text = render(build())
        except NotImplementedError:
            print(f"skipped {path.name} (generator not implemented yet)")
            continue
        path.write_text(text)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
