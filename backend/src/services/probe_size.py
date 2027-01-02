"""The ceiling on a probe definition's bytes (069 D069-14, FR-069.23; FTDD §4.1 "The ceiling").

WHY THE MODEL'S OWN BYTES. The operator refused a small fixed cap ("Why am I constraining to 2MB?"). A head larger than
the model it reads is not a probe, so the default ceiling is the model's weight bytes AS ITS CHECKPOINT STORES THEM;
the operator may override it with `probe_definition_max_bytes`.

THE RULE (`resolve_ceiling`, pure, shared with miServer 055 through `docs/schemas/probe-head-ceiling-cases.json`):
override if set → the sum of tensor data bytes in the checkpoint's safetensors headers → (no readable header: a `.bin`
checkpoint or a damaged header) the sum of the weight files' sizes → unknown (`head_ceiling_unknown`).

⚠ NEVER `params_count × an assumed dtype width` (review M3): it disagrees with miServer ≈ 4× for a pre-quantized
checkpoint, 2× for a float32 checkpoint served in bfloat16, and is undefined for a NULL dtype. miServer inserts one
step we do not have (its loaded model's bytes, only when no checkpoint bytes exist), so the case file carries both
orders.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from ..core import runtime_settings
from ..core.config import settings
from ..ml.safetensors_stream import read_header

__all__ = [
    "Ceiling",
    "HeadCeilingUnknown",
    "HeadTooLarge",
    "SETTING",
    "check_declared",
    "checkpoint_bytes",
    "definition_ceiling",
    "model_weight_bytes",
    "resolve_ceiling",
]

Basis = Literal["override", "checkpoint_headers", "weight_files", "unknown"]
SETTING = "probe_definition_max_bytes"

#: A checkpoint header larger than this is treated as damaged (a hostile length must not be read). Real model
#: headers are kilobytes to a few MB; 100 MB is the safetensors library's own limit.
CHECKPOINT_HEADER_BOUND = 100_000_000
#: Non-safetensors weight files counted by size.
OTHER_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth")


@dataclass(frozen=True)
class Ceiling:
    bytes: Optional[int]
    basis: Basis

    def as_dict(self) -> Dict[str, Any]:
        return {"bytes": self.bytes, "basis": self.basis}


def resolve_ceiling(
    override: Optional[int], header_tensor_bytes: Optional[int], weight_file_bytes: Optional[int]
) -> Ceiling:
    """The rule, pure. First that applies wins."""
    if override is not None:
        return Ceiling(int(override), "override")
    if header_tensor_bytes is not None:
        return Ceiling(int(header_tensor_bytes), "checkpoint_headers")
    if weight_file_bytes is not None:
        return Ceiling(int(weight_file_bytes), "weight_files")
    return Ceiling(None, "unknown")


def _weight_files(root: Path) -> Tuple[List[Path], List[Path]]:
    """(safetensors files, other weight files) under `root`, each real file once (HF caches symlink into blobs)."""
    seen = set()
    safetensors: List[Path] = []
    others: List[Path] = []
    for path in sorted(root.rglob("*")):
        name = path.name.lower()
        is_st = name.endswith(".safetensors")
        is_other = name.endswith(OTHER_WEIGHT_SUFFIXES)
        if not (is_st or is_other) or not path.is_file():
            continue
        real = os.path.realpath(path)
        if real in seen:
            continue
        seen.add(real)
        (safetensors if is_st else others).append(path)
    return safetensors, others


def _header_tensor_bytes(path: Path) -> int:
    _, header = read_header(path, bound=CHECKPOINT_HEADER_BOUND)
    total = 0
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        if not (isinstance(start, int) and isinstance(end, int) and 0 <= start <= end):
            raise ValueError(f"{path}: bad data_offsets for {name!r}")
        total += end - start
    return total


_MEMO: Dict[Tuple[str, float], Tuple[Optional[int], Optional[int]]] = {}


def _scan(root: Path) -> Tuple[Optional[int], Optional[int]]:
    safetensors, others = _weight_files(root)
    if not safetensors and not others:
        return None, None
    file_bytes = sum(p.stat().st_size for p in safetensors + others)
    if not safetensors:  # a `.bin`/`.pt` checkpoint has no header figure (D20: file size only without safetensors)
        return None, file_bytes
    # A repository shipping BOTH formats (`model.safetensors` beside `pytorch_model.bin`, or a stray
    # `training_args.bin`) is measured by its safetensors headers, as D20 says; summing both formats' files
    # doubled the ceiling (review 069-A m-3).
    try:
        header_bytes = sum(_header_tensor_bytes(p) for p in safetensors)
    except (OSError, ValueError, KeyError, TypeError):
        return None, file_bytes  # a damaged or truncated header: fall back to file sizes
    return header_bytes, file_bytes


def _tree_mtime(root: Path) -> float:
    latest = root.stat().st_mtime
    for path in root.rglob("*"):
        try:
            latest = max(latest, path.stat().st_mtime)
        except OSError:
            continue
    return latest


def checkpoint_bytes(directory: Optional[Path]) -> Tuple[Optional[int], Optional[int]]:
    """`(header_tensor_bytes | None, weight_file_bytes | None)` of the checkpoint under `directory`.

    Reads headers only. Memoised per (path, newest mtime under it), so a re-download is seen."""
    if directory is None:
        return None, None
    root = Path(directory)
    if not root.is_dir():
        return None, None
    key = (str(root.resolve()), _tree_mtime(root))
    if key not in _MEMO:
        _MEMO[key] = _scan(root)
    return _MEMO[key]


def _model_dir(model: Any) -> Optional[Path]:
    file_path = getattr(model, "file_path", None) if model is not None else None
    if not file_path:
        return None
    return settings.resolve_data_path(file_path)


def model_weight_bytes(model: Any) -> Optional[int]:
    """The model's weight bytes by the rule without the override (header bytes, else file sizes), or None."""
    header, files = checkpoint_bytes(_model_dir(model))
    return resolve_ceiling(None, header, files).bytes


def definition_ceiling(model: Any) -> Ceiling:
    """The ceiling for a probe on `model` (an ORM `Model` row, or anything with `file_path`). Reads the runtime
    setting on every call."""
    override = runtime_settings.effective().probe_definition_max_bytes
    if override is not None:
        return resolve_ceiling(override, None, None)
    header, files = checkpoint_bytes(_model_dir(model))
    return resolve_ceiling(None, header, files)


class _CeilingError(ValueError):
    code: str  # set by each subclass; both are registered in core/error_codes.py
    status_code = 422

    def __init__(self, total_bytes: int, ceiling: Ceiling, model_weight_bytes: Optional[int], next_: List[Any]):
        self.bytes = total_bytes
        self.ceiling = ceiling
        self.model_weight_bytes = model_weight_bytes
        self.next = next_
        super().__init__(f"{self.code}: {total_bytes} bytes against ceiling {ceiling.bytes} ({ceiling.basis})")

    def _body(self) -> Dict[str, Any]:
        return {
            "bytes": self.bytes,
            "ceiling": self.ceiling.bytes,
            "basis": self.ceiling.basis,
            "setting": SETTING,
            "model_weight_bytes": self.model_weight_bytes,
            "next": list(self.next),
        }


class HeadTooLarge(_CeilingError):
    code = "head_too_large"

    def detail(self) -> Dict[str, Any]:
        # The code is a literal at each site, so the error-code registry's scan resolves it (test_error_codes_registry).
        return {"code": "head_too_large", **self._body()}


class HeadCeilingUnknown(_CeilingError):
    code = "head_ceiling_unknown"

    def detail(self) -> Dict[str, Any]:
        return {"code": "head_ceiling_unknown", **self._body()}


def check_declared(total_bytes: int, model: Any) -> Ceiling:
    """Refuse `total_bytes` (a definition's declared or written bytes) over the model's ceiling; return the ceiling."""
    ceiling = definition_ceiling(model)
    weight_bytes = model_weight_bytes(model)
    if ceiling.bytes is None:
        raise HeadCeilingUnknown(total_bytes, ceiling, weight_bytes, [
            {"action": "set_setting", "setting": SETTING, "why": "no readable checkpoint weights to bound the head"},
            {"action": "download_model", "why": "re-download the model so its checkpoint can be read"},
        ])
    if total_bytes > ceiling.bytes:
        raise HeadTooLarge(total_bytes, ceiling, weight_bytes, [
            {"action": "set_setting", "setting": SETTING, "why": "raise the ceiling, or declare a smaller head"},
        ])
    return ceiling
