"""A streaming safetensors writer and a bounded header reader (069 FR-069.20, FR-069.22; FTDD §8, T11).

WHY NOT `safetensors.torch.save_file`. The library builds the whole file in memory before writing it; a barrier head
of hundreds of MB (070) would sit in RAM twice. This writer emits the 8-byte length, the header, then each tensor's
bytes in MANIFEST ORDER, hashing as it writes, so the peak is one tensor.

THE FORMAT (safetensors, checked against the installed library by `test_safetensors_stream.py`): a little-endian u64
header length, a JSON header (`__metadata__` first, then one entry per tensor `{dtype, shape, data_offsets}` whose
offsets tile the data region in order), padded with spaces to a multiple of 8, then the data. Compact separators.

⚠ ONE KNOWN DIFFERENCE FROM THE LIBRARY: `safetensors.torch.save` orders tensors by name (and lays the data out in that
order); we keep the manifest's order (`mean`, `std`, `layers.0.weight`, …). Both are valid files every reader loads;
the contract is the published `probe-weights-header-cases.json`, not the library's choice (FTID §3).

`ml/` imports nothing from `services/`.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from .probe_architectures import TensorSpec

__all__ = [
    "HeaderTooLarge",
    "probe_weights_metadata",
    "WrittenFile",
    "read_header",
    "safetensors_header",
    "sha256_of_file",
    "write_weights",
]

#: safetensors dtype → (numpy dtype, bytes per element). Probe weights are float32 only (D18).
_DTYPES = {"F32": (np.dtype("<f4"), 4)}


class HeaderTooLarge(ValueError):
    """A header longer than the caller's bound: refused before a byte of it is read."""


@dataclass(frozen=True)
class WrittenFile:
    sha256: str
    bytes: int


def _element_size(spec: TensorSpec) -> int:
    if spec.dtype not in _DTYPES:
        raise ValueError(f"unsupported dtype {spec.dtype!r} for tensor {spec.name!r}")
    return _DTYPES[spec.dtype][1]


def safetensors_header(manifest: Sequence[TensorSpec], metadata: Optional[Mapping[str, str]]) -> bytes:
    """The JSON header (padded, WITHOUT the 8-byte length) for these tensors in this order."""
    header: Dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    for spec in manifest:
        size = spec.numel * _element_size(spec)
        header[spec.name] = {"dtype": spec.dtype, "shape": list(spec.shape), "data_offsets": [offset, offset + size]}
        offset += size
    text = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(text)) % 8
    return text + b" " * pad


def probe_weights_metadata(type_: str, params: Any) -> Dict[str, str]:
    """A probe weights file's `__metadata__` (FTDD §4.3), every value a string, in this order:
    `architecture`, `activation`, `norm`, `norm_eps` (Python `repr` of the float), for a barrier `kappa` and `delta`
    (070), `format_version` "1"."""
    from .probe_architectures import resolve

    _, parsed = resolve({"type": type_, "params": params})
    metadata: Dict[str, str] = {"architecture": type_}
    # A barrier (070 FTDD §4.2) states its per-barrier shape here, then its κ and δ.
    shape = getattr(parsed, "per_barrier", parsed)
    for key in ("activation", "norm"):
        if hasattr(shape, key):
            metadata[key] = str(getattr(shape, key))
    if hasattr(shape, "norm_eps"):
        metadata["norm_eps"] = repr(float(shape.norm_eps))
    if type_ == "barrier_mlp":
        metadata["kappa"] = repr(float(parsed.kappa))
        metadata["delta"] = repr(float(parsed.delta))
    metadata["format_version"] = "1"
    return metadata


def _tensor_bytes(spec: TensorSpec, tensor: Any) -> bytes:
    if hasattr(tensor, "detach"):  # torch, without importing it here
        tensor = tensor.detach().cpu().contiguous().numpy()
    array = np.asarray(tensor)
    want_dtype = _DTYPES[spec.dtype][0]
    if array.dtype != np.float32:
        raise ValueError(f"tensor {spec.name!r} has dtype {array.dtype}, the manifest says {spec.dtype}")
    if tuple(array.shape) != tuple(spec.shape):
        raise ValueError(f"tensor {spec.name!r} has shape {tuple(array.shape)}, the manifest says {tuple(spec.shape)}")
    return np.ascontiguousarray(array, dtype=want_dtype).tobytes()


def write_weights(
    path: Path,
    manifest: Sequence[TensorSpec],
    tensors: Iterable[Any],
    metadata: Optional[Mapping[str, str]],
) -> WrittenFile:
    """Write `tensors` (one per manifest entry, in order) to `path` atomically; returns the digest of what was written.

    A temporary file in the same directory is flushed, fsynced and renamed over `path`; on any error it is removed.
    """
    path = Path(path)
    header = safetensors_header(manifest, metadata)
    digest = hashlib.sha256()
    written = 0
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            def emit(chunk: bytes) -> None:
                nonlocal written
                handle.write(chunk)
                digest.update(chunk)
                written += len(chunk)

            emit(struct.pack("<Q", len(header)))
            emit(header)
            iterator = iter(tensors)
            for spec in manifest:
                try:
                    tensor = next(iterator)
                except StopIteration:
                    raise ValueError(f"fewer tensors than the manifest: {spec.name!r} is missing") from None
                emit(_tensor_bytes(spec, tensor))
            if next(iterator, _END) is not _END:
                raise ValueError("more tensors than the manifest")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise
    return WrittenFile(sha256=digest.hexdigest(), bytes=written)


_END = object()


def read_header(path: Path, *, bound: Optional[int] = None) -> Tuple[int, Dict[str, Any]]:
    """`(header_length, header)` reading only `8 + header_length` bytes. Refuses a length over `bound`, a file shorter
    than its stated header, and a header that is not a JSON object (`ValueError`)."""
    with open(path, "rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path}: shorter than the 8-byte header length")
        (length,) = struct.unpack("<Q", prefix)
        if bound is not None and length > bound:
            raise HeaderTooLarge(f"{path}: header length {length} exceeds the bound {bound}")
        raw = handle.read(length)
    if len(raw) != length:
        raise ValueError(f"{path}: header truncated ({len(raw)} of {length} bytes)")
    try:
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{path}: header is not JSON: {exc}") from None
    if not isinstance(header, dict):
        raise ValueError(f"{path}: header is not a JSON object")
    return length, header


def sha256_of_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
