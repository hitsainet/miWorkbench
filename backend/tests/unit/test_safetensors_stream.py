"""The streaming weights writer against the installed `safetensors` library (069 FR-069.20, FR-069.22; FTID §3).

⚠ KEY ORDER (recorded, FTID §3): `safetensors.torch.save` (0.8.0 here) orders tensors BY NAME and lays the data out in
that order; our writer keeps the MANIFEST order (`mean`, `std`, `layers.0.weight`, …). The headers are therefore equal
modulo tensor order and data offsets: the same metadata, the same tensor names, dtypes, shapes and per-tensor data
sizes, the same padding rule. Every reader loads both. We keep ours: the contract is `probe-weights-header-cases.json`.
"""
from __future__ import annotations

import hashlib
import json
import struct

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save as library_save

from src.ml.probe_architectures import TensorSpec, header_bound, tensor_manifest
from src.ml.safetensors_stream import (
    HeaderTooLarge,
    read_header,
    safetensors_header,
    sha256_of_file,
    write_weights,
)

METADATA = {"architecture": "mlp", "activation": "relu", "norm": "none", "norm_eps": "1e-05", "format_version": "1"}


def _manifest(d=64):
    return tensor_manifest("mlp", {"hidden_widths": [16, 8]}, d)


def _tensors(manifest, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(*spec.shape, generator=gen, dtype=torch.float32) for spec in manifest]


def test_library_reads_what_we_write(tmp_path):
    manifest = _manifest()
    tensors = _tensors(manifest)
    path = tmp_path / "w.safetensors"
    write_weights(path, manifest, iter(tensors), METADATA)
    with safe_open(str(path), framework="pt") as handle:
        assert handle.metadata() == METADATA
        assert set(handle.keys()) == {spec.name for spec in manifest}
        for spec, tensor in zip(manifest, tensors):
            assert torch.equal(handle.get_tensor(spec.name), tensor)


def test_header_matches_library_for_defaults(tmp_path):
    """Equal modulo tensor order (see the module docstring): metadata, names, dtypes, shapes, sizes, padding."""
    manifest = tensor_manifest("mlp", {}, 2048)
    zeros = {spec.name: torch.zeros(*spec.shape) for spec in manifest}
    blob = library_save(zeros, metadata=METADATA)
    (lib_len,) = struct.unpack("<Q", blob[:8])
    lib = json.loads(blob[8:8 + lib_len])
    ours_raw = safetensors_header(manifest, METADATA)
    ours = json.loads(ours_raw)
    assert len(ours_raw) % 8 == 0 and lib_len % 8 == 0
    # Same padding rule: spaces after the JSON up to a multiple of 8 (lengths differ only by the offsets' digits).
    lib_raw = blob[8:8 + lib_len]
    assert lib_raw.rstrip(b" ") + b" " * (lib_len - len(lib_raw.rstrip(b" "))) == lib_raw
    assert len(ours_raw) - len(ours_raw.rstrip(b" ")) == (-len(ours_raw.rstrip(b" "))) % 8
    assert lib_len - len(lib_raw.rstrip(b" ")) == (-len(lib_raw.rstrip(b" "))) % 8
    assert ours["__metadata__"] == lib["__metadata__"]
    assert set(ours) == set(lib)
    for name in ours:
        if name == "__metadata__":
            continue
        a, b = ours[name], lib[name]
        assert (a["dtype"], a["shape"]) == (b["dtype"], b["shape"])
        assert a["data_offsets"][1] - a["data_offsets"][0] == b["data_offsets"][1] - b["data_offsets"][0]
    # Ours is in manifest order and tiles the data region.
    names = [k for k in ours if k != "__metadata__"]
    assert names == [spec.name for spec in manifest]
    end = 0
    for name in names:
        assert ours[name]["data_offsets"][0] == end
        end = ours[name]["data_offsets"][1]


@pytest.mark.parametrize("d", [2048, 4096])
def test_header_within_bound(d):
    manifest = tensor_manifest("mlp", {}, d)
    assert len(safetensors_header(manifest, METADATA)) <= header_bound(len(manifest))


def test_digest_is_of_written_bytes(tmp_path):
    manifest = _manifest()
    path = tmp_path / "w.safetensors"
    written = write_weights(path, manifest, _tensors(manifest), METADATA)
    data = path.read_bytes()
    assert written.bytes == len(data)
    assert written.sha256 == hashlib.sha256(data).hexdigest() == sha256_of_file(path, chunk=7)
    assert [p.name for p in tmp_path.iterdir()] == ["w.safetensors"]  # no temp file left behind


def test_shape_mismatch_refused_and_nothing_left(tmp_path):
    manifest = _manifest()
    tensors = _tensors(manifest)
    tensors[2] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="shape"):
        write_weights(tmp_path / "w.safetensors", manifest, tensors, METADATA)
    assert list(tmp_path.iterdir()) == []


def test_dtype_and_count_mismatch_refused(tmp_path):
    manifest = [TensorSpec("a", "F32", (2,))]
    with pytest.raises(ValueError, match="dtype"):
        write_weights(tmp_path / "w", manifest, [np.zeros(2, dtype=np.float64)], None)
    with pytest.raises(ValueError, match="more tensors"):
        write_weights(tmp_path / "w", manifest, [np.zeros(2, np.float32)] * 2, None)
    with pytest.raises(ValueError, match="fewer"):
        write_weights(tmp_path / "w", manifest, [], None)


def test_read_header_reads_and_bounds(tmp_path):
    manifest = _manifest()
    path = tmp_path / "w.safetensors"
    write_weights(path, manifest, _tensors(manifest), METADATA)
    length, header = read_header(path, bound=header_bound(len(manifest)))
    assert length == len(safetensors_header(manifest, METADATA))
    assert header["__metadata__"] == METADATA
    with pytest.raises(HeaderTooLarge):
        read_header(path, bound=length - 1)
    truncated = tmp_path / "t.safetensors"
    truncated.write_bytes(path.read_bytes()[: 8 + length // 2])
    with pytest.raises(ValueError, match="truncated"):
        read_header(truncated)
