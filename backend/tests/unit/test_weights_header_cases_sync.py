"""`docs/schemas/probe-weights-header-cases.json` is the real writer's output (069 FR-069.22; consumed by miServer 055).

Regenerate with `cd backend && python -m scripts.generate_mlp_cases`, then READ THE DIFF.
"""
from __future__ import annotations

import json
import struct

import numpy as np
import pytest

from scripts.generate_mlp_cases import HEADER_CASES, header_cases, render
from src.ml import probe_architectures as pa
from src.ml.safetensors_stream import probe_weights_metadata, safetensors_header, write_weights

PUBLISHED = json.loads(HEADER_CASES.read_text())


def test_published_file_equals_the_generator():
    assert HEADER_CASES.read_text() == render(header_cases())


def test_kind_and_mlp_defaults_present():
    assert PUBLISHED["kind"] == "mi.probe-weights-header-cases/1"
    shapes = {(e["architecture"], e["d_model"]) for e in PUBLISHED["entries"]}
    assert {("mlp", 2048), ("mlp", 4096)} <= shapes


@pytest.mark.parametrize("entry", PUBLISHED["entries"], ids=lambda e: f'{e["architecture"]}-{e["d_model"]}')
def test_entry_is_within_bound_and_equals_the_writer(entry, tmp_path):
    count = entry["tensor_count"]
    assert entry["header_length"] <= 4_096 + 512 * count == entry["header_bound"]
    assert len(entry["header"].encode("utf-8")) == entry["header_length"]
    layout = pa.weights_layout(entry["architecture"], entry["params"], entry["d_model"])
    assert len(layout.tensors) == count and layout.data_bytes == entry["data_bytes"]
    metadata = probe_weights_metadata(entry["architecture"], entry["params"])
    header = safetensors_header(list(layout.tensors), metadata)
    assert header.decode("utf-8") == entry["header"]
    assert entry["bytes"] == 8 + entry["header_length"] + entry["data_bytes"]
    if entry["architecture"] == "mlp":
        path = tmp_path / "w.safetensors"
        written = write_weights(path, list(layout.tensors),
                                (np.zeros(t.shape, np.float32) for t in layout.tensors), metadata)
        with open(path, "rb") as handle:
            head = handle.read(8 + entry["header_length"])
        assert head == struct.pack("<Q", entry["header_length"]) + entry["header"].encode("utf-8")
        assert (written.bytes, written.sha256) == (entry["bytes"], entry["file_sha256"])
