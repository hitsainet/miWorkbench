"""The probe-definition ceiling (069 D069-14, FR-069.23; `services/probe_size.py`). No database."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from src.core import runtime_settings
from src.services import probe_size
from src.services.probe_size import (
    Ceiling,
    HeadCeilingUnknown,
    HeadTooLarge,
    check_declared,
    checkpoint_bytes,
    definition_ceiling,
    resolve_ceiling,
)


@pytest.fixture(autouse=True)
def _fresh():
    runtime_settings.reset()
    probe_size._MEMO.clear()
    yield
    runtime_settings.reset()
    probe_size._MEMO.clear()


def _two_file_checkpoint(root):
    root.mkdir(parents=True, exist_ok=True)
    save_file({"a": torch.zeros(10, 4), "b": torch.zeros(3, dtype=torch.bfloat16)}, str(root / "model-00001-of-00002.safetensors"),
              metadata={"format": "pt"})
    save_file({"c": torch.zeros(5, dtype=torch.uint8)}, str(root / "model-00002-of-00002.safetensors"))
    (root / "config.json").write_text("{}")
    return 10 * 4 * 4 + 3 * 2 + 5  # exact tensor data bytes, as stored


def test_two_file_checkpoint_gives_exact_tensor_bytes(tmp_path):
    expected = _two_file_checkpoint(tmp_path / "m")
    header, files = checkpoint_bytes(tmp_path / "m")
    assert header == expected
    assert files > expected  # the files also hold their headers


def test_packed_bytes_counted_as_stored(tmp_path):
    root = tmp_path / "q"
    root.mkdir()
    # A 4-bit checkpoint stores packed uint8: 1,000 parameters in 500 bytes.
    save_file({"w.packed": torch.zeros(500, dtype=torch.uint8)}, str(root / "model.safetensors"))
    assert checkpoint_bytes(root)[0] == 500


def test_no_checkpoint_is_none(tmp_path):
    assert checkpoint_bytes(None) == (None, None)
    assert checkpoint_bytes(tmp_path / "missing") == (None, None)
    (tmp_path / "empty").mkdir()
    assert checkpoint_bytes(tmp_path / "empty") == (None, None)
    assert definition_ceiling(SimpleNamespace(file_path=None)) == Ceiling(None, "unknown")


def test_damaged_header_falls_back_to_weight_files(tmp_path):
    root = tmp_path / "d"
    _two_file_checkpoint(root)
    shard = root / "model-00002-of-00002.safetensors"
    shard.write_bytes(shard.read_bytes()[:20])  # the header is cut short
    header, files = checkpoint_bytes(root)
    assert header is None
    assert files == sum(p.stat().st_size for p in root.glob("*.safetensors"))
    assert resolve_ceiling(None, header, files).basis == "weight_files"


def test_bin_checkpoint_counts_file_sizes(tmp_path):
    root = tmp_path / "b"
    root.mkdir()
    (root / "pytorch_model.bin").write_bytes(b"\0" * 1234)
    assert checkpoint_bytes(root) == (None, 1234)


def test_resolve_order():
    assert resolve_ceiling(7, 8, 9) == Ceiling(7, "override")
    assert resolve_ceiling(None, 8, 9) == Ceiling(8, "checkpoint_headers")
    assert resolve_ceiling(None, None, 9) == Ceiling(9, "weight_files")
    assert resolve_ceiling(None, None, None) == Ceiling(None, "unknown")


def test_override_takes_precedence_over_the_checkpoint(tmp_path):
    _two_file_checkpoint(tmp_path / "m")
    model = SimpleNamespace(file_path=str(tmp_path / "m"))
    assert definition_ceiling(model).basis == "checkpoint_headers"
    runtime_settings.apply({"probe_definition_max_bytes": 2_000_000})
    assert definition_ceiling(model) == Ceiling(2_000_000, "override")


def test_definition_ceiling_reads_the_runtime_setting_each_call(tmp_path):
    """The reader test for `probe_definition_max_bytes` (test_environment_readers.READER_TESTS)."""
    model = SimpleNamespace(file_path=str(tmp_path / "none"))
    assert definition_ceiling(model) == Ceiling(None, "unknown")
    runtime_settings.apply({"probe_definition_max_bytes": 3_000_000})
    assert definition_ceiling(model) == Ceiling(3_000_000, "override")
    runtime_settings.apply({"probe_definition_max_bytes": 4_000_000})
    assert definition_ceiling(model) == Ceiling(4_000_000, "override")
    runtime_settings.apply({})
    assert definition_ceiling(model).basis == "unknown"


def test_check_declared_refusals(tmp_path):
    expected = _two_file_checkpoint(tmp_path / "m")
    model = SimpleNamespace(file_path=str(tmp_path / "m"))
    assert check_declared(expected, model).bytes == expected
    with pytest.raises(HeadTooLarge) as too_large:
        check_declared(expected + 1, model)
    detail = too_large.value.detail()
    assert detail["code"] == "head_too_large"
    assert (detail["bytes"], detail["ceiling"], detail["basis"]) == (expected + 1, expected, "checkpoint_headers")
    assert detail["setting"] == "probe_definition_max_bytes" and detail["model_weight_bytes"] == expected
    with pytest.raises(HeadCeilingUnknown) as unknown:
        check_declared(1, SimpleNamespace(file_path=None))
    assert unknown.value.detail()["code"] == "head_ceiling_unknown"
    assert unknown.value.detail()["next"]


def test_memo_sees_a_redownload(tmp_path):
    root = tmp_path / "m"
    root.mkdir()
    save_file({"a": torch.zeros(4)}, str(root / "model.safetensors"))
    assert checkpoint_bytes(root)[0] == 16
    import os
    save_file({"a": torch.zeros(8)}, str(root / "model.safetensors"))
    st = (root / "model.safetensors").stat()
    os.utime(root / "model.safetensors", (st.st_atime, st.st_mtime + 10))
    assert checkpoint_bytes(root)[0] == 32
