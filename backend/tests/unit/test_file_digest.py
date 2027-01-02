"""`services/file_digest.sha256_cached`: hashed once while unchanged, again after any change (069/070 debt)."""
from __future__ import annotations

import hashlib
import os

import pytest

from src.services import file_digest


@pytest.fixture(autouse=True)
def _fresh():
    file_digest.clear()
    yield
    file_digest.clear()


def _count_reads(monkeypatch):
    calls = []
    real = file_digest.hash_file

    def counting(path):
        calls.append(str(path))
        return real(path)

    monkeypatch.setattr(file_digest, "hash_file", counting)
    return calls


def test_unchanged_file_is_hashed_once(tmp_path, monkeypatch):
    path = tmp_path / "head.safetensors"
    path.write_bytes(b"abc" * 1000)
    calls = _count_reads(monkeypatch)
    first = file_digest.sha256_cached(path)
    second = file_digest.sha256_cached(path)
    assert first == second == hashlib.sha256(b"abc" * 1000).hexdigest()
    assert len(calls) == 1


def test_rewritten_file_is_hashed_again(tmp_path, monkeypatch):
    path = tmp_path / "head.safetensors"
    path.write_bytes(b"one")
    calls = _count_reads(monkeypatch)
    assert file_digest.sha256_cached(path) == hashlib.sha256(b"one").hexdigest()
    path.write_bytes(b"two")          # same size, new mtime
    os.utime(path, ns=(1, 2))         # and a different mtime_ns even on a coarse clock
    assert file_digest.sha256_cached(path) == hashlib.sha256(b"two").hexdigest()
    assert len(calls) == 2


def test_replaced_by_rename_is_hashed_again(tmp_path):
    path = tmp_path / "head.safetensors"
    path.write_bytes(b"one")
    stat = path.stat()
    assert file_digest.sha256_cached(path) == hashlib.sha256(b"one").hexdigest()
    staged = tmp_path / "head.safetensors.tmp"
    staged.write_bytes(b"two")
    os.utime(staged, ns=(stat.st_atime_ns, stat.st_mtime_ns))   # same size AND same mtime: only the inode differs
    os.replace(staged, path)
    assert file_digest.sha256_cached(path) == hashlib.sha256(b"two").hexdigest()


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        file_digest.sha256_cached(tmp_path / "gone.safetensors")


def test_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(file_digest, "MAX_ENTRIES", 3)
    for i in range(5):
        p = tmp_path / f"f{i}"
        p.write_bytes(bytes([i]))
        file_digest.sha256_cached(p)
    assert len(file_digest._cache) == 3


def test_the_head_digest_is_remembered(tmp_path, monkeypatch):
    """070 debt: the probe list asks `head_sha256` for every barrier probe on every poll; it hashes a head once."""
    from types import SimpleNamespace

    from src.services.barrier_acceptance import head_sha256

    path = tmp_path / "head.safetensors"
    path.write_bytes(b"barrier head")
    calls = _count_reads(monkeypatch)
    probe = SimpleNamespace(id="pm_1", weights_path=str(path))
    assert head_sha256(probe) == head_sha256(probe) == hashlib.sha256(b"barrier head").hexdigest()
    assert len(calls) == 1
