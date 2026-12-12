"""050 P2: the weights identity is read the way the loader loads, and compared with one rule (FR-050.20 to .23).

* `resolve_loaded_revision` equals what `AutoConfig.from_pretrained(repo_id, cache_dir=…, local_files_only=True)`
  loads, proven on a two-snapshot cache where the first glob match is NOT `refs/main` (PD-050-13).
* `current_identity` fills every field from the weights or names why it could not (no default), a flat download
  records `revision: null` with its reason, and the dtype is the shared rule's, not a literal.
* `compare`'s rules (M12, M13 controls here; the cases file pins the rest).
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.services import jlens_identity as I

REPO = "example-org/tiny"


def _snapshot(cache: Path, commit: str, *, torch_dtype: str = "bfloat16", marker: str = "") -> Path:
    snap = cache / f"models--{REPO.replace('/', '--')}" / "snapshots" / commit
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({
        "model_type": "llama", "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2,
        "num_hidden_layers": 2, "num_key_value_heads": 2, "vocab_size": 64, "torch_dtype": torch_dtype,
        "marker": marker or commit[:6]}))
    return snap


def _refs_main(cache: Path, commit: str) -> None:
    ref = cache / f"models--{REPO.replace('/', '--')}" / "refs"
    ref.mkdir(parents=True, exist_ok=True)
    (ref / "main").write_text(commit)


def test_two_snapshots_resolve_to_what_from_pretrained_loads(tmp_path: Path):
    from transformers import AutoConfig

    first, second = "0" * 40, "f" * 40  # sorted and globbed first: "000…"; refs/main names "fff…"
    _snapshot(tmp_path, first, marker="first")
    _snapshot(tmp_path, second, marker="second")
    _refs_main(tmp_path, second)
    revision, why = I.resolve_loaded_revision(REPO, tmp_path)
    loaded = AutoConfig.from_pretrained(REPO, cache_dir=tmp_path, local_files_only=True)
    assert (revision, why) == (second, None)
    assert loaded.marker == "second"
    assert getattr(loaded, "_commit_hash", revision) == revision


def test_one_snapshot_without_refs_is_that_snapshot(tmp_path: Path):
    _snapshot(tmp_path, "1" * 40)
    assert I.resolve_loaded_revision(REPO, tmp_path) == ("1" * 40, None)


def test_two_snapshots_without_refs_are_ambiguous(tmp_path: Path):
    _snapshot(tmp_path, "1" * 40)
    _snapshot(tmp_path, "2" * 40)
    assert I.resolve_loaded_revision(REPO, tmp_path) == (None, "ambiguous_snapshots")


def test_a_refs_main_naming_a_missing_snapshot_is_not_trusted(tmp_path: Path):
    _snapshot(tmp_path, "1" * 40)
    _snapshot(tmp_path, "2" * 40)
    _refs_main(tmp_path, "3" * 40)
    assert I.resolve_loaded_revision(REPO, tmp_path) == (None, "ambiguous_snapshots")


def test_a_flat_download_records_no_revision(tmp_path: Path):
    (tmp_path / "config.json").write_text("{}")
    assert I.resolve_loaded_revision(REPO, tmp_path) == (None, "flat_download")


def _row(cache: Path, quantization="FP16"):
    return SimpleNamespace(id="m1", repo_id=REPO, file_path=str(cache), quantization=quantization)


@pytest.fixture
def located(monkeypatch):
    """`locate_weights` reads `settings.resolve_data_path`; point it at the fixture path as given."""
    from src.core.config import settings

    monkeypatch.setattr(type(settings), "resolve_data_path", lambda self, p: Path(p), raising=False)


def test_current_identity_reads_the_snapshot(tmp_path: Path, located):
    _snapshot(tmp_path, "a" * 40, torch_dtype="bfloat16")
    _refs_main(tmp_path, "a" * 40)
    got = I.current_identity(_row(tmp_path))
    assert got.model_dump() == {
        "repo_id": REPO, "revision": "a" * 40, "quantization": "FP16", "dtype": "bfloat16", "origin": "hub",
        "weights_sha256": None, "base": None, "commits_since_load": 0,
        "unrecorded": {"weights_sha256": "hub_identified_by_revision"},
    }


def test_the_dtype_is_the_shared_rule_not_a_literal(tmp_path: Path, located):
    """An FP32 row loads float32 whatever the checkpoint records; an FP16 row of a float16 checkpoint, float16."""
    _snapshot(tmp_path, "a" * 40, torch_dtype="float16")
    _refs_main(tmp_path, "a" * 40)
    assert I.current_identity(_row(tmp_path, "FP16")).dtype == "float16"
    assert I.current_identity(_row(tmp_path, "FP32")).dtype == "float32"


def test_a_flat_download_identity_names_why(tmp_path: Path, located):
    (tmp_path / "config.json").write_text("{}")
    got = I.current_identity(_row(tmp_path))
    assert got.revision is None and got.unrecorded["revision"] == "flat_download"
    assert got.origin == "hub"


def test_every_null_field_names_its_reason(tmp_path: Path, located):
    """The field walk (FR-050.20): every field of the identity is either filled from the weights or null with a
    reason; `base` (an adapter's) is the one that does not apply to a Hub load."""
    _snapshot(tmp_path, "1" * 40)
    _snapshot(tmp_path, "2" * 40)
    got = I.current_identity(_row(tmp_path, quantization=None))
    for name in I.WeightsIdentity.model_fields:
        if name in ("unrecorded", "base"):
            continue
        value = getattr(got, name)
        assert value is not None or name in got.unrecorded, f"{name} is null with no reason"
    assert got.unrecorded["revision"] == "ambiguous_snapshots"
    assert got.unrecorded["quantization"] == "model_row_records_none"


def test_lens_identity_reads_config_yaml(tmp_path: Path):
    ident = I.WeightsIdentity(repo_id=REPO, revision="a" * 40, quantization="FP16", dtype="bfloat16", origin="hub",
                              weights_sha256=None, base=None, commits_since_load=0,
                              unrecorded={"weights_sha256": "hub_identified_by_revision"})
    config = tmp_path / "config.yaml"
    config.write_text(f"model: x\n{I.CONFIG_KEY}: {ident.model_dump_json()}\n")
    assert I.lens_identity(SimpleNamespace(config_path=config, slug="s")) == ident
    config.write_text("model: x\n")
    assert I.lens_identity(SimpleNamespace(config_path=config, slug="s")) is None
    config.write_text(f"model: x\n{I.CONFIG_KEY}: {{not json\n")
    assert I.lens_identity(SimpleNamespace(config_path=config, slug="s")) is None


def _hub(**over):
    base = dict(repo_id=REPO, revision="a" * 40, quantization="FP16", dtype="bfloat16", origin="hub",
                weights_sha256=None, base=None, commits_since_load=0,
                unrecorded={"weights_sha256": "hub_identified_by_revision"})
    base.update(over)
    return I.WeightsIdentity(**base)


def test_an_absent_lens_identity_is_not_checked_never_match():
    """M12: `compare` returning match for a lens with no identity makes this red."""
    assert I.compare(None, _hub()).result == "not_checked"


def test_a_changed_revision_is_stale_naming_it():
    """M13: dropping `revision` from the compared fields makes this red."""
    got = I.compare(_hub(), _hub(revision="b" * 40))
    assert (got.result, got.changed) == ("stale", ["revision"])
    assert got.lens["revision"] == "a" * 40 and got.current["revision"] == "b" * 40
