"""ENH-016 B3: the reference's six evaluation sets, vendored at one commit and pinned byte for byte.

`docs/schemas/jlens-eval-sets/` is the published copy, `src/schemas/vendored/jlens-eval-sets/` the package copy the
image reads. Each upstream file's SHA-256 is pinned HERE as a literal (not only in MANIFEST.json, which a careless
re-vendor would rewrite along with the data), and the loader refuses a file whose bytes differ from its manifest.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src.services import jlens_eval_sets
from src.services.jlens_eval_sets import EVAL_SETS_DIR, EvalSetTampered, load_items

REPO = Path(__file__).resolve().parents[3]
PUBLISHED = REPO / "docs" / "schemas" / "jlens-eval-sets"

#: anthropics/jacobian-lens at this commit, data/evaluations/ (fetched 2026-12-12).
COMMIT = "581d398613e5602a5af361e1c34d3a92ea82ba8e"
PINNED = {
    "lens-eval-association.json": "d1a98cd4911b594282e74168091c77d849dae18ffe2acb5761074853f327d71c",
    "lens-eval-multihop.json": "50b7e4c9255291c0ca2a8e94615be9f44531fa57bb1a844e4f9616056d987416",
    "lens-eval-multilingual.json": "fa70b9bd89416a6d8d985a80dc628b109ae6fd3b25b9275c0fc5065d7ff4a0ef",
    "lens-eval-order-ops.json": "b203206d16ff628152cc86f3838604e06cb54776f3e14fa1c34f150db8bc7560",
    "lens-eval-poetry.json": "6aeb3415c5a5c3f3827c9efe63f006de02f5ef39a816bbac68e15e733aba60cc",
    "lens-eval-typo.json": "9d05e16b7234a57d0773d120a4e1c4e94fd3bc2235a8125d4200a70e60ab17aa",
    "README.md": "e061d9cce02a1cc651d58a81927833b760d3cef65bf4995126ecbe372a0ebe07",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
ITEMS = {"association": 102, "multihop": 93, "multilingual": 107, "order_ops": 55, "poetry": 98, "typo": 96}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("name", sorted(PINNED))
def test_each_upstream_file_has_its_pinned_digest_in_both_copies(name):
    assert _sha(PUBLISHED / name) == PINNED[name]
    assert _sha(EVAL_SETS_DIR / name) == PINNED[name]


def test_the_package_copy_is_byte_equal_to_the_published_copy():
    published = sorted(p.name for p in PUBLISHED.iterdir())
    assert published == sorted(p.name for p in EVAL_SETS_DIR.iterdir())
    assert set(published) == set(PINNED) | {"MANIFEST.json", "NOTICE"}
    for name in published:
        assert (PUBLISHED / name).read_bytes() == (EVAL_SETS_DIR / name).read_bytes(), name


def test_the_manifest_records_the_commit_the_digests_and_the_items():
    manifest = json.loads((PUBLISHED / "MANIFEST.json").read_text())
    assert manifest["commit"] == COMMIT == jlens_eval_sets.commit()
    assert (manifest["license"], manifest["copyright"]) == ("Apache-2.0", "Anthropic PBC")
    assert manifest["source"] == "https://github.com/anthropics/jacobian-lens"
    for name, entry in manifest["sets"].items():
        assert entry["sha256"] == PINNED[entry["file"]], name
        assert entry["items"] == ITEMS[name] == len(load_items(name)), name
    assert {k: v for k, v in manifest["files"].items()} == {"README.md": PINNED["README.md"],
                                                             "LICENSE": PINNED["LICENSE"]}


def test_the_notice_attributes_the_source():
    notice = (PUBLISHED / "NOTICE").read_text()
    for needle in ("Anthropic PBC", "Apache License, Version 2.0", "https://github.com/anthropics/jacobian-lens",
                   COMMIT):
        assert needle in notice, needle


def test_the_read_positions_are_the_readmes():
    """README.md: the token before `target` (multihop, multilingual, order-ops), the last newline (poetry), the final
    prompt token (association, typo)."""
    manifest = json.loads((PUBLISHED / "MANIFEST.json").read_text())
    assert {k: v["readout"] for k, v in manifest["sets"].items()} == {
        "multihop": "token_before_target", "multilingual": "token_before_target", "order_ops": "token_before_target",
        "poetry": "last_newline", "association": "final_prompt_token", "typo": "final_prompt_token"}


def test_a_tampered_set_is_refused(tmp_path):
    """MUTATION CONTROL: drop the digest comparison in `load_items` and this fails."""
    copy = tmp_path / "sets"
    shutil.copytree(EVAL_SETS_DIR, copy)
    target = copy / "lens-eval-multihop.json"
    target.write_bytes(target.read_bytes().replace(b"Brazil", b"Brasil", 1))
    jlens_eval_sets.manifest.cache_clear()
    try:
        with pytest.raises(EvalSetTampered):
            load_items("multihop", directory=copy)
    finally:
        jlens_eval_sets.manifest.cache_clear()
