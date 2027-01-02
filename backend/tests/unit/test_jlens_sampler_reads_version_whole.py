"""052 FR-052.4 (task 2.4, M7), cross-repo: the fit's sampler reads a miDataworks `fit_corpus` version whole.

The producer half lives in miDataworks: its shipped `fit_corpus` manifest fixture
(`backend/tests/unit/contract/fixtures/jlens_manifests/fit_corpus.json`) states the mark, and its `docs/jlens-sets.md`
states the row contract ("one split `fit`; exactly `n` rows, each stripped and inside the band", lengths in code
points). This test reads BOTH from the miDataworks checkout, validates the manifest through miWorkbench's own vendored
schema and `FACT_PATHS`, builds `n` rows the way that contract says miDataworks ships them (stripped; lengths at both
band edges; multi-byte code points; internal newlines), and runs `sample_prompts` with the mark's parameters exactly as
`resolve_fit_corpus` passes them. Every row must come back once, in order, uncut.

The sibling is found by `MIDATAWORKS_REPO` or `tests/support/sibling_repos.py`; absent, the test skips loudly, and
fails under `MIWORKBENCH_REQUIRE_CROSS_REPO_CHECKS=1` (IC-4).

NC M7: `text[:max_chars - 1]` in `sample_prompts` turns this red (the max-edge rows lose a character).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.services import dataset_version_manifest as manifests
from src.services import jlens_version_source as V
from tests.support.cross_repo import REQUIRE_NEW, REQUIRE_SWITCH, require_cross_repo
from tests.support.sibling_repos import midataworks_repo

FIXTURE = Path("backend/tests/unit/contract/fixtures/jlens_manifests/fit_corpus.json")
DOC = Path("docs/jlens-sets.md")
ROW_CONTRACT = "exactly `n` rows, each stripped and inside the band"


def _producer(root: Path) -> tuple[dict, str]:
    fixture, doc = root / FIXTURE, root / DOC
    if not (fixture.is_file() and doc.is_file()):
        message = (f"miDataworks' fit_corpus fixture or jlens-sets doc is not at {fixture} / {doc} (set "
                   f"MIDATAWORKS_REPO to a miDataworks checkout). Skipping is expected on the public mirror; set "
                   f"{REQUIRE_NEW}=1 to make this a failure.")
        if require_cross_repo():
            pytest.fail(message)
        pytest.skip(message)
    return json.loads(fixture.read_text(encoding="utf-8")), doc.read_text(encoding="utf-8")


def _rows_per_contract(n: int, lo: int, hi: int) -> list[str]:
    """`n` stripped texts inside [lo, hi] code points: the max edge, the min edge, and lengths between, with
    multi-byte code points and internal whitespace (a cut or a strip anywhere would show)."""
    texts = []
    for i in range(n):
        length = (hi, lo, (lo + hi) // 2)[i % 3]
        head = f"{i:05d} é—漢\n\tmid "
        body = head + "z" * (length - len(head) - 1) + "."
        assert body == body.strip() and len(body) == length
        texts.append(body)
    return texts


def test_the_sampler_reads_a_midataworks_fit_corpus_whole_and_uncut():
    from datasets import Dataset

    document, doc = _producer(midataworks_repo())
    assert ROW_CONTRACT in doc, "miDataworks' fit_corpus row contract changed; re-read docs/jlens-sets.md"
    facts = manifests.validate(document)
    assert facts.split_names() == [V.FIT_SPLIT]
    assert facts.split_fact(V.FIT_SPLIT, "jlens_set_kind") == "fit_corpus"
    assert V.TEXT_COLUMN in facts.column_names()
    n = int(facts.split_fact(V.FIT_SPLIT, "jlens_n"))
    lo = int(facts.split_fact(V.FIT_SPLIT, "jlens_min_chars"))
    hi = int(facts.split_fact(V.FIT_SPLIT, "jlens_max_chars"))
    seed = int(facts.split_fact(V.FIT_SPLIT, "jlens_seed"))
    texts = _rows_per_contract(n, lo, hi)
    assert {len(t) for t in texts} >= {lo, hi}
    rows = Dataset.from_dict({V.TEXT_COLUMN: texts})

    assert V.count_usable(rows, V.TEXT_COLUMN, lo) == n
    prompts = V.sample_prompts(rows, V.TEXT_COLUMN, n=n, min_chars=lo, max_chars=hi, seed=seed)
    assert prompts == texts


def test_an_absent_sibling_skips_loudly(tmp_path, monkeypatch):
    for switch in REQUIRE_SWITCH:
        monkeypatch.delenv(switch, raising=False)
    with pytest.raises(pytest.skip.Exception) as skipped:
        _producer(tmp_path)
    assert REQUIRE_NEW in str(skipped.value)


def test_an_absent_sibling_fails_under_the_switch(tmp_path, monkeypatch):
    monkeypatch.setenv(REQUIRE_NEW, "1")
    with pytest.raises(pytest.fail.Exception):
        _producer(tmp_path)
