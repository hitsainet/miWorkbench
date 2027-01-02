"""A poetry set HELD OUT of J-Lens WSP bundles (025 8.2 follow-up, 2026-12-23).

The six reference sets stay vendored unmodified; `poetry` is a PRACTICE set, so before this the editor trained on every
poetry prompt and no held-out figure said anything about poetry. `poetry_heldout` is miWorkbench's own set: 120 rhyming
couplets from the public-domain Gutenberg poetry corpus (CC0), in the reference poetry set's shape, sharing no line and
no rhyme word with it. Its digest is pinned HERE as a literal, as the vendored sets' are.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import pytest

from src.services import jlens_eval_sets
from tests.unit.test_jlens_wsp_reachability import _residuals, lens_world  # noqa: F401 - the fixture

REPO = Path(__file__).resolve().parents[3]
PUBLISHED = REPO / "docs" / "schemas" / "jlens-eval-sets-local"
SHA = "f7cf7e60ae8be35ca7bfa0b44524283fa757fb33d9f34c6168c7f7f2d2db2618"
NAME = "poetry_heldout"


def test_the_set_is_pinned_and_byte_equal_in_both_copies():
    for d in (PUBLISHED, jlens_eval_sets.LOCAL_SETS_DIR):
        assert hashlib.sha256((d / "poetry-heldout.json").read_bytes()).hexdigest() == SHA
    for f in ("MANIFEST.json", "poetry-heldout.json"):
        assert (PUBLISHED / f).read_bytes() == (jlens_eval_sets.LOCAL_SETS_DIR / f).read_bytes()
    entry = json.loads((PUBLISHED / "MANIFEST.json").read_text())["sets"][NAME]
    assert (entry["sha256"], entry["items"], entry["license"], entry["readout"]) == (
        SHA,
        120,
        "CC0-1.0",
        "last_newline",
    )
    assert entry["revision"] == "fcd42e249fed48dbd1d3b9b969528ef9298d3464"


def test_items_load_in_the_reference_poetry_shape():
    items = jlens_eval_sets.load_items(NAME)
    assert len(items) == 120 and len({i["name"] for i in items}) == 120
    for it in items:
        assert it["prompt"].startswith("A rhyming couplet:\n") and it["prompt"].count("\n") == 2
        assert it["prompt"].endswith(" ") and len(it["intermediates"]) == 1
        assert re.fullmatch(r"[a-z]+", it["intermediates"][0])
    assert jlens_eval_sets.record(NAME)["source"] == "local"


def test_it_shares_no_line_and_no_rhyme_word_with_the_practice_poetry_set():
    practice = jlens_eval_sets.load_items("poetry")
    lines = {ln.strip().lower() for it in practice for ln in it["prompt"].split("\n")[1:] if ln.strip()}
    words = {w.lower() for it in practice for w in it["intermediates"]}
    for it in jlens_eval_sets.load_items(NAME):
        assert not ({ln.strip().lower() for ln in it["prompt"].split("\n")[1:] if ln.strip()} & lines)
        assert it["intermediates"][0] not in words


def test_the_reference_sets_are_unchanged():
    assert NAME not in jlens_eval_sets.set_names()  # pass@k and replication keep the reference's six
    assert len(jlens_eval_sets.set_names()) == 6


def test_a_tampered_copy_is_refused(tmp_path):
    d = tmp_path / "local"
    shutil.copytree(jlens_eval_sets.LOCAL_SETS_DIR, d)
    (d / "poetry-heldout.json").write_text('{"items": []}\n')
    jlens_eval_sets.manifest.cache_clear()
    with pytest.raises(jlens_eval_sets.EvalSetTampered):
        jlens_eval_sets.load_items(NAME, local_directory=d)


def test_its_view_id_names_its_own_digest_not_the_reference_commit():
    from src.services import jlens_wsp_export as ex

    assert ex.eval_set_view_id([NAME]) == f"jlens-eval:{NAME}@{SHA[:12]}"
    assert ex.eval_set_view_id(["multihop"]).endswith(jlens_eval_sets.commit()[:12])


def test_the_bundle_holds_poetry_out_and_the_capture_seals_it(lens_world):  # noqa: F811 - the fixture
    """Wiring: removing `poetry_heldout` from HELDOUT_SETS turns this red."""
    from src.services import jlens_wsp_export as ex

    w = lens_world
    assert "poetry" in ex.PRACTICE_SETS and NAME not in ex.PRACTICE_SETS
    w.tasks.build_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, layers=[1, 2], residuals=_residuals())
    names = [s["name"] for s in w.bundle.manifest["heldout_ref"]["sets"]]
    assert names == ["jlens-multihop", "jlens-multilingual", f"jlens-{NAME}"]
    held = next(s for s in w.bundle.manifest["heldout_ref"]["sets"] if s["name"] == f"jlens-{NAME}")
    assert held["view_id"] == f"jlens-eval:{NAME}@{SHA[:12]}"
    cap = w.tasks.capture_heldout_run(w.task, db=w.db, loaded=w.loaded, bundle=w.bundle, residuals=_residuals())
    assert f"jlens-{NAME}" in cap["sets"]
