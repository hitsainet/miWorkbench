"""052 debt: the subsample stride drew fewer than `n` prompts when unusable rows sat on the stride, although the split
held enough usable rows. `sample_prompts` now fills from the rows off the stride; a draw the stride already filled is
unchanged (recorded recipes reproduce), and a split with too few usable rows still comes back short (the dataset path
refuses that, `resolve_fit_corpus` refuses it for a version)."""
from src.services.jlens_version_source import sample_prompts


def _rows(texts):
    return [{"text": t} for t in texts]


def test_unusable_rows_on_the_stride_no_longer_shorten_the_draw():
    # stride 2 from 0 lands on the empty rows 0, 2, 4, 6; the usable rows sit off the stride
    rows = _rows(["", "row one", "", "row two", "", "row three", "", "row four"])
    prompts = sample_prompts(rows, "text", n=4, min_chars=1, max_chars=100, seed=0)
    assert prompts == ["row one", "row two", "row three", "row four"]


def test_a_draw_the_stride_fills_is_unchanged_and_deterministic():
    rows = _rows([f"row {i}" for i in range(10)])
    first = sample_prompts(rows, "text", n=5, min_chars=1, max_chars=100, seed=1)
    assert first == ["row 1", "row 3", "row 5", "row 7", "row 9"]
    assert sample_prompts(rows, "text", n=5, min_chars=1, max_chars=100, seed=1) == first


def test_too_few_usable_rows_still_comes_back_short_without_repeats():
    rows = _rows(["", "only", "", "two"])
    assert sample_prompts(rows, "text", n=3, min_chars=1, max_chars=100, seed=0) == ["only", "two"]


# ── 055 debt: the steering comparison's neutral sample had the same shortfall ──────────────────────────────────


def test_the_neutral_sample_fills_from_rows_off_the_stride():
    from src.api.v1.endpoints.jlens import _neutral_sample

    rows = _rows(["", "n1", " ", "n2", "", "n3", "", "n4"])
    assert _neutral_sample(rows, "text", 4, 0) == ["n1", "n2", "n3", "n4"]


def test_a_neutral_draw_the_stride_fills_is_unchanged_and_a_short_split_stays_short():
    from src.api.v1.endpoints.jlens import _neutral_sample

    rows = _rows([f"n{i}" for i in range(10)])
    assert _neutral_sample(rows, "text", 5, 1) == ["n1", "n3", "n5", "n7", "n9"]
    assert _neutral_sample(_rows(["", "a", "", "b"]), "text", 3, 0) == ["a", "b"]
