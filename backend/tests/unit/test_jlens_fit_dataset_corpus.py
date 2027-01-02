"""Naming a dataset as the fitting corpus, instead of inlining 1200 documents.

BR-007 makes the corpus part of the recipe and the caller's choice, so there is
no server-chosen default: exactly one of `prompts` or `dataset_id` is required.
Naming a dataset is BETTER provenance than inlining its text -- the artifact
records `dataset + n_prompts + max_chars + seed`, which re-derives the corpus,
where 1200 opaque strings cannot be re-derived at all.

It is also the only route to a reference-sized corpus: 1200 documents at the
reference recipe's 2000-char cap is 2.2 MB against a 1024 KB body cap, so the
inline path 413s on the very recipe it exists to reproduce (observed
2026-09-05 fitting gemma-4-12B).
"""

import pytest
from pydantic import ValidationError

from src.api.v1.endpoints.jlens import FitRequest

PROBE = {"prompt": "The capital of France is", "expected_intermediate": " Paris"}


class TestExactlyOneCorpusSource:
    def test_inline_prompts_alone_is_valid(self):
        r = FitRequest(model_id="m_x", prompts=["a"] * 100, semantic_probe=PROBE)
        assert r.dataset_id is None

    def test_dataset_id_alone_is_valid(self):
        r = FitRequest(model_id="m_x", dataset_id="ds_1", semantic_probe=PROBE)
        assert r.prompts is None
        assert r.n_prompts == 1000  # the paper's default (ENH-016 B4)
        assert r.default_corpus_source() is None

    def test_neither_is_the_documented_default_corpus(self):
        """ENH-016 B4: no longer a silent server choice but the reference's named WikiText-103 draw."""
        r = FitRequest(model_id="m_x", semantic_probe=PROBE)
        source = r.default_corpus_source()
        assert source == {"kind": "hf", "repo": "Salesforce/wikitext", "config": "wikitext-103-raw-v1",
                          "split": "train", "n_prompts": 1000, "min_chars": 600, "offset": 0,
                          "construction": "chunks", "max_chars": 2000}

    def test_both_is_refused(self):
        """An ambiguous recipe: the artifact could not say which it used."""
        with pytest.raises(ValidationError, match="at most one"):
            FitRequest(model_id="m_x", prompts=["a"], dataset_id="ds_1")

    def test_empty_prompt_list_counts_as_absent(self):
        """`prompts=[]` must not sneak past as 'supplied': it is the default corpus, named."""
        assert FitRequest(model_id="m_x", prompts=[]).default_corpus_source()["repo"] == "Salesforce/wikitext"


class TestSamplingDefaults:
    def test_max_chars_matches_the_reference_effective_input(self):
        """ENH-016 B4: the token cap (128) is the length control; 2000 characters is the reference's transport cap."""
        r = FitRequest(model_id="m", dataset_id="d")
        assert r.max_chars == 2000 and r.max_seq_len == 128 and r.skip_first_positions == 16

    def test_min_chars_floor_exists(self):
        """A near-empty prompt linearises around no context and drags the mean
        J toward the null input."""
        assert FitRequest(model_id="m", dataset_id="d").min_chars == 600  # the reference loader's floor

    def test_seed_is_recorded_and_defaults_deterministically(self):
        assert FitRequest(model_id="m", dataset_id="d").sample_seed == 0

    @pytest.mark.parametrize("n", [99, 20001])
    def test_n_prompts_is_bounded(self, n):
        """Below the fitter's own floor of 100 the request is dead on arrival."""
        with pytest.raises(ValidationError):
            FitRequest(model_id="m", dataset_id="d", n_prompts=n)
