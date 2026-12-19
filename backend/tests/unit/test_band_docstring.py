"""057 FR-057.28 (T4, Q7 (a)): `derive_boundaries`' docstring states the rule the code runs: the motor band starts at
the PEAK layer inside the above-median runs, not at "the final sustained rise". Six band tests and every stored band
report agree with the peak rule; the docstring was the outlier.

Mutation control (FR NC): restore "final sustained rise" in the docstring; this test fails.
"""
from __future__ import annotations

import inspect

from src.ml.jlens_metrics import derive_boundaries


def test_the_docstring_names_the_peak_rule():
    doc = inspect.getdoc(derive_boundaries) or ""
    assert "peak" in doc.lower()
    assert "final sustained rise" not in doc.lower()
