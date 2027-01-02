"""The published MLP and architecture case files equal the generator's output (069 FR-069.18).

A file edited by hand, or code changed without regenerating, goes red here. Regenerate with
`cd backend && python -m scripts.generate_mlp_cases` and read the diff.
"""
from __future__ import annotations

import pytest

from scripts import generate_mlp_cases as gen


@pytest.mark.parametrize("path, build", [
    (gen.MLP_CASES, gen.mlp_cases),
    (gen.ARCHITECTURE_CASES, gen.architecture_cases),
], ids=["mlp-probe-cases", "probe-architecture-cases"])
def test_case_file_equals_generator_output(path, build):
    assert path.read_text() == gen.render(build()), f"{path.name} is stale: run python -m scripts.generate_mlp_cases"
