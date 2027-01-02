"""057 FR-057.25 (M12a residue): a merge compares the two position-convention fields, so parts that summed over
different target positions or averaged over different source positions are never merged as one recipe.

Mutation control: drop `source_position_aggregation` from `MERGE_FIELDS`; the refusal test fails.
"""
from __future__ import annotations

import pytest

from src.services import jlens_merge
from tests.unit.test_jlens_merge_parts import REPO, _part, service  # noqa: F401 (fixture)


def test_merge_fields_name_both_position_conventions():
    names = [name for name, _ in jlens_merge.MERGE_FIELDS]
    assert "target_position_scope" in names and "source_position_aggregation" in names


@pytest.mark.parametrize("field, value", [("source_position_aggregation", "all_positions"),
                                          ("target_position_scope", "self_only")])
def test_a_merge_of_parts_that_differ_in_a_position_convention_refuses(service, field, value):  # noqa: F811
    _part(service, "g0", [0, 1], seed=1, target_position_scope="all_subsequent",
          source_position_aggregation="mean_over_valid_positions")
    _part(service, "g1", [2, 3], seed=2, **{"target_position_scope": "all_subsequent",
                                             "source_position_aggregation": "mean_over_valid_positions",
                                             field: value})
    with pytest.raises(jlens_merge.MergeMismatch) as exc:
        jlens_merge.merge_parts(service, REPO, ["g0", "g1"])
    assert exc.value.field == field
