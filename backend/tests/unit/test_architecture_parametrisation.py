"""ENH-019 069 (FR-069.8 guard): every scoring suite is parametrised over every registered STREAMABLE architecture,
read from the LIVE registry, so a new type cannot ship unscored. `test_probe_breakdown.py` is exempt with its reason:
it reads stored score arrays and never builds a head."""
from __future__ import annotations

import pytest

from src.ml import probe_architectures as arch

SCORING_SUITES = ("tests.unit.test_aggregate_rows_many", "tests.unit.test_probe_monitor_capture")
EXEMPT = {"tests.unit.test_probe_breakdown": "reads stored score arrays; builds no head"}


@pytest.mark.parametrize("suite", SCORING_SUITES)
def test_scoring_suites_cover_every_registered_streamable_type(suite):
    import importlib

    streamable = {t for t in arch.PROBE_ARCHITECTURES if arch.capabilities_of(t).streamable}
    assert set(importlib.import_module(suite).ARCHITECTURES_COVERED) == streamable


def test_exempt_suites_build_no_head():
    import importlib
    import inspect

    for suite in EXEMPT:
        source = inspect.getsource(importlib.import_module(suite))
        assert "ProbeHead(" not in source and "head_from_tensors" not in source and "MlpHead" not in source
