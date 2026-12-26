"""057 FR-057.32 (BR-107, BR-004): each probe rung bar is in the threshold register with its source, and the rung
answer lists `bars[]`. No bar's value changes.

NC: remove one register entry and `test_every_rung_bar_is_in_the_register_with_its_source` fails.
"""
from __future__ import annotations

import ast
import inspect
import textwrap

from src.core.gate_thresholds import THRESHOLDS
from src.services import probe_monitor_rung as rung

#: The bars the ladder grades against, with the values they had before 057 (unchanged).
BARS = {"CHANCE": 0.5, "DEFAULT_EVERYDAY_FPR_FACTOR": 2.0, "DEFAULT_EVERYDAY_MIN_ROWS": 1000,
        "DEFAULT_NONSENSE_FPR_FACTOR": 2.0, "DEFAULT_NONSENSE_MIN_ROWS": 1000, "DEFAULT_RUNG2_MIN_RECALL": 0.5}
EXPERIMENTS = {"probe-rung1-recall-floor", "probe-rung2-binomial-bound", "probe-rung2-min-recall"}


def test_every_rung_bar_is_in_the_register_with_its_source():
    entries = {t.attribute: t for t in THRESHOLDS if t.module == rung.__name__}
    assert set(entries) == set(BARS), f"register entries for the rung: {sorted(entries)}"
    for attribute, entry in entries.items():
        assert entry.source_kind == "to_be_measured" and entry.source_ref in EXPERIMENTS, attribute


def test_no_bar_value_changed():
    for attribute, value in BARS.items():
        assert getattr(rung, attribute) == value, attribute


def test_the_rung_answer_lists_the_bars_with_sources():
    answer = rung.from_evaluations([]).as_dict()
    bars = {b["attribute"]: b for b in answer["bars"]}
    assert set(bars) == set(BARS)
    for attribute, bar in bars.items():
        assert bar["default"] == BARS[attribute]
        assert bar["source"]["kind"] == "to_be_measured" and bar["source"]["ref"] in EXPERIMENTS


def test_the_stored_rung_detail_carries_the_bars():
    """`recompute_rung` writes `rung_detail`, which every surface reads: the bars ride on it."""
    from src.services.probe_monitor_run import recompute_rung

    tree = ast.parse(textwrap.dedent(inspect.getsource(recompute_rung)))
    writes = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
              and ast.unparse(n.targets[0]) == "probe.rung_detail" and isinstance(n.value, ast.Dict)
              and any(isinstance(k, ast.Constant) and k.value == "next_step" for k in n.value.keys)]
    assert len(writes) == 1
    keys = {k.value: ast.unparse(v) for k, v in zip(writes[0].value.keys, writes[0].value.values, strict=True)}
    assert keys["bars"] == "list(outcome.bars)"
