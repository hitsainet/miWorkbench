"""057 FR-057.34 (X38): grouped AUROC interval.

Red first (X38): before 057 `evaluate` resampled ROWS whatever the rows were, so a view of contrastive pairs (or any
duplicated rows) got an interval as narrow as if every row were independent evidence.
"""
from __future__ import annotations

import ast
import inspect
import random
import textwrap

from src.services.paired_interval import auroc_group_bootstrap
from src.services.probe_monitor_metrics import auroc_ci, evaluate


def _data(groups=40, copies=5, seed=3):
    rng = random.Random(seed)
    scores, labels, keys = [], [], []
    for g in range(groups):
        label = g % 2
        base = rng.gauss(0.8 if label else 0.0, 1.0)
        for _ in range(copies):
            scores.append(base)
            labels.append(label)
            keys.append(f"g{g}")
    return scores, labels, keys


def test_duplicated_rows_per_group_give_a_wider_group_interval_than_the_row_interval():
    scores, labels, keys = _data()
    grouped = auroc_group_bootstrap(scores, labels, keys)
    rows = auroc_ci(scores, labels)
    assert grouped["method"] == "auroc_group_bootstrap" and grouped["groups"] == 40
    assert (grouped["high"] - grouped["low"]) > 1.5 * (rows["high"] - rows["low"])


def test_the_same_seed_gives_the_same_interval_and_another_seed_may_not():
    scores, labels, keys = _data()
    assert auroc_group_bootstrap(scores, labels, keys, seed=7) == auroc_group_bootstrap(scores, labels, keys, seed=7)
    assert auroc_group_bootstrap(scores, labels, keys, seed=7)["seed"] == 7


def test_a_draw_with_one_class_is_skipped_and_counted():
    scores, labels, keys = [0.1, 0.9, 0.2], [0, 1, 0], ["a", "b", "c"]
    out = auroc_group_bootstrap(scores, labels, keys, resamples=200)
    assert out["skipped"] > 0 and out["skipped"] < 200


def test_evaluate_resamples_groups_when_every_row_has_one_else_rows():
    scores, labels, keys = _data()
    grouped = evaluate(scores, labels, name="v", groups=keys)
    assert grouped["interval_method"] == "auroc_group_bootstrap" and grouped["ci"]["method"] == "auroc_group_bootstrap"
    partial = evaluate(scores, labels, name="v", groups=keys[:-1] + [None])
    assert partial["interval_method"] == "auroc_row_bootstrap"
    assert evaluate(scores, labels, name="v")["interval_method"] == "auroc_row_bootstrap"
    wide = grouped["ci"]["high"] - grouped["ci"]["low"]
    narrow = partial["ci"]["high"] - partial["ci"]["low"]
    assert wide > narrow, "the group interval is the wider one on duplicated rows"


def test_evaluation_metrics_passes_the_groups_to_both_blocks():
    from types import SimpleNamespace

    from src.services.probe_monitor_run import evaluation_metrics

    scores, labels, keys = _data()
    view = SimpleNamespace(name="v", distribution="in_distribution", role="eval")
    metrics = evaluation_metrics(view, scores, labels, [10] * len(scores), [0] * len(scores), target_fpr=0.01,
                                 threshold=None, max_length=512, groups=keys)
    assert metrics["interval_method"] == "auroc_group_bootstrap"
    assert metrics["untruncated"]["interval_method"] == "auroc_group_bootstrap"


def test_the_GPU_evaluator_passes_each_rows_pair_as_its_group():
    """The caller line (mutation survivors cluster on callers): `_evaluate_probes_on_sets` hands `evaluation_metrics`
    the examples' `pair_id`s, aligned with the scores."""
    from src.services.probe_monitor_run import _evaluate_probes_on_sets

    tree = ast.parse(textwrap.dedent(inspect.getsource(_evaluate_probes_on_sets)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "evaluation_metrics"]
    assert len(calls) == 1
    [groups] = [k.value for k in calls[0].keywords if k.arg == "groups"]
    assert ast.unparse(groups) == "[example.pair_id for example in examples]"
