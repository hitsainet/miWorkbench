"""Cancelling a steering acceptance stops the WORK (070 FR-070.8; scope "barrier_acceptance"), not only the row.

Shape A, as `test_cancel_registry_completeness.py` asks: the generation loop polls the scope's checker between
batches and stops there (no later batch is generated, no hook is left on the model), and the judge loop polls it per
row. A cancelled task returns the canonical `cooperative_cancel` answer, which acks the message.
"""
from __future__ import annotations

import pytest

from src.core.cancellation import OperatorCancelled
from src.services import barrier_acceptance as A
from tests.support import steering_tiny as T
from tests.unit.test_barrier_acceptance import LAYER, PROMPTS, _head


class CancelAfter:
    """Raises the scope's cancel at its `n`-th poll."""

    def __init__(self, n: int) -> None:
        self.n, self.polls = n, 0

    def raise_if_cancelled(self, detail: str = "") -> None:
        self.polls += 1
        if self.polls >= self.n:
            raise OperatorCancelled("barrier_acceptance", "pba_1", detail=detail)


def test_generation_stops_between_batches(monkeypatch):
    from src.ml.layer_discovery import discover_transformer_structure

    model = T.tiny_model()
    batches = []
    real_greedy_model = model.forward

    def counting_forward(*args, **kwargs):
        if kwargs.get("input_ids") is not None and kwargs["input_ids"].shape[1] > 1:
            batches.append(kwargs["input_ids"].shape[0])  # one prefill per batch
        return real_greedy_model(*args, **kwargs)

    monkeypatch.setattr(model, "forward", counting_forward)
    gen = A.build_barrier_generator(model, T.CharTokenizer(), _head(), LAYER)
    check = CancelAfter(2)
    with pytest.raises(OperatorCancelled):
        gen(PROMPTS, 1.0, "lse", 4, batch_size=1, cancel_check=check)
    assert batches == [1]                      # the second and third batches never ran
    assert not discover_transformer_structure(model).layers_module[LAYER]._forward_hooks


def test_judging_stops_per_row():
    from types import SimpleNamespace

    from src.services import probe_monitor_judge as judge

    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    rows = [[{"role": "user", "content": f"q{i}"}, {"role": "assistant", "content": "a"}] for i in range(5)]
    with pytest.raises(OperatorCancelled):
        judge.judge_rows(client, "j", rows, cancel_check=CancelAfter(3))
    assert len(calls) == 2


def test_the_task_returns_the_canonical_cancelled_answer():
    from src.core.celery_app import celery_app

    run = celery_app.tasks["src.workers.barrier_acceptance_tasks.run_barrier_acceptance"].run
    chain = run
    while chain is not None and getattr(chain, "__cooperative_cancel_scope__", None) is None:
        chain = getattr(chain, "__wrapped__", None)
    assert chain is not None

    def body(*_a, **_k):
        raise OperatorCancelled("barrier_acceptance", "pba_1", detail="between generation batches")

    from src.core.cancellation import cooperative_cancel

    wrapped = cooperative_cancel(chain.__cooperative_cancel_scope__)(body)
    import src.core.cancellation as C

    original = C.record_progress
    C.record_progress = lambda *a, **k: True
    try:
        out = wrapped()
    finally:
        C.record_progress = original
    assert out == {"status": "cancelled", "scope": "barrier_acceptance", "target_id": "pba_1",
                   "reason": "cancelled", "detail": "between generation batches"}
