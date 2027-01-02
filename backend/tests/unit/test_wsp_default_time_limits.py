"""D071-12 and the 2026-12-31 refit: the two default time limits hold the work they are for, without an operator's edit."""
from src.core.celery_app import celery_app
from src.core.config import Settings


def test_a_score_call_gets_the_longest_limit_by_default():
    """A 16-head barrier call on a CPU takes about 45 minutes; 600 s refused it."""
    field = Settings.model_fields["wsp_score_timeout_seconds"]
    assert field.default == 3_600 == next(m.le for m in field.metadata if hasattr(m, "le"))


def test_a_barrier_refit_fits_and_still_ends_before_the_worker_is_stopped():
    """A barrier's refit took about 3 hours. Past the worker's soft limit the whole bundle fails instead of one fit
    reading `pending`, so the default stays at least an hour under it."""
    default = Settings.model_fields["wsp_baseline_max_seconds"].default
    assert 2 * 3 * 3600 <= default <= celery_app.conf.task_soft_time_limit - 3600
