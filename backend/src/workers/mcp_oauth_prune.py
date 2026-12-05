"""ENH-015 FR-5: the hourly pruning of the MCP authorization server's tables (FTDD 049 §2.6).

Removing the beat entry `prune-mcp-oauth` fails test_mcp_oauth_wiring.py::test_the_prune_beat_entry_is_wired; removing
this module from the Celery `include` list fails test_mcp_oauth_wiring.py::test_a_worker_registers_the_prune_task.
"""
import logging

from ..core.celery_app import celery_app
from .base_task import DatabaseTask

logger = logging.getLogger(__name__)


@celery_app.task(bind=True, base=DatabaseTask, name="prune_mcp_oauth")
def prune_mcp_oauth(self) -> dict:
    from src.services.mcp_client_auth.prune import prune

    with self.get_db() as db:
        pruned = prune(db)
    if pruned:
        logger.info("pruned %d never-authorized MCP client registration(s)", len(pruned))
    return {"pruned_clients": len(pruned)}
