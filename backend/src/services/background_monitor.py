"""
Background System Monitor Service

Asyncio-based system monitoring that runs independently of Celery.
This avoids the blocking issue where long-running Celery tasks prevent
monitoring tasks from executing.

The monitor runs as a background asyncio task started with the FastAPI app.
"""

import asyncio
import logging
from datetime import datetime
from typing import Optional


from ..core.clock import utc_now, utc_now_iso

logger = logging.getLogger(__name__)


class BackgroundMonitor:
    """
    Asyncio-based background monitor for system metrics.

    Runs independently of Celery to ensure monitoring is never blocked
    by long-running tasks like training.
    """

    def __init__(self, interval_seconds: Optional[float] = None):
        """
        Initialize the background monitor.

        Args:
            interval_seconds: How often to collect and emit metrics. ``None`` (the app's
                monitor) reads ``system_monitor_interval_seconds`` through the override layer
                before every sleep, so an operator's change applies at the next tick (Feature
                036). A number pins the interval (tests).
        """
        self._fixed_interval = interval_seconds
        self._task: Optional[asyncio.Task] = None
        self._running = False

    @property
    def interval_seconds(self) -> float:
        """The interval in force now: the pinned one, or the runtime setting."""
        if self._fixed_interval is not None:
            return float(self._fixed_interval)
        from ..core.runtime_settings import effective

        return float(effective().system_monitor_interval_seconds)

    async def start(self):
        """Start the background monitoring task."""
        if self._running:
            logger.warning("Background monitor already running")
            return

        # `_running` IS SET LAST, AND UNWOUND ON FAILURE (MIS-E2E-139).
        #
        # It used to be set first. A crash while building the HTTP client or
        # creating the task then left `_running = True` with no task running, so
        # `start()` refused every retry with "already running" — and logged that
        # at WARNING, which reads like a duplicate call rather than a fault.
        #
        # Every `system/*` channel — CPU, memory, disk, network, per-GPU — went
        # permanently silent, and the Monitor page simply froze. The frontend
        # fallback keys on CONNECTION, not data freshness, so a live socket
        # delivering nothing looks healthy: the same shape as the recorded P0
        # where metrics emission 403'd silently.
        try:
            self._task = asyncio.create_task(self._monitor_loop())
        except Exception:
            logger.exception(
                "Background monitor failed to start — every system/* channel "
                "will be silent until this is fixed and start() is called again"
            )
            self._running = False
            self._task = None
            raise

        self._running = True
        logger.info(f"Background monitor started (interval: {self.interval_seconds}s)")

    async def stop(self):
        """Stop the background monitoring task."""
        self._running = False

        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            except Exception:
                # A loop that died of something else re-raised here and out
                # through the FastAPI lifespan (MIS-E2E-139). Shutdown must not depend on the
                # loop having exited cleanly.
                logger.exception("Background monitor loop failed before shutdown")
            self._task = None

        logger.info("Background monitor stopped")

    async def _monitor_loop(self):
        """Main monitoring loop - collects and emits metrics periodically."""
        # Import here to avoid circular imports
        from .system_monitor_service import get_system_monitor_service
        from .gpu_monitor_service import get_gpu_monitor_service

        system_service = get_system_monitor_service()
        gpu_service = get_gpu_monitor_service()

        logger.info("Background monitor loop starting...")

        while self._running:
            try:
                await self._collect_and_emit_metrics(system_service, gpu_service)
            except Exception as e:
                logger.error(f"Error in monitor loop: {e}", exc_info=True)

            # Wait for next interval — re-read every tick (Feature 036).
            await asyncio.sleep(self.interval_seconds)

    async def _collect_and_emit_metrics(self, system_service, gpu_service):
        """Collect all system metrics and emit via WebSocket."""
        timestamp = utc_now_iso()
        metrics_emitted = []

        # ================================================================
        # GPU Metrics (if available)
        # ================================================================
        if gpu_service.is_available():
            try:
                gpu_count = gpu_service.get_device_count()

                for gpu_id in range(gpu_count):
                    try:
                        # NVML is a blocking C call; a busy or wedged card must not stall the API's loop.
                        gpu_metrics = await asyncio.to_thread(gpu_service.get_gpu_metrics, gpu_id)
                        metrics_data = gpu_metrics.to_dict()
                        metrics_data["timestamp"] = timestamp
                        metrics_data["metric_type"] = "gpu"

                        if await self._emit_to_channel(
                            channel=f"system/gpu/{gpu_id}",
                            event="system:metrics",
                            data=metrics_data
                        ):
                            metrics_emitted.append(f"gpu/{gpu_id}")

                    except Exception as e:
                        logger.error(f"Failed to collect GPU {gpu_id} metrics: {e}")

            except Exception as e:
                logger.error(f"Failed to collect GPU metrics: {e}")

        # ================================================================
        # System Metrics (CPU, RAM, Swap, Disk I/O, Network I/O)
        # ================================================================
        try:
            # Off the loop: `psutil.cpu_percent(interval=0.1)` sleeps 100 ms per tick inside it.
            system_metrics = await asyncio.to_thread(system_service.get_system_metrics)
            system_dict = system_metrics.to_dict()

            # CPU Metrics
            cpu_data = {
                **system_dict["cpu"],
                "timestamp": timestamp,
                "metric_type": "cpu",
            }
            if await self._emit_to_channel("system/cpu", "system:metrics", cpu_data):
                metrics_emitted.append("cpu")

            # Memory Metrics (RAM + Swap)
            memory_data = {
                "ram": system_dict["ram"],
                "swap": system_dict["swap"],
                "timestamp": timestamp,
                "metric_type": "memory",
            }
            if await self._emit_to_channel("system/memory", "system:metrics", memory_data):
                metrics_emitted.append("memory")

            # Disk I/O Metrics
            disk_data = {
                **system_dict["disk_io"],
                "timestamp": timestamp,
                "metric_type": "disk",
            }
            if await self._emit_to_channel("system/disk", "system:metrics", disk_data):
                metrics_emitted.append("disk")

            # Network I/O Metrics
            network_data = {
                **system_dict["network_io"],
                "timestamp": timestamp,
                "metric_type": "network",
            }
            if await self._emit_to_channel("system/network", "system:metrics", network_data):
                metrics_emitted.append("network")

        except Exception as e:
            logger.error(f"Failed to collect system metrics: {e}")

        if metrics_emitted:
            logger.debug(f"Emitted metrics: {metrics_emitted}")

    async def _emit_to_channel(self, channel: str, event: str, data: dict) -> bool:
        """Emit data to a WebSocket channel IN PROCESS.

        The monitor runs inside the API, so the manager is right here. It used to POST to the API's own
        `/api/internal/ws/emit` through the Service: ~5 requests every tick (12,774 in 45 min on 2026-12-25),
        each a hairpin round trip that only this same event loop could answer, the hop MIS-E2E-136 removed from
        `emit_progress`.
        """
        from ..core.websocket import ws_manager

        try:
            await ws_manager.emit_event(channel=channel, event=event, data=data)
            return True
        except Exception as e:
            logger.error(f"Failed to emit to {channel}: {e}")
            return False


# Singleton instance
_background_monitor: Optional[BackgroundMonitor] = None


def get_background_monitor() -> BackgroundMonitor:
    """Get or create the singleton background monitor instance."""
    global _background_monitor

    if _background_monitor is None:
        # No interval given: the monitor reads the runtime setting at every tick (Feature 036).
        # It used to capture `settings.system_monitor_interval_seconds` here, once per process.
        _background_monitor = BackgroundMonitor()

    return _background_monitor
