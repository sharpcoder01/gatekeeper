import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from .schemas import RouteEvent

logger = logging.getLogger(__name__)


class Telemetry:
    def __init__(self, audit_path: Path | None):
        self.registry = CollectorRegistry()
        self.requests = Counter("gatekeeper_requests_total", "Requests by route and outcome",
                                ["decision", "outcome"], registry=self.registry)
        self.latency = Histogram("gatekeeper_request_seconds", "Request duration", ["decision"],
                                 registry=self.registry)
        self.router = Histogram("gatekeeper_router_seconds", "Embedding and classifier duration",
                                buckets=(.001, .002, .005, .01, .015, .025, .05, .1, .25, 1),
                                registry=self.registry)
        self.router_outcomes = Counter("gatekeeper_local_inference_total", "Local inference outcomes",
                                       ["outcome"], registry=self.registry)
        self.savings = Histogram("gatekeeper_cost_saved_usd", "Estimated savings when usage is known",
                                 buckets=(-.1, -.01, -.001, 0, .0001, .001, .01, .1, 1),
                                 registry=self.registry)
        self.audit_path = audit_path
        self.lock = asyncio.Lock()

    async def record(self, event: RouteEvent):
        self.requests.labels(event.decision, event.outcome).inc()
        self.latency.labels(event.decision).observe(event.latency_ms / 1000)
        self.router_outcomes.labels(event.router_outcome).inc()
        if event.router_ms:
            self.router.observe(event.router_ms / 1000)
        if event.cost_saved_usd is not None:
            self.savings.observe(event.cost_saved_usd)
        if self.audit_path:
            line = json.dumps({**event.model_dump(), "timestamp": datetime.now(timezone.utc).isoformat()}) + "\n"
            async with self.lock:
                try:
                    await asyncio.to_thread(self._append, line)
                except OSError:
                    logger.exception("Could not append Gatekeeper audit event")

    def _append(self, line: str):
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with self.audit_path.open("a", encoding="utf-8") as handle:
            handle.write(line)

    def render(self) -> bytes:
        return generate_latest(self.registry)
