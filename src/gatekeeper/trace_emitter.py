"""Bounded delivery and callback correlation for TraceGuard."""

import asyncio
from base64 import urlsafe_b64decode, urlsafe_b64encode
from collections import OrderedDict
from contextlib import suppress
from hmac import compare_digest, digest
import logging
from secrets import token_bytes
from uuid import uuid4

import httpx
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .bandit import FRONTIER, SMALL
from .features import message_text, query_text
from .schemas import ChatRequest

logger = logging.getLogger(__name__)
TEXT_LIMIT = 8192
RECENT_LIMIT = 2000


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trace_id: str = Field(min_length=1, max_length=256)
    reward: float = Field(ge=-1.5, le=1, allow_inf_nan=False)
    reason: str = Field(min_length=1, max_length=512)
    query: str | None = Field(default=None, min_length=1, max_length=TEXT_LIMIT)


def trace_inputs(chat: ChatRequest) -> tuple[str, list[str]]:
    extras = chat.model_extra or {}
    metadata = extras.get("metadata")
    supplied = metadata.get("retrieved_contexts") if isinstance(metadata, dict) else None
    if supplied is None:
        supplied = extras.get("retrieved_contexts")
    if not isinstance(supplied, list):
        supplied = [message_text(msg.content) for msg in chat.messages if msg.role == "system"]
    contexts = [item[:2048].strip() for item in supplied[:8] if isinstance(item, str)]
    return query_text(chat)[:TEXT_LIMIT].strip(), [item for item in contexts if item]


class TraceEmitter:
    def __init__(self, client: httpx.AsyncClient, url: str, api_key: str):
        self.client = client
        self.url = url
        self.headers = {"X-API-Key": api_key}
        self.pending: asyncio.Queue[dict] = asyncio.Queue(maxsize=32)

    def submit(self, payload: dict) -> bool:
        try:
            self.pending.put_nowait(payload)
        except asyncio.QueueFull:
            return False
        return True

    async def run(self):
        while True:
            payload = await self.pending.get()
            try:
                async with asyncio.timeout(5):
                    async with self.client.stream("POST", self.url, headers=self.headers, json=payload) as response:
                        response.raise_for_status()
            except (TimeoutError, httpx.HTTPError, ValueError):
                logger.warning("TraceGuard trace delivery failed")
            finally:
                self.pending.task_done()

    async def close(self, worker: asyncio.Task):
        with suppress(TimeoutError):
            await asyncio.wait_for(self.pending.join(), timeout=2)
        worker.cancel()
        with suppress(asyncio.CancelledError):
            await worker


class FeedbackHistory:
    def __init__(self, max_size: int = RECENT_LIMIT):
        self.max_size = max_size
        self.recent: OrderedDict[str, tuple[int, np.ndarray, bool]] = OrderedDict()
        self.applied: OrderedDict[str, None] = OrderedDict()
        self.signing_key = token_bytes(32)

    def _remember(self, history: OrderedDict, trace_id: str, value):
        history[trace_id] = value
        history.move_to_end(trace_id)
        if len(history) > self.max_size:
            history.popitem(last=False)

    def _signature(self, token: str, query: str) -> str:
        return digest(self.signing_key, f"{token}:{query}".encode(), "sha256").hex()

    def issue(self, *, arm: int, query: str, grounded: bool, structure: np.ndarray | None) -> str:
        nonce = uuid4().hex
        if structure is None:
            return nonce
        encoded = urlsafe_b64encode(structure.astype("<f4").tobytes()).decode()
        token = f"{nonce}.{arm}.{int(grounded)}.{encoded}"
        return f"{token}.{self._signature(token, query)}"

    def reconstruct(self, trace_id: str, query: str) -> tuple[int, bool, np.ndarray] | None:
        parts = trace_id.split(".")
        if len(parts) == 5 and parts[1] in {str(FRONTIER), str(SMALL)} and parts[2] in {"0", "1"}:
            if compare_digest(self._signature(".".join(parts[:4]), query).encode(), parts[4].encode()):
                structure = np.frombuffer(urlsafe_b64decode(parts[3]), dtype="<f4")
                return int(parts[1]), parts[2] == "1", structure
        return None

    def remember(self, trace_id: str, arm: int, context: np.ndarray, grounded: bool):
        self._remember(self.recent, trace_id, (arm, context, grounded))

    def recall(self, trace_id: str) -> tuple[int, np.ndarray, bool] | None:
        if trace_id not in self.recent:
            return None
        self.recent.move_to_end(trace_id)
        return self.recent[trace_id]

    def mark_applied(self, trace_id: str):
        self.recent.pop(trace_id, None)
        self._remember(self.applied, trace_id, None)
