import json

from .cascade import strict_json


def sse(data) -> bytes:
    text = data if isinstance(data, str) else json.dumps(data, separators=(",", ":"), ensure_ascii=True)
    return f"data: {text}\n\n".encode()


async def replay(payload: dict, include_usage: bool):
    base = {key: payload[key] for key in ("id", "created", "model", "system_fingerprint", "service_tier")
            if key in payload}
    base["object"] = "chat.completion.chunk"
    for choice in payload["choices"]:
        index = choice["index"]
        role = choice["message"]["role"]
        message = {key: value for key, value in choice["message"].items() if key != "role"}
        details = {"usage": None} if include_usage else {}
        yield sse({**base, **details, "choices": [{"index": index, "delta": {"role": role},
                                                  "finish_reason": None}]})
        yield sse({**base, **details, "choices": [{"index": index, "delta": message,
                                                  "finish_reason": None, "logprobs": choice.get("logprobs")}]})
        yield sse({**base, **details, "choices": [{"index": index, "delta": {},
                                                  "finish_reason": choice.get("finish_reason")}]})
    if include_usage and payload.get("usage") is not None:
        yield sse({**base, "choices": [], "usage": payload["usage"]})
    yield sse("[DONE]")


class StreamCapture:
    """Read OpenAI SSE metadata while forwarding the original bytes unchanged."""

    def __init__(self, cacheable: bool, limit: int = 1_048_576, trace_limit: int = 0):
        self.cacheable = cacheable
        self.limit = limit
        self.pending = b""
        self.parts: list[str] = []
        self.size = 0
        self.done = False
        self.failed = False
        self.metadata: dict = {}
        self.usage = None
        self.finish = None
        self.trace_remaining = trace_limit
        self.trace_parts: list[str] = []
        self.trace_model = None

    def feed(self, chunk: bytes):
        lines = (self.pending + chunk).split(b"\n")
        self.pending = lines.pop()
        if len(self.pending) > self.limit:
            self.pending = b""
            self.cacheable = False
        for line in lines:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                self.done = True
                continue
            if len(data) > self.limit:
                self.cacheable = False
                continue
            try:
                event = strict_json(data)
                if not isinstance(event, dict):
                    raise ValueError("Invalid SSE data")
                self._event(event)
            except (ValueError, TypeError, AttributeError, RecursionError):
                self.cacheable = False

    def _event(self, event: dict):
        self.failed |= "error" in event
        if isinstance(event.get("usage"), dict):
            self.usage = event["usage"]
        if self.trace_remaining and not self.failed:
            if isinstance(event.get("model"), str):
                self.trace_model = event["model"][:256]
            for choice in event.get("choices", []):
                content = choice.get("delta", {}).get("content")
                if choice.get("index") == 0 and isinstance(content, str) and content:
                    self.trace_parts.append(content[:self.trace_remaining])
                    self.trace_remaining -= min(len(content), self.trace_remaining)
        if not self.cacheable or self.failed:
            return
        for name in ("id", "model", "created", "system_fingerprint", "service_tier"):
            if name in event:
                self.metadata[name] = event[name]
        for choice in event.get("choices", []):
            delta = choice.get("delta", {})
            content = delta.get("content") or ""
            if (choice.get("index") != 0 or not isinstance(content, str)
                    or choice.get("logprobs") is not None or any(delta.get(key) for key in delta if key not in {"role", "content"})):
                self.cacheable = False
                return
            self.size += len(content)
            if self.size > self.limit:
                self.cacheable = False
                self.parts.clear()
                return
            if content:
                self.parts.append(content)
            self.finish = choice.get("finish_reason") or self.finish

    def completion(self) -> dict | None:
        if not self.cacheable or not self.done or self.failed or self.finish != "stop":
            return None
        if not {"id", "model", "created"} <= self.metadata.keys():
            return None
        payload = {**self.metadata, "object": "chat.completion", "choices": [{"index": 0,
                   "message": {"role": "assistant", "content": "".join(self.parts)}, "finish_reason": self.finish}]}
        if self.usage is not None:
            payload["usage"] = self.usage
        return payload
