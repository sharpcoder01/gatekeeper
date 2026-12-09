from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    model_config = ConfigDict(extra="allow")
    role: str
    content: str | list[dict[str, Any]] | None = None


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    model: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0, le=2)
    stream: bool | None = False
    stream_options: dict[str, Any] | None = None
    tools: list[dict[str, Any]] | None = None
    function_call: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    n: int | None = Field(default=None, ge=1)

    def upstream_payload(self, model: str, stream: bool) -> dict:
        payload = self.model_dump(mode="json", exclude_unset=True)
        payload.update(model=model, stream=stream)
        if not stream:
            payload.pop("stream_options", None)
        return payload


class Usage(BaseModel):
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)


class Choice(BaseModel):
    model_config = ConfigDict(extra="allow")
    index: int
    message: Message
    finish_reason: str | None = None


class ChatResponse(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    object: Literal["chat.completion"]
    created: int
    model: str
    choices: list[Choice] = Field(min_length=1)
    usage: Usage | None = None


Decision = Literal["exact_cache", "semantic_cache", "small", "frontier", "cascade"]


class RouteEvent(BaseModel):
    decision: Decision
    confidence: float | None
    latency_ms: float
    router_ms: float
    router_outcome: Literal["bypassed", "busy", "ok", "deadline", "error"]
    cost_saved_usd: float | None
    outcome: Literal["ok", "error", "interrupted"]
