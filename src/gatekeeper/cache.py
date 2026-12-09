from dataclasses import dataclass
import hashlib
import json
import logging
from math import isfinite
from pathlib import Path

import numpy as np
from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError

from .cascade import strict_json
from .features import EMBEDDING_DIM, FEATURE_VERSION
from .schemas import ChatRequest, ChatResponse

logger = logging.getLogger(__name__)
_CACHE_FIELDS = {"model", "messages", "temperature", "stream", "stream_options", "response_format",
                 "max_tokens", "max_completion_tokens", "top_p", "frequency_penalty", "presence_penalty",
                 "seed", "stop", "n"}


def fingerprint(data) -> str:
    encoded = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


@dataclass(frozen=True)
class CacheKey:
    exact: str
    system: str
    scope: str
    semantic: bool


def cache_key(chat: ChatRequest, cache_control: str, policy: dict) -> CacheKey | None:
    directives = {item.split("=", 1)[0].strip().lower() for item in cache_control.split(",")}
    if (chat.temperature is None or chat.temperature > 0.2 or chat.n not in (None, 1)
            or directives & {"no-cache", "no-store"} or chat.model_fields_set - _CACHE_FIELDS):
        return None
    messages = [msg.model_dump(mode="json", exclude_unset=True) for msg in chat.messages]
    if any(msg.role not in {"system", "developer", "assistant", "user"} or not isinstance(msg.content, str)
           or msg.model_extra for msg in chat.messages):
        return None
    system = fingerprint([(i, msg) for i, msg in enumerate(messages) if msg["role"] in {"system", "developer"}])
    non_system = [msg for msg in chat.messages if msg.role not in {"system", "developer"}]
    semantic = (len(non_system) == 1 and non_system[0].role == "user"
                and non_system[0].content.isascii() and 0 < len(non_system[0].content) <= 400
                and chat.response_format in (None, {"type": "text"}))
    args = chat.upstream_payload(chat.model, False)
    args.pop("messages")
    try:
        scope = fingerprint([policy, args, FEATURE_VERSION])
        return CacheKey(fingerprint([system, messages, scope]), system, scope, semantic)
    except ValueError:
        return None


def calibrated_threshold(path: Path | None, minimum: float) -> float | None:
    if path is None:
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    threshold = float(data["threshold"])
    if (data["feature_version"] != FEATURE_VERSION or not minimum <= threshold <= 1
            or not 0.95 <= data["test_precision_lower_bound"] <= 1 or data["test_hits"] < 75):
        raise ValueError("Semantic calibration does not meet the deployment acceptance criteria")
    return threshold


class RedisCache:
    def __init__(self, redis: Redis, namespace: str, ttl: int, threshold: float | None):
        self.redis = redis
        self.ttl = ttl
        self.threshold = threshold
        self.exact_prefix = f"{namespace}:v1:exact:"
        self.vector_prefix = f"{namespace}:v1:vector:"
        self.index = f"{namespace}_v1_hnsw"
        self.semantic_ready = False

    async def start(self):
        if self.threshold is None:
            return
        try:
            await self.redis.execute_command("FT.CREATE", self.index, "ON", "HASH", "PREFIX", 1,
                                             self.vector_prefix, "SCHEMA", "system", "TAG", "scope", "TAG",
                                             "embedding", "VECTOR", "HNSW", 6, "TYPE", "FLOAT32", "DIM",
                                             EMBEDDING_DIM, "DISTANCE_METRIC", "COSINE")
        except ResponseError as exc:
            if "index already exists" not in str(exc).lower():
                logger.warning("Semantic cache index unavailable: %s", exc)
                return
        except RedisError as exc:
            logger.warning("Redis unavailable during semantic cache initialization: %s", exc)
            return
        self.semantic_ready = True

    @staticmethod
    def decode(raw: bytes | None) -> dict | None:
        if not raw:
            return None
        try:
            payload = strict_json(raw)
            ChatResponse.model_validate(payload)
            return payload
        except (ValueError, RecursionError):
            return None

    async def exact(self, key: CacheKey) -> dict | None:
        try:
            return self.decode(await self.redis.get(self.exact_prefix + key.exact))
        except RedisError as exc:
            logger.warning("Redis exact lookup failed: %s", exc)
            return None

    @staticmethod
    def blob(vector: np.ndarray) -> bytes:
        return np.asarray(vector, dtype="<f4").tobytes()

    async def semantic(self, key: CacheKey, vector: np.ndarray) -> dict | None:
        if not self.semantic_ready or not key.semantic:
            return None
        query = f"(@system:{{{key.system}}} @scope:{{{key.scope}}})=>[KNN 1 @embedding $vec AS distance]"
        try:
            result = await self.redis.execute_command(
                "FT.SEARCH", self.index, query, "PARAMS", 2, "vec", self.blob(vector),
                "SORTBY", "distance", "RETURN", 4, "distance", "payload", "system", "scope", "DIALECT", 2,
            )
            if not isinstance(result, list) or len(result) < 3 or not result[0]:
                return None
            fields = dict(zip(result[2][::2], result[2][1::2]))
            distance = float(fields[b"distance"])
            if (isfinite(distance) and 1 - distance >= self.threshold
                    and fields.get(b"system") == key.system.encode() and fields.get(b"scope") == key.scope.encode()):
                return self.decode(fields.get(b"payload"))
        except (RedisError, KeyError, TypeError, ValueError) as exc:
            logger.warning("Redis semantic lookup failed: %s", exc)
        return None

    async def store(self, key: CacheKey, payload: dict, vector: np.ndarray | None = None):
        data = json.dumps(payload, separators=(",", ":"), ensure_ascii=True)
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.set(self.exact_prefix + key.exact, data, ex=self.ttl)
                if self.semantic_ready and key.semantic and vector is not None:
                    name = self.vector_prefix + key.exact
                    pipe.hset(name, mapping={"system": key.system, "scope": key.scope, "payload": data,
                                             "embedding": self.blob(vector)})
                    pipe.expire(name, self.ttl)
                await pipe.execute()
        except RedisError as exc:
            logger.warning("Redis cache write failed: %s", exc)
