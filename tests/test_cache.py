import os
from uuid import uuid4

from fakeredis import FakeAsyncRedis
import numpy as np
import pytest
from redis.asyncio import Redis

from gatekeeper.cache import RedisCache, cache_key
from gatekeeper.schemas import ChatRequest
from test_proxy_e2e import RESPONSE


def chat(persona="science teacher", query="Explain why the seasons change.", **kwargs):
    return ChatRequest.model_validate({"model": "gatekeeper", "temperature": 0.1,
                                      "messages": [{"role": "system", "content": persona},
                                                   {"role": "user", "content": query}], **kwargs})


@pytest.mark.parametrize("kwargs,control", [({"temperature": .3}, ""), ({"tools": []}, ""),
                                            ({"function_call": "none"}, ""), ({}, "No-Cache, private"),
                                            ({}, "no-store"), ({"temperature": None}, ""),
                                            ({"user": "tenant-2"}, "")])
def test_bypass(kwargs, control):
    assert cache_key(chat(**kwargs), control, {}) is None


async def test_exact_cache_ttl_and_request_identity():
    async with FakeAsyncRedis() as redis:
        cache = RedisCache(redis, "test", 60, None)
        key = cache_key(chat(), "", {})
        await cache.store(key, RESPONSE)
        assert await cache.exact(key) == RESPONSE
        assert 0 < await redis.ttl(cache.exact_prefix + key.exact) <= 60
        assert key == cache_key(chat(stream=True, stream_options={"include_usage": True}), "", {})
        for other in (chat(persona="historian"), chat(query="Explain  why the seasons change."),
                      chat(max_tokens=9), chat(response_format={"type": "json_object"})):
            assert await cache.exact(cache_key(other, "", {})) is None
        assert cache_key(chat(), "", {"version": 2}) != key


@pytest.mark.skipif(not os.getenv("GK_TEST_REDIS_URL"), reason="Set GK_TEST_REDIS_URL for Redis Stack")
async def test_hnsw_distance_and_strict_partition():
    async with Redis.from_url(os.environ["GK_TEST_REDIS_URL"], protocol=2) as redis:
        namespace = "test_" + uuid4().hex
        cache = RedisCache(redis, namespace, 60, .94)
        await cache.start()
        assert cache.semantic_ready
        try:
            key = cache_key(chat(), "", {})
            vector = np.eye(2, 384, dtype=np.float32)
            await cache.store(key, RESPONSE, vector[0])
            same_persona = cache_key(chat(query="Why do the seasons change?"), "", {})
            different_persona = cache_key(chat(persona="historian"), "", {})
            different_scope = cache_key(chat(max_tokens=10), "", {})
            assert await cache.semantic(same_persona, vector[0]) == RESPONSE
            assert await cache.semantic(same_persona, vector[1]) is None
            assert await cache.semantic(different_persona, vector[0]) is None
            assert await cache.semantic(different_scope, vector[0]) is None
        finally:
            await redis.execute_command("FT.DROPINDEX", cache.index, "DD")
            await redis.delete(cache.exact_prefix + key.exact)
