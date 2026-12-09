from contextlib import asynccontextmanager
import json
import os
from uuid import uuid4

from fakeredis import FakeAsyncRedis
import httpx
import numpy as np
import pytest
from pydantic import SecretStr
from redis.asyncio import Redis

from gatekeeper import __main__ as startup
from gatekeeper.cache import RedisCache, connect_redis
from gatekeeper.config import Settings
from gatekeeper.proxy import create_app
from gatekeeper.router_model import Router


REQUEST = {"model": "gatekeeper", "messages": [{"role": "user", "content": "Explain the seasons."}]}
RESPONSE = {"id": "chatcmpl-1", "object": "chat.completion", "created": 123, "model": "frontier",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "The Earth's axis is tilted."}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 8, "total_tokens": 16}}


@asynccontextmanager
async def gateway(handler, settings=None, **kwargs):
    settings = settings or Settings(_env_file=None, frontier_model="frontier")
    if not settings.api_key:
        settings = settings.model_copy(update={"api_key": SecretStr("local-test-key")})
    app = create_app(settings, transport=httpx.MockTransport(handler), **kwargs)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test",
                                     headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}) as client:
            yield client


async def test_frontier_json():
    def upstream(request):
        assert request.url.path == "/v1/chat/completions"
        assert b'"model":"frontier"' in request.content
        assert b'"max_tokens":40' in request.content
        return httpx.Response(200, json=RESPONSE)

    async with gateway(upstream) as client:
        result = await client.post("/v1/chat/completions", json={**REQUEST, "max_tokens": 40})
        assert result.json() == RESPONSE
        assert result.headers["X-Gatekeeper-Decision"] == "frontier"
        assert (await client.get("/health")).is_success
        assert 'decision="frontier",outcome="ok"' in (await client.get("/metrics")).text


async def test_frontier_stream():
    data = b'data: {"choices": []}\n\ndata: [DONE]\n\n'

    def upstream(request):
        assert b'"stream":true' in request.content
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    async with gateway(upstream) as client:
        result = await client.post("/v1/chat/completions", json={**REQUEST, "stream": True})
        assert result.content == data
        assert result.headers["X-Gatekeeper-Decision"] == "frontier"


async def test_upstream_error_and_gate_auth():
    def upstream(request):
        return httpx.Response(429, json={"error": {"message": "quota"}}, headers={"Retry-After": "10"})

    async with gateway(upstream, Settings(_env_file=None, api_key="local-key", frontier_model="frontier")) as client:
        assert (await client.post("/v1/chat/completions", json=REQUEST,
                                  headers={"Authorization": ""})).status_code == 401
        result = await client.post("/v1/chat/completions", json={**REQUEST, "stream": True},
                                   headers={"Authorization": "Bearer local-key"})
        assert result.status_code == 429
        assert result.headers["Retry-After"] == "10"
        assert result.json()["error"]["message"] == "quota"


def test_startup_respects_port(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GK_PORT", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("FORWARDED_ALLOW_IPS", raising=False)
    assert Settings().port == 8080
    monkeypatch.setenv("PORT", "7860")
    calls = []
    monkeypatch.setattr(startup.uvicorn, "run", lambda app, **options: calls.append((app, options)))
    startup.main()
    assert calls == [("gatekeeper.proxy:app", {"host": "0.0.0.0", "port": 7860, "workers": 1,
                                              "forwarded_allow_ips": ""})]


async def test_rediss_requires_certificate_and_hostname_validation():
    async with connect_redis("rediss://default:example@redis.test:6379/0?ssl_cert_reqs=none&ssl_check_hostname=0",
                             1.0) as redis:
        options = redis.connection_pool.connection_kwargs
        assert options["ssl_cert_reqs"] == "required"
        assert options["ssl_check_hostname"] is True
        assert options["host"] == "redis.test" and options["port"] == 6379


@pytest.mark.parametrize("platform", ["local", "spaces", "render", "render-disabled"])
async def test_public_demo_and_per_ip_rate_limit_without_api_key(monkeypatch, platform):
    monkeypatch.delenv("SPACE_ID", raising=False)
    monkeypatch.delenv("RENDER", raising=False)
    if platform == "spaces":
        monkeypatch.setenv("SPACE_ID", "test/gatekeeper")
    if platform in {"render", "render-disabled"}:
        monkeypatch.setenv("RENDER", "true")
    calls = []

    def upstream(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=RESPONSE)

    settings = Settings(_env_file=None, frontier_model="frontier", api_key=None,
                        demo_trust_render_edge=platform == "render")
    app = create_app(settings, transport=httpx.MockTransport(upstream))
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("192.0.2.1", 1234)),
                                     base_url="http://test") as client:
            page = await client.get("/")
            assert page.status_code == 200
            assert all(label in page.text for label in ("Easy", "Hard", "Cached"))
            assert "script-src 'nonce-" in page.headers["content-security-policy"]
            assert (await client.post("/v1/chat/completions", json=REQUEST)).status_code == 401
            for i in range(10):
                connecting_ip = "198.51.100.1" if platform == "render" else f"198.51.100.{i}"
                result = await client.post("/demo/chat", json={"prompt": "Explain the seasons."},
                                           headers={"X-Forwarded-For": f"203.0.113.{i}, 192.0.2.1",
                                                    "CF-Connecting-IP": connecting_ip})
                assert result.status_code == 200
                assert result.json() == {"answer": "The Earth's axis is tilted.", "decision": "frontier",
                                         "confidence": None, "bandit_margin": None, "router_latency_ms": 0,
                                         "estimated_savings_usd": 0}
            limited = await client.post("/demo/chat", json={"prompt": "One more question"},
                                        headers={"X-Forwarded-For": "203.0.113.99, 192.0.2.1",
                                                 "CF-Connecting-IP": "198.51.100.1"})
            assert limited.status_code == 429
            assert 1 <= int(limited.headers["Retry-After"]) <= 3600
        other_peer = "192.0.2.1" if platform in {"spaces", "render"} else "192.0.2.2"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=(other_peer, 1234)),
                                     base_url="http://test") as other:
            assert (await other.post("/demo/chat", json={"prompt": "Explain the seasons."},
                                     headers={"X-Forwarded-For": "203.0.113.99, 192.0.2.2",
                                              "CF-Connecting-IP": "198.51.100.2"})).status_code == 200
        assert len(calls) == 11
        assert all(call["temperature"] == 0 and call["max_completion_tokens"] == 192 for call in calls)


async def test_upstash_cache_isolates_demo_from_authenticated_api():
    data = {}
    upstream_calls = []

    def upstream(request):
        payload = json.loads(request.content)
        if request.url.host == "redis.test":
            assert request.headers["Authorization"] == "Bearer test-cache-credential"
            if payload[0] == "GET":
                return httpx.Response(200, json={"result": data.get(payload[1])})
            assert payload[0] == "SET" and payload[3:] == ["EX", 3600]
            data[payload[1]] = payload[2]
            return httpx.Response(200, json={"result": "OK"})
        upstream_calls.append(payload)
        return httpx.Response(200, json=RESPONSE)

    settings = Settings(_env_file=None, frontier_model="frontier", upstash_redis_rest_url="https://redis.test",
                        upstash_redis_rest_token="test-cache-credential")
    async with gateway(upstream, settings) as client:
        demo = {"prompt": "Explain the seasons."}
        api = {**REQUEST, "model": "gatekeeper-demo", "temperature": 0, "max_completion_tokens": 192}
        assert (await client.post("/demo/chat", json=demo)).json()["decision"] == "frontier"
        assert (await client.post("/demo/chat", json=demo)).json()["decision"] == "exact_cache"
        assert (await client.post("/v1/chat/completions", json=api)).headers["X-Gatekeeper-Decision"] == "frontier"
        assert (await client.post("/v1/chat/completions", json=api)).headers["X-Gatekeeper-Decision"] == "exact_cache"
        assert len(upstream_calls) == 2 and len(data) == 2


class Score:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, matrix):
        return np.array([[1 - self.probability, self.probability]])


class Embedding:
    def encode(self, text):
        return np.zeros(384, dtype=np.float32)


async def test_shipped_router_loads_and_requires_a_compatible_upstream():
    def upstream(_):
        pytest.fail("The hosted API has retired the shipped model snapshots")

    settings = Settings(_env_file=None, small_model="gpt-3.5-turbo-1106", frontier_model="gpt-4-1106-preview")
    assert settings.router_timeout_ms == 120 and settings.embedding_threads == 4
    async with gateway(upstream, settings, embedder_override=Embedding()) as client:
        health = (await client.get("/health")).json()
        assert health["router_active"]
        assert not health["upstreams_configured"]
        response = await client.post("/v1/chat/completions", json=REQUEST)
        assert response.status_code == 503
        assert "Configure an upstream" in response.json()["error"]["message"]


async def test_active_defaults_preserve_historical_evidence_and_call_the_frontier():
    def upstream(request):
        assert json.loads(request.content)["model"] == "gpt-6.2-sol"
        return httpx.Response(200, json=RESPONSE)

    settings = Settings(_env_file=None)
    assert settings.small_model == "gpt-6-luna"
    assert settings.small_prices.model_dump() == {"input": .10, "output": .50}
    assert settings.frontier_prices.model_dump() == {"input": 2, "output": 10}
    async with gateway(upstream, settings) as client:
        health = (await client.get("/health")).json()
        assert health["upstreams_configured"] and not health["router_active"]
        assert (await client.post("/v1/chat/completions", json=REQUEST)).is_success


def test_router_timeout_supports_legacy_override(monkeypatch):
    monkeypatch.delenv("GK_ROUTER_TIMEOUT_MS", raising=False)
    monkeypatch.setenv("GK_ROUTER_BUDGET_MS", "35")
    assert Settings(_env_file=None).router_timeout_ms == 35
    monkeypatch.setenv("GK_ROUTER_TIMEOUT_MS", "45")
    assert Settings(_env_file=None).router_timeout_ms == 45


@pytest.mark.parametrize("probability,small_result,expected", [(.1, None, "frontier"),
                          (.9, "The Earth has a tilted axis.", "small"),
                          (.9, "I cannot answer without more information.", "cascade"),
                          (.9, None, "cascade")])
async def test_router_cascade_and_cost(probability, small_result, expected):
    calls = []

    def upstream(request):
        model = json.loads(request.content)["model"]
        calls.append(model)
        if model == "small":
            if small_result is None:
                raise httpx.ReadTimeout("small failed", request=request)
            return httpx.Response(200, json={**RESPONSE, "model": "small", "choices": [{"index": 0,
                "finish_reason": "stop", "message": {"role": "assistant", "content": small_result}}]})
        return httpx.Response(200, json=RESPONSE)

    settings = Settings(_env_file=None, frontier_model="frontier", small_model="small",
                        frontier_prices={"input": 10, "output": 20}, small_prices={"input": 1, "output": 2})
    router = Router(Score(probability), .5, "test-router")
    async with gateway(upstream, settings, router_override=router, embedder_override=Embedding()) as client:
        result = await client.post("/v1/chat/completions", json=REQUEST)
        assert result.headers["X-Gatekeeper-Decision"] == expected
        assert float(result.headers["X-Gatekeeper-Confidence"]) == pytest.approx(probability)
        assert result.json()["model"] == ("small" if expected == "small" else "frontier")
        assert calls == {"frontier": ["frontier"], "small": ["small"], "cascade": ["small", "frontier"]}[expected]
        if expected == "small":
            assert float(result.headers["X-Gatekeeper-Cost-Saved-Usd"]) == pytest.approx(.000216)
        elif expected == "cascade" and small_result:
            assert float(result.headers["X-Gatekeeper-Cost-Saved-Usd"]) == pytest.approx(-.000024)


async def test_exact_cache_replays_sse_with_usage_and_bypasses():
    calls = 0

    def upstream(_):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=RESPONSE)

    async with FakeAsyncRedis() as redis:
        cache = RedisCache(redis, "e2e", 60, None)
        async with gateway(upstream, cache_override=cache) as client:
            body = {**REQUEST, "temperature": 0.1}
            first = await client.post("/v1/chat/completions", json=body)
            assert first.headers["X-Gatekeeper-Decision"] == "frontier"
            second = await client.post("/v1/chat/completions", json={**body, "stream": True,
                                       "stream_options": {"include_usage": True}})
            assert second.headers["X-Gatekeeper-Decision"] == "exact_cache"
            events = [json.loads(line[6:]) for line in second.text.splitlines() if line.startswith("data: {")]
            assert events[1]["choices"][0]["delta"]["content"] == RESPONSE["choices"][0]["message"]["content"]
            assert events[-1]["usage"] == RESPONSE["usage"] and events[-1]["choices"] == []
            assert events[0]["id"] != RESPONSE["id"]
            assert second.text.endswith("data: [DONE]\n\n")
            await client.post("/v1/chat/completions", json=body, headers={"Cache-Control": "no-cache"})
            await client.post("/v1/chat/completions", json={**body, "tools": []})
            assert calls == 3


async def test_stream_cascade_commits_only_frontier_bytes():
    data = b'data: {"choices": []}\n\ndata: [DONE]\n\n'

    def upstream(request):
        payload = json.loads(request.content)
        if payload["model"] == "small":
            assert payload["stream"] is False
            return httpx.Response(200, json={**RESPONSE, "choices": [{"index": 0, "finish_reason": "stop",
                                  "message": {"role": "assistant", "content": "bad JSON"}}]})
        assert payload["stream"] is True
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    settings = Settings(_env_file=None, frontier_model="frontier", small_model="small")
    async with gateway(upstream, settings, router_override=Router(Score(.9), .5, "test"),
                       embedder_override=Embedding()) as client:
        result = await client.post("/v1/chat/completions", json={**REQUEST, "stream": True,
                                   "response_format": {"type": "json_object"}})
        assert result.headers["X-Gatekeeper-Decision"] == "cascade"
        assert result.content == data


async def test_router_deadline_and_busy_slot_fall_through():
    from threading import Event

    release = Event()

    class SlowEmbedding(Embedding):
        def encode(self, text):
            release.wait(2)
            return super().encode(text)

    def upstream(request):
        assert json.loads(request.content)["model"] == "frontier"
        return httpx.Response(200, json=RESPONSE)

    settings = Settings(_env_file=None, frontier_model="frontier", small_model="small",
                        router_budget_ms=5, embedding_concurrency=1)
    async with gateway(upstream, settings, router_override=Router(Score(.9), .5, "test"),
                       embedder_override=SlowEmbedding()) as client:
        try:
            first = await client.post("/v1/chat/completions", json=REQUEST)
            second = await client.post("/v1/chat/completions", json=REQUEST)
            assert first.headers["X-Gatekeeper-Router-Outcome"] == "deadline"
            assert second.headers["X-Gatekeeper-Router-Outcome"] == "busy"
        finally:
            release.set()


async def test_native_frontier_stream_populates_exact_cache():
    base = {"id": "chatcmpl-stream", "object": "chat.completion.chunk", "model": "frontier", "created": 0}
    chunks = [{**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hello "},
                                    "finish_reason": None}]},
              {**base, "choices": [{"index": 0, "delta": {"content": "there!"}, "finish_reason": "stop"}]}]
    data = b"".join(f"data: {json.dumps(chunk)}\r\n\r\n".encode() for chunk in chunks) + b"data: [DONE]\n\n"

    def upstream(request):
        assert json.loads(request.content)["stream"] is True
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    async with FakeAsyncRedis() as redis:
        cache = RedisCache(redis, "e2e", 60, None)
        async with gateway(upstream, cache_override=cache) as client:
            body = {**REQUEST, "temperature": 0}
            streamed = await client.post("/v1/chat/completions", json={**body, "stream": True})
            exact = await client.post("/v1/chat/completions", json=body)
            assert streamed.content == data
            assert exact.headers["X-Gatekeeper-Decision"] == "exact_cache"
            assert exact.json()["choices"][0]["message"]["content"] == "Hello there!"


@pytest.mark.skipif(not os.getenv("GK_TEST_REDIS_URL"), reason="Set GK_TEST_REDIS_URL for Redis Stack")
@pytest.mark.parametrize("truncate", [False, True])
async def test_semantic_cache_through_proxy(truncate):
    embeds = []
    scores = []
    writes = []
    stored_vector = np.eye(1, 384, dtype=np.float32)[0]

    class IdenticalEmbeddings:
        def encode_with_truncation(self, text):
            embeds.append(text)
            return stored_vector, truncate and text == "Why do seasons change?"

    class InspectScore(Score):
        def predict_proba(self, matrix):
            np.testing.assert_array_equal(matrix[0, :384], stored_vector)
            scores.append(True)
            return super().predict_proba(matrix)

    class InspectCache(RedisCache):
        async def store(self, key, payload, vector=None):
            writes.append(vector)
            await super().store(key, payload, vector)

    def upstream(request):
        return httpx.Response(200, json=RESPONSE)

    async with Redis.from_url(os.environ["GK_TEST_REDIS_URL"], protocol=2) as redis:
        cache = InspectCache(redis, "e2e_" + uuid4().hex, 60, .94)
        settings = Settings(_env_file=None, frontier_model="frontier", small_model="small")
        try:
            async with gateway(upstream, settings, cache_override=cache, embedder_override=IdenticalEmbeddings(),
                               router_override=Router(InspectScore(.1), .5, "test")) as client:
                async def send(persona, text):
                    return await client.post("/v1/chat/completions", json={**REQUEST, "temperature": 0,
                        "messages": [{"role": "system", "content": persona}, {"role": "user", "content": text}]})

                first = await send("teacher", "Explain the seasons.")
                exact = await send("teacher", "Explain the seasons.")
                same = await send("teacher", "Why do seasons change?")
                other = await send("historian", "Why do seasons change?")
                assert first.headers["X-Gatekeeper-Decision"] == "frontier"
                assert exact.headers["X-Gatekeeper-Decision"] == "exact_cache"
                assert same.headers["X-Gatekeeper-Decision"] == ("frontier" if truncate else "semantic_cache")
                assert other.headers["X-Gatekeeper-Decision"] == "frontier"
                assert embeds == ["Explain the seasons.", "Why do seasons change?", "Why do seasons change?"]
                assert len(scores) == (3 if truncate else 2)
                assert writes[0] is stored_vector
                if truncate:
                    assert writes[1:] == [None, None]
                else:
                    assert len(writes) == 2 and writes[1] is stored_vector
        finally:
            if cache.semantic_ready:
                await redis.execute_command("FT.DROPINDEX", cache.index, "DD")
