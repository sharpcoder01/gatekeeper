import asyncio
import json

import httpx
import numpy as np
import pytest

from gatekeeper.config import Settings
from gatekeeper.proxy import create_app
from gatekeeper.streaming import sse


class Embedder:
    def encode(self, text):
        return np.ones(384, dtype=np.float32) / np.sqrt(384)


@pytest.mark.parametrize("evict", [False, True])
async def test_traceguard_penalty_changes_next_route(tmp_path, evict):
    sent = []
    blocked = asyncio.Event()
    release = asyncio.Event()
    auth = {"Authorization": "Bearer local-gateway-key"}
    prompt = "Why does Earth have seasons?"
    contexts = ["Earth's axis tilts relative to its orbit."]
    chat = {"model": "gatekeeper", "messages": [{"role": "system", "content": "Give a short answer."},
                                                {"role": "user", "content": prompt}],
            "metadata": {"retrieved_contexts": contexts}}

    async def upstream(request):
        payload = json.loads(request.content)
        if request.url.host == "traceguard.test":
            assert request.headers["X-API-Key"] == "local-trace-key"
            sent.append(payload)
            blocked.set()
            await release.wait()
            return httpx.Response(200, json={})
        assert "metadata" not in payload
        model = payload["model"]
        usage = {"prompt_tokens": 8, "completion_tokens": 8}
        if payload["stream"]:
            stream = sse({"model": model, "choices": [{"index": 0, "delta": {
                "content": "The axial tilt changes sunlight."}}], "usage": usage}) + sse("[DONE]")
            return httpx.Response(200, content=stream, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": model,
            "choices": [{"index": 0, "finish_reason": "stop", "message": {
                "role": "assistant", "content": "The axial tilt changes sunlight."}}], "usage": usage,
        })

    settings = Settings(_env_file=None, router_mode="bandit", bandit_state_path=tmp_path / "bandit.npz",
                        frontier_model="frontier", small_model="small", router_timeout_ms=1000,
                        frontier_prices={"input": 1, "output": 1}, small_prices={"input": .9, "output": .9},
                        api_key="local-gateway-key", traceguard_url="https://traceguard.test/v1/traces",
                        traceguard_api_key="local-trace-key")
    app = create_app(settings, transport=httpx.MockTransport(upstream), embedder_override=Embedder())
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            try:
                post_chat = "/v1/chat/completions"
                first = await asyncio.wait_for(client.post(post_chat, json={**chat, "stream": True},
                                                           headers=auth), timeout=1)
                assert first.headers["X-Gatekeeper-Decision"] == "frontier"
                await asyncio.wait_for(blocked.wait(), timeout=1)
                assert b"[DONE]" in first.content and not release.is_set()
                second = await asyncio.wait_for(client.post(post_chat, json=chat, headers=auth), timeout=1)
                assert second.headers["X-Gatekeeper-Decision"] == "small"
            finally:
                release.set()
            gateway = app.state.gateway
            await asyncio.wait_for(gateway.emitter.pending.join(), timeout=1)
            streamed, small = sent
            assert streamed["response"] == "The axial tilt changes sunlight."
            assert small["query"] == prompt and small["retrieved_contexts"] == contexts
            assert small["model"] == "small" and small["metadata"]["model_tier"] == "small"
            assert small["latency_ms"] >= 0 and small["cost_usd"] == pytest.approx(0.0000144)
            if evict:
                gateway.feedback.recent.pop(small["trace_id"])
            callback = "/v1/bandit/feedback"
            body = {"trace_id": small["trace_id"], "query": prompt, "reward": -1.5,
                    "reason": "hallucination_or_tool_error"}
            assert (await client.post(callback, json=body)).status_code == 401
            assert (await client.post(callback, json=body, headers={"X-API-Key": "wrong"})).status_code == 401
            if evict:
                assert (await client.post(callback, json={**body, "query": "wrong"}, headers=auth)).status_code == 404
            callback_auth = {"X-API-Key": "local-gateway-key"}
            assert (await client.post(callback, json=body, headers=callback_auth)).json()["status"] == "applied"
            assert (await client.post(callback, json=body, headers=auth)).json()["status"] == "duplicate"
            follow_up = await client.post(post_chat, json=chat, headers=auth)
            assert follow_up.headers["X-Gatekeeper-Decision"] == "frontier"
