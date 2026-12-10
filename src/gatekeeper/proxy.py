from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from hmac import compare_digest
import logging
from time import perf_counter, time
from uuid import uuid4
from zipfile import BadZipFile

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
import httpx
import numpy as np
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import ValidationError
from starlette.background import BackgroundTask

from .bandit import CASCADE_REWARD, FRONTIER, SMALL, BanditRouter
from .cache import CacheKey, RedisCache, UpstashExactCache, cache_key, calibrated_threshold, connect_redis, fingerprint
from .cascade import rejection_reason, strict_json
from .config import Settings
from .demo import DEMO_BODY_BYTES, DEMO_REPLY_TOKENS, DemoLimiter, DemoPrompt, demo_client_ip, demo_page
from .features import Embedder, OnnxEmbedder, message_text, query_text, structural_features
from .router_model import Router
from .schemas import ChatRequest, ChatResponse, Decision, RouteEvent, Usage
from .streaming import StreamCapture, replay, sse
from .telemetry import Telemetry
from .trace_emitter import Feedback, FeedbackHistory, TEXT_LIMIT, TraceEmitter, trace_inputs

logger = logging.getLogger(__name__)
_FRONTIER_FIELDS = {"tools", "tool_choice", "functions", "function_call", "parallel_tool_calls",
                    "audio", "prediction", "modalities", "reasoning_effort", "web_search_options"}


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error"
                                   if status < 500 else "upstream_error", "param": None, "code": None}},
                        status_code=status)


async def bounded_body(request: Request, limit: int) -> bytearray | None:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > limit:
            return None
        body.extend(chunk)
    return body


@dataclass
class Trace:
    start: float = field(default_factory=perf_counter)
    decision: Decision = "frontier"
    confidence: float | None = None
    bandit_margin: float | None = None
    router_ms: float = 0
    router_outcome: str = "bypassed"
    savings: float | None = None
    emit: bool = False
    choice: RouteChoice | None = None
    payload: dict | None = None
    cascade_cost: float | None = None

    def latency(self):
        return (perf_counter() - self.start) * 1000

    def headers(self):
        return {"X-Gatekeeper-Decision": self.decision,
                "X-Gatekeeper-Confidence": "unknown" if self.confidence is None else f"{self.confidence:.6f}",
                "X-Gatekeeper-Latency-Ms": f"{self.latency():.3f}",
                "X-Gatekeeper-Router-Ms": f"{self.router_ms:.3f}",
                "X-Gatekeeper-Router-Outcome": self.router_outcome,
                "X-Gatekeeper-Cost-Saved-Usd": "unknown" if self.savings is None else f"{self.savings:.9f}"}

    async def record(self, telemetry: Telemetry, outcome):
        await telemetry.record(RouteEvent(decision=self.decision, confidence=self.confidence,
                                          latency_ms=self.latency(), router_ms=self.router_ms,
                                          router_outcome=self.router_outcome, cost_saved_usd=self.savings,
                                          outcome=outcome))


@dataclass(frozen=True)
class RouteChoice:
    action: int
    confidence: float | None
    context: np.ndarray | None = None
    bandit_margin: float | None = None


class Gateway:
    def __init__(self, settings: Settings, client: httpx.AsyncClient, cache: RedisCache | UpstashExactCache | None,
                 embedder: Embedder | None, router: Router | None, bandit: BanditRouter | None = None):
        self.settings = settings
        self.client = client
        self.telemetry = Telemetry(settings.audit_path)
        self.cache = cache
        self.embedder = embedder
        self.router = router if embedder else None
        self.bandit = bandit if embedder else None
        self.demo_bandit = (BanditRouter(bandit.mean, bandit.components, None, bandit.policy_id, bandit.alpha)
                            if self.bandit else None)
        self.policy = {**settings.model_policy(), "router": self.router.policy_id if self.router else None,
                       "bandit": self.bandit.policy_id if self.bandit else None,
                       "guard": "v1", "router_timeout_ms": settings.router_timeout_ms}
        self.embedding_slots = asyncio.Semaphore(settings.embedding_concurrency)
        self.in_flight_inference: set[asyncio.Task] = set()
        self.feedback = FeedbackHistory()
        self.emitter = (TraceEmitter(client, settings.traceguard_url, settings.traceguard_api_key.get_secret_value())
                        if settings.traceguard_url else None)

    @staticmethod
    def warm_embedder(settings: Settings):
        embedder = OnnxEmbedder(settings.embedding_cache_dir, settings.embedding_threads,
                                settings.embedding_model_path)
        embedder.warmup()
        return embedder

    def build_upstream(self, chat: ChatRequest, *, small: bool = False, stream: bool = False):
        url, model, key, _ = self.settings.upstream(small)
        headers = {"Authorization": f"Bearer {key.get_secret_value()}"} if key else {}
        payload = chat.upstream_payload(model, stream)
        if self.emitter:
            payload.pop("retrieved_contexts", None)
            metadata = payload.get("metadata")
            if isinstance(metadata, dict) and "retrieved_contexts" in metadata:
                metadata.pop("retrieved_contexts")
                if not metadata:
                    payload.pop("metadata")
        return self.client.build_request("POST", f"{url.rstrip('/')}/chat/completions", headers=headers, json=payload)

    async def complete(self, chat: ChatRequest, *, small: bool = False) -> dict | Response:
        if not self.settings.upstream_configured(small):
            return error(503, "Configure an upstream serving the selected model snapshot")
        result = await self.client.send(self.build_upstream(chat, small=small), stream=True)
        try:
            body = bytearray()
            async for chunk in result.aiter_bytes():
                if len(body) + len(chunk) > self.settings.max_response_bytes:
                    return error(502, "Upstream response exceeds Gatekeeper limit")
                body.extend(chunk)
            if not result.is_success:
                return self.upstream_error(result, body)
            payload = strict_json(body)
            ChatResponse.model_validate(payload)
        except (ValueError, RecursionError):
            return error(502, "Invalid chat completion from upstream")
        finally:
            await result.aclose()
        return payload

    @staticmethod
    def upstream_error(result: httpx.Response, body: bytes) -> Response:
        try:
            payload = strict_json(body)
        except (ValueError, RecursionError):
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("error"), dict) and not result.is_redirect:
            headers = {"Retry-After": result.headers["Retry-After"]} if "Retry-After" in result.headers else {}
            return JSONResponse(payload, status_code=result.status_code, headers=headers)
        status = result.status_code if result.status_code >= 400 else 502
        return error(status, "Upstream rejected the request")

    async def stream(self, chat: ChatRequest, trace: Trace, key: CacheKey | None, vector: np.ndarray | None):
        if not self.settings.upstream_configured(False):
            return error(503, "Configure an upstream serving the selected model snapshot")
        upstream = await self.client.send(self.build_upstream(chat, stream=True), stream=True)
        if not upstream.is_success:
            try:
                body = bytearray()
                async for chunk in upstream.aiter_bytes():
                    if len(body) + len(chunk) > self.settings.max_response_bytes:
                        return error(502, "Upstream error exceeds Gatekeeper limit")
                    body.extend(chunk)
                return self.upstream_error(upstream, body)
            finally:
                await upstream.aclose()
        if "text/event-stream" not in upstream.headers.get("content-type", ""):
            await upstream.aclose()
            return error(502, "Upstream did not return an event stream")

        async def events():
            outcome = "interrupted"
            capture = StreamCapture(key is not None, trace_limit=TEXT_LIMIT if trace.emit else 0)
            try:
                async for chunk in upstream.aiter_bytes():
                    capture.feed(chunk)
                    yield chunk
                if capture.done and not capture.failed:
                    outcome = "ok"
                    if trace.emit and capture.trace_parts:
                        trace.payload = {"model": capture.trace_model,
                                         "choices": [{"message": {"content": "".join(capture.trace_parts)}}],
                                         "usage": capture.usage}
                    payload = capture.completion()
                    if payload:
                        await self.store(chat, key, payload, vector)
                elif capture.failed:
                    outcome = "error"
            except httpx.HTTPError:
                yield sse({"error": {"type": "upstream_error", "message": "Upstream stream interrupted"}})
            finally:
                await upstream.aclose()
                await trace.record(self.telemetry, outcome)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={**trace.headers(), "Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    def cost(self, payload: dict, *, small: bool = False) -> float | None:
        try:
            usage = Usage.model_validate(payload.get("usage"))
        except ValidationError:
            return None
        prices = self.settings.small_prices if small else self.settings.frontier_prices
        return prices.cost(usage.prompt_tokens, usage.completion_tokens)

    async def store(self, chat: ChatRequest, key: CacheKey | None, payload: dict, vector: np.ndarray | None):
        if key is not None and await asyncio.to_thread(rejection_reason, chat, payload, 1) is None:
            await self.cache.store(key, payload, vector)

    @staticmethod
    def usable_cache_hit(chat: ChatRequest, payload: dict | None) -> bool:
        return payload is not None and (payload.get("usage") is not None or not chat.stream
                                        or not (chat.stream_options or {}).get("include_usage"))

    def response(self, chat: ChatRequest, payload: dict, trace: Trace):
        if not chat.stream:
            if trace.emit:
                trace.payload = payload
            return JSONResponse(payload)
        async def events():
            outcome = "interrupted"
            try:
                async for event in replay(payload, bool((chat.stream_options or {}).get("include_usage"))):
                    yield event
                outcome = "ok"
                if trace.emit:
                    trace.payload = payload
            finally:
                await trace.record(self.telemetry, outcome)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={**trace.headers(), "Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    def cached_response(self, chat: ChatRequest, payload: dict, trace: Trace):
        trace.savings = self.cost(payload)
        envelope = {**payload, "id": f"chatcmpl-{uuid4().hex}", "created": int(time())}
        return self.response(chat, envelope, trace)

    def score_request(self, chat: ChatRequest, bandit: BanditRouter | None) -> RouteChoice:
        vector = self.embedder.encode(query_text(chat))
        return self.choose_route(chat, vector, bandit)

    def choose_route(self, chat: ChatRequest, vector: np.ndarray, bandit: BanditRouter | None) -> RouteChoice:
        confidence = self.router.probability(chat, vector) if self.router else None
        eligible = self.router is None or self.router.select_small(confidence)
        if bandit is None:
            return RouteChoice(SMALL if eligible else FRONTIER, confidence)
        context = bandit.context(chat, vector)
        action, margin = bandit.decision(context, allow_small=eligible)
        return RouteChoice(action, confidence, context, margin)

    @staticmethod
    def observe(bandit: BanditRouter | None, choice: RouteChoice | None, reward: float):
        if bandit is not None and choice is not None and choice.context is not None:
            bandit.update(choice.action, choice.context, reward)

    def embed_for_cache(self, chat: ChatRequest) -> tuple[np.ndarray, bool]:
        return self.embedder.encode_with_truncation(query_text(chat))

    def release_inference(self, task: asyncio.Task):
        self.in_flight_inference.discard(task)
        self.embedding_slots.release()
        # A timed-out or disconnected caller might no longer await the worker.
        if not task.cancelled() and task.exception() is not None:
            exc = task.exception()
            logger.error("Local inference failed; using frontier", exc_info=exc)

    async def local_inference(self, work, trace: Trace):
        remaining_ms = self.settings.router_timeout_ms - trace.router_ms
        if remaining_ms <= 0:
            trace.router_outcome = "deadline"
            return None
        if self.embedding_slots.locked():
            trace.router_outcome = "busy"
            return None
        await self.embedding_slots.acquire()
        start = perf_counter()
        task = asyncio.create_task(asyncio.to_thread(work))
        self.in_flight_inference.add(task)
        task.add_done_callback(self.release_inference)
        try:
            result = await asyncio.wait_for(asyncio.shield(task), timeout=remaining_ms / 1000)
            trace.router_outcome = "ok"
            return result
        except TimeoutError:
            trace.router_outcome = "deadline"
        except Exception:
            trace.router_outcome = "error"
        finally:
            trace.router_ms += (perf_counter() - start) * 1000
        return None

    async def dispatch(self, chat: ChatRequest, request: Request, trace: Trace, *, demo: bool = False):
        policy = {**self.policy, "surface": "public-demo"} if demo else self.policy
        bandit = self.demo_bandit if demo else self.bandit
        key = cache_key(chat, ",".join(request.headers.getlist("cache-control")), policy) if self.cache else None
        if key is not None:
            exact = await self.cache.exact(key)
            if self.usable_cache_hit(chat, exact):
                trace.decision = "exact_cache"
                return self.cached_response(chat, exact, trace)

        route = ((self.router is not None or bandit is not None) and self.settings.upstream_configured(True)
                 and chat.n in (None, 1) and not chat.model_fields_set & _FRONTIER_FIELDS
                 and all(msg.role in {"user", "assistant", "system", "developer"} and isinstance(msg.content, str)
                         and not msg.model_extra for msg in chat.messages))
        semantic = not demo and key is not None and key.semantic and self.cache.semantic_ready
        semantic_vector = None
        choice = None
        if self.embedder and semantic:
            encoded = await self.local_inference(partial(self.embed_for_cache, chat), trace)
            if encoded is not None:
                vector, truncated = encoded
                if not truncated:
                    semantic_vector = vector
                    match = await self.cache.semantic(key, vector)
                    if self.usable_cache_hit(chat, match):
                        trace.decision = "semantic_cache"
                        return self.cached_response(chat, match, trace)
                if route:
                    choice = await self.local_inference(partial(self.choose_route, chat, vector, bandit), trace)
        elif route:
            choice = await self.local_inference(partial(self.score_request, chat, bandit), trace)

        trace.savings = 0.0
        trace.confidence = choice.confidence if choice else None
        trace.bandit_margin = choice.bandit_margin if choice else None
        if choice is not None and choice.action == SMALL:
            trace.decision = "small"
            try:
                attempt = await self.complete(chat, small=True)
            except httpx.HTTPError:
                attempt = None
            if isinstance(attempt, dict):
                cost = self.cost(attempt, small=True)
                reason = await asyncio.to_thread(rejection_reason, chat, attempt, self.settings.min_response_words)
                if reason is None:
                    baseline = self.cost(attempt)
                    trace.savings = baseline - cost if cost is not None and baseline is not None else None
                    if baseline and trace.savings is not None:
                        self.observe(bandit, choice, trace.savings / baseline)
                    await self.store(chat, key, attempt, None)
                    trace.choice = choice if trace.emit else None
                    return self.response(chat, attempt, trace)
                trace.savings = -cost if cost is not None else None
                trace.cascade_cost = cost
            else:
                trace.savings = None
            trace.decision = "cascade"
            self.observe(bandit, choice, CASCADE_REWARD)
        else:
            self.observe(bandit, choice, 0.0)
            trace.choice = choice if trace.emit else None

        if chat.stream:
            return await self.stream(chat, trace, key, semantic_vector)
        result = await self.complete(chat)
        if isinstance(result, Response):
            return result
        await self.store(chat, key, result, semantic_vector)
        return self.response(chat, result, trace)

    async def run_chat(self, chat: ChatRequest, request: Request, trace: Trace, *, demo: bool = False):
        try:
            return await self.dispatch(chat, request, trace, demo=demo)
        except httpx.TimeoutException:
            return error(504, "Upstream timed out")
        except httpx.HTTPError:
            return error(502, "Upstream connection failed")

    async def finish(self, chat: ChatRequest, trace: Trace, status: int, *, streamed: bool):
        payload = trace.payload
        if payload is not None:
            query, contexts = trace_inputs(chat)
            answer = message_text(payload["choices"][0]["message"].get("content"))[:TEXT_LIMIT].strip()
            if query and answer:
                cached = trace.decision in {"exact_cache", "semantic_cache"}
                model = payload.get("model")
                small = trace.decision == "small" or (cached and model == self.settings.small_model)
                model = model or self.settings.upstream(small)[1]
                cost = 0.0 if cached else self.cost(payload, small=small)
                if trace.decision == "cascade":
                    cost = cost + trace.cascade_cost if cost is not None and trace.cascade_cost is not None else None
                choice = trace.choice
                has_features = choice is not None and choice.context is not None
                structure = structural_features(chat) if has_features and query == query_text(chat) else None
                trace_id = self.feedback.issue(arm=choice.action if has_features else FRONTIER,
                                               query=query, grounded=bool(contexts), structure=structure)
                submitted = self.emitter.submit({
                    "trace_id": trace_id, "query": query, "response": answer, "retrieved_contexts": contexts,
                    "model": model[:256], "prompt_version": "gatekeeper-v1", "latency_ms": trace.latency(),
                    "cost_usd": cost if cost is not None else 0.0,
                    "metadata": {"model_tier": "small" if small else "frontier", "model_name": model[:256],
                                 "cost_known": cost is not None, "decision": trace.decision},
                })
                if submitted and has_features:
                    self.feedback.remember(trace_id, choice.action, choice.context, bool(contexts))
        if not streamed:
            await trace.record(self.telemetry, "ok" if status < 400 else "error")

    def feedback_context(self, query: str, structure: np.ndarray):
        return self.bandit.context_from_structure(structure, self.embedder.encode(query))

    async def apply_feedback(self, item: Feedback):
        if self.bandit is None:
            return error(503, "Bandit routing is unavailable")
        if item.trace_id in self.feedback.applied:
            return {"status": "duplicate"}
        recent = self.feedback.recall(item.trace_id)
        if recent is not None:
            arm, context, grounded = recent
        else:
            fallback = self.feedback.reconstruct(item.trace_id, item.query) if item.query else None
            if fallback is None:
                return error(404, "No routed features for this trace")
            arm, grounded, structure = fallback
            context = await self.local_inference(partial(self.feedback_context, item.query, structure), Trace())
            if context is None:
                return error(503, "Feedback inference is busy or unavailable")
            if item.trace_id in self.feedback.applied:
                return {"status": "duplicate"}
        if not grounded and item.reason == "hallucination_or_tool_error":
            return {"status": "ignored_no_context"}
        self.bandit.update(arm, context, item.reward)
        self.feedback.mark_applied(item.trace_id)
        return {"status": "applied"}


async def checkpoint_bandit(bandit: BanditRouter, stop: asyncio.Event):
    while True:
        try:
            await asyncio.wait_for(stop.wait(), timeout=10)
        except TimeoutError:
            pass
        stopping = stop.is_set()
        try:
            await asyncio.to_thread(bandit.save)
        except OSError:
            logger.exception("Unable to checkpoint LinUCB state")
        if stopping:
            return


def create_app(settings: Settings | None = None, *, transport: httpx.AsyncBaseTransport | None = None,
               cache_override: RedisCache | None = None, embedder_override: Embedder | None = None,
               router_override: Router | None = None):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        config = settings or Settings()
        async with AsyncExitStack() as resources:
            client = await resources.enter_async_context(httpx.AsyncClient(
                transport=transport, timeout=config.upstream_timeout_s,
                limits=httpx.Limits(max_connections=config.upstream_connections)))
            cache = cache_override
            embedder = embedder_override
            router = router_override if config.router_mode != "bandit" else None
            if router is None and config.router_mode != "bandit":
                try:
                    router = await asyncio.to_thread(partial(Router.load, config.artifact_dir, config.small_model,
                                                             config.frontier_model))
                except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as exc:
                    logger.warning("Router artifact rejected; using frontier: %s", exc)
            bandit = None
            if config.router_mode == "bandit" or (config.router_mode == "hybrid" and router is not None):
                scope = fingerprint([config.model_policy(), config.router_mode, router.policy_id if router else None,
                                     config.small_prices.model_dump(), config.frontier_prices.model_dump()])
                try:
                    bandit = await asyncio.to_thread(BanditRouter.load, config.bandit_pca_path,
                                                     config.bandit_state_path, scope, config.bandit_alpha)
                except (OSError, EOFError, ValueError, KeyError, TypeError, BadZipFile, np.linalg.LinAlgError) as exc:
                    logger.warning("Bandit state or projection rejected: %s", exc)
            if cache is None and config.upstash_redis_rest_url and config.upstash_redis_rest_token:
                cache = UpstashExactCache(client, config.upstash_redis_rest_url,
                                          config.upstash_redis_rest_token.get_secret_value(),
                                          config.cache_namespace, config.cache_ttl_s, config.redis_timeout_s)
            if cache is None and config.redis_url:
                redis = await resources.enter_async_context(connect_redis(config.redis_url, config.redis_timeout_s))
                try:
                    threshold = calibrated_threshold(config.semantic_calibration, config.semantic_threshold)
                except (ValueError, KeyError, OSError, TypeError):
                    threshold = None
                    logger.exception("Semantic calibration rejected; using exact cache")
                cache = RedisCache(redis, config.cache_namespace, config.cache_ttl_s, threshold)
            if isinstance(cache, RedisCache) and not cache.semantic_ready:
                await cache.start()
            if embedder is None and (router or bandit or (cache and cache.semantic_ready)):
                try:
                    embedder = await asyncio.to_thread(Gateway.warm_embedder, config)
                except Exception:
                    logger.exception("Embedding startup failed; using exact cache and frontier")
            gateway = Gateway(config, client, cache, embedder, router, bandit)
            app.state.gateway = gateway
            app.state.demo_limiter = DemoLimiter()
            stop = asyncio.Event()
            checkpoint = asyncio.create_task(checkpoint_bandit(gateway.bandit, stop)) if gateway.bandit else None
            emitter_worker = asyncio.create_task(gateway.emitter.run()) if gateway.emitter else None
            try:
                yield
            finally:
                if emitter_worker:
                    await gateway.emitter.close(emitter_worker)
                if gateway.in_flight_inference:
                    await asyncio.gather(*gateway.in_flight_inference, return_exceptions=True)
                if checkpoint:
                    stop.set()
                    await checkpoint

    app = FastAPI(title="Gatekeeper", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def demo_home():
        return demo_page()

    @app.post("/demo/chat")
    async def demo_chat(request: Request):
        gateway: Gateway = request.app.state.gateway
        ip = demo_client_ip(request, trust_render_edge=gateway.settings.demo_trust_render_edge)
        retry_after = request.app.state.demo_limiter.check(ip)
        if retry_after is not None:
            response = error(429, "Demo limit reached. Try again later.")
            response.headers["Retry-After"] = str(retry_after)
            return response
        if request.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            return error(415, "Use application/json for demo requests")
        body = await bounded_body(request, DEMO_BODY_BYTES)
        if body is None:
            return error(413, "Demo request body too large")
        try:
            demo = DemoPrompt.model_validate(strict_json(body))
        except (ValueError, RecursionError):
            return error(400, "Enter a prompt between 1 and 800 characters")
        chat = ChatRequest.model_validate({"model": "gatekeeper-demo", "temperature": 0,
                                           "max_completion_tokens": DEMO_REPLY_TOKENS,
                                           "messages": [{"role": "user", "content": demo.prompt}]})
        trace = Trace()
        result = await gateway.run_chat(chat, request, trace, demo=True)
        if result.status_code == 200:
            payload = strict_json(result.body)
            response = JSONResponse({"answer": message_text(payload["choices"][0]["message"].get("content")),
                                     "decision": trace.decision, "confidence": trace.confidence,
                                     "bandit_margin": trace.bandit_margin,
                                     "router_latency_ms": round(trace.router_ms, 3),
                                     "estimated_savings_usd": trace.savings})
        else:
            status = result.status_code if result.status_code in {429, 503, 504} else 502
            response = error(status, "The demo provider is temporarily unavailable. Try again later.")
        response.headers["Cache-Control"] = "no-store"
        response.background = BackgroundTask(trace.record, gateway.telemetry,
                                             "ok" if response.status_code == 200 else "error")
        return response

    @app.get("/health")
    async def health(request: Request):
        gateway = request.app.state.gateway
        return {"status": "ok", "router_active": gateway.router is not None or gateway.bandit is not None,
                "router_mode": gateway.settings.router_mode, "bandit_active": gateway.bandit is not None,
                "upstreams_configured": all(gateway.settings.upstream_configured(small) for small in (True, False)),
                "exact_cache_configured": gateway.cache is not None,
                "semantic_cache_active": bool(gateway.cache and gateway.cache.semantic_ready and gateway.embedder)}

    @app.get("/metrics", include_in_schema=False)
    async def metrics(request: Request):
        return Response(request.app.state.gateway.telemetry.render(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/v1/chat/completions")
    async def completions(request: Request):
        gateway: Gateway = request.app.state.gateway
        key = gateway.settings.api_key
        if not key or not compare_digest(request.headers.get("Authorization", "").encode(),
                                         f"Bearer {key.get_secret_value()}".encode()):
            return error(401, "Invalid Gatekeeper API key")
        body = await bounded_body(request, gateway.settings.max_body_bytes)
        if body is None:
            return error(413, "Request body exceeds Gatekeeper limit")
        try:
            chat = ChatRequest.model_validate(strict_json(body))
        except (ValueError, RecursionError):
            return error(400, "Invalid chat completion request")
        trace = Trace(emit=gateway.emitter is not None)
        result = await gateway.run_chat(chat, request, trace)
        streamed = isinstance(result, StreamingResponse)
        if not streamed:
            result.headers.update(trace.headers())
        if trace.emit or not streamed:
            result.background = BackgroundTask(gateway.finish, chat, trace, result.status_code, streamed=streamed)
        return result

    @app.post("/v1/bandit/feedback")
    async def bandit_feedback(request: Request):
        gateway: Gateway = request.app.state.gateway
        key = gateway.settings.api_key
        candidate = request.headers.get("Authorization")
        if candidate is None:
            candidate = f"Bearer {request.headers.get('X-API-Key', '')}"
        if not key or not compare_digest(candidate.encode(), f"Bearer {key.get_secret_value()}".encode()):
            return error(401, "Invalid Gatekeeper API key")
        body = await bounded_body(request, 64 * 1024)
        if body is None:
            return error(413, "Feedback body exceeds Gatekeeper limit")
        try:
            item = Feedback.model_validate(strict_json(body))
        except (ValueError, RecursionError):
            return error(400, "Invalid bandit feedback")
        return await gateway.apply_feedback(item)

    return app


app = create_app()
