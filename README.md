---
title: Gatekeeper
sdk: docker
app_port: 7860
colorFrom: blue
colorTo: green
---

# Gatekeeper

Gatekeeper serves `POST /v1/chat/completions` for OpenAI-compatible upstreams such as OpenAI, OpenRouter, and vLLM. Configure one small model and one frontier model. Clients call the proxy with the same JSON or SSE request shape they already use.

```mermaid
flowchart LR
    A[Chat completion request] --> B{Cache eligible?}
    B -- Yes --> C{Redis exact hit?}
    C -- Hit --> R[Respond and record telemetry]
    C -- Miss --> D[Local BGE ONNX embedding]
    B -- No --> D
    D --> E{Calibrated Redis HNSW hit?}
    E -- Hit --> R
    E -- Miss --> F{Routing policy selects small?}
    F -- Yes --> G[Small model]
    G --> H{Response passes validation?}
    F -- No or deadline --> I[Frontier model]
    H -- No --> I
    H -- Yes --> J[Write eligible cache entries]
    I --> J
    J --> R
```

## Run locally

1. Copy `.env.example` to `.env` and set the provider API keys. The active defaults are `gpt-6-luna` at **$0.10 input / $0.50 output** and `gpt-6.2-sol` at **$2.00 input / $10.00 output** per million tokens, using Standard short-context rates. Set the corresponding prices for custom providers or models. Set `GK_API_KEY` to enable authenticated access to `/v1/chat/completions`. [OpenAI token prices](https://developers.openai.com/api/docs/pricing)
2. Run `docker compose up --build -d`. The API listens at `http://127.0.0.1:8080/v1`. Health is at `/health`, metrics are at `/metrics`, and the Prometheus UI listens on `http://127.0.0.1:9090`.
3. Check `/health` for `router_mode`, `router_active`, `bandit_active`, `upstreams_configured`, and `semantic_cache_active`. The bundled LightGBM artifact is matched to the historical RouterBench model IDs. With the active GPT-6 pair, `lightgbm` serves the frontier until you supply a matching artifact. Set `GK_ROUTER_MODE=bandit` to opt into online exploration on the active pair. `upstreams_configured` checks compatibility between the configured endpoints and model IDs from configuration alone.

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Authorization: Bearer $GATEKEEPER_CLIENT_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"gatekeeper","temperature":0,"messages":[{"role":"user","content":"Explain why the seasons change."}]}'
```

For local Python development, use Python 3.11+, install with `python -m pip install -c runtime-constraints.txt -e '.[training,test,lint]'`, and run `python -m gatekeeper`. It binds to `PORT`, which defaults to `8080`. Linux deployments need `libgomp1`. The manifest records the serialization versions, model IDs, and artifact digest. Load only artifacts you built or obtained from a trusted source because `joblib` deserializes Python objects.

## Deploy to Render (Free)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/sharpcoder01/gatekeeper)

The blueprint creates a 512 MB Docker web service with the bandit router, Groq's GPT-OSS models, and Upstash HTTPS exact caching. In Render's setup form, enter a Groq API key for both `GK_SMALL_API_KEY` and `GK_FRONTIER_API_KEY`, the Upstash REST URL and read/write token, and a separate key you generate for `GK_API_KEY`.

Open the service's `onrender.com` URL for the demo or `/health` to confirm `bandit_active` is true. Free services spin down after 15 minutes of inactivity. The first request after a spin-down may take longer, and the local bandit state and demo rate limits reset. Upstash cache entries survive a restart until their TTL expires. [Render Free limits](https://render.com/docs/free) · [Upstash REST credentials](https://upstash.com/docs/redis/features/restapi) · [Groq free-plan limits](https://console.groq.com/docs/rate-limits)

The blueprint enables `GK_DEMO_TRUST_RENDER_EDGE` for per-visitor rate limits behind Render's public Cloudflare edge. Turn this setting off if you move to a service that accepts private-network traffic. [Render's client IP guidance](https://render.com/articles/host-pocketbase-on-render)

## Docker Space demo

This repository includes the Docker Space configuration for port 7860. Hugging Face currently requires a paid plan to create Docker Spaces, even on hardware with no hourly charge. Upstash and Groq offer free tiers subject to their quotas. [Hugging Face Space requirements](https://huggingface.co/docs/hub/spaces-overview) · [Upstash Redis pricing](https://upstash.com/pricing/redis) · [Groq free-plan limits](https://console.groq.com/docs/rate-limits)

Set these Space variables for the Groq demo. [Docker Space variables and secrets](https://huggingface.co/docs/hub/spaces-sdks-docker) · [Groq models and standard prices](https://console.groq.com/docs/models)

| Variable | Value |
|---|---|
| `PORT` | `7860` |
| `GK_SMALL_URL`, `GK_FRONTIER_URL` | `https://api.groq.com/openai/v1` |
| `GK_SMALL_MODEL` | `openai/gpt-oss-20b` |
| `GK_FRONTIER_MODEL` | `openai/gpt-oss-120b` |
| `GK_SMALL_PRICES__INPUT`, `GK_SMALL_PRICES__OUTPUT` | `0.17`, `0.36` USD per million tokens |
| `GK_FRONTIER_PRICES__INPUT`, `GK_FRONTIER_PRICES__OUTPUT` | `0.33`, `0.71` USD per million tokens |
| `GK_ROUTER_MODE` | `bandit` |
| `GK_EMBEDDING_THREADS` | `2` for CPU Basic |
| `UPSTASH_REDIS_REST_URL` | HTTPS endpoint from the Upstash console |
| `GK_REDIS_TIMEOUT_S` | `1.0` for remote Redis |

Add Space **Secrets** `GK_SMALL_API_KEY` and `GK_FRONTIER_API_KEY` with the Groq key and `UPSTASH_REDIS_REST_TOKEN` with the Upstash write token. Set `GK_API_KEY` separately to enable the protected `/v1/chat/completions` endpoint. The demo estimates savings at the published token prices, including when a request uses a free quota. [Upstash REST credentials](https://upstash.com/docs/redis/features/restapi)

Spaces limit outbound connections to ports 80, 443, and 8080. The Upstash HTTPS backend provides exact caching over port 443. On hosts that allow Redis TCP, use `GK_REDIS_URL=rediss://...` with certificate and hostname verification. When both are configured, the REST backend takes precedence. [Spaces networking](https://huggingface.co/docs/hub/spaces-overview#networking) · [Upstash TLS](https://upstash.com/docs/redis/features/security)

Open `/` and try **Easy**, **Hard**, or **Cached**. The demo calls the same routing and cascade code as the API and uses its own exact-cache keys and in-memory bandit feedback. With the Groq settings above, the demo shows the LinUCB score margin for the small model. LightGBM displays the classifier's probability when a matching artifact scores the prompt. The demo accepts 800 characters and caps replies at 192 tokens. The single Docker worker enforces a rolling limit of 10 demo requests per IP and 30 across all visitors per hour. These counters reset when the process restarts. Spaces uses the visitor IP appended by its proxy. Other hosts use the connection IP unless you set `FORWARDED_ALLOW_IPS` to trusted proxy addresses. [Spaces proxy behavior](https://github.com/gradio-app/gradio/commit/0326cb3fcf752e03402d2fd3ba1a82c01f6e1158)

## Request behavior

- Exact caching requires explicit `temperature <= 0.2` and a supported text request. The request signature preserves message text and order, and includes the system/developer prompt hash, response format, generation parameters, and model policy. Tools, function calls, `Cache-Control: no-cache` and `no-store`, omitted temperatures, multimodal requests, and tenant-sensitive extensions bypass caching. Use separate cache namespaces and service credentials for separate tenants.
- Redis HNSW lookups filter by both system/developer prompt hash and generation scope. This tier covers short, single-turn ASCII text whose embedding fits the 128-token window and admits only validated frontier responses. It requires an independent semantic calibration artifact for that window with a cosine floor of 0.94. Redis failures allow requests to continue upstream.
- The router uses one 384-dimensional INT8 BGE embedding per eligible request with a 128-token input limit and four ONNX intra-op threads. Semantic lookup and classification share the vector, and exact-cache hits skip embedding. The default `GK_ROUTER_TIMEOUT_MS=120` falls through to the frontier when local inference times out or all slots are busy. The worker retains its slot until inference ends. Existing `GK_ROUTER_BUDGET_MS` overrides still apply when the new variable is unset. [Pinned ONNX model](https://huggingface.co/Xenova/bge-small-en-v1.5/tree/ea104dacec62c0de699686887e3f920caeb4f3e3/onnx) · [ONNX Runtime threading](https://onnxruntime.ai/docs/performance/tune-performance/threading.html)
- Frontier SSE passes through live. The proxy validates a buffered small-model response before emitting SSE so a failed attempt can cascade without exposing partial output. Cache hits replay OpenAI-style SSE chunks and include usage when requested and available. Requests with tools, audio, or multiple choices go directly to the frontier.
- Diagnostic headers report decision, confidence, latency to response commitment, and estimated USD savings. Streaming completion duration is recorded in metrics and the optional JSONL audit. `X-Gatekeeper-Router-Ms` and `X-Gatekeeper-Router-Outcome` expose local inference time and deadline or saturation. Cost headers use the available token counts and configured prices. Cascade savings include the additional small attempt when its usage is known. JSONL stores routing metadata without request or response text. Use one audit file per process.

## Train and evaluate

The scaled run uses RouterBench's pinned zero-shot release for `gpt-3.5-turbo-1106` and `gpt-4-1106-preview`. Each pair has recorded responses, benchmark scores, and estimated model costs. A small-model score at least as high as the frontier score counts as a win or tie. Preparation removes duplicate prompts by exact hash and by Unicode NFKC, case-folded, whitespace-normalized hash. `GroupShuffleSplit` keeps normalized prompt groups disjoint across training, validation, and test. [RouterBench zero-shot release](https://huggingface.co/datasets/withmartian/routerbench/blob/a5cc682e4a49d53186b0e3a89ba1d2b629d4f250/routerbench_0shot.pkl)

The classifier uses five-fold stratified calibration on training data. Threshold selection maximizes estimated dollar savings on validation and requires a one-sided 95% Wilson lower bound of at least 90% retention. A failed small-model reply incurs both upstream charges and receives the frontier response. Publication requires at least 90% observed retention on the independent test split. The bundled historical RouterBench artifact uses the 128-token embedding limit and is stored in `training/artifacts/routerbench-128`. Replay selects the model pair and recorded costs from this historical evidence.

```bash
python -m training.prepare_data --routerbench --limit 13000 \
  --output .cache/routerbench-pairs.jsonl
GK_EMBEDDING_THREADS=1 python -m training.train_router --data .cache/routerbench-pairs.jsonl \
  --artifacts training/artifacts/routerbench-128 --validation-size 0.1 --test-size 0.1 \
  --min-train-prompts 10000 --min-test-prompts 1000 --feature-workers 8
python -m evals.pareto_report --data .cache/routerbench-pairs.jsonl \
  --steps 30 --json .cache/routerbench-128-pareto.json
python -m evals.run_benchmark --data .cache/routerbench-pairs.jsonl \
  --redis-url redis://127.0.0.1:6379/0 --min-cost-savings-pct 50 \
  --json evals/results/routerbench-default-128.json --markdown evals/results/routerbench-default-128.md
```

`--routerbench-pickle` accepts a local copy of the same checksum-verified snapshot. `--arena` and `--arena-csv` load the historical human-vote dataset. For a deployment-specific corpus, pass `--input` with JSONL containing `id`, `source`, `request`, `small_model`, `frontier_model`, `small_response`, `frontier_response`, and integer `label`. Set `label` to 1 when independent evaluation judges the small model at least as good as the frontier. Include `small_cost_usd` and `frontier_cost_usd` or configure both price schedules before training. For token-based costs, supply `[prompt_tokens, completion_tokens]` arrays under `small_tokens` and `frontier_tokens` when available. `--synthetic 240` generates a deterministic offline fixture corpus. Fixture-trained artifacts load in the evaluator only. Set `GK_EMBEDDING_MODEL_PATH` to a directory containing `tokenizer.json` and `onnx/model_quantized.onnx` for offline inference with the pinned model files.

The benchmark replays recorded provider responses through the proxy, uses Redis when a URL is supplied, and reports the independent first pass and the full repeated workload separately. It measures proxy overhead with mock providers. The Pareto table sweeps held-out scores retrospectively with the cascade validator and without cache or deadlines. Threshold selection remains on validation data. The [historical Arena report](evals/results/arena.md) uses assumed price schedules and estimated token counts.

### RouterBench results

The source contained 36,497 paired outcomes for the configured model IDs. Exact and normalized deduplication left 36,481 unique prompts. The seeded sample contained 10,400 training prompts, 1,300 validation prompts, and 1,300 test prompts, with zero shared exact or normalized prompt hashes across splits.

The shipped 128-token artifact selected `τ = 0.6963029096492663` on validation. The default 120 ms proxy replay on 1,300 held-out prompts scored every request, with zero deadlines or busy skips and 733 cascades. Quality retention and savings both passed the replay gates. The benchmark used recorded upstream responses and model costs. [Current default-budget replay](evals/results/routerbench-default-128.md)

| Default proxy profile | Quality retention | 95% lower bound | Estimated cost savings | Requests scored | Router p95 |
|---|---:|---:|---:|---:|---:|
| 128 tokens, four threads, 120 ms timeout | 93.62% | 92.41% | 54.36% | 1,300/1,300 | 39.73 ms |

#### Historical 512-token results

The 512-token reference configuration selected `τ = 0.6424329069852764`, with 55.74% estimated savings and 94.31% retention on validation. The historical table measures that threshold on the independent 1,300-prompt test. All rows use the recorded RouterBench costs and count both model calls on a cascade.

| Held-out profile | Quality retention | 95% lower bound | Estimated cost savings | Small attempts | Cascades | Router p95 |
|---|---:|---:|---:|---:|---:|---:|
| Cascade-aware Pareto replay | 93.69% | 92.49% | 53.44% | 1,123 | 831 | 92.42 ms |
| Proxy replay, previous 12 ms budget | 100.00% | 99.79% | 0.12% | 1 | 0 | 14.67 ms |
| Proxy replay, 1,000 ms test budget | 93.69% | 92.49% | 53.44% | 1,123 | 831 | 97.17 ms |

With the previous 12 ms budget, local inference hit its deadline on 79.08% of requests and had all workers occupied on 20.85%. The relaxed test budget let every request receive a score and exercised all 831 cascades through the proxy. The three cold profiles had zero cache hits. [Pareto report](evals/results/routerbench-pareto.md) · [12 ms replay](evals/results/routerbench.md) · [Relaxed-budget replay](evals/results/routerbench-relaxed-budget.md)

### Historical Arena comparison

The shipped Arena classifier attempted the small model on `13/124` unseen prompts (`0.10483870967741935`). At its deployed threshold, the cascade-aware Pareto replay estimated `5.933445363825118%` savings. The older deadline-limited proxy replay estimated 5.72% on the first pass and 52.32% across the first pass plus one identical repeat. [Router comparison](evals/results/router-comparison.md) · [Arena proxy replay](evals/results/arena.md)

### Calibrate semantic reuse

Collect separately labeled validation and test nearest-neighbor results using the pinned embedder and production scope filters. Each JSONL row needs `split` (`validation` or `test`), a unique independent query `group`, the top result's `similarity`, and a Boolean `accepted` judgment of whether the cached reply satisfies the new request. The command selects on validation and verifies support from at least 75 matches above threshold and a one-sided lower precision bound of at least 95% on the test split. Set `GK_SEMANTIC_CALIBRATION` to the resulting file. The reference deployment keeps this tier disabled until calibration is available.

```bash
python -m training.calibrate_cache --data semantic-matches.jsonl \
  --output training/artifacts/semantic_calibration.json
```

To score semantic hits during proxy replay, use `--semantic-calibration` and `--semantic-judgments` with an independent JSON mapping from target pair ID to source pair ID to a Boolean judgment. The replay fails if a served match lacks a judgment.

### Test

```bash
pytest -q
GK_TEST_ONNX=1 GK_TEST_REDIS_URL=redis://127.0.0.1:6379/0 pytest -q
```

The second command exercises a warm quantized ONNX session and live Redis Stack. For host-based cache tests and replay, start a test Redis instance with `docker run --rm -p 127.0.0.1:6379:6379 redis/redis-stack-server:7.4.0-v8`.

## Contextual bandit

Set `GK_ROUTER_MODE` (or `ROUTER_MODE`) to choose a policy.

| Mode | Routing behavior |
|---|---|
| `lightgbm` | Uses the matching classifier and its calibrated threshold. This is the default. |
| `bandit` | LinUCB selects either the frontier (`0`) or the small model (`1`). |
| `hybrid` | LinUCB selects between eligible actions. The matching LightGBM threshold must allow the small model first. |

LinUCB uses 32 PCA components from the shared query embedding, seven structural features, and an intercept. The bundled PCA was fitted on 1,024 prompts from the RouterBench training split. On a validated small response, the reward is estimated savings divided by the same-usage frontier cost. A cascade earns `-1.5`, and a direct frontier decision earns `0.0`. Cache hits and bypassed routing produce no feedback. Missing price or usage data skips the reward update for a clean small response. The reward measures cost and the cascade validator’s outcome. Live quality for the GPT-6 pair requires its own evaluation.

The update uses Sherman–Morrison to maintain each arm’s inverse covariance in memory. The proxy saves atomically every 10 seconds when state has changed and flushes at shutdown. The local default is `training/artifacts/bandit_state.npz`. The Docker image writes to `/var/lib/gatekeeper/bandit_state.npz`, which Compose mounts on a persistent volume. Use one state path per worker and routing policy. Configure `GK_BANDIT_STATE_PATH` and `GK_BANDIT_ALPHA` to change the path and exploration coefficient. The bundled projection can be regenerated with `python -m training.fit_bandit_pca --data .cache/routerbench-pairs.jsonl --artifacts training/artifacts/routerbench-128`.

## Closed-Loop TraceGuard Integration

In Gatekeeper, set `GK_TRACEGUARD_URL` to TraceGuard's HTTPS `/v1/traces` endpoint and set `GK_TRACEGUARD_API_KEY` to its `TG_API_KEY`. Set `GK_ROUTER_MODE=bandit` (or use a working hybrid router). In TraceGuard, set `TG_GATEKEEPER_FEEDBACK_URL` to Gatekeeper's HTTPS `/v1/bandit/feedback` endpoint, and set `TG_GATEKEEPER_API_KEY` to Gatekeeper's `GK_API_KEY`. On Render, add these values in each service's Environment settings. [TraceGuard repository](https://github.com/sharpcoder01/traceguard)

Completed text replies from the authenticated API queue a trace after the response is sent, including completed SSE responses. Traces include the query, first answer, model and tier, latency, cost, and grounding context. Supply grounding as `metadata.retrieved_contexts` (a list of strings). Gatekeeper also accepts top-level `retrieved_contexts` or uses system messages when explicit context is absent. TraceGuard receives this text, so configure it only for traffic you intend to share. Unknown costs are flagged in the trace metadata. The worker caps text lengths and buffers up to 32 traces. If TraceGuard is slow or unavailable, delivery is best effort.

TraceGuard sends a `-1.5` reward for flagged small-model replies. The callback accepts `X-API-Key` or bearer authentication and updates the original arm using the stored features. The last 2,000 routed traces are retained in memory. During the same process lifetime, Gatekeeper can reconstruct an evicted trace from a signed trace ID and the original, untruncated query. Duplicate callbacks within the retained history are ignored. Automatic hallucination callbacks require grounding context. Feedback affects fresh routing decisions. Existing cached replies retain their configured TTL.

## CI/CD quality gate

`.github/workflows/ci.yml` runs on pushes and pull requests. It runs `ruff check .`, the full `pytest -q` suite with live Redis Stack and ONNX checks, the historical 1,300-prompt RouterBench replay, and `docker build .`. The replay must retain at least **90%** quality and stay at or below **50.0 ms** p95 routing overhead. It uses recorded responses, so it requires no live model credentials. The JSON report is uploaded as a workflow artifact.

On pushes to `main`, `.github/workflows/cd.yml` runs the same verification before publishing `ghcr.io/<owner>/<repository>:latest`. Publishing uses the workflow’s `GITHUB_TOKEN` with package write permission. [GitHub Container Registry authentication](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
