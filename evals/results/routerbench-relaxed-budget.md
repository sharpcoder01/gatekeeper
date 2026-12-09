# Gatekeeper benchmark

Dataset `withmartian/routerbench@a5cc682e4a49d53186b0e3a89ba1d2b629d4f250`
Models `gpt-3.5-turbo-1106` → `gpt-4-1106-preview`
Recorded RouterBench scores and model costs
Local inference budget 1000 ms

| Metric | Held-out first pass | Entire workload |
|---|---:|---:|
| requests | 1300 | 1300 |
| routing_accuracy | 0.7138 | 0.7138 |
| quality_retention_pct | 93.69 | 93.69 |
| quality_retention_lower_95_pct | 92.49 | 92.49 |
| baseline_cost_usd | 4.055 | 4.055 |
| routed_cost_usd | 1.888 | 1.888 |
| cost_savings_pct | 53.44 | 53.44 |
| small_route_rate | 0.8638 | 0.8638 |
| cache_hit_rate | 0 | 0 |
| cascade_rate | 0.6392 | 0.6392 |
| router_deadline_rate | 0 | 0 |
| router_busy_rate | 0 | 0 |
| router_scored_rate | 1 | 1 |
| p50_router_overhead_ms | 42.04 | 42.04 |
| p95_router_overhead_ms | 97.17 | 97.17 |
| p50_proxy_latency_ms | 47.05 | 47.05 |
| p95_proxy_latency_ms | 102.2 | 102.2 |

Quality retention counts frontier responses and small-model wins or ties against the frontier. The small-route rate includes cascades, and costs charge both calls when a cascade occurs. The independent Wilson bound uses one row per held-out prompt. Routing accuracy uses scored requests only. Replay latency excludes live provider latency. Where recorded usage is unavailable, costs use configured prices and an estimate of one token per four UTF-8 bytes.
