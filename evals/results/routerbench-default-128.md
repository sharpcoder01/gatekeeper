# Gatekeeper benchmark

Dataset `withmartian/routerbench@a5cc682e4a49d53186b0e3a89ba1d2b629d4f250`
Models `gpt-3.5-turbo-1106` → `gpt-4-1106-preview`
Recorded RouterBench scores and model costs
Local inference budget 120 ms

| Metric | Held-out first pass | Entire workload |
|---|---:|---:|
| requests | 1300 | 1300 |
| routing_accuracy | 0.6877 | 0.6877 |
| quality_retention_pct | 93.62 | 93.62 |
| quality_retention_lower_95_pct | 92.41 | 92.41 |
| baseline_cost_usd | 4.055 | 4.055 |
| routed_cost_usd | 1.851 | 1.851 |
| cost_savings_pct | 54.36 | 54.36 |
| small_route_rate | 0.7915 | 0.7915 |
| cache_hit_rate | 0 | 0 |
| cascade_rate | 0.5638 | 0.5638 |
| router_deadline_rate | 0 | 0 |
| router_busy_rate | 0 | 0 |
| router_scored_rate | 1 | 1 |
| p50_router_overhead_ms | 29.25 | 29.25 |
| p95_router_overhead_ms | 39.73 | 39.73 |
| p50_proxy_latency_ms | 33.84 | 33.84 |
| p95_proxy_latency_ms | 44.44 | 44.44 |

Quality retention counts frontier responses and small-model wins or ties against the frontier. The small-route rate includes cascades, and costs charge both calls when a cascade occurs. The independent Wilson bound uses one row per held-out prompt. Routing accuracy uses scored requests only. Replay latency excludes live provider latency. Where recorded usage is unavailable, costs use configured prices and an estimate of one token per four UTF-8 bytes.
