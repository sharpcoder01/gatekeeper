# Gatekeeper benchmark

Dataset `lmarena-ai/arena-human-preference-55k@18c298340948c0e7f7727399fd459cca6ce0ca6f`
Models `gpt-3.5-turbo-0613` → `gpt-4-1106-preview`
Recorded human preferences
Local inference budget 12 ms

| Metric | Held-out first pass | Entire workload |
|---|---:|---:|
| requests | 124 | 248 |
| routing_accuracy | 0.6154 | 0.6196 |
| quality_retention_pct | 95.16 | 95.16 |
| quality_retention_lower_95_pct | 90.92 | — |
| baseline_cost_usd | 1.642 | 3.285 |
| routed_cost_usd | 1.549 | 1.566 |
| cost_savings_pct | 5.717 | 52.32 |
| cache_hit_rate | 0 | 0.496 |
| cascade_rate | 0 | 0 |
| router_deadline_rate | 0.2581 | 0.129 |
| router_busy_rate | 0.008065 | 0.004032 |
| router_scored_rate | 0.7339 | 0.371 |
| p50_router_overhead_ms | 8.649 | 8.717 |
| p95_router_overhead_ms | 13.1 | 13.09 |
| p50_proxy_latency_ms | 11.84 | 6.614 |
| p95_proxy_latency_ms | 18.68 | 17.3 |

Quality retention counts frontier responses and small-model wins or ties against the frontier. The independent Wilson bound uses one row per held-out prompt. Routing accuracy uses scored requests only. Replay latency excludes live provider latency. Where recorded usage is unavailable, costs use configured prices and an estimate of one token per four UTF-8 bytes.
