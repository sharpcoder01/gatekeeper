# Gatekeeper benchmark

Dataset `withmartian/routerbench@a5cc682e4a49d53186b0e3a89ba1d2b629d4f250`
Models `gpt-3.5-turbo-1106` → `gpt-4-1106-preview`
Recorded RouterBench scores and model costs
Local inference budget 12 ms

| Metric | Held-out first pass | Entire workload |
|---|---:|---:|
| requests | 1300 | 1300 |
| routing_accuracy | 1 | 1 |
| quality_retention_pct | 100 | 100 |
| quality_retention_lower_95_pct | 99.79 | 99.79 |
| baseline_cost_usd | 4.055 | 4.055 |
| routed_cost_usd | 4.05 | 4.05 |
| cost_savings_pct | 0.1159 | 0.1159 |
| small_route_rate | 0.0007692 | 0.0007692 |
| cache_hit_rate | 0 | 0 |
| cascade_rate | 0 | 0 |
| router_deadline_rate | 0.7908 | 0.7908 |
| router_busy_rate | 0.2085 | 0.2085 |
| router_scored_rate | 0.0007692 | 0.0007692 |
| p50_router_overhead_ms | 12.86 | 12.86 |
| p95_router_overhead_ms | 14.67 | 14.67 |
| p50_proxy_latency_ms | 18.46 | 18.46 |
| p95_proxy_latency_ms | 24.03 | 24.03 |

Quality retention counts frontier responses and small-model wins or ties against the frontier. The small-route rate includes cascades, and costs charge both calls when a cascade occurs. The independent Wilson bound uses one row per held-out prompt. Routing accuracy uses scored requests only. Replay latency excludes live provider latency. Where recorded usage is unavailable, costs use configured prices and an estimate of one token per four UTF-8 bytes.
