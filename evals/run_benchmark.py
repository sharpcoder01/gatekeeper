"""Replay untouched preference pairs through the ASGI proxy and report observed decisions."""

import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
from uuid import uuid4

import httpx
import numpy as np
from pydantic import SecretStr

from gatekeeper.config import Settings
from gatekeeper.proxy import create_app
from gatekeeper.router_model import Router
from training.prepare_data import Pair, load_pairs
from training.replay_cost import cost, usage
from training.train_router import dataset_digest, wilson_lower


def load_holdout(data: Path, artifacts: Path) -> tuple[dict, list[Pair]]:
    manifest = json.loads((artifacts / "threshold_config.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != dataset_digest(data):
        raise ValueError("Benchmark dataset differs from the recorded training dataset")
    pairs = {pair.id: pair for pair in load_pairs(data)}
    test = [pairs[identifier] for identifier in manifest["test_ids"]]
    if len({pair.group() for pair in test}) != len(test):
        raise ValueError("Held-out prompts contain normalized duplicates")
    return manifest, test


def metrics(rows: list[dict], *, independent: bool = True):
    counts = Counter(row["decision"] for row in rows)
    inference = Counter(row.get("router_outcome", "ok") for row in rows)
    labels = [row["retained"] for row in rows]
    savings_known = all(row["baseline"] is not None and row["actual"] is not None for row in rows)
    baseline = sum(row["baseline"] for row in rows) if savings_known else None
    actual = sum(row["actual"] for row in rows) if savings_known else None
    classifier = [row["correct"] for row in rows if row["correct"] is not None]
    routed = [row["router_ms"] for row in rows if row["router_ms"] > 0]
    return {"requests": len(rows), "routing_accuracy": float(np.mean(classifier)) if classifier else None,
            "quality_retention_pct": 100 * float(np.mean(labels)),
            "quality_retention_lower_95_pct": 100 * wilson_lower(sum(labels), len(rows)) if independent else None,
            "baseline_cost_usd": baseline, "routed_cost_usd": actual,
            "cost_savings_pct": 100 * (1 - actual / baseline) if baseline else None,
            "small_route_rate": (counts["small"] + counts["cascade"]) / len(rows),
            "cache_hit_rate": (counts["exact_cache"] + counts["semantic_cache"]) / len(rows),
            "cascade_rate": counts["cascade"] / len(rows), "decisions": dict(counts),
            "router_deadline_rate": inference["deadline"] / len(rows),
            "router_busy_rate": inference["busy"] / len(rows),
            "router_scored_rate": len(classifier) / len(rows),
            "p50_router_overhead_ms": float(np.percentile(routed, 50)) if routed else None,
            "p95_router_overhead_ms": float(np.percentile(routed, 95)) if routed else None,
            "p50_proxy_latency_ms": float(np.percentile([row["latency_ms"] for row in rows], 50)),
            "p95_proxy_latency_ms": float(np.percentile([row["latency_ms"] for row in rows], 95))}


def render(report: dict) -> str:
    if report["synthetic"]:
        evidence = "Synthetic fixtures"
    elif any(source.startswith("withmartian/routerbench@") for source in report["source"]):
        evidence = "Recorded RouterBench scores and model costs"
    else:
        evidence = "Recorded human preferences"
    lines = ["# Gatekeeper benchmark", "", f"Dataset `{', '.join(report['source'])}`",
             f"Models `{report['small_model']}` → `{report['frontier_model']}`", evidence,
             f"Local inference budget {report['router_budget_ms']:g} ms", "",
             "| Metric | Held-out first pass | Entire workload |", "|---|---:|---:|"]
    for key, cold in report["first_pass"].items():
        if key == "decisions":
            continue
        values = [cold, report["workload"][key]]
        rendered = [f"{value:.4g}" if isinstance(value, (float, int)) else "—" for value in values]
        lines.append(f"| {key} | {' | '.join(rendered)} |")
    lines += ["", "Quality retention counts frontier responses and small-model wins or ties against the frontier. "
              "The small-route rate includes cascades, and costs charge both calls when a cascade occurs. "
              "The independent Wilson bound uses one row per held-out prompt. Routing accuracy uses scored requests only. "
              "Replay latency excludes live provider latency. "
              "Where recorded usage is unavailable, costs use configured prices and an estimate of one token per four UTF-8 bytes."]
    return "\n".join(lines) + "\n"


async def benchmark(pairs, manifest, args):
    guard = {"min_response_words": manifest["min_response_words"]} if "min_response_words" in manifest else {}
    settings = Settings(artifact_dir=args.artifacts, small_model=manifest["small_model"],
                        frontier_model=manifest["frontier_model"], router_mode="lightgbm", redis_url=args.redis_url,
                        small_url="https://replay.invalid/v1", frontier_url="https://replay.invalid/v1",
                        cache_namespace=f"benchmark_{uuid4().hex}", cache_ttl_s=600,
                        semantic_calibration=args.semantic_calibration, audit_path=None,
                        api_key=SecretStr(uuid4().hex), **guard)
    router = (Router.load(settings.artifact_dir, settings.small_model, settings.frontier_model, allow_synthetic=True)
              if manifest["synthetic"] else None)
    current: Pair
    charges: list[float | None] = []

    def upstream(request: httpx.Request):
        model = json.loads(request.content)["model"]
        small = model == settings.small_model
        charges.append(cost(current, settings, small))
        prompt, completion = usage(current, small)
        text = current.small_response if small else current.frontier_response
        return httpx.Response(200, json={"id": "chatcmpl-replay", "object": "chat.completion", "created": 0,
                              "model": model, "system_fingerprint": current.id,
                              "choices": [{"index": 0, "finish_reason": "stop", "message": {
                                  "role": "assistant", "content": text}}], "usage": {"prompt_tokens": prompt,
                                  "completion_tokens": completion, "total_tokens": prompt + completion}})

    judgments = json.loads(args.semantic_judgments.read_text(encoding="utf-8")) if args.semantic_judgments else {}
    app = create_app(settings, transport=httpx.MockTransport(upstream), router_override=router)
    rows = []
    async with app.router.lifespan_context(app):
        gateway = app.state.gateway
        if gateway.router is None:
            raise RuntimeError("Benchmark requires a warmed ONNX model and an active router")
        if args.semantic_calibration and not (gateway.cache and gateway.cache.semantic_ready):
            raise RuntimeError("Semantic benchmark requires Redis Stack and an accepted calibration")
        try:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://benchmark",
                                         headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"}
                                         if settings.api_key else None) as client:
                for current in pairs * args.repeats:
                    charges.clear()
                    response = await client.post("/v1/chat/completions", json=current.request.upstream_payload(
                        current.request.model, False))
                    response.raise_for_status()
                    payload = response.json()
                    decision = response.headers["X-Gatekeeper-Decision"]
                    small = payload["model"] == settings.small_model
                    retained = bool(not small or current.label)
                    if decision == "semantic_cache":
                        source = payload["system_fingerprint"]
                        retained = judgments.get(current.id, {}).get(source)
                        if type(retained) is not bool:
                            raise ValueError(f"Missing independent semantic judgment for {current.id} from {source}")
                    if decision == "exact_cache":
                        # Exact keys include all request fields; duplicate prompts were removed before splitting.
                        assert not charges
                    raw_score = response.headers["X-Gatekeeper-Confidence"]
                    rows.append({"decision": decision, "retained": retained,
                                 "correct": (decision in {"small", "cascade"}) == bool(current.label)
                                 if raw_score != "unknown" else None,
                                 "baseline": cost(current, settings, False),
                                 "actual": sum(charges) if all(value is not None for value in charges) else None,
                                 "router_outcome": response.headers["X-Gatekeeper-Router-Outcome"],
                                 "router_ms": float(response.headers["X-Gatekeeper-Router-Ms"]),
                                 "latency_ms": float(response.headers["X-Gatekeeper-Latency-Ms"])})
        finally:
            cache = gateway.cache
            if cache and cache.semantic_ready:
                await cache.redis.execute_command("FT.DROPINDEX", cache.index, "DD")
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--artifacts", type=Path, default=Settings().artifact_dir)
    cli.add_argument("--redis-url", help="Enable cache replay on this Redis instance")
    cli.add_argument("--repeats", type=int, default=1)
    cli.add_argument("--semantic-calibration", type=Path)
    cli.add_argument("--semantic-judgments", type=Path, help="JSON mapping target ID to source ID to acceptance")
    cli.add_argument("--json", type=Path)
    cli.add_argument("--markdown", type=Path)
    cli.add_argument("--min-cost-savings-pct", type=float, help="Fail if the held-out first pass saves less")
    cli.add_argument("--max-p95-router-overhead-ms", type=float, help="Fail above this held-out routing latency")
    args = cli.parse_args()
    if args.repeats < 1 or (args.semantic_calibration and not (args.redis_url and args.semantic_judgments)):
        cli.error("Use at least one pass and provide a Redis URL and judgments for semantic replay")
    manifest, pairs = load_holdout(args.data, args.artifacts)
    rows = asyncio.run(benchmark(pairs, manifest, args))
    report = {key: manifest[key] for key in ("small_model", "frontier_model", "source", "synthetic", "tau")}
    settings = Settings()
    report.update(first_pass=metrics(rows[:len(pairs)]), workload=metrics(rows, independent=args.repeats == 1),
                  router_budget_ms=settings.router_timeout_ms, pricing_usd_per_million={
                      "small": settings.small_prices.model_dump(), "frontier": settings.frontier_prices.model_dump()})
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    text = render(report)
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(text, encoding="utf-8")
    print(text)
    if report["first_pass"]["quality_retention_pct"] < 90:
        cli.exit(1, "Independent held-out proxy quality gate failed.\n")
    savings = report["first_pass"]["cost_savings_pct"]
    if args.min_cost_savings_pct is not None and (savings is None or savings < args.min_cost_savings_pct):
        cli.exit(1, "Independent held-out proxy cost-savings gate failed.\n")
    p95 = report["first_pass"]["p95_router_overhead_ms"]
    if args.max_p95_router_overhead_ms is not None and (p95 is None or p95 > args.max_p95_router_overhead_ms):
        cli.exit(1, "Independent held-out proxy p95 routing latency gate failed.\n")


if __name__ == "__main__":
    main()
