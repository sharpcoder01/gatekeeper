"""Report the held-out router/cascade trade-off without changing the deployed threshold."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from evals.run_benchmark import load_holdout, metrics
from gatekeeper.config import Settings
from gatekeeper.features import OnnxEmbedder, query_text
from gatekeeper.router_model import Router
from training.replay_cost import cost, small_cascades


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--artifacts", type=Path, default=Settings().artifact_dir)
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--json", type=Path)
    args = cli.parse_args()
    if args.steps < 2:
        cli.error("Use at least two threshold intervals")
    manifest, pairs = load_holdout(args.data, args.artifacts)
    guard = {"min_response_words": manifest["min_response_words"]} if "min_response_words" in manifest else {}
    settings = Settings(**guard)
    router = Router.load(args.artifacts, manifest["small_model"], manifest["frontier_model"],
                         allow_synthetic=manifest["synthetic"])
    embedder = OnnxEmbedder(settings.embedding_cache_dir, settings.embedding_threads, settings.embedding_model_path)
    embedder.warmup()
    options = []
    for pair in pairs:
        start = perf_counter()
        score = router.probability(pair.request, embedder.encode(query_text(pair.request)))
        elapsed = (perf_counter() - start) * 1000
        cascades = small_cascades(pair, settings)
        options.append((pair.label, score, elapsed, cascades, cost(pair, settings, True), cost(pair, settings, False)))

    results = []
    for tau in sorted(set(np.linspace(0, 1, args.steps + 1).tolist()) | {router.tau}):
        rows = []
        for label, score, elapsed, cascades, small_cost, frontier_cost in options:
            small = score >= tau
            cascade = small and cascades
            actual = small_cost if small else frontier_cost
            if cascade:
                actual = small_cost + frontier_cost if small_cost is not None and frontier_cost is not None else None
            rows.append({"decision": "cascade" if cascade else "small" if small else "frontier",
                         "retained": not small or cascade or bool(label), "correct": small == bool(label),
                         "baseline": frontier_cost, "actual": actual, "router_ms": elapsed, "latency_ms": elapsed})
        result = metrics(rows)
        result.pop("p50_proxy_latency_ms")
        result.pop("p95_proxy_latency_ms")
        results.append({"tau": float(tau), "deployed": tau == router.tau, **result})

    for row in results:
        row["pareto"] = row["cost_savings_pct"] is not None and not any(
            other["cost_savings_pct"] is not None
            and other["cost_savings_pct"] >= row["cost_savings_pct"]
            and other["quality_retention_pct"] >= row["quality_retention_pct"]
            and (other["cost_savings_pct"] > row["cost_savings_pct"]
                 or other["quality_retention_pct"] > row["quality_retention_pct"])
            for other in results)
    print("| Threshold | Quality retained | 95% lower bound | Cost saved | Pareto | Deployed |")
    print("|---:|---:|---:|---:|:---:|:---:|")
    for row in results:
        savings = "—" if row["cost_savings_pct"] is None else f"{row['cost_savings_pct']:.2f}%"
        print(f"| {row['tau']:.6g} | {row['quality_retention_pct']:.2f}% | "
              f"{row['quality_retention_lower_95_pct']:.2f}% | {savings} | "
              f"{'yes' if row['pareto'] else ''} | {'yes' if row['deployed'] else ''} |")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
