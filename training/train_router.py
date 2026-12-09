"""Train a five-fold calibrated router with separate validation and test splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import ceil, sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
from lightgbm import LGBMClassifier
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold

from gatekeeper.config import Settings
from gatekeeper.features import FEATURE_COUNT, FEATURE_VERSION, OnnxEmbedder, feature_vector, query_text
from gatekeeper.router_model import model_versions, positive_probability
from training.prepare_data import Pair, deduplicate_pairs, load_pairs
from training.replay_cost import cost, small_cascades


def wilson_lower(success: int, total: int, z: float = 1.6448536269514722) -> float:
    if not total:
        return 0.0
    p = success / total
    return (p + z*z / (2*total) - z * sqrt((p*(1-p) + z*z / (4*total))/total)) / (1 + z*z/total)


def split_pairs(pairs: list[Pair], seed: int, validation_size: float = .2, test_size: float = .2):
    ordered = sorted(deduplicate_pairs(pairs), key=Pair.group)
    groups = [pair.group() for pair in ordered]
    val_count, test_count = ceil(len(ordered) * validation_size), ceil(len(ordered) * test_size)
    training, held = next(GroupShuffleSplit(n_splits=1, test_size=val_count + test_count, random_state=seed)
                          .split(ordered, groups=groups))
    holdout = [ordered[i] for i in held]
    validation, test = next(GroupShuffleSplit(n_splits=1, test_size=test_count, random_state=seed + 1)
                            .split(holdout, groups=[groups[i] for i in held]))
    return [ordered[i] for i in training], [holdout[i] for i in validation], [holdout[i] for i in test]


def fit(matrix: np.ndarray, labels: np.ndarray, seed: int, method: str):
    if min(np.bincount(labels, minlength=2)) < 5:
        raise ValueError("Five-fold stratified calibration requires at least five examples per class")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    classifier = LGBMClassifier(n_estimators=120, learning_rate=.05, num_leaves=15, min_child_samples=12,
                                random_state=seed, n_jobs=1, verbosity=-1, deterministic=True, force_col_wise=True)
    model = CalibratedClassifierCV(classifier, cv=cv, method=method, ensemble=False, n_jobs=1)
    return model.fit(matrix, labels)


def summarize(labels: np.ndarray, probabilities: np.ndarray, tau: float, *,
              cascades: np.ndarray | None = None, savings: np.ndarray | None = None,
              frontier_cost: float | None = None) -> dict:
    choices = probabilities >= tau
    cascaded = choices & cascades if cascades is not None else np.zeros(len(labels), dtype=bool)
    safe = int(len(labels) - np.count_nonzero(choices & (labels == 0) & ~cascaded))
    return {"requests": len(labels), "small_requests": int(choices.sum()),
            "small_route_rate": float(choices.mean()), "cascade_requests": int(cascaded.sum()),
            "quality_retention": safe / len(labels), "quality_lower_bound": wilson_lower(safe, len(labels)),
            "routing_accuracy": float(np.mean(choices == labels)),
            "brier_score": float(brier_score_loss(labels, probabilities)),
            "cost_savings_pct": 100 * float(savings[choices].sum()) / frontier_cost if frontier_cost else None}


def threshold_for(labels: np.ndarray, scores: np.ndarray, target: float = .90, floor: float = 0, *,
                  cascades: np.ndarray | None = None, savings: np.ndarray | None = None) -> float:
    order = np.argsort(scores, kind="stable")
    scores, labels = scores[order], labels[order]
    fails = labels == 0
    if cascades is not None:
        fails &= ~cascades[order]
    remaining_losses = np.r_[np.cumsum(fails[::-1])[::-1], 0]
    deltas = savings[order] if savings is not None else np.ones(len(labels))
    remaining_savings = np.r_[np.cumsum(deltas[::-1])[::-1], 0.0]
    # A threshold just above an observed score drops that entire tied group.
    candidates = np.r_[floor, np.nextafter(np.unique(scores[scores >= floor]), np.inf)]
    cuts = np.searchsorted(scores, candidates)
    valid = [(remaining_savings[cut], float(tau)) for tau, cut in zip(candidates, cuts, strict=True)
             if wilson_lower(len(labels) - int(remaining_losses[cut]), len(labels)) >= target]
    if not valid:
        raise ValueError("No threshold meets the confidence-adjusted validation quality target")
    return max(valid, key=lambda result: (result[0], -result[1]))[1]


def matrix_for(pairs: list[Pair], embedder: OnnxEmbedder, workers: int = 1) -> np.ndarray:
    texts = [query_text(pair.request) for pair in pairs]
    if workers == 1:
        vectors = embedder.encode_many(texts)
        return np.stack([feature_vector(pair.request, vector) for pair, vector in zip(pairs, vectors, strict=True)])
    with ThreadPoolExecutor(max_workers=workers) as executor:
        vectors = executor.map(embedder.encode, texts)
        return np.stack([feature_vector(pair.request, vector) for pair, vector in zip(pairs, vectors, strict=True)])


def economics(pairs: list[Pair], settings: Settings):
    cascades = np.array([small_cascades(pair, settings) for pair in pairs], dtype=bool)
    quotes = [(cost(pair, settings, True), cost(pair, settings, False)) for pair in pairs]
    if any(small is None or frontier is None for small, frontier in quotes):
        raise ValueError("Cost optimization requires recorded costs or both configured model prices")
    small, frontier = np.array(quotes).T
    baseline = float(frontier.sum())
    if baseline <= 0:
        raise ValueError("Cost optimization requires a positive frontier baseline")
    return cascades, np.where(cascades, -small, frontier - small), baseline


def dataset_digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", required=True, type=Path)
    cli.add_argument("--artifacts", type=Path, default=Path("training/artifacts"))
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--calibration", choices=("sigmoid", "isotonic"), default="sigmoid")
    cli.add_argument("--validation-size", type=float, default=.2)
    cli.add_argument("--test-size", type=float, default=.2)
    cli.add_argument("--min-train-prompts", type=int, default=1)
    cli.add_argument("--min-test-prompts", type=int, default=1)
    cli.add_argument("--feature-workers", type=int, default=1)
    args = cli.parse_args()
    if (min(args.validation_size, args.test_size) <= 0 or args.validation_size + args.test_size >= 1
            or min(args.min_train_prompts, args.min_test_prompts, args.feature_workers) < 1):
        cli.error("Split fractions must be positive and sum to less than 1, and counts must be positive")
    pairs = load_pairs(args.data)
    train, validation, test = split_pairs(pairs, args.seed, args.validation_size, args.test_size)
    if len(train) < args.min_train_prompts or len(test) < args.min_test_prompts:
        cli.error(f"Split has {len(train)} training prompts and {len(test)} held-out prompts")
    print(f"Prompt groups: {len(train)} train, {len(validation)} validation, {len(test)} test.", flush=True)
    settings = Settings()
    val_cascades, val_savings, val_baseline = economics(validation, settings)
    test_cascades, test_savings, test_baseline = economics(test, settings)
    embedder = OnnxEmbedder(settings.embedding_cache_dir, settings.embedding_threads, settings.embedding_model_path)
    embedder.warmup()
    train_y, val_y, test_y = (np.array([pair.label for pair in part]) for part in (train, validation, test))
    print("Embedding training prompts and fitting the calibrated router.", flush=True)
    model = fit(matrix_for(train, embedder, args.feature_workers), train_y, args.seed, args.calibration)
    print("Selecting the threshold on validation, then scoring the held-out test.", flush=True)
    val_scores = positive_probability(model, matrix_for(validation, embedder, args.feature_workers))
    tau = threshold_for(val_y, val_scores, cascades=val_cascades, savings=val_savings)
    test_scores = positive_probability(model, matrix_for(test, embedder, args.feature_workers))
    evidence = {"tau": tau, "source": sorted({p.source for p in pairs}), "synthetic": pairs[0].synthetic,
                "small_model": pairs[0].small_model, "frontier_model": pairs[0].frontier_model,
                "feature_version": FEATURE_VERSION, "feature_count": FEATURE_COUNT, "versions": model_versions(),
                "dataset_sha256": dataset_digest(args.data), "seed": args.seed, "calibration": args.calibration,
                "split": "exact-normalized-dedup-group-shuffle-v1", "train_requests": len(train),
                "min_response_words": settings.min_response_words,
                "validation": summarize(val_y, val_scores, tau, cascades=val_cascades, savings=val_savings,
                                        frontier_cost=val_baseline),
                "test": summarize(test_y, test_scores, tau, cascades=test_cascades, savings=test_savings,
                                  frontier_cost=test_baseline), "test_ids": [p.id for p in test]}
    args.artifacts.mkdir(parents=True, exist_ok=True)
    if evidence["test"]["quality_retention"] < .90:
        report = args.artifacts / "rejected_training.json"
        report.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        cli.exit(1, f"Independent held-out quality gate failed. See {report}.\n")
    with TemporaryDirectory(dir=args.artifacts) as temp:
        staging = Path(temp)
        model_path = staging / "model.joblib"
        joblib.dump(model, model_path, compress=3)
        evidence["model_sha256"] = dataset_digest(model_path)
        manifest = staging / "threshold_config.json"
        manifest.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        model_path.replace(args.artifacts / model_path.name)
        manifest.replace(args.artifacts / manifest.name)
    print(json.dumps({key: evidence[key] for key in ("tau", "synthetic", "validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
