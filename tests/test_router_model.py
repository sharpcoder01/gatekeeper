from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pytest

from gatekeeper.features import FEATURE_COUNT, FEATURE_VERSION
from gatekeeper.router_model import Router, model_versions
from training.prepare_data import deduplicate_pairs, make_request, synthetic_pairs
from training.train_router import dataset_digest, fit, split_pairs, summarize, threshold_for


def test_split_groups_and_quality_threshold():
    train, validation, test = split_pairs(list(synthetic_pairs(180, 42)), 42)
    assert len({pair.group() for pair in train + validation + test}) == 180
    scores = np.array([.1] * 60 + [.9] * 40)
    labels = np.array([0] * 60 + [1] * 40)
    tau = threshold_for(labels, scores)
    assert .1 < tau < .9
    assert summarize(labels, scores, tau)["quality_lower_bound"] >= .90


def test_group_split_deduplicates_exact_and_normalized_prompts():
    pairs = list(synthetic_pairs(20, 42))
    first = pairs[0].model_copy(update={"request": make_request([{"role": "user", "content": "Ａ test prompt"}])})
    exact = first.model_copy(update={"id": "duplicate-exact"})
    normalized = first.model_copy(update={"id": "duplicate-normalized", "request": make_request([
        {"role": "user", "content": " a   TEST\tprompt "}])})
    rows = [first, exact, normalized, *pairs[1:]]
    assert first.exact_prompt_hash() == exact.exact_prompt_hash()
    assert first.exact_prompt_hash() != normalized.exact_prompt_hash()
    assert first.group() == normalized.group()
    assert len(deduplicate_pairs(rows)) == 20
    train, validation, test = split_pairs(rows, 42)
    assert len(train) + len(validation) + len(test) == len({p.group() for p in train + validation + test}) == 20


def test_threshold_maximizes_net_savings_after_cascades():
    labels = np.r_[np.zeros(20), np.ones(80)]
    scores = np.r_[np.full(20, .2), np.full(80, .8)]
    cascades = labels == 0
    savings = np.where(cascades, -3., 1.)
    tau = threshold_for(labels, scores, cascades=cascades, savings=savings)
    assert .2 < tau <= .8
    chosen = summarize(labels, scores, tau, cascades=cascades, savings=savings, frontier_cost=100)
    assert chosen["quality_retention"] == 1
    assert chosen["cost_savings_pct"] == 80


def test_calibrated_artifact_and_latency(tmp_path: Path):
    import json

    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(200, FEATURE_COUNT)).astype(np.float32)
    labels = (matrix[:, 0] > -.4).astype(int)
    model = fit(matrix, labels, 42, "sigmoid")
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    manifest = {"small_model": "fixture-small", "frontier_model": "fixture-frontier",
                "feature_version": FEATURE_VERSION, "feature_count": FEATURE_COUNT, "versions": model_versions(),
                "synthetic": True, "test": {"quality_retention": .95}, "tau": .5,
                "model_sha256": dataset_digest(path)}
    (tmp_path / "threshold_config.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="evidence"):
        Router.load(tmp_path, "fixture-small", "fixture-frontier")
    router = Router.load(tmp_path, "fixture-small", "fixture-frontier", allow_synthetic=True)
    chat = next(synthetic_pairs(1, 42)).request
    latency = []
    for row in matrix[:30]:
        start = perf_counter()
        score = router.probability(chat, row[:384])
        latency.append((perf_counter() - start) * 1000)
        assert 0 <= score <= 1
        assert router.select_small(score) == (score >= .5)
    assert np.percentile(latency[1:], 95) < 5
