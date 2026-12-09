"""Fit the bandit's PCA projection using only the classifier training split."""

import argparse
import json
from pathlib import Path
from random import Random

import numpy as np
from sklearn.decomposition import PCA

from gatekeeper.config import Settings
from gatekeeper.features import EMBEDDING_DIM, FEATURE_VERSION, OnnxEmbedder
from training.prepare_data import load_pairs
from training.train_router import dataset_digest, matrix_for, split_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = json.loads((args.artifacts / "threshold_config.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != dataset_digest(args.data) or manifest["feature_version"] != FEATURE_VERSION:
        parser.error("Training data or embedding version differs from the classifier manifest")
    pairs = load_pairs(args.data)
    train, validation, test = split_pairs(pairs, manifest["seed"], manifest["validation"]["requests"] / len(pairs),
                                          len(manifest["test_ids"]) / len(pairs))
    if (len(train) != manifest["train_requests"] or len(validation) != manifest["validation"]["requests"]
            or [pair.id for pair in test] != manifest["test_ids"]):
        parser.error("Unable to reproduce the classifier split")
    if not 32 <= args.sample_size <= len(train) or args.workers < 1:
        parser.error("Expected a sample of at least 32 training prompts and at least one worker")
    settings = Settings()
    embedder = OnnxEmbedder(settings.embedding_cache_dir, settings.embedding_threads, settings.embedding_model_path)
    sample = Random(manifest["seed"]).sample(train, args.sample_size)
    features = matrix_for(sample, embedder, args.workers)
    pca = PCA(n_components=32, svd_solver="randomized", random_state=manifest["seed"])
    pca.fit(features[:, :EMBEDDING_DIM])
    output = args.artifacts / "bandit_pca.npz"
    np.savez_compressed(output, mean=pca.mean_, components=pca.components_, feature_version=FEATURE_VERSION)
    print(f"Saved {output} using {len(sample)} training prompts.")


if __name__ == "__main__":
    main()
