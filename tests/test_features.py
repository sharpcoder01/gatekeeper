import os
from time import perf_counter

import numpy as np
import pytest

from gatekeeper.features import FEATURE_COUNT, OnnxEmbedder, feature_vector, query_text, structural_features
from gatekeeper.config import Settings
from gatekeeper.schemas import ChatRequest


def test_structure_and_context():
    chat = ChatRequest(model="test", messages=[{"role": "system", "content": "private persona"},
                       {"role": "user", "content": "First?"}, {"role": "assistant", "content": "Context"},
                       {"role": "user", "content": "Prove this? ```python\n1 + 1\n```"}],
                       tools=[], response_format={"type": "json_object"})
    features = structural_features(chat)
    assert features[0] > 10 and 0 < features[1] < 1
    assert list(features[2:5]) == [2, 1, 1]
    assert features[5] > 0 and features[6] == 2
    assert query_text(chat).startswith("Prove this?")
    assert "private persona" not in query_text(chat)
    assert "assistant: Context" in query_text(chat)
    assert feature_vector(chat, np.zeros(384)).shape == (FEATURE_COUNT,)


@pytest.mark.skipif(not os.getenv("GK_TEST_ONNX"), reason="Set GK_TEST_ONNX=1 for real ONNX inference")
def test_warm_feature_latency():
    settings = Settings()
    embedder = OnnxEmbedder(settings.embedding_cache_dir, settings.embedding_threads, settings.embedding_model_path)
    embedder.warmup()
    chat = ChatRequest(model="gatekeeper", messages=[{"role": "user", "content":
                       "What is caching and how can it reduce latency?"}])
    samples = []
    for _ in range(40):
        start = perf_counter()
        vector = feature_vector(chat, embedder.encode(query_text(chat)))
        samples.append((perf_counter() - start) * 1000)
    assert vector.shape == (FEATURE_COUNT,) and np.isfinite(vector).all()
    assert np.linalg.norm(vector[:384]) == pytest.approx(1, abs=1e-5)
    _, same = embedder.encode_many(["Different text with a different length.", query_text(chat)])
    np.testing.assert_array_equal(vector[:384], same)
    long = "cache " * 400
    assert len(embedder.tokenizer.encode(long).ids) == 128
    _, truncated = embedder.encode_with_truncation(long)
    assert truncated
    np.testing.assert_array_equal(embedder.encode_with_truncation(query_text(chat))[0], same)
    assert np.percentile(samples, 95) < 15
