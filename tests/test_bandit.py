import json
from time import perf_counter_ns

import httpx
import numpy as np
import pytest

from gatekeeper.bandit import CONTEXT_DIM, FRONTIER, PCA_DIM, SMALL, BanditRouter
from gatekeeper.config import Settings
from gatekeeper.features import EMBEDDING_DIM, FEATURE_VERSION
from gatekeeper.schemas import ChatRequest
from test_proxy_e2e import REQUEST, RESPONSE, Embedding, Score, gateway
from gatekeeper.router_model import Router


@pytest.fixture
def files(tmp_path):
    projection = tmp_path / "pca.npz"
    state = tmp_path / "state.npz"
    np.savez(projection, mean=np.zeros(EMBEDDING_DIM), components=np.eye(PCA_DIM, EMBEDDING_DIM),
             feature_version=FEATURE_VERSION)
    return projection, state


def test_state_and_linucb_updates(files):
    projection, state = files
    bandit = BanditRouter.load(projection, state, "scope", .25)
    request = ChatRequest.model_validate(REQUEST)
    context = bandit.context(request, np.ones(EMBEDDING_DIM))
    assert context.shape == (CONTEXT_DIM,)
    assert bandit.select(context) == FRONTIER
    bandit.update(FRONTIER, context, 0)
    assert bandit.select(context) == SMALL
    assert bandit.select(context, allow_small=False) == FRONTIER
    bandit.update(SMALL, context, -1.5)
    assert bandit.select(context) == FRONTIER
    covariance = np.eye(CONTEXT_DIM) + np.outer(context, context)
    np.testing.assert_allclose(bandit.inverse[SMALL], np.linalg.inv(covariance), atol=1e-12)
    bandit.save()
    loaded = BanditRouter.load(projection, state, "scope", .25)
    np.testing.assert_array_equal(bandit.targets, loaded.targets)
    np.testing.assert_array_equal(loaded.counts, [1, 1])
    assert loaded.select(context) == FRONTIER
    with pytest.raises(ValueError, match="different routing policy"):
        BanditRouter.load(projection, state, "other pair", .25)


def test_update_latency(files):
    bandit = BanditRouter.load(*files, "scope", .25)
    context = np.ones(CONTEXT_DIM) / np.sqrt(CONTEXT_DIM)
    bandit.update(SMALL, context, 0.5)
    times = []
    for _ in range(128):
        start = perf_counter_ns()
        bandit.update(SMALL, context, 0.5)
        times.append(perf_counter_ns() - start)
    assert np.percentile(times, 95) < 2_000_000


@pytest.mark.parametrize("reject,decision,reward", [(False, "small", .95), (True, "cascade", -1.5)])
async def test_bandit_mode_records_outcome_and_flushes_at_shutdown(files, reject, decision, reward):
    projection, state = files
    settings = Settings(_env_file=None, router_mode="bandit", bandit_pca_path=projection, bandit_state_path=state)

    def upstream(request):
        model = json.loads(request.content)["model"]
        if reject and model == settings.small_model:
            return httpx.Response(200, json={**RESPONSE, "model": model, "choices": [{"index": 0,
                "finish_reason": "stop", "message": {"role": "assistant", "content": "I cannot answer."}}]})
        return httpx.Response(200, json={**RESPONSE, "model": model})

    async with gateway(upstream, settings, embedder_override=Embedding()) as client:
        assert (await client.get("/health")).json()["bandit_active"]
        first = await client.post("/v1/chat/completions", json=REQUEST)
        second = await client.post("/v1/chat/completions", json=REQUEST)
        assert first.headers["X-Gatekeeper-Decision"] == "frontier"
        assert second.headers["X-Gatekeeper-Decision"] == decision
    with np.load(state, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["counts"], [1, 1])
        np.testing.assert_array_equal(archive["targets"][FRONTIER], 0)
        request = ChatRequest.model_validate(REQUEST)
        context = BanditRouter.load(projection, state.with_name("unused.npz"), "scope", .25).context(
            request, np.zeros(EMBEDDING_DIM))
        np.testing.assert_allclose(archive["targets"][SMALL], reward * context)


async def test_hybrid_masks_small_when_classifier_rejects(files):
    projection, state = files
    settings = Settings(_env_file=None, router_mode="hybrid", bandit_pca_path=projection, bandit_state_path=state)

    def upstream(request):
        assert json.loads(request.content)["model"] == settings.frontier_model
        return httpx.Response(200, json=RESPONSE)

    async with gateway(upstream, settings, embedder_override=Embedding(),
                       router_override=Router(Score(.1), .5, "guarded")) as client:
        for _ in range(2):
            response = await client.post("/v1/chat/completions", json=REQUEST)
            assert response.headers["X-Gatekeeper-Decision"] == "frontier"
    with np.load(state, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["counts"], [2, 0])
