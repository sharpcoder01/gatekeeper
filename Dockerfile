FROM ghcr.io/astral-sh/uv:0.11.26 AS uv

FROM python:3.11-slim
COPY --from=uv /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 gatekeeper
WORKDIR /app
COPY pyproject.toml runtime-constraints.txt ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv pip install --system -c runtime-constraints.txt . \
    && mkdir -p /app/training/artifacts /var/cache/gatekeeper /var/lib/gatekeeper \
    && chown -R gatekeeper:gatekeeper /var/cache/gatekeeper /var/lib/gatekeeper
COPY training/artifacts/routerbench-128/model.joblib training/artifacts/routerbench-128/threshold_config.json \
     training/artifacts/routerbench-128/bandit_pca.npz \
     ./training/artifacts/routerbench-128/
ENV GK_EMBEDDING_CACHE_DIR=/var/cache/gatekeeper GK_BANDIT_STATE_PATH=/var/lib/gatekeeper/bandit_state.npz \
    PYTHONUNBUFFERED=1
ENV OMP_NUM_THREADS=1
ENV MALLOC_ARENA_MAX=2
USER gatekeeper
EXPOSE 8080 7860
CMD ["python", "-m", "gatekeeper"]
