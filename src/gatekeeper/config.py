from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AliasChoices, BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_RETIRED_OPENAI_MODELS = {"gpt-3.5-turbo-1106", "gpt-4-1106-preview"}


class Prices(BaseModel):
    # USD per million tokens. Zero enables routing without claiming savings.
    input: float = Field(default=0, ge=0, allow_inf_nan=False)
    output: float = Field(default=0, ge=0, allow_inf_nan=False)

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (self.input * prompt_tokens + self.output * completion_tokens) / 1e6

    def with_defaults(self, input_rate: float, output_rate: float):
        return Prices(**({"input": input_rate, "output": output_rate} | self.model_dump(exclude_unset=True)))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="GK_", env_nested_delimiter="__",
                                      extra="ignore", populate_by_name=True, hide_input_in_errors=True)
    port: int = Field(default=8080, ge=1, le=65535, validation_alias=AliasChoices("PORT", "GK_PORT", "port"))
    frontier_url: str = "https://api.openai.com/v1"
    small_url: str = "https://api.openai.com/v1"
    frontier_model: str = "gpt-6.2-sol"
    small_model: str = "gpt-6-luna"
    frontier_api_key: SecretStr | None = None
    small_api_key: SecretStr | None = None
    api_key: SecretStr | None = None
    traceguard_url: str | None = None
    traceguard_api_key: SecretStr | None = None
    demo_trust_render_edge: bool = False
    frontier_prices: Prices = Field(default_factory=Prices)
    small_prices: Prices = Field(default_factory=Prices)
    upstream_timeout_s: float = Field(default=90, gt=0)
    upstream_connections: int = Field(default=100, ge=1)
    redis_url: str | None = Field(default=None, repr=False)
    upstash_redis_rest_url: str | None = Field(default=None, validation_alias=AliasChoices(
        "GK_UPSTASH_REDIS_REST_URL", "UPSTASH_REDIS_REST_URL", "upstash_redis_rest_url"))
    upstash_redis_rest_token: SecretStr | None = Field(default=None, validation_alias=AliasChoices(
        "GK_UPSTASH_REDIS_REST_TOKEN", "UPSTASH_REDIS_REST_TOKEN", "upstash_redis_rest_token"))
    redis_timeout_s: float = Field(default=0.15, gt=0)
    cache_ttl_s: int = Field(default=3600, ge=1)
    cache_namespace: str = Field(default="gatekeeper", pattern=r"^[a-zA-Z0-9_]+$")
    semantic_threshold: float = Field(default=0.94, ge=0.94, le=1)
    semantic_calibration: Path | None = None
    artifact_dir: Path = Path("training/artifacts/routerbench-128")
    router_mode: Literal["lightgbm", "bandit", "hybrid"] = Field(
        default="lightgbm", validation_alias=AliasChoices("GK_ROUTER_MODE", "ROUTER_MODE", "router_mode"))
    bandit_pca_path: Path = Path("training/artifacts/routerbench-128/bandit_pca.npz")
    bandit_state_path: Path = Path("training/artifacts/bandit_state.npz")
    bandit_alpha: float = Field(default=0.25, gt=0, allow_inf_nan=False)
    embedding_cache_dir: Path = Path(".cache/fastembed")
    embedding_model_path: Path | None = None
    embedding_threads: int = Field(default=4, ge=1)
    embedding_concurrency: int = Field(default=4, ge=1)
    router_timeout_ms: float = Field(default=120, gt=0, allow_inf_nan=False, validation_alias=AliasChoices(
        "GK_ROUTER_TIMEOUT_MS", "GK_ROUTER_BUDGET_MS", "router_timeout_ms", "router_budget_ms"))
    max_body_bytes: int = Field(default=1_048_576, ge=1024)
    max_response_bytes: int = Field(default=16_777_216, ge=1024)
    min_response_words: int = Field(default=3, ge=1)
    audit_path: Path | None = None

    @property
    def router_budget_ms(self) -> float:
        return self.router_timeout_ms

    @model_validator(mode="after")
    def validate_upstreams(self):
        if bool(self.traceguard_url) != bool(self.traceguard_api_key):
            raise ValueError("Set both Gatekeeper TraceGuard settings")
        if self.traceguard_url:
            target = urlsplit(self.traceguard_url)
            if (target.scheme != "https" or not target.hostname or target.username is not None
                    or target.query or target.fragment):
                raise ValueError("Use an HTTPS TraceGuard URL without inline credentials, query or fragment")
        for url in (self.frontier_url, self.small_url):
            origin = urlsplit(url)
            if origin.scheme not in {"http", "https"} or not origin.hostname or origin.query or origin.fragment:
                raise ValueError("Use an HTTP(S) upstream base URL without query or fragment")
        if self.redis_url:
            redis = urlsplit(self.redis_url)
            if redis.scheme not in {"redis", "rediss"} or not redis.hostname:
                raise ValueError("GK_REDIS_URL must be a redis:// or rediss:// URL")
        if bool(self.upstash_redis_rest_url) != bool(self.upstash_redis_rest_token):
            raise ValueError("Set both the Upstash REST URL and token")
        if self.upstash_redis_rest_url:
            rest = urlsplit(self.upstash_redis_rest_url)
            if (rest.scheme != "https" or not rest.hostname or rest.username is not None
                    or rest.query or rest.fragment):
                raise ValueError("Use an HTTPS Upstash REST URL without inline credentials, query or fragment")
        if self.frontier_model == "gpt-6.2-sol":
            self.frontier_prices = self.frontier_prices.with_defaults(2, 10)
        if self.small_model == "gpt-6-luna":
            self.small_prices = self.small_prices.with_defaults(.10, .50)
        return self

    def upstream(self, small: bool):
        if small:
            return self.small_url, self.small_model, self.small_api_key, self.small_prices
        return self.frontier_url, self.frontier_model, self.frontier_api_key, self.frontier_prices

    def upstream_configured(self, small: bool) -> bool:
        url, model, _, _ = self.upstream(small)
        return not (model in _RETIRED_OPENAI_MODELS and urlsplit(url).hostname == "api.openai.com")

    def model_policy(self) -> dict:
        return {field: getattr(self, field) for field in
                ("frontier_url", "frontier_model", "small_url", "small_model", "min_response_words")}
