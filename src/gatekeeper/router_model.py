from dataclasses import dataclass
import hashlib
from importlib.metadata import version
import json
from math import inf, isfinite, nextafter
from pathlib import Path
import warnings

import joblib
import numpy as np

from .features import FEATURE_COUNT, FEATURE_VERSION, feature_vector
from .schemas import ChatRequest


def model_versions() -> dict[str, str]:
    return {name: version(name) for name in ("scikit-learn", "lightgbm", "numpy", "joblib")}


def positive_probability(model, matrix: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*LGBMClassifier",
                                category=UserWarning)
        return model.predict_proba(matrix)[:, 1]


@dataclass(frozen=True)
class Router:
    model: object
    tau: float
    policy_id: str

    @classmethod
    def load(cls, directory: Path, small: str, frontier: str, *, allow_synthetic: bool = False):
        manifest = directory / "threshold_config.json"
        if not manifest.is_file():
            return None
        config = json.loads(manifest.read_text(encoding="utf-8"))
        tau = float(config["tau"])
        if ((config["small_model"], config["frontier_model"]) != (small, frontier)
                or config["feature_version"] != FEATURE_VERSION or config["feature_count"] != FEATURE_COUNT
                or config["versions"] != model_versions() or not 0 <= tau <= nextafter(1.0, inf)
                or (config["synthetic"] and not allow_synthetic)
                or not .90 <= config["test"]["quality_retention"] <= 1):
            raise ValueError("Router evidence, model pair, or runtime versions do not match deployment")
        model_path = directory / "model.joblib"
        digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
        if digest != config["model_sha256"]:
            raise ValueError("Router model does not match the threshold manifest")
        estimator = joblib.load(model_path)
        if list(estimator.classes_) != [0, 1] or estimator.n_features_in_ != FEATURE_COUNT:
            raise ValueError("Invalid router estimator shape or class order")
        return cls(estimator, tau, f"{digest}:{tau}")

    def probability(self, chat: ChatRequest, vector: np.ndarray) -> float:
        value = float(positive_probability(self.model, feature_vector(chat, vector).reshape(1, -1))[0])
        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Non-probability returned by router")
        return value

    def select_small(self, score: float) -> bool:
        return score >= self.tau
