"""Two-arm disjoint LinUCB for online routing feedback."""

from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

import numpy as np

from .features import EMBEDDING_DIM, FEATURE_NAMES, FEATURE_VERSION, structural_features
from .schemas import ChatRequest

FRONTIER, SMALL = 0, 1
CASCADE_REWARD = -1.5
PCA_DIM = 32
CONTEXT_DIM = PCA_DIM + len(FEATURE_NAMES) + 1


class BanditRouter:
    def __init__(self, mean: np.ndarray, components: np.ndarray, path: Path | None, policy_id: str, alpha: float):
        self.mean = np.asarray(mean, dtype=np.float64)
        self.components = np.asarray(components, dtype=np.float64)
        if (self.mean.shape != (EMBEDDING_DIM,) or self.components.shape != (PCA_DIM, EMBEDDING_DIM)
                or not np.isfinite(self.mean).all() or not np.isfinite(self.components).all()):
            raise ValueError("Invalid bandit PCA projection")
        if not np.allclose(self.components @ self.components.T, np.eye(PCA_DIM), atol=1e-5):
            raise ValueError("Bandit PCA components must be orthonormal")
        self.path = path
        self.policy_id = policy_id
        self.alpha = alpha
        self.inverse = np.repeat(np.eye(CONTEXT_DIM)[None, :, :], 2, axis=0)
        self.targets = np.zeros((2, CONTEXT_DIM))
        self.counts = np.zeros(2, dtype=np.int64)
        self.saved_updates = 0
        self.lock = Lock()
        self.save_lock = Lock()

    @classmethod
    def load(cls, projection: Path, state: Path, scope: str, alpha: float):
        data = projection.read_bytes()
        with np.load(BytesIO(data), allow_pickle=False) as archive:
            if archive["feature_version"].item() != FEATURE_VERSION:
                raise ValueError("Bandit PCA embedding version differs")
            bandit = cls(archive["mean"], archive["components"], state,
                         f"linucb-v1:{scope}:{sha256(data).hexdigest()}:{alpha:g}", alpha)
        if state.exists():
            with np.load(state, allow_pickle=False) as archive:
                if archive["policy_id"].item() != bandit.policy_id:
                    raise ValueError("Bandit state belongs to a different routing policy")
                inverse, targets, counts = (archive[key] for key in ("inverse", "targets", "counts"))
            if (inverse.shape != bandit.inverse.shape or targets.shape != bandit.targets.shape
                    or counts.shape != (2,) or not np.issubdtype(counts.dtype, np.integer)
                    or not np.isfinite(inverse).all() or not np.isfinite(targets).all()
                    or (counts < 0).any() or not np.allclose(inverse, inverse.swapaxes(1, 2))):
                raise ValueError("Invalid LinUCB state")
            np.linalg.cholesky(inverse)
            bandit.inverse, bandit.targets = inverse.astype(float), targets.astype(float)
            bandit.counts = counts.astype(np.int64)
            bandit.saved_updates = int(counts.sum())
        return bandit

    def context(self, chat: ChatRequest, vector: np.ndarray) -> np.ndarray:
        return self.context_from_structure(structural_features(chat), vector)

    def context_from_structure(self, features: np.ndarray, vector: np.ndarray) -> np.ndarray:
        structure = features.astype(float)
        structure[[0, 2, 6]] = np.log1p(structure[[0, 2, 6]]) / [10, 5, 5]
        context = np.concatenate((self.components @ (vector - self.mean), structure, [1.0]))
        return context / max(1.0, np.linalg.norm(context))

    def select(self, context: np.ndarray, *, allow_small: bool = True) -> int:
        return self.decision(context, allow_small=allow_small)[0]

    def decision(self, context: np.ndarray, *, allow_small: bool = True) -> tuple[int, float | None]:
        if not allow_small:
            return FRONTIER, None
        with self.lock:
            weighted = self.inverse @ context
            means = np.einsum("ij,ij->i", self.targets, weighted)
            uncertainty = np.sqrt(np.maximum(weighted @ context, 0))
            scores = means + self.alpha * uncertainty
        margin = float(scores[SMALL] - scores[FRONTIER])
        return (SMALL if margin > 0 else FRONTIER), margin

    def update(self, action: int, context: np.ndarray, reward: float):
        if action not in (FRONTIER, SMALL) or context.shape != (CONTEXT_DIM,) or not isfinite(reward):
            raise ValueError("Invalid bandit feedback")
        if not np.isfinite(context).all():
            raise ValueError("Nonfinite bandit context")
        with self.lock:
            inverse = self.inverse[action]
            weighted = inverse @ context
            # Sherman–Morrison keeps each update quadratic in the context size.
            inverse -= np.outer(weighted, weighted) / (1 + context @ weighted)
            self.targets[action] += reward * context
            self.counts[action] += 1

    def save(self):
        """Checkpoint the latest state atomically, leaving the previous file readable on failure."""
        if self.path is None:
            return
        with self.save_lock:
            with self.lock:
                updates = int(self.counts.sum())
                if updates == self.saved_updates:
                    return
                inverse, targets, counts = self.inverse.copy(), self.targets.copy(), self.counts.copy()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=self.path.parent, suffix=".npz", delete=False) as handle:
                temporary = Path(handle.name)
            try:
                np.savez(temporary, policy_id=self.policy_id, inverse=inverse, targets=targets, counts=counts)
                temporary.replace(self.path)
                self.saved_updates = updates
            finally:
                temporary.unlink(missing_ok=True)
