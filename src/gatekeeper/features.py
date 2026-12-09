from hashlib import file_digest
from pathlib import Path
import re
from typing import Protocol

import numpy as np

from .schemas import ChatRequest

ONNX_REPOSITORY = "Xenova/bge-small-en-v1.5"
ONNX_REVISION = "ea104dacec62c0de699686887e3f920caeb4f3e3"
ONNX_FILE = "onnx/model_quantized.onnx"
_MODEL_DIGESTS = {ONNX_FILE: "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
                  # Public SHA-256 of the tokenizer at ONNX_REVISION.
                  "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"}  # gitleaks:allow
EMBEDDING_DIM = 384
EMBEDDING_MAX_LENGTH = 128
FEATURE_VERSION = "bge-small-en-v1.5-int8-single-128-struct-v1"
FEATURE_NAMES = ("prompt_token_estimate", "code_fence_ratio", "multi_turn_depth", "has_tools",
                 "has_response_format", "constraint_reasoning_density", "question_count")
FEATURE_COUNT = EMBEDDING_DIM + len(FEATURE_NAMES)
_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_CODE = re.compile(r"```[\s\S]*?(?:```|\Z)")
_REASON = re.compile(r"\b(?:must|only|exactly|constraint|reason|prove|derive|step.by.step|"
                     r"justify|compare|analy[sz]e|optimi[sz]e|calculate|without)\b", re.I)


class Embedder(Protocol):
    def encode(self, text: str) -> np.ndarray: ...

    def encode_with_truncation(self, text: str) -> tuple[np.ndarray, bool]: ...


class OnnxEmbedder:
    def __init__(self, cache_dir: Path, threads: int = 4, model_path: Path | None = None):
        from huggingface_hub import snapshot_download
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = model_path or Path(snapshot_download(repo_id=ONNX_REPOSITORY, revision=ONNX_REVISION,
                                                     cache_dir=cache_dir,
                                                     allow_patterns=[ONNX_FILE, "tokenizer.json"]))
        for filename, expected in _MODEL_DIGESTS.items():
            with (path / filename).open("rb") as file:
                if file_digest(file, "sha256").hexdigest() != expected:
                    raise ValueError(f"Embedding dependency {filename} differs from the pinned snapshot")
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=EMBEDDING_MAX_LENGTH)
        self.tokenizer.no_padding()
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path / ONNX_FILE), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = tuple(item.name for item in self.session.get_inputs())

    def encode(self, text: str) -> np.ndarray:
        return self._encode(self.tokenizer.encode(text))

    def encode_with_truncation(self, text: str) -> tuple[np.ndarray, bool]:
        encoded = self.tokenizer.encode(text)
        return self._encode(encoded), bool(encoded.overflowing)

    def encode_many(self, texts: list[str]):
        # Dynamic quantization can share a scale across a batch. Use serving semantics in training.
        for text in texts:
            yield self.encode(text)

    def _encode(self, encoded) -> np.ndarray:
        values = {"input_ids": [encoded.ids], "attention_mask": [encoded.attention_mask],
                  "token_type_ids": [encoded.type_ids]}
        inputs = {name: np.asarray(values[name], dtype=np.int64) for name in self.inputs}
        embeddings = self.session.run(None, inputs)[0]
        vector = embeddings[0, 0] if embeddings.ndim == 3 else embeddings[0]
        return vector / max(np.linalg.norm(vector), 1e-12)

    def warmup(self):
        vector = self.encode("Explain why the seasons change.")
        if vector.shape != (EMBEDDING_DIM,) or not np.isfinite(vector).all():
            raise ValueError("Invalid embedding model output")


def message_text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part["text"] for part in content or []
                     if part.get("type") == "text" and isinstance(part.get("text"), str))


def query_text(chat: ChatRequest) -> str:
    turns = [(msg.role, message_text(msg.content)) for msg in chat.messages if msg.role in {"user", "assistant"}]
    if len(turns) == 1:
        return turns[0][1]
    context = "\n".join(f"{role}: {text[-600:]}" for role, text in turns[:-1])
    return f"{turns[-1][1][:1200]}\n{context[-1200:]}" if turns else ""


def structural_features(chat: ChatRequest) -> np.ndarray:
    text = "\n".join(message_text(msg.content) for msg in chat.messages)
    count = sum(1 for _ in _TOKEN.finditer(text))
    fenced = sum(match.end() - match.start() for match in _CODE.finditer(text))
    return np.array([count, fenced / max(len(text), 1), sum(msg.role == "user" for msg in chat.messages),
                     bool({"tools", "functions", "function_call", "tool_choice"} & chat.model_fields_set),
                     chat.response_format is not None, sum(1 for _ in _REASON.finditer(text)) / max(count, 1),
                     text.count("?")], dtype=np.float32)


def feature_vector(chat: ChatRequest, embedding: np.ndarray) -> np.ndarray:
    return np.concatenate((embedding, structural_features(chat)), dtype=np.float32)
