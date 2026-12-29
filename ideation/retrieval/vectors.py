"""Text embeddings. The real embedder is model2vec (static vectors, CPU only), loaded from a local folder.

Nothing is downloaded at run time: without the package or the folder, search uses keywords only.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

MODEL_NAME = "potion-retrieval-32M"
THREADS = "2"


class Embedder(Protocol):
    id: str
    """Stored with the vectors; another id means they are computed again."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """One L2-normalised float32 row per text."""


def unit_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(norm > 0, norm, 1.0)


class Model2VecEmbedder:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.id = f"model2vec:{self.path.name}"
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                os.environ.setdefault("RAYON_NUM_THREADS", THREADS)  # read when the tokenizer pool starts
                from model2vec import StaticModel

                self._model = StaticModel.from_pretrained(str(self.path))
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        # max_length=None: the default stops at 512 tokens, which cuts off the end of number-heavy passages
        return unit_rows(self._load().encode(list(texts), max_length=None))


@lru_cache(maxsize=4)
def load_embedder(path: Path) -> tuple[Embedder | None, str]:
    """``(embedder, "")`` or ``(None, why)``. One model per process."""
    if importlib.util.find_spec("model2vec") is None:
        return None, "model2vec is not installed (uv sync --group vectors)"
    if not (Path(path) / "model.safetensors").is_file():
        return None, f"no model folder at {path}"
    return Model2VecEmbedder(path), ""
