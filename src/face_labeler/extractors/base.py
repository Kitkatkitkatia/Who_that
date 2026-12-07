from typing import Protocol, TypedDict

import numpy as np


class _FaceEmbeddingRequired(TypedDict):
    bbox: list[float]
    embedding: np.ndarray


class FaceEmbedding(_FaceEmbeddingRequired, total=False):
    det_score: float


class FaceExtractor(Protocol):
    def get_primary_embedding(self, img_bgr: np.ndarray) -> np.ndarray | None: ...

    def get_all_embeddings(self, img_bgr: np.ndarray) -> list[FaceEmbedding]: ...
