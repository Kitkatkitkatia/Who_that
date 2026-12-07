from pathlib import Path
from typing import Literal

from .base import FaceExtractor


def create_extractor(
    backend: Literal["auraface", "insightface"],
    *,
    model_name: str = "buffalo_l",
    cache_dir: Path = Path.home() / ".cache" / "face-embeddings",
    det_thresh: float = 0.4,
    det_size: tuple[int, int] = (640, 640),
    ctx_id: int = -1,
) -> FaceExtractor:
    if backend == "auraface":
        from .auraface import AuraFaceExtractor

        return AuraFaceExtractor(
            cache_dir=cache_dir,
            det_thresh=det_thresh,
            det_size=det_size,
            ctx_id=ctx_id,
        )
    if backend == "insightface":
        from .insightface import InsightFaceExtractor

        return InsightFaceExtractor(
            model_name=model_name,
            det_thresh=det_thresh,
            det_size=det_size,
            ctx_id=ctx_id,
        )
    raise ValueError(f"Unsupported extractor backend: {backend}")
