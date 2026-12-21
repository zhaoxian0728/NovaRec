"""Day 9. Three-stage pipeline: retrieve (FAISS) -> rank (XGBoost) -> re-rank (MMR+rules)."""


class Pipeline:
    def __init__(self, cfg: dict):
        raise NotImplementedError("Day 9")

    def recommend(self, user_id: str, k: int = 10) -> dict:
        """Return {'items': [...], 'timings_ms': {'retrieval':..,'rank':..,'rerank':..}}."""
        raise NotImplementedError("Day 9")
