"""
FAISS semantic retriever. Loads the pre-built index once at startup (singleton).
"""

import pickle
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = Path(__file__).parent.parent / "data" / "faiss_index.pkl"


class CatalogRetriever:
    def __init__(self, index_path: Path = INDEX_PATH):
        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found at {index_path}.\n"
                "Run: python indexer/build_index.py"
            )
        with open(index_path, "rb") as f:
            bundle = pickle.load(f)

        self.catalog: list[dict] = bundle["catalog"]
        self.model_name: str = bundle["model_name"]
        self.dim: int = bundle["dim"]
        self.index = faiss.deserialize_index(bundle["index"])
        self.model = SentenceTransformer(self.model_name, device="cpu")

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Semantic search over the catalog. Returns up to top_k items
        sorted by cosine similarity (highest first).
        """
        query_vec = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.index.search(query_vec, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = dict(self.catalog[idx])
            item["_score"] = float(score)
            results.append(item)
        return results

    def get_by_name(self, name: str) -> dict | None:
        """Exact (case-insensitive) name lookup for compare queries."""
        name_lower = name.lower().strip()
        for item in self.catalog:
            if item.get("name", "").lower().strip() == name_lower:
                return item
        # Partial match fallback
        for item in self.catalog:
            if name_lower in item.get("name", "").lower():
                return item
        return None

    def get_all(self) -> list[dict]:
        return list(self.catalog)


@lru_cache(maxsize=1)
def get_retriever() -> CatalogRetriever:
    """Singleton — loaded once, reused across all requests."""
    return CatalogRetriever()
