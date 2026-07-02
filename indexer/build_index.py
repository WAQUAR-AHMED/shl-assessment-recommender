"""
Builds a FAISS flat index from catalog.json using sentence-transformers embeddings.
Outputs data/faiss_index.pkl (index + metadata bundled together).

Run: python indexer/build_index.py
"""

import json
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

CATALOG_PATH = Path(__file__).parent.parent / "data" / "catalog.json"
INDEX_PATH = Path(__file__).parent.parent / "data" / "faiss_index.pkl"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def build_document(item: dict) -> str:
    name = item.get("name", "")
    desc = item.get("description", "")
    test_type = item.get("test_type", "")

    parts = [name]
    if test_type:
        parts.append("Type: " + test_type)
    if desc:
        parts.append(desc)

    job_levels = item.get("job_levels") or []
    if job_levels:
        parts.append("Job levels: " + ", ".join(job_levels))

    duration = item.get("duration", "")
    if duration:
        parts.append(f"Duration: {duration}")

    if item.get("remote_testing", "").lower() == "yes":
        parts.append("Supports remote testing online delivery")

    if item.get("adaptive_irt", "").lower() == "yes":
        parts.append("Adaptive IRT item response theory")

    return " | ".join(parts)


def build_index():
    if not CATALOG_PATH.exists():
        raise FileNotFoundError(
            f"Catalog not found at {CATALOG_PATH}. Run scraper first:\n"
            "  python scraper/scrape_catalog.py"
        )

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8-sig"))
    print(f"Loaded {len(catalog)} items from catalog")

    print(f"Loading embedding model: {MODEL_NAME}")
    model = SentenceTransformer(MODEL_NAME, device="cpu")

    documents = [build_document(item) for item in catalog]
    print(f"Encoding {len(documents)} documents...")
    embeddings = model.encode(documents, show_progress_bar=True, normalize_embeddings=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    print(f"Embedding dim: {dim}, building FAISS index...")

    # Inner product on normalized vectors = cosine similarity
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"Index built with {index.ntotal} vectors")

    # Bundle index + metadata together so the API only loads one file
    bundle = {
        "index": faiss.serialize_index(index),
        "catalog": catalog,
        "documents": documents,
        "model_name": MODEL_NAME,
        "dim": dim,
    }

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(INDEX_PATH, "wb") as f:
        pickle.dump(bundle, f)

    print(f"Saved index to {INDEX_PATH}")
    print(f"Bundle size: {INDEX_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    build_index()
