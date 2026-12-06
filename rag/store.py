from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "chroma_db"


@lru_cache
def embedder():
    return SentenceTransformer("all-MiniLM-L6-v2")  # 384 dimensions, runs on CPU, free


def embed(texts):
    # normalized vectors: dot product == cosine similarity
    return embedder().encode(texts, normalize_embeddings=True).tolist()


def collection(name="jobs"):
    return chromadb.PersistentClient(path=str(DB_PATH)).get_or_create_collection(name)
