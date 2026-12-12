"""Step 2: embeddings + ChromaDB vector store (the retrieval part of RAG)."""
import os
import uuid
from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.config import Settings

KB_DIR = Path(__file__).resolve().parent.parent / "knowledge_base"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding
    kwargs = {}
    # Optional: use a model already saved on disk (offline use).
    if os.getenv("EMBED_MODEL_PATH"):
        kwargs["specific_model_path"] = os.environ["EMBED_MODEL_PATH"]
    return TextEmbedding(EMBED_MODEL, **kwargs)


def embed(texts: list) -> list:
    return [v.tolist() for v in _model().embed(texts)]


class VectorStore:
    """A small in-memory Chroma collection that uses cosine similarity."""

    def __init__(self, items: list):
        """items: list of dicts that each have a 'text' key."""
        self.items = items
        self._client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
        self._name = f"c{uuid.uuid4().hex}"
        self._collection = self._client.create_collection(
            self._name, configuration={"hnsw": {"space": "cosine"}}
        )
        if items:
            texts = [i["text"] for i in items]
            self._collection.add(
                ids=[str(n) for n in range(len(items))],
                documents=texts,
                embeddings=embed(texts),
            )

    def search(self, queries: list, k: int = 3) -> list:
        """For each query return [(item, similarity), ...], best first."""
        if not queries or not self.items:
            return [[] for _ in queries]
        res = self._collection.query(
            query_embeddings=embed(queries),
            n_results=min(k, len(self.items)),
            include=["distances"],
        )
        return [
            [(self.items[int(i)], 1.0 - d) for i, d in zip(ids, dists)]
            for ids, dists in zip(res["ids"], res["distances"])
        ]

    def close(self):
        self._client.delete_collection(self._name)


@lru_cache(maxsize=1)
def knowledge_store() -> VectorStore:
    """Index the ATS guideline files once. One '## ' section = one chunk."""
    items = []
    for path in sorted(KB_DIR.glob("*.md")):
        for block in path.read_text(encoding="utf-8").split("\n## ")[1:]:
            title, _, body = block.partition("\n")
            items.append({
                "title": title.strip(),
                "source": path.name,
                "text": f"{title.strip()}. {body.strip()}",
            })
    return VectorStore(items)
