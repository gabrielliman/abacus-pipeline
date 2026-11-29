"""
Local (no OpenAI) Chroma index of BioDEX reaction terms.

The paper's index embeds reaction terms with OpenAI's text-embedding-3-small, and palimpzest's TopKOp only accepts
Chroma collections that use OpenAI or CLIP embedding functions. To run everything locally we:
  1. embed the terms with a local sentence-transformers model (default all-MiniLM-L6-v2, from the HF cache), and
  2. hand palimpzest a thin wrapper which is *not* a chromadb Collection, so TopKOp passes the query strings to the
     search function, and Chroma embeds the queries with the same local model.

Side effect (documented in the experiment notes): with a non-Collection index palimpzest does not treat top-k as an
LLM operator, so it is not part of the MAB search space (the maps still are).
"""
from __future__ import annotations

import os

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

COLLECTION = "biodex-reaction-terms-local"


class QueryOnlyIndex:
    """Wraps a chromadb Collection; `query` takes query *texts* (embedded by the collection's local function)."""

    def __init__(self, collection):
        self.collection = collection

    def query(self, query, n_results: int = 5, **kwargs):
        texts = [query] if isinstance(query, str) else list(query)
        return self.collection.query(query_texts=texts, n_results=n_results, **kwargs)


def build_or_load(terms_path: str, persist_dir: str, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                  batch: int = 4096) -> QueryOnlyIndex:
    ef = SentenceTransformerEmbeddingFunction(model_name=model_name)
    client = chromadb.PersistentClient(persist_dir)
    collection = client.get_or_create_collection(name=COLLECTION, embedding_function=ef, metadata={"hnsw:space": "cosine"})
    with open(terms_path) as f:
        terms = [line.strip() for line in f if line.strip()]
    if collection.count() < len(terms):
        print(f"building local index of {len(terms)} reaction terms with {model_name} in {persist_dir}", flush=True)
        for start in range(collection.count(), len(terms), batch):
            chunk = terms[start:start + batch]
            collection.add(documents=chunk, ids=[f"id{i}" for i in range(start, start + len(chunk))])
    return QueryOnlyIndex(collection)


if __name__ == "__main__":
    import sys
    idx = build_or_load(sys.argv[1], sys.argv[2])
    print(idx.query(["nausea and vomiting", "liver injury"], n_results=3)["documents"])
    print("count", idx.collection.count(), "persist", os.path.abspath(sys.argv[2]))
