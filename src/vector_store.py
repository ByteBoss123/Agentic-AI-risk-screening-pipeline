"""
vector_store.py
-----------------
A small FAISS index over the property policy documents (eligibility rules
and fair housing guidelines), chunked by section. Used by the agent to
ground document-completeness checks and decision explanations in the actual
policy text rather than letting the LLM improvise eligibility rules.
"""
import glob
import re
from pathlib import Path
from typing import List, Tuple

import faiss
import numpy as np

from src.bedrock_client import BedrockEmbeddingClient

POLICY_DIR = Path(__file__).resolve().parent.parent / "policies"


def _chunk_markdown(text: str, source: str) -> List[Tuple[str, str]]:
    """Splits a markdown policy file into (chunk_text, source) pairs on ## headers."""
    sections = re.split(r"\n(?=## )", text)
    chunks = []
    for section in sections:
        section = section.strip()
        if section:
            chunks.append((section, source))
    return chunks


class PolicyVectorStore:
    def __init__(self):
        self.embedder = BedrockEmbeddingClient()
        self.chunks: List[str] = []
        self.sources: List[str] = []
        self.index = None

    def build(self):
        for path in sorted(glob.glob(str(POLICY_DIR / "*.md"))):
            text = Path(path).read_text()
            for chunk_text, source in _chunk_markdown(text, Path(path).name):
                self.chunks.append(chunk_text)
                self.sources.append(source)

        self.embedder.fit_local(self.chunks)
        vectors = self.embedder.embed(self.chunks)
        dim = vectors.shape[1]
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(vectors)
        return self

    def search(self, query: str, k: int = 2) -> List[dict]:
        if self.index is None:
            raise RuntimeError("Call build() before search().")
        query_vec = self.embedder.embed([query])
        distances, indices = self.index.search(query_vec, k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "chunk": self.chunks[idx],
                "source": self.sources[idx],
                "distance": float(dist),
            })
        return results


if __name__ == "__main__":
    store = PolicyVectorStore().build()
    for r in store.search("what documents are required for a complete application"):
        print(r["source"], "->", r["chunk"][:80].replace("\n", " "), "...")
