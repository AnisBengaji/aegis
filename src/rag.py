"""Lightweight hybrid-search knowledge base for the Aegis analyst.

Dense retrieval (Ollama embeddings + cosine) and lexical retrieval (BM25),
fused with Reciprocal Rank Fusion. Deliberately dependency-light and
transparent: no external vector database. If the embedding service is
unreachable the store degrades to BM25-only instead of failing.
"""
from __future__ import annotations
import os
import json
import pathlib
import numpy as np
import requests
from rank_bm25 import BM25Okapi

EMBED_MODEL = "nomic-embed-text"


def _ollama():
    return os.environ.get("OLLAMA_URL", "http://localhost:11434")


def _tok(s: str):
    return s.lower().replace("/", " ").replace("(", " ").replace(")", " ").split()


def embed(texts, model=EMBED_MODEL, host=None):
    """Return an (N, d) float32 matrix, or None if the service is unreachable."""
    host = host or _ollama()
    try:
        out = []
        for t in texts:
            r = requests.post(f"{host}/api/embeddings", timeout=60,
                              json={"model": model, "prompt": t})
            r.raise_for_status()
            out.append(r.json()["embedding"])
        return np.asarray(out, dtype="float32")
    except Exception:
        return None


class KnowledgeBase:
    def __init__(self, path="kb"):
        self.path = pathlib.Path(path)
        self.docs = []        # list of dicts; each must have a "text" field
        self.emb = None       # (N, d) float32 or None
        self.bm25 = None

    # ---- build / persist -------------------------------------------------
    def build(self, docs):
        self.docs = list(docs)
        corpus = [d["text"] for d in self.docs]
        self.bm25 = BM25Okapi([_tok(c) for c in corpus])
        self.emb = embed(corpus)
        return self

    def save(self):
        self.path.mkdir(parents=True, exist_ok=True)
        (self.path / "docs.json").write_text(json.dumps(self.docs, indent=2))
        if self.emb is not None:
            np.save(self.path / "emb.npy", self.emb)
        return self

    def load(self):
        self.docs = json.loads((self.path / "docs.json").read_text())
        self.bm25 = BM25Okapi([_tok(d["text"]) for d in self.docs])
        f = self.path / "emb.npy"
        self.emb = np.load(f) if f.exists() else None
        return self

    # ---- retrieve --------------------------------------------------------
    def _dense_rank(self, query):
        if self.emb is None:
            return []
        q = embed([query])
        if q is None:
            return []
        q = q[0]
        sims = self.emb @ q / (
            np.linalg.norm(self.emb, axis=1) * np.linalg.norm(q) + 1e-9)
        return list(np.argsort(-sims))

    def _lexical_rank(self, query):
        scores = self.bm25.get_scores(_tok(query))
        return list(np.argsort(-scores))

    def by_family(self, fam):
        """Docs explicitly tagged with this UNSW family (authoritative lookup)."""
        fam = (fam or "").lower()
        if not fam:
            return []
        return [d for d in self.docs
                if fam in [x.lower() for x in d.get("families", [])]]

    def retrieve(self, query, k=3, rrf_k=60):
        """Hybrid retrieve: fuse dense + lexical rankings with RRF."""
        rankings = [r for r in (self._dense_rank(query),
                                 self._lexical_rank(query)) if len(r)]
        fused = {}
        for ranking in rankings:
            for rank, idx in enumerate(ranking):
                idx = int(idx)
                fused[idx] = fused.get(idx, 0.0) + 1.0 / (rrf_k + rank)
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [self.docs[i] for i in top]
