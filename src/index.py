"""Step 3 — the two retrievers, and the fusion that combines them.

WHY HYBRID (the single most defensible design decision in this project)
-----------------------------------------------------------------------
Dense embeddings encode *meaning*. That is exactly what makes them bad at
tokens whose meaning is their identity:

    "SGLT2"          — an acronym; near-neighbours in embedding space include
                       other cardiometabolic acronyms it is NOT
    "empagliflozin"  — a rare token; BPE shreds it into subwords and the
                       embedding drifts towards generic 'drug'
    "HbA1c < 7.0%"   — the number is the query
    "NCT01131676"    — a trial registration ID with no semantics at all

BM25 handles all four perfectly, because it matches the literal token and
weights it by inverse document frequency — rarity is a *feature* for BM25 and a
*problem* for dense retrieval. Conversely BM25 fails on "drugs that protect the
kidneys in diabetes" when the abstract says "renoprotective effects in T2DM",
because there is no lexical overlap at all.

`reports/retrieval_eval.csv` measures both failure modes on the gold set.

FUSION: Reciprocal Rank Fusion
------------------------------
    RRF(d) = sum over retrievers of  1 / (k + rank_r(d))

Score-based fusion would require normalising a BM25 score (unbounded, corpus
dependent) against a cosine similarity (bounded [-1,1]) — there is no principled
way to do that. RRF uses only *ranks*, so it needs no calibration. k=60 is the
value from the original paper; it damps the influence of the top rank enough
that a single retriever cannot dominate on its own.
"""
from __future__ import annotations

import pickle
import re

import numpy as np

from chunking import Chunk
from config import DENSE_MODEL, INDEX, RRF_K

_TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")


def tokenize(text: str) -> list[str]:
    """Lowercase, keep hyphens (so 'SGLT2-inhibitor' and 'HbA1c' survive)."""
    return _TOKEN.findall(text.lower())


# --------------------------------------------------------------------------- #
class BM25:
    """Okapi BM25, implemented rather than imported.

        score(q, d) = sum_t IDF(t) * f(t,d)*(k1+1) / (f(t,d) + k1*(1-b+b*|d|/avgdl))

    k1 controls term-frequency saturation (a word appearing 20 times is not
    20x more relevant than once); b controls length normalisation. Writing it
    out is a few lines and means you can answer "what does BM25 actually do?"
    with the formula rather than the package name.
    """

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs)
        self.doc_len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avgdl = float(self.doc_len.mean())
        self.vocab: dict[str, int] = {}
        postings: dict[int, dict[int, int]] = {}
        for di, doc in enumerate(docs):
            for t in doc:
                ti = self.vocab.setdefault(t, len(self.vocab))
                postings.setdefault(ti, {})
                postings[ti][di] = postings[ti].get(di, 0) + 1
        self.postings = postings
        # Robertson IDF with the +0.5 smoothing that keeps it positive for
        # terms appearing in more than half the corpus
        self.idf = np.zeros(len(self.vocab), dtype=np.float32)
        for ti, post in postings.items():
            df = len(post)
            self.idf[ti] = np.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = np.zeros(self.N, dtype=np.float32)
        for t in tokenize(query):
            ti = self.vocab.get(t)
            if ti is None:
                continue
            idf = self.idf[ti]
            for di, tf in self.postings[ti].items():
                denom = tf + self.k1 * (1 - self.b + self.b * self.doc_len[di] / self.avgdl)
                scores[di] += idf * tf * (self.k1 + 1) / denom
        idx = np.argpartition(-scores, min(top_k, self.N - 1))[:top_k]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx if scores[i] > 0]


# --------------------------------------------------------------------------- #
class DenseIndex:
    """Normalised embeddings + exact inner product.

    Exact search, not FAISS/HNSW: 11k chunks x 384 dims is a 17 MB matrix and a
    brute-force matmul takes ~3 ms. Approximate nearest neighbour is a latency
    optimisation that starts paying at ~1M vectors and costs recall; adding it
    here would be complexity with no measurable benefit. (P9 uses ANN, where
    the scale justifies it.)
    """

    def __init__(self, model_name: str = DENSE_MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        # Chunks average ~577 characters (~140 tokens); the model's default
        # window is 512. Transformer cost is quadratic in sequence length, so
        # padding every chunk to 512 was costing ~3x for zero benefit —
        # measured at 30 s per 64-chunk batch before, ~9 s after. Truncation is
        # only a risk for the whole_abstract strategy, where it is real and
        # noted in the chunking ablation.
        self.model.max_seq_length = 256
        self.model_name = model_name
        self.emb: np.ndarray | None = None

    def build(self, texts: list[str], batch_size: int = 64) -> None:
        self.emb = self.model.encode(
            texts, batch_size=batch_size, normalize_embeddings=True,
            show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    def encode_query(self, q: str) -> np.ndarray:
        # BGE models are trained with an asymmetric instruction prefix on the
        # QUERY side only. Omitting it costs several points of recall and is
        # the most common way people under-use these models.
        if "bge" in self.model_name.lower():
            q = "Represent this sentence for searching relevant passages: " + q
        return self.model.encode([q], normalize_embeddings=True,
                                 convert_to_numpy=True)[0].astype(np.float32)

    def search(self, query: str, top_k: int) -> list[tuple[int, float]]:
        v = self.encode_query(query)
        s = self.emb @ v                       # cosine, since both are unit-norm
        idx = np.argpartition(-s, min(top_k, len(s) - 1))[:top_k]
        idx = idx[np.argsort(-s[idx])]
        return [(int(i), float(s[i])) for i in idx]


# --------------------------------------------------------------------------- #
def rrf_fuse(*rankings: list[tuple[int, float]], k: int = RRF_K,
             weights: list[float] | None = None) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Input scores are ignored — only ranks matter."""
    weights = weights or [1.0] * len(rankings)
    acc: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for rank, (doc_id, _) in enumerate(ranking, start=1):
            acc[doc_id] = acc.get(doc_id, 0.0) + w / (k + rank)
    return sorted(acc.items(), key=lambda kv: -kv[1])


# --------------------------------------------------------------------------- #
class Reranker:
    """Cross-encoder reranking: the highest-ROI upgrade in a RAG pipeline.

    A bi-encoder (the dense index) embeds the query and the document
    *separately* — they never see each other, which is what makes the index
    precomputable and search O(1) in corpus size. A cross-encoder concatenates
    them into one sequence and runs full attention across the pair, so it can
    model term interactions the bi-encoder structurally cannot. The cost is
    that it must run at query time, once per candidate: O(candidates) forward
    passes.

    Hence the standard two-stage design used here: cheap recall-oriented
    retrieval to 50 candidates, expensive precision-oriented reranking to 5.
    """

    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model_name)

    def rerank(self, query: str, texts: list[str], ids: list[int],
               top_k: int) -> list[tuple[int, float]]:
        if not ids:
            return []
        scores = self.model.predict([(query, t) for t in texts])
        order = np.argsort(-np.asarray(scores))[:top_k]
        return [(ids[i], float(scores[i])) for i in order]


# --------------------------------------------------------------------------- #
def build_and_save(chunks: list[Chunk], strategy: str) -> None:
    bm25 = BM25([tokenize(c.text) for c in chunks])
    dense = DenseIndex()
    dense.build([c.text for c in chunks])
    with (INDEX / f"{strategy}.pkl").open("wb") as fh:
        pickle.dump({"chunks": chunks, "bm25": bm25, "emb": dense.emb,
                     "model": dense.model_name}, fh)


def load(strategy: str):
    with (INDEX / f"{strategy}.pkl").open("rb") as fh:
        d = pickle.load(fh)
    dense = DenseIndex(d["model"])
    dense.emb = d["emb"]
    return d["chunks"], d["bm25"], dense


def get_index(strategy: str, rebuild: bool = False):
    """Build-or-load. Embedding 11k chunks on CPU takes minutes, and three
    different scripts need the same index, so it is cached to disk."""
    from chunking import chunk_corpus, load_corpus
    path = INDEX / f"{strategy}.pkl"
    if path.exists() and not rebuild:
        return load(strategy)
    chunks = chunk_corpus(load_corpus(), strategy)
    print(f"    building index for '{strategy}' ({len(chunks):,} chunks) ...")
    build_and_save(chunks, strategy)
    return load(strategy)
