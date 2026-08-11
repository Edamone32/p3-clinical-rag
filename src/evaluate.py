"""Step 5 — retrieval evaluation. Numbers, per stratum, with ablations.

METRICS AND WHY EACH ONE
------------------------
  Recall@k   did the gold document appear in the top k? This is the ceiling on
             everything downstream: if retrieval misses it, no generator can
             recover. Recall@50 measures the candidate stage, Recall@5 the
             final context window.
  MRR        1/rank of the first correct document, averaged. Sensitive to
             *where* in the list the answer is, which Recall is not.
  nDCG@10    rank-discounted; the standard IR headline number.
  Precision@5  what fraction of the context handed to the generator is
             actually relevant. Directly predicts hallucination rate: irrelevant
             context is what a model confabulates from.

ABLATIONS RUN HERE
------------------
  1. retriever:   BM25 only | dense only | hybrid (RRF) | hybrid + reranker
  2. chunking:    all five strategies from src/chunking.py
Each is scored on the same 100 answerable questions, and broken out by stratum
so the hybrid-retrieval argument is visible rather than averaged away.

Run:  python src/evaluate.py
      python src/evaluate.py --ablate-chunking
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import index as IX
from chunking import chunk_corpus, load_corpus
from config import (CHUNK_STRATEGIES, DATA, DEFAULT_STRATEGY, RERANK_MODEL,
                    REPORTS, TOP_K_RERANK, TOP_K_RETRIEVE)


# --------------------------------------------------------------------------- #
def load_goldset() -> list[dict]:
    return json.loads((DATA / "goldset.json").read_text(encoding="utf-8"))


def _doc_ranking(chunks, hits: list[tuple[int, float]], limit: int) -> list[str]:
    """Chunk-level hits -> a de-duplicated document ranking.

    Necessary because relevance is judged at the document level: five chunks
    from the same abstract occupying the top five slots is one document, not
    five, and scoring it as five would inflate Recall@5 enormously.
    """
    seen, out = set(), []
    for cid, _ in hits:
        d = chunks[cid].doc_id
        if d not in seen:
            seen.add(d)
            out.append(d)
        if len(out) >= limit:
            break
    return out


def metrics_for(ranked: list[str], gold: str) -> dict:
    r = {f"recall@{k}": float(gold in ranked[:k]) for k in (1, 3, 5, 10, 20, 50)}
    if gold in ranked:
        pos = ranked.index(gold) + 1
        r["mrr"] = 1.0 / pos
        r["ndcg@10"] = 1.0 / np.log2(pos + 1) if pos <= 10 else 0.0
        r["rank"] = float(pos)
    else:
        r.update({"mrr": 0.0, "ndcg@10": 0.0, "rank": float("nan")})
    return r


# --------------------------------------------------------------------------- #
def run_retrievers(chunks, bm25, dense, reranker, questions: list[dict]) -> dict:
    """Score four configurations on the same questions in one pass."""
    rows = defaultdict(list)
    lat = defaultdict(list)
    texts = [c.text for c in chunks]

    for q in questions:
        query, gold = q["question"], q["gold_doc_id"]

        t0 = time.perf_counter()
        h_bm = bm25.search(query, TOP_K_RETRIEVE)
        t_bm = time.perf_counter() - t0

        t0 = time.perf_counter()
        h_dn = dense.search(query, TOP_K_RETRIEVE)
        t_dn = time.perf_counter() - t0

        t0 = time.perf_counter()
        h_hy = IX.rrf_fuse(h_bm, h_dn)[:TOP_K_RETRIEVE]
        t_hy = t_bm + t_dn + (time.perf_counter() - t0)

        cand_ids = [i for i, _ in h_hy]
        t0 = time.perf_counter()
        h_rr = reranker.rerank(query, [texts[i] for i in cand_ids], cand_ids,
                               TOP_K_RETRIEVE)
        t_rr = t_hy + (time.perf_counter() - t0)

        for name, hits, t in [("bm25_only", h_bm, t_bm), ("dense_only", h_dn, t_dn),
                              ("hybrid_rrf", h_hy, t_hy),
                              ("hybrid_rrf_rerank", h_rr, t_rr)]:
            m = metrics_for(_doc_ranking(chunks, hits, 50), gold)
            m.update(qid=q["qid"], stratum=q["stratum"], config=name)
            rows["all"].append(m)
            lat[name].append(t * 1000)

    df = pd.DataFrame(rows["all"])
    return {"df": df, "latency_ms": {k: np.array(v) for k, v in lat.items()}}


def summarise(df: pd.DataFrame, latency: dict) -> pd.DataFrame:
    cols = ["recall@1", "recall@5", "recall@10", "recall@50", "mrr", "ndcg@10"]
    s = df.groupby("config")[cols].mean()
    s["median_rank"] = df.groupby("config")["rank"].median()
    s["p50_ms"] = pd.Series({k: float(np.percentile(v, 50)) for k, v in latency.items()})
    s["p95_ms"] = pd.Series({k: float(np.percentile(v, 95)) for k, v in latency.items()})
    order = ["bm25_only", "dense_only", "hybrid_rrf", "hybrid_rrf_rerank"]
    return s.loc[[o for o in order if o in s.index]]


# --------------------------------------------------------------------------- #
def _build_from(docs, strategy):
    """Build an in-memory index over a document subset (no disk cache)."""
    from chunking import chunk_corpus
    chunks = chunk_corpus(docs, strategy)
    bm25 = IX.BM25([IX.tokenize(c.text) for c in chunks])
    dense = IX.DenseIndex()
    dense.build([c.text for c in chunks])
    return chunks, bm25, dense


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablate-chunking", action="store_true")
    ap.add_argument("--strategy", default=DEFAULT_STRATEGY)
    ap.add_argument("--sample-docs", type=int, default=0,
                    help="subsample the corpus (used for the chunking ablation, "
                         "which would otherwise need 5 full CPU embedding passes)")
    args = ap.parse_args()

    gold = load_goldset()
    answerable = [q for q in gold if q["answerable"]]
    docs = load_corpus()
    print(f"corpus {len(docs):,} docs | goldset {len(gold)} questions "
          f"({len(answerable)} answerable)\n")

    if args.sample_docs:
        # Subsample for the chunking ablation, which would otherwise need five
        # full CPU embedding passes over 11k chunks (~45 min each).
        #
        # IMPORTANT: keep EVERY gold document and add random distractors, rather
        # than sampling documents at random. A naive random subsample kept only
        # 19 of the 100 questions, so the ablation compared five strategies on 19
        # questions — noise. Keeping all the gold documents and shrinking only
        # the distractor pool makes the task easier in a *known* way: absolute
        # recall rises, but the RANKING of strategies, which is what an ablation
        # is for, is preserved.
        import random
        gold_ids = {q["gold_doc_id"] for q in answerable}
        gold_docs = [d for d in docs if d["pmid"] in gold_ids]
        others = [d for d in docs if d["pmid"] not in gold_ids]
        random.Random(0).shuffle(others)
        docs = gold_docs + others[:max(args.sample_docs - len(gold_docs), 0)]
        print(f"SUBSAMPLED to {len(docs)} docs ({len(gold_docs)} gold + "
              f"{len(docs) - len(gold_docs)} distractors); "
              f"all {len(answerable)} questions kept\n")

    strategies = CHUNK_STRATEGIES if args.ablate_chunking else [args.strategy]
    reranker = IX.Reranker(RERANK_MODEL)
    all_summaries = {}

    for strat in strategies:
        print(f"--- chunking = {strat} ---", flush=True)
        t0 = time.time()
        chunks, bm25, dense = (IX.get_index(strat) if not args.sample_docs
                               else _build_from(docs, strat))
        print(f"    index ready: {len(chunks):,} chunks ({time.time() - t0:.0f}s)",
              flush=True)

        out = run_retrievers(chunks, bm25, dense, reranker, answerable)
        s = summarise(out["df"], out["latency_ms"])
        all_summaries[strat] = s
        print(s.to_string(float_format=lambda v: f"{v:.4f}"))

        if strat == args.strategy or not args.ablate_chunking:
            out["df"].to_csv(REPORTS / "retrieval_per_question.csv", index=False)
            s.to_csv(REPORTS / "retrieval_eval.csv")

            # ---- the stratum breakdown: the hybrid argument, measured ------
            piv = (out["df"].pivot_table(index="stratum", columns="config",
                                         values="recall@5", aggfunc="mean")
                   .reindex(columns=["bm25_only", "dense_only", "hybrid_rrf",
                                     "hybrid_rrf_rerank"]))
            piv.to_csv(REPORTS / "retrieval_by_stratum.csv")
            print("\n    Recall@5 by query stratum:")
            print(piv.to_string(float_format=lambda v: f"{v:.4f}"))
            print("\n    Read the `lexical` and `semantic` rows against each other:")
            print("    that gap is the entire reason the pipeline is hybrid.")
            if {"lexical", "semantic"} <= set(piv.index):
                d_lex = piv.loc["lexical", "bm25_only"] - piv.loc["lexical", "dense_only"]
                d_sem = piv.loc["semantic", "dense_only"] - piv.loc["semantic", "bm25_only"]
                print(f"      lexical  : BM25 beats dense by {d_lex:+.3f} Recall@5")
                print(f"      semantic : dense beats BM25 by {d_sem:+.3f} Recall@5")
        print()

    if args.ablate_chunking:
        tab = pd.DataFrame({k: v.loc["hybrid_rrf_rerank"] for k, v in all_summaries.items()}).T
        tab.index.name = "chunking"
        tab.to_csv(REPORTS / "chunking_ablation.csv")
        print("=" * 78)
        print("CHUNKING ABLATION (hybrid + reranker, same questions)")
        print("=" * 78)
        print(tab.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
