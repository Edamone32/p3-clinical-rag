"""Step 6 driver — run BOTH generators over the gold set and measure grounding.

This was the one item in HANDOFF.md 4.1 left un-run: `LLMGenerator` existed in
generate.py but nothing had ever called it, so no generation metric was
claimed. This script closes that gap with a small CPU model
(Qwen2.5-0.5B-Instruct, ~1GB download, no GPU/API key needed) and reports the
extractive generator alongside it as the faithfulness ceiling — the same
"designed-in comparison, not a single number" pattern as every other project
here.

Run:  python src/run_generation.py
      python src/run_generation.py --limit 20   # smoke test
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import index as IX
from chunking import load_corpus
from config import DEFAULT_STRATEGY, RERANK_MODEL, REPORTS, TOP_K_RERANK, TOP_K_RETRIEVE
from evaluate import load_goldset
from generate import IDF, ExtractiveGenerator, LLMGenerator, grounding_report


def retrieve_context(question: str, chunks, bm25, dense, reranker, k: int = TOP_K_RERANK) -> list[dict]:
    hy = IX.rrf_fuse(bm25.search(question, TOP_K_RETRIEVE),
                     dense.search(question, TOP_K_RETRIEVE))[:TOP_K_RETRIEVE]
    ids = [i for i, _ in hy]
    texts = [chunks[i].text for i in ids]
    rr = reranker.rerank(question, texts, ids, k)
    out = []
    for rank, (cid, score) in enumerate(rr):
        c = chunks[cid]
        out.append({"doc_id": c.doc_id, "text": c.parent_text, "year": c.year,
                    "url": c.url, "rank": rank, "rerank_score": float(score)})
    return out


def run_generator(name: str, gen, questions: list[dict], contexts_by_qid: dict, idf: IDF) -> pd.DataFrame:
    rows = []
    for q in questions:
        ctx = contexts_by_qid[q["qid"]]
        t0 = time.perf_counter()
        ans = gen.generate(q["question"], ctx)
        latency_ms = (time.perf_counter() - t0) * 1000
        rep = grounding_report(ans, idf)
        gold_cited = q["gold_doc_id"] in ans.citations if not ans.abstained else False
        rows.append({
            "qid": q["qid"], "stratum": q["stratum"], "generator": name,
            "abstained": ans.abstained, "latency_ms": latency_ms,
            "n_sentences": rep["n_sentences"], "supported_rate": rep["supported_rate"],
            "unsupported_rate": rep["unsupported_rate"], "mean_support": rep["mean_support"],
            "citation_validity": rep["citation_validity"], "cited_rate": rep["cited_rate"],
            "gold_doc_cited": gold_cited, "answer_len_chars": len(ans.text),
        })
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("generator")
    return pd.DataFrame({
        "n_questions": g.size(),
        "abstain_rate": g["abstained"].mean(),
        "mean_supported_rate": g["supported_rate"].mean(),
        "mean_unsupported_rate": g["unsupported_rate"].mean(),
        "mean_citation_validity": g["citation_validity"].mean(),
        "mean_cited_rate": g["cited_rate"].mean(),
        "gold_doc_cited_rate": g["gold_doc_cited"].mean(),
        "p50_latency_ms": g["latency_ms"].median(),
        "p95_latency_ms": g["latency_ms"].quantile(0.95),
    })


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="cap questions for a smoke test")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    args = ap.parse_args()

    gold = load_goldset()
    questions = [q for q in gold if q["answerable"]]
    if args.limit:
        questions = questions[:args.limit]
    print(f"{len(questions)} answerable questions\n")

    print("loading index + reranker ...")
    chunks, bm25, dense = IX.get_index(DEFAULT_STRATEGY)
    reranker = IX.Reranker(RERANK_MODEL)

    print("retrieving top-5 context per question ...")
    contexts_by_qid = {q["qid"]: retrieve_context(q["question"], chunks, bm25, dense, reranker)
                       for q in questions}

    print("building corpus IDF for the grounding score ...")
    idf = IDF([d["abstract"] for d in load_corpus()])

    print("running ExtractiveGenerator (the faithfulness ceiling) ...")
    ext = run_generator("extractive", ExtractiveGenerator(idf), questions, contexts_by_qid, idf)

    print(f"loading {args.model} for LLMGenerator (first run downloads the model) ...")
    llm_gen = LLMGenerator(model_id=args.model)
    print("running LLMGenerator ...")
    llm = run_generator("llm", llm_gen, questions, contexts_by_qid, idf)

    per_q = pd.concat([ext, llm], ignore_index=True)
    per_q.to_csv(REPORTS / "generation_per_question.csv", index=False)

    summary = summarise(per_q)
    summary.to_csv(REPORTS / "generation_summary.csv")

    print("\n" + "=" * 78)
    print(f"GENERATION EVAL — {args.model} vs. extractive ceiling, {len(questions)} questions")
    print("=" * 78)
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    by_stratum = per_q.groupby(["stratum", "generator"])["supported_rate"].mean().unstack()
    print("\nsupported_rate by stratum:")
    print(by_stratum.to_string(float_format=lambda v: f"{v:.4f}"))

    (REPORTS / "generation_summary.json").write_text(json.dumps({
        "model": args.model, "n_questions": len(questions),
        "backend": "real transformers model, CPU, run locally",
        "summary": summary.to_dict(orient="index"),
    }, indent=2, default=float))
    print(f"\nwrote {REPORTS}/generation_per_question.csv, generation_summary.{{csv,json}}")


if __name__ == "__main__":
    main()
