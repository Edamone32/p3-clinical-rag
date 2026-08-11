"""Step 7 — the abstention gate. This is the point of the whole project.

THE ARGUMENT
------------
In a clinical setting a confident wrong answer is worse than no answer. A
system that answers every question, including the 30 in the gold set about
oncology and orthopaedics that this corpus knows nothing about, will produce
30 fluent, well-cited, completely wrong answers. Fluency is not evidence.

THE GATE
--------
    confidence = sigmoid(max cross-encoder rerank score over the top-k context)
    if confidence < tau:  refuse

Why the reranker score and not the dense cosine: cosine similarity between a
query and *its nearest neighbour in a corpus that does not contain the answer*
is still high — every corpus has a nearest neighbour, and dense scores are
poorly separated near the top. The cross-encoder actually reads the pair and
scores relevance directly, so its output separates "this passage answers the
question" from "this passage is vaguely on-topic" far better. The separation is
measured below (`score distribution by stratum`), not assumed.

THE HEADLINE METRIC
-------------------
    unsupported-answer rate
        = P(the system emits an answer that is not grounded in a correct source)
        = (answers to unanswerable questions + answers where the gold document
           was not in the retrieved context) / total questions

Reporting it against coverage — the fraction of answerable questions still
answered — is the whole trade-off. Any abstention threshold can drive one to
zero; the engineering is in the curve.

Run:  python src/abstain.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import index as IX
from chunking import chunk_corpus, load_corpus
from config import (DEFAULT_STRATEGY, RERANK_MODEL, REPORTS, TOP_K_RERANK,
                    TOP_K_RETRIEVE)
from evaluate import load_goldset


def sigmoid(x: np.ndarray | float):
    return 1 / (1 + np.exp(-np.asarray(x, dtype=float)))


def score_all(strategy: str = DEFAULT_STRATEGY) -> pd.DataFrame:
    """Run the full retrieval stack over every gold question and record, per
    question, the reranker confidence and whether the gold document made it
    into the top-k context."""
    chunks, bm25, dense = IX.get_index(strategy)
    reranker = IX.Reranker(RERANK_MODEL)
    texts = [c.text for c in chunks]

    rows = []
    for q in load_goldset():
        hy = IX.rrf_fuse(bm25.search(q["question"], TOP_K_RETRIEVE),
                         dense.search(q["question"], TOP_K_RETRIEVE))[:TOP_K_RETRIEVE]
        ids = [i for i, _ in hy]
        rr = reranker.rerank(q["question"], [texts[i] for i in ids], ids, TOP_K_RERANK)
        ctx_docs = [chunks[i].doc_id for i, _ in rr]
        top = rr[0][1] if rr else -20.0
        rows.append({
            "qid": q["qid"], "stratum": q["stratum"], "answerable": q["answerable"],
            "raw_rerank_score": float(top),
            "confidence": float(sigmoid(top)),
            "gold_in_context": bool(q["gold_doc_id"] in ctx_docs) if q["answerable"] else False,
            "top_doc": ctx_docs[0] if ctx_docs else None,
        })
    return pd.DataFrame(rows)


def sweep(df: pd.DataFrame) -> pd.DataFrame:
    n_ans = int(df["answerable"].sum())
    n_un = int((~df["answerable"]).sum())
    out = []
    for tau in np.round(np.concatenate([[0.0], np.linspace(0.01, 0.99, 40), [1.0]]), 4):
        answer = df["confidence"] >= tau
        a_ans = answer & df["answerable"]
        a_un = answer & ~df["answerable"]
        # an answer is "unsupported" if the question was unanswerable, or the
        # gold document never reached the generator's context
        unsupported = int(a_un.sum() + (a_ans & ~df["gold_in_context"]).sum())
        out.append({
            "tau": float(tau),
            "coverage": float(a_ans.sum() / n_ans),
            "answered_total": int(answer.sum()),
            "correct_refusal_rate": float((~answer & ~df["answerable"]).sum() / n_un),
            "wrong_refusal_rate": float((~answer & df["answerable"]).sum() / n_ans),
            "unsupported_answer_rate": unsupported / len(df),
            "grounded_answer_rate": float((a_ans & df["gold_in_context"]).sum()
                                          / max(int(answer.sum()), 1)),
        })
    return pd.DataFrame(out)


def main() -> None:
    df = score_all()
    df.to_csv(REPORTS / "abstain_per_question.csv", index=False)

    print("confidence distribution by stratum "
          "(the gate only works if these separate):")
    g = df.groupby("stratum")["confidence"].describe()[["count", "mean", "25%", "50%", "75%"]]
    print(g.to_string(float_format=lambda v: f"{v:.4f}"))
    sep = (df.loc[df["answerable"], "confidence"].mean()
           - df.loc[~df["answerable"], "confidence"].mean())
    print(f"\nmean confidence gap answerable - unanswerable = {sep:+.4f}")

    # AUC of confidence as a detector of answerability — the cleanest single
    # number for "does this gate work at all?"
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(df["answerable"].astype(int), df["confidence"])
    print(f"AUC of confidence for detecting answerability = {auc:.4f}")

    s = sweep(df)
    s.to_csv(REPORTS / "abstention_sweep.csv", index=False)

    print("\n" + "=" * 78)
    print("COVERAGE / FAITHFULNESS TRADE-OFF")
    print("=" * 78)
    show = s.iloc[np.linspace(0, len(s) - 1, 14).astype(int)]
    print(show[["tau", "coverage", "correct_refusal_rate",
                "unsupported_answer_rate", "grounded_answer_rate"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    no_gate = s.iloc[0]
    # operating point: the smallest tau that keeps >=85% coverage
    ok = s[s["coverage"] >= 0.85]
    chosen = ok.iloc[-1] if len(ok) else s.iloc[len(s) // 2]
    print("\n" + "-" * 78)
    print(f"no gate (tau=0)      : coverage {no_gate['coverage']:.0%}  "
          f"unsupported-answer rate {no_gate['unsupported_answer_rate']:.1%}  "
          f"correct refusals {no_gate['correct_refusal_rate']:.0%}")
    print(f"chosen (tau={chosen['tau']:.3f})   : coverage {chosen['coverage']:.0%}  "
          f"unsupported-answer rate {chosen['unsupported_answer_rate']:.1%}  "
          f"correct refusals {chosen['correct_refusal_rate']:.0%}")
    drop = (no_gate["unsupported_answer_rate"] - chosen["unsupported_answer_rate"])
    print(f"\n>>> the gate removes {drop:.1%} of all questions from the "
          f"'answered but unsupported' bucket,")
    print(f"    at the cost of {no_gate['coverage'] - chosen['coverage']:.1%} "
          f"coverage on questions the corpus CAN answer.")

    (REPORTS / "abstention_summary.json").write_text(json.dumps({
        "confidence_auc_answerability": float(auc),
        "no_gate": no_gate.to_dict(),
        "chosen": chosen.to_dict(),
    }, indent=2))


if __name__ == "__main__":
    main()
