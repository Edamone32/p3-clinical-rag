"""Tests for the RAG pipeline.

The gold-set tests are the important ones. An evaluation set that cannot
distinguish two systems is worse than no evaluation set, and this project has
already been bitten by exactly that: v1 of the gold set built questions from
document titles, every configuration scored Recall@5 = 0.99, and the numbers
were meaningless. These tests are what stop it happening again.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import index as IX                                               # noqa: E402
from abstain import sigmoid, sweep                               # noqa: E402
from chunking import chunk_corpus, load_corpus                   # noqa: E402
from config import DATA                                          # noqa: E402
from generate import IDF, ExtractiveGenerator, grounding_report  # noqa: E402
from goldset import OVERLAP_BANDS, lexical_overlap, paraphrase   # noqa: E402


@pytest.fixture(scope="module")
def gold():
    p = DATA / "goldset.json"
    if not p.exists():
        pytest.skip("run src/goldset.py first")
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def docs():
    if not (DATA / "corpus.jsonl").exists():
        pytest.skip("run src/ingest.py first")
    return load_corpus()


# --------------------------------------------------------------- gold set ---
def test_strata_respect_their_lexical_overlap_bands(gold, docs):
    """The design of the evaluation set, asserted. If `semantic` questions drift
    above 0.30 overlap the hybrid comparison stops meaning anything."""
    by_id = {d["pmid"]: d["title"] + " " + d["abstract"] for d in docs}
    for q in gold:
        if not q["answerable"]:
            continue
        lo, hi = OVERLAP_BANDS[q["stratum"]]
        ov = lexical_overlap(q["question"], by_id[q["gold_doc_id"]])
        assert lo <= ov < hi, (q["qid"], q["stratum"], ov)


def test_lexical_and_semantic_strata_are_actually_different(gold):
    lex = [q["lexical_overlap"] for q in gold if q["stratum"] == "lexical"]
    sem = [q["lexical_overlap"] for q in gold if q["stratum"] == "semantic"]
    assert np.mean(lex) - np.mean(sem) > 0.3
    assert max(sem) < min(lex)


def test_unanswerable_questions_have_no_gold_document(gold):
    un = [q for q in gold if not q["answerable"]]
    assert len(un) >= 25
    assert all(q["gold_doc_id"] is None for q in un)


def test_every_answerable_question_points_at_a_real_document(gold, docs):
    ids = {d["pmid"] for d in docs}
    for q in gold:
        if q["answerable"]:
            assert q["gold_doc_id"] in ids


def test_at_most_one_question_per_document(gold):
    used = [q["gold_doc_id"] for q in gold if q["answerable"]]
    assert len(used) == len(set(used))


def test_paraphrase_actually_removes_the_original_terms():
    t = "type 2 diabetes and hypertension increase cardiovascular mortality"
    p = paraphrase(t).lower()
    for term in ["diabetes", "hypertension", "cardiovascular", "mortality"]:
        assert term not in p


# --------------------------------------------------------------- chunking ---
def test_every_chunk_carries_its_document_title(docs):
    for strat in ["fixed_256", "sentence_window", "parent_child"]:
        for c in chunk_corpus(docs[:20], strat)[:50]:
            assert c.text.startswith(c.title[:40]), strat


def test_parent_child_returns_more_context_than_it_indexes(docs):
    cs = chunk_corpus(docs[:20], "parent_child")
    assert all(len(c.parent_text) >= len(c.text) for c in cs)
    assert any(len(c.parent_text) > len(c.text) * 2 for c in cs)


def test_fixed_chunks_overlap_so_a_split_fact_survives(docs):
    cs = [c for c in chunk_corpus(docs[:5], "fixed_256")
          if c.doc_id == docs[0]["pmid"]]
    if len(cs) < 2:
        pytest.skip("document too short")
    tail = cs[0].text[-60:]
    assert any(tail[i:i + 20] in cs[1].text for i in range(0, 40, 5))


def test_whole_abstract_is_one_chunk_per_document(docs):
    cs = chunk_corpus(docs[:30], "whole_abstract")
    assert len(cs) == 30
    assert len({c.doc_id for c in cs}) == 30


# --------------------------------------------------------------- retrieval --
def test_bm25_ranks_a_rare_literal_token_first():
    corpus = ["the patient received metformin for glycaemic control",
              "the patient received a placebo tablet daily",
              "empagliflozin reduced cardiovascular death in this trial",
              "general discussion of diabetes management strategies"]
    bm = IX.BM25([IX.tokenize(c) for c in corpus])
    assert bm.search("empagliflozin", 3)[0][0] == 2


def test_bm25_idf_prefers_the_rare_term():
    corpus = ["patient " * 10 + " rareword"] + ["patient " * 10 for _ in range(50)]
    bm = IX.BM25([IX.tokenize(c) for c in corpus])
    assert bm.idf[bm.vocab["rareword"]] > bm.idf[bm.vocab["patient"]]


def test_rrf_uses_ranks_not_scores():
    """RRF exists because an unbounded BM25 score and a bounded cosine cannot be
    added without an arbitrary normalisation. Scaling one retriever's scores by
    1e6 must not change the fused order."""
    a = [(1, 1000.0), (2, 999.0), (3, 1.0)]
    b = [(1, 0.9), (2, 0.8), (3, 0.7)]
    scaled = [(i, s * 1e6) for i, s in a]
    assert IX.rrf_fuse(a, b) == IX.rrf_fuse(scaled, b)


def test_rrf_promotes_a_document_both_retrievers_like():
    a = [(1, 9), (2, 8), (3, 7)]
    b = [(3, 9), (4, 8), (1, 7)]
    assert IX.rrf_fuse(a, b)[0][0] in (1, 3)


def test_tokenizer_keeps_hyphens_and_alphanumerics():
    t = IX.tokenize("SGLT2-inhibitor lowered HbA1c by 1.2% (NCT01131676)")
    assert "sglt2-inhibitor" in t and "hba1c" in t and "nct01131676" in t


# ------------------------------------------------------- generation/abstain --
def test_the_extractive_generator_cannot_hallucinate(docs):
    idf = IDF([d["abstract"] for d in docs[:200]])
    ctx = [{"text": docs[0]["title"] + " " + docs[0]["abstract"], "rank": 0,
            "doc_id": docs[0]["pmid"], "url": docs[0]["url"],
            "year": docs[0]["year"]}]
    ans = ExtractiveGenerator(idf).generate("what did the study find?", ctx)
    body = re.sub(r"\[PMID:\d+\]", "", ans.text)
    for sent in body.split(". "):
        if len(sent) > 40:
            assert sent.strip().rstrip(".") in ctx[0]["text"]
    assert grounding_report(ans, idf)["supported_rate"] == 1.0


def test_a_fabricated_citation_is_detected(docs):
    from generate import Answer
    idf = IDF([d["abstract"] for d in docs[:200]])
    ctx = [{"text": "Metformin lowered HbA1c by 1.1 percent.", "rank": 0,
            "doc_id": "111", "url": "", "year": "2020"}]
    a = Answer(text="Metformin lowered HbA1c by 1.1 percent. [PMID:999]",
               citations=["999"], contexts=ctx)
    assert grounding_report(a, idf)["citation_validity"] == 0.0


def _fake_scores(n_ans=70, n_un=30, sep=True):
    import pandas as pd
    conf = (list(np.linspace(0.35, 1.0, n_ans)) + list(np.linspace(0.0, 0.3, n_un))
            if sep else list(np.linspace(0, 1, n_ans + n_un)))
    return pd.DataFrame({
        "qid": [f"q{i}" for i in range(n_ans + n_un)],
        "stratum": ["general"] * n_ans + ["unanswerable"] * n_un,
        "answerable": [True] * n_ans + [False] * n_un,
        "confidence": conf,
        "gold_in_context": [True] * n_ans + [False] * n_un,
    })


def test_abstention_sweep_is_monotone_in_the_threshold():
    s = sweep(_fake_scores())
    assert s["coverage"].is_monotonic_decreasing
    assert s["correct_refusal_rate"].is_monotonic_increasing
    assert s.iloc[0]["coverage"] == 1.0
    # The gate is `confidence >= tau`, so at tau = 1.0 a question whose
    # confidence is exactly 1.0 is still answered. Asserting == 0.0 here would
    # be asserting a strict inequality the code does not implement.
    assert s.iloc[-1]["coverage"] <= 1 / 70 + 1e-9


def test_a_perfect_confidence_signal_admits_a_perfect_operating_point():
    s = sweep(_fake_scores())
    perfect = s[(s["coverage"] == 1.0) & (s["correct_refusal_rate"] == 1.0)]
    assert len(perfect) > 0
    assert perfect.iloc[0]["unsupported_answer_rate"] == 0.0


def test_no_gate_answers_every_unanswerable_question():
    s = sweep(_fake_scores())
    row = s.iloc[0]
    assert row["correct_refusal_rate"] == 0.0
    assert row["unsupported_answer_rate"] == pytest.approx(30 / 100)


def test_sigmoid_maps_rerank_logits_into_zero_one():
    v = sigmoid(np.array([-20.0, 0.0, 20.0]))
    assert v[0] < 0.01 and v[1] == pytest.approx(0.5) and v[2] > 0.99
