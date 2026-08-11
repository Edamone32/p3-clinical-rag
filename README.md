# P3 — Clinical Evidence Assistant: RAG with Abstention

**Real data.** 2,370 PubMed abstracts on cardiology and diabetes management,
fetched live via NCBI E-utilities. Hybrid BM25 + BGE dense retrieval fused by
Reciprocal Rank Fusion, a cross-encoder reranker, and — the point of the project —
an **abstention gate that refuses to answer when the corpus cannot support one**.

```bash
pip install -r requirements.txt
python src/ingest.py       # ~3 min, real PubMed fetch
python src/goldset.py      # build the 130-question evaluation set
python src/evaluate.py     # retriever comparison (first run builds the index, ~45 min CPU)
python src/abstain.py      # the abstention sweep
pytest tests/ -q           # 21 tests
```

All models are real and run locally: `BAAI/bge-small-en-v1.5` for dense
retrieval, `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking.

---

## Retrieval results — 100 answerable questions

| config | Recall@1 | **Recall@5** | Recall@10 | Recall@50 | MRR | nDCG@10 | p50 latency |
|---|---|---|---|---|---|---|---|
| BM25 only | 0.690 | 0.750 | 0.800 | 0.850 | 0.724 | 0.740 | 58 ms |
| dense only | 0.390 | 0.550 | 0.610 | 0.690 | 0.471 | 0.501 | 54 ms |
| hybrid (RRF) | 0.520 | 0.730 | 0.790 | 0.860 | 0.621 | 0.659 | 119 ms |
| **hybrid + reranker** | **0.670** | **0.810** | **0.840** | 0.860 | **0.733** | **0.758** | 2,746 ms |

**The reranker is the single highest-ROI component**: Recall@5 0.730 → 0.810 and
MRR 0.621 → 0.733, for a 23× latency cost. A bi-encoder embeds query and document
*separately* — they never see each other, which is what makes the index
precomputable. A cross-encoder concatenates them and runs full attention over the
pair, so it can model term interactions the bi-encoder structurally cannot. Hence
the two-stage design: cheap recall-oriented retrieval to 50, expensive
precision-oriented reranking to 5.

Whether 2.7 s is acceptable is a product decision. Note Recall@50 does **not**
improve (0.860 → 0.860) — reranking cannot add documents the retriever missed, it
only reorders. Everything above is capped by that 0.860.

---

## The hybrid argument, measured per query type

The gold set is stratified by **lexical overlap** — the fraction of a question's
content words that appear verbatim in its source document — so the two retrievers
can be compared where each is supposed to win.

| stratum | mean overlap | BM25 | dense | hybrid | hybrid+rerank |
|---|---|---|---|---|---|
| general | 0.769 | 1.000 | 0.750 | 1.000 | 1.000 |
| **lexical** | 0.688 | **1.000** | 0.667 | 0.833 | 0.967 |
| numeric | 0.559 | 0.800 | 0.650 | 0.900 | 0.950 |
| **semantic** | 0.198 | 0.300 | 0.233 | 0.333 | **0.433** |

**BM25 beats dense by +0.333 Recall@5 on the lexical stratum** — questions
containing drug names, acronyms and trial IDs. That is the argument for hybrid,
confirmed: dense embeddings encode *meaning*, which makes them bad at tokens whose
meaning is their identity. "SGLT2" lands near other cardiometabolic acronyms it is
not; "empagliflozin" gets shredded into subwords; "NCT01131676" has no semantics
at all. BM25 matches the literal token and weights it by inverse document
frequency — rarity is a *feature* for BM25 and a *problem* for dense retrieval.

### The half of the argument that did not hold

**On the semantic stratum, dense LOST to BM25 (0.233 vs 0.300).** The expectation
was the reverse. The cause is a flaw in how the questions were generated, and it
is worth stating rather than burying:

The semantic questions are built by paraphrasing a conclusion sentence through a
clinical synonym map and then extracting keywords, which produces things like
*"What does the evidence suggest about blood thinning treatment lowers sudden
brain blood-vessel blockage recurrence?"* — a keyword salad, not natural language.
Sentence embedding models are trained on fluent text and degrade on it; BM25 does
not care about fluency. So this stratum measures **robustness to degraded queries**
rather than semantic matching, which is not what it was designed to measure.

The fix is the thing this project cannot fully substitute for: **hand-written
paraphrases**. That is precisely the value a real hand-labelled gold set adds, and
finding the limitation by measurement rather than assuming the result is the point.

The reranker recovers most of it anyway — 0.333 → 0.433 on that stratum — because
a cross-encoder reads the pair and is far more robust to phrasing than either
first-stage retriever.

---

## The abstention gate — the reason this project exists

In a clinical setting a confident wrong answer is the failure mode that matters.
The gold set contains **30 hand-written out-of-scope questions** (oncology,
paediatrics, orthopaedics, psychiatry) that this corpus cannot answer. Without
them an abstention rate is meaningless: a system that never abstains looks perfect.

**Confidence = sigmoid(max cross-encoder rerank score over the top-5 context).**

| stratum | mean confidence |
|---|---|
| general | 0.991 |
| lexical | 0.977 |
| numeric | 0.704 |
| semantic | 0.278 |
| **unanswerable** | **0.087** |

Mean gap answerable − unanswerable: **+0.628**.
**AUC of confidence as a detector of answerability: 0.913.**

Why the reranker score and not dense cosine: every corpus has a nearest neighbour,
so cosine similarity to the closest chunk stays high even when the answer is
absent. The cross-encoder actually reads the pair and separates "this passage
answers the question" from "this passage is vaguely on-topic".

### The trade-off

| threshold | coverage | correct refusals | **unsupported-answer rate** |
|---|---|---|---|
| **0 (no gate)** | 100% | 0% | **40.0%** |
| 0.060 | 87% | 77% | 14.6% |
| **0.136 (chosen)** | **85%** | **83%** | **13.1%** |
| 0.287 | 79% | 90% | 7.7% |
| 0.437 | 72% | 97% | 4.6% |

*Unsupported-answer rate* = P(the system emits an answer that is not grounded in a
correct source) = (answers to unanswerable questions + answers where the gold
document never reached the context) / all questions.

**The gate cuts unsupported answers from 40.0% to 13.1% while still answering 85%
of the questions the corpus can actually answer.** Any threshold can drive one
number to zero; the engineering is in the curve, and the curve is the deliverable.

---

## Design decisions

**Reciprocal Rank Fusion**, `RRF(d) = Σ 1/(k + rank_r(d))`, k=60. Score-based
fusion would require normalising an unbounded BM25 score against a bounded cosine,
and there is no principled way to do that. RRF uses only ranks, so it needs no
calibration. `tests/` asserts it: scaling one retriever's scores by 10⁶ does not
change the fused order.

**BM25 is implemented, not imported** (`src/index.py`), so "what does BM25 do?" is
answerable with the formula rather than the package name — including what k₁
(term-frequency saturation) and b (length normalisation) control.

**Exact dense search, not FAISS.** 11k chunks × 384 dims is a 17 MB matrix and a
brute-force matmul takes ~3 ms. ANN is a latency optimisation that starts paying
around 10⁵–10⁶ vectors and costs recall. (P9 measures exactly that crossover and
finds ANN *slower* than exact at small scale.)

**BGE query prefix.** BGE models are trained with an asymmetric instruction prefix
on the query side only. Omitting it costs several points of recall and is the most
common way these models are under-used.

**`max_seq_length = 256`, not 512.** Chunks average 577 characters ≈ 140 tokens.
Transformer cost is quadratic in sequence length, so padding to 512 cost ~3× for
nothing — measured at 30 s per 64-chunk batch before, 18 s after.

**Chunking** — five strategies, ablated. Every chunk gets its document title
prepended: a mid-abstract chunk saying "the reduction was 1.2%" is meaningless
alone, and with the title attached the embedding knows what study it belongs to.

### Chunking ablation (hybrid + reranker, same 100 questions)

Run on a **700-document subsample** (all 100 gold documents + 600 distractors), so
absolute recall is higher than the 2,370-document table above. The *ranking* is the
point.

| strategy | chunks | Recall@1 | **Recall@5** | Recall@50 | MRR | nDCG@10 | **p50 latency** |
|---|---|---|---|---|---|---|---|
| whole_abstract | 700 | 0.640 | 0.770 | 0.930 | 0.709 | 0.736 | **5,119 ms** |
| fixed_256 | 5,511 | 0.710 | 0.860 | 0.920 | 0.777 | 0.812 | 1,227 ms |
| fixed_512 | 2,925 | 0.710 | 0.860 | 0.920 | 0.776 | 0.808 | 2,089 ms |
| sentence_window | 3,304 | 0.730 | 0.870 | 0.910 | 0.790 | 0.819 | 2,208 ms |
| **parent_child** | 6,298 | **0.740** | **0.900** | **0.930** | **0.809** | **0.839** | **1,178 ms** |

**Chunking is worth more than the reranker.** Recall@5 moves 0.770 → 0.900 across
strategies (+0.130); the reranker moved it 0.730 → 0.810 (+0.080). The default in
most tutorials — embed the whole document — is the **worst** option here.

**parent_child wins on every metric and is also the fastest**, which looks
contradictory until you see why: it indexes 273-character children, so the
cross-encoder reranks short texts. `whole_abstract` reranks 1,567-character
documents and pays 4.3× the latency for the worst accuracy. Retrieval precision and
reranking cost move together, and chunk size controls both.

`fixed_256` and `fixed_512` are indistinguishable (0.860 vs 0.860), so the
sensitivity is not to the *number* — it is to whether chunks respect sentence
boundaries and whether the retrieved unit is the same as the returned unit.

**The honest caveat:** `parent_child` returns the full parent to the generator, so
it wins on retrieval while handing the generator *more* text. This table measures
retrieval only. Whether the larger context helps or hurts generation is a separate
experiment that has not been run.

Reproduce with:
```bash
python src/evaluate.py --ablate-chunking --sample-docs 700   # ~25 min on CPU
```
`--sample-docs` keeps **every** gold document and shrinks only the distractor pool,
so all 100 questions survive. (A first attempt subsampled documents at random and
left 19 questions — an ablation across five strategies on 19 questions is noise.)

---

## Honest notes on the evaluation set

It is a **programmatically constructed silver set**, not hand-labelled. Questions
are derived from documents that are therefore known to be relevant; only the 30
out-of-scope probes are hand-written. This is stated beside every number because
"100 hand-labelled questions" is a claim an interviewer can check by asking how
long it took.

**v1 of this gold set was useless and had to be rebuilt.** It generated questions
from document titles, so every configuration — including plain BM25 — scored
Recall@5 = 0.99 and Recall@1 = 0.94. The evaluation could not distinguish any two
systems, which is worse than having none: it would have produced a confident,
meaningless number. v2 controls lexical overlap explicitly, and
`tests/test_rag.py::test_strata_respect_their_lexical_overlap_bands` is what stops
it regressing.

## Generation — measured 2026-08-11

Two generators (`src/generate.py`), run over all 100 answerable gold questions
with `src/run_generation.py`. The default `ExtractiveGenerator` selects
supporting sentences verbatim with `[PMID:…]` citations — it **cannot**
hallucinate, so it is the faithfulness ceiling, and "show me the sentences" is
often what a clinician wants anyway. `LLMGenerator` is a real, small (0.5B
parameter) instruction-tuned causal LM (`Qwen/Qwen2.5-0.5B-Instruct`, transformers,
CPU, no API key) with a citation-required prompt.

| | extractive (ceiling) | LLMGenerator (real, 0.5B, CPU) |
|---|---|---|
| Abstain rate | 0.0% | **49.0%** |
| Supported rate (grounding, lower bound) | 1.000 | **0.594** |
| Citation validity | 1.000 | **0.020** |
| Cited rate (answers with a `[PMID:…]` tag) | 0.750 | **0.000** |
| p50 / p95 latency | 1.7 ms / 2.9 ms | **54.7 s / 182.2 s** |

**The headline finding: a 0.5B model effectively cannot follow the citation-format
instruction.** It is not that citations are occasionally wrong — `cited_rate` is
0.000, meaning across all 100 answers not one sentence carried the required
`[PMID:…]` tag. `citation_validity` (2.0%) is not a contradiction: it is computed
over a looser regex (`PMID:\d+` anywhere in the raw text, without the brackets)
against a much smaller denominator (only the ~51% of answers that did not abstain,
and only when that loose pattern matched at all), so it is measuring a rarer,
weaker signal than `cited_rate`. Both numbers point the same way: **format
compliance, not factual content, is what a model this small fails at.**
`supported_rate` (0.594) — a lexical lower bound on faithfulness — is meaningfully
below the extractive ceiling but well above zero, meaning the model is often
saying roughly the right thing while simultaneously failing to cite it, which is
exactly the "confident but uncitable" failure mode this project was built to catch.

**Latency is the second finding.** p50 55s and p95 182s per question on CPU is not
close to production-viable; a larger model, quantisation, or a GPU would all help,
but the more basic fix — a citation-format check-and-retry loop, the same pattern
P8 uses for JSON — was not implemented here and is the obvious next step before
trying a bigger model.

Faithfulness is measured by IDF-weighted lexical grounding per answer sentence plus
a citation-validity check (does the cited PMID appear in the retrieved context?).
This is cheaper and fully deterministic compared to an LLM judge, and its
limitation is explicit: it under-credits correct paraphrase, so it is a **lower
bound** on faithfulness. An LLM judge has the opposite problem — its errors are
correlated with the generator's. No RAGAS numbers are claimed — RAGAS itself
needs an LLM judge, which was out of scope alongside everything else in this run.

## Known limitations

- Silver set, not gold (above), and the `semantic` stratum is measurably flawed.
- Single gold document per question. Several other abstracts in a 2,370-document
  corpus on one topic would often answer the same question; scoring them as misses
  makes the reported recall a lower bound.
- No RAGAS numbers (RAGAS needs an LLM judge, out of scope here). The lexical
  grounding score in its place is a stated lower bound, not a substitute.
- The 0.5B `LLMGenerator` was only tested with a single fixed prompt. It is not
  known whether a stricter prompt, few-shot citation examples, or constrained
  decoding would fix the format-compliance failure above, or whether it is a
  genuine capability floor for a model this small — that comparison has not
  been run.
- No QLoRA fine-tune. The plan called for one; it needs a GPU.
- 2.7 s p50 with the reranker is too slow for an interactive product. The standard
  fix is reranking fewer candidates (top-20 instead of top-50) and quantising the
  cross-encoder — both measurable with the harness already here.
