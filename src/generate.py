"""Step 6 — answer synthesis with mandatory citations.

TWO GENERATORS
--------------
`ExtractiveGenerator` (default, always available, zero cost)
    Selects the sentences from the reranked context that best support the
    question and returns them verbatim with a [PMID] citation attached to each.
    It cannot hallucinate — every token it emits came from a retrieved
    abstract — so it is the faithfulness *ceiling* against which the generative
    path is measured. In a clinical setting this is not a toy: "show me the
    sentences" is what a clinician often wants anyway.

`LLMGenerator` (optional)
    A small instruction-tuned causal LM with a strict citation-required prompt.
    Fluent, and capable of synthesising across sources, at the cost of being
    able to invent things. Enabled with --llm; the model is configurable and
    runs on CPU. If it is not installed the pipeline falls back to extractive
    and says so, rather than silently changing what it measured.

MEASURING FAITHFULNESS WITHOUT A JUDGE MODEL
--------------------------------------------
RAGAS and similar frameworks use an LLM as a judge. That is the right tool when
you have one, but it has two problems worth naming in an interview: it costs a
model call per claim, and its own errors are correlated with the generator's
(same failure modes, same blind spots). The grounding score implemented here is
cheaper and fully deterministic:

    for each sentence of the answer:
        support = max over retrieved chunks of  IDF-weighted token overlap
    supported if support >= tau

It under-credits correct paraphrase — it is a *lexical* measure — so treat it
as a lower bound on faithfulness, not a substitute for human review. Stating
that limitation is the point; a metric whose failure mode you cannot describe
is not an evaluation.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from index import tokenize

STOP = set("""a an the of in on for to with and or is are was were be been being
by as at from that this these those it its we our their they which who what how
when where than then also may might can could should would will shall not no""".split())


# --------------------------------------------------------------------------- #
@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    abstained: bool = False
    abstain_reason: str | None = None
    confidence: float = 0.0
    contexts: list[dict] = field(default_factory=list)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 25]


class IDF:
    """Corpus IDF, used to weight the overlap so that matching 'empagliflozin'
    counts far more than matching 'patients'."""

    def __init__(self, docs: list[str]):
        n = len(docs)
        df: dict[str, int] = {}
        for d in docs:
            for t in set(tokenize(d)):
                df[t] = df.get(t, 0) + 1
        self.idf = {t: math.log(1 + n / (c + 1)) for t, c in df.items()}
        self.default = math.log(1 + n)

    def weight(self, t: str) -> float:
        return self.idf.get(t, self.default)

    def overlap(self, a: str, b: str) -> float:
        """IDF-weighted recall of a's content tokens inside b, in [0, 1]."""
        ta = [t for t in tokenize(a) if t not in STOP]
        if not ta:
            return 0.0
        tb = set(tokenize(b))
        num = sum(self.weight(t) for t in ta if t in tb)
        den = sum(self.weight(t) for t in ta)
        return num / den if den else 0.0


# --------------------------------------------------------------------------- #
class ExtractiveGenerator:
    def __init__(self, idf: IDF, max_sentences: int = 4):
        self.idf = idf
        self.max_sentences = max_sentences

    def generate(self, question: str, contexts: list[dict]) -> Answer:
        scored = []
        for c in contexts:
            for s in _sentences(c["text"]):
                # score = how much of the question this sentence covers,
                # boosted slightly by the rank of the chunk it came from
                sc = self.idf.overlap(question, s) + 0.15 / (1 + c["rank"])
                scored.append((sc, s, c["doc_id"], c["url"]))
        scored.sort(key=lambda t: -t[0])

        picked, seen = [], set()
        for sc, s, doc, url in scored:
            key = s[:80]
            if key in seen:
                continue
            seen.add(key)
            picked.append((s, doc, url))
            if len(picked) >= self.max_sentences:
                break

        if not picked:
            return Answer(text="", abstained=True, abstain_reason="no context")
        body = " ".join(f"{s} [PMID:{doc}]" for s, doc, _ in picked)
        return Answer(text=body, citations=[d for _, d, _ in picked],
                      contexts=contexts)


# --------------------------------------------------------------------------- #
CITATION_PROMPT = """You are a clinical evidence assistant. Answer ONLY from the \
numbered sources below.

RULES
1. Every factual sentence must end with a citation in the form [PMID:xxxxxxx].
2. If the sources do not contain the answer, reply exactly: INSUFFICIENT EVIDENCE
3. Do not add facts, doses, or numbers that are not in the sources.
4. Be concise: at most four sentences.

SOURCES
{sources}

QUESTION: {question}

ANSWER:"""


class LLMGenerator:
    """Optional. Loads a small instruction-tuned model via transformers."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct",
                 max_new_tokens: int = 180):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        self.model.eval()
        self.max_new_tokens = max_new_tokens
        self.model_id = model_id

    def generate(self, question: str, contexts: list[dict]) -> Answer:
        import torch
        src = "\n\n".join(
            f"[{i + 1}] PMID:{c['doc_id']} ({c['year']}) {c['text'][:900]}"
            for i, c in enumerate(contexts))
        prompt = CITATION_PROMPT.format(sources=src, question=question)
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt")
        # transformers >=4.49 can return a BatchEncoding here instead of a bare
        # tensor depending on the tokenizer's chat template config; normalise.
        if not hasattr(ids, "shape"):
            ids = ids["input_ids"]
        with torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=self.max_new_tokens,
                                      do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
        if "INSUFFICIENT EVIDENCE" in text.upper():
            return Answer(text=text, abstained=True,
                          abstain_reason="model declared insufficient evidence",
                          contexts=contexts)
        cites = re.findall(r"PMID:(\d+)", text)
        return Answer(text=text, citations=cites, contexts=contexts)


# --------------------------------------------------------------------------- #
def grounding_report(answer: Answer, idf: IDF, tau: float = 0.55) -> dict:
    """Per-sentence grounding + citation validity."""
    if answer.abstained or not answer.text:
        return {"n_sentences": 0, "supported_rate": float("nan"),
                "unsupported_rate": float("nan"), "mean_support": float("nan"),
                "citation_validity": float("nan"), "cited_rate": float("nan")}
    ctx = [c["text"] for c in answer.contexts]
    retrieved_ids = {c["doc_id"] for c in answer.contexts}
    sents = _sentences(answer.text) or [answer.text]
    sup = [max((idf.overlap(re.sub(r"\[PMID:\d+\]", "", s), c) for c in ctx),
               default=0.0) for s in sents]
    cited = [bool(re.search(r"\[PMID:\d+\]", s)) for s in sents]
    valid = [c in retrieved_ids for c in answer.citations]
    return {
        "n_sentences": len(sents),
        "supported_rate": float(np.mean([v >= tau for v in sup])),
        "unsupported_rate": float(np.mean([v < tau for v in sup])),
        "mean_support": float(np.mean(sup)),
        # a citation pointing at a PMID that was never retrieved is a
        # fabricated citation — the specific failure mode that makes RAG
        # dangerous in a clinical setting
        "citation_validity": float(np.mean(valid)) if valid else 0.0,
        "cited_rate": float(np.mean(cited)),
    }
