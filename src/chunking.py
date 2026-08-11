"""Step 2 — chunking. Five strategies, so the choice can be *measured*.

Chunking is the decision that most silently determines RAG quality, and it is
almost always left at a library default. The trade-off:

  too small  -> the chunk that matches the query lexically no longer contains
                the information needed to answer it. "Reduced HbA1c by 1.2%"
                is useless without the sentence naming the drug and the
                population.
  too large  -> the embedding is an average over several topics, so it is close
                to nothing in particular. Dense retrieval degrades, and the
                generator's context fills with irrelevant text (which measurably
                increases hallucination).

The five strategies here span that axis:

  whole_abstract  — one chunk per document. Maximum context, weakest embedding.
  fixed_256/512   — character windows with overlap. The naive default.
  sentence_window — chunk on sentence boundaries to a target size, never
                    splitting mid-sentence. Usually the best of the simple options.
  parent_child    — embed and retrieve small child chunks, but *return the
                    parent* to the generator. Gets precise retrieval and full
                    context at the same time; the extra cost is bookkeeping.

`src/evaluate.py --ablate-chunking` scores all five on the same question set.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass

from config import DATA


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str            # pmid
    text: str
    parent_text: str       # what the generator sees (== text unless parent_child)
    title: str
    year: str
    journal: str
    url: str
    position: int


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    """Deliberately regex-based rather than an NLP dependency.

    Known failure mode on this corpus: abbreviations like 'e.g.', 'i.v.',
    'vs.' and numeric ranges ('1.2 vs. 0.8%') cause false splits. That matters
    less than it looks because the sentence-window strategy re-joins sentences
    up to a target size, so a bad split usually lands inside the same chunk.
    If it did matter, the fix is pysbd or scispacy, not a longer regex.
    """
    return [s.strip() for s in _SENT.split(text) if s.strip()]


def load_corpus() -> list[dict]:
    with (DATA / "corpus.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _mk(doc: dict, text: str, parent: str, pos: int) -> Chunk:
    return Chunk(
        chunk_id=f"{doc['pmid']}:{pos}", doc_id=doc["pmid"], text=text,
        parent_text=parent, title=doc["title"], year=doc["year"],
        journal=doc["journal"], url=doc["url"], position=pos)


def chunk_corpus(docs: list[dict], strategy: str) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        # The title is prepended to every chunk. This is a cheap and
        # disproportionately effective trick: a mid-abstract chunk saying
        # "the reduction was 1.2%" is meaningless on its own, but with the
        # title attached the embedding knows what study it belongs to.
        head = f"{doc['title']}\n"
        body = doc["abstract"]

        if strategy == "whole_abstract":
            out.append(_mk(doc, head + body, head + body, 0))

        elif strategy.startswith("fixed_"):
            size = int(strategy.split("_")[1])
            step = size - size // 4          # 25% overlap so a fact split
            for i, start in enumerate(range(0, max(len(body), 1), step)):  # across
                piece = body[start:start + size]                          # a
                if len(piece) < 60:                                       # boundary
                    continue                                              # survives
                t = head + piece
                out.append(_mk(doc, t, t, i))

        elif strategy == "sentence_window":
            sents, buf, n, i = split_sentences(body), [], 0, 0
            for s in sents:
                buf.append(s)
                n += len(s)
                if n >= 420:
                    t = head + " ".join(buf)
                    out.append(_mk(doc, t, t, i))
                    i += 1
                    buf, n = buf[-1:], len(buf[-1])   # 1-sentence overlap
            if buf:
                t = head + " ".join(buf)
                out.append(_mk(doc, t, t, i))

        elif strategy == "parent_child":
            parent = head + body
            for i, s in enumerate(split_sentences(body)):
                if len(s) < 40:
                    continue
                # child is embedded/searched; parent is what gets returned
                out.append(_mk(doc, head + s, parent, i))

        else:
            raise ValueError(f"unknown chunking strategy: {strategy}")
    return out


def stats(chunks: list[Chunk]) -> dict:
    lens = [len(c.text) for c in chunks]
    return {
        "n_chunks": len(chunks),
        "n_docs": len({c.doc_id for c in chunks}),
        "chars_mean": sum(lens) / len(lens),
        "chars_p10": sorted(lens)[len(lens) // 10],
        "chars_p90": sorted(lens)[9 * len(lens) // 10],
        "chunks_per_doc": len(chunks) / len({c.doc_id for c in chunks}),
    }


if __name__ == "__main__":
    from config import CHUNK_STRATEGIES
    docs = load_corpus()
    print(f"{len(docs):,} documents\n")
    print(f"{'strategy':18s} {'chunks':>8s} {'per doc':>8s} {'mean chars':>11s} "
          f"{'p10':>7s} {'p90':>7s}")
    for s in CHUNK_STRATEGIES:
        st = stats(chunk_corpus(docs, s))
        print(f"{s:18s} {st['n_chunks']:>8,} {st['chunks_per_doc']:>8.1f} "
              f"{st['chars_mean']:>11.0f} {st['chars_p10']:>7d} {st['chars_p90']:>7d}")
