"""Step 1 — build the corpus from PubMed. This is real data, fetched live.

NCBI E-utilities, two calls per topic:
  esearch  -> a list of PMIDs matching a query
  efetch   -> the full records for those PMIDs (XML)

Rate limits: 3 requests/second without an API key, 10 with one. Set NCBI_API_KEY
if you have one; the sleep below respects the unauthenticated limit otherwise.
Being polite to a public API is part of doing this properly — and 'how did you
handle rate limiting?' is a fair question about any scraping-adjacent project.

Run:  python src/ingest.py
"""
from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

from config import DATA, DOCS_PER_QUERY, EMAIL, NCBI_API_KEY, PUBMED_QUERIES

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SLEEP = 0.12 if NCBI_API_KEY else 0.36


def _get(endpoint: str, params: dict) -> bytes:
    params = {**params, "email": EMAIL, "tool": "placement-rag-project"}
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    url = f"{BASE}/{endpoint}?{urllib.parse.urlencode(params)}"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                time.sleep(SLEEP)
                return r.read()
        except Exception as e:                                  # noqa: BLE001
            if attempt == 3:
                raise
            # exponential backoff — NCBI returns 429 under load
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def search(query: str, retmax: int) -> list[str]:
    raw = _get("esearch.fcgi", {
        "db": "pubmed", "term": query, "retmax": retmax, "retmode": "json",
        # only records that actually have an abstract, and only recent ones —
        # a corpus of 1970s abstracts would answer today's questions wrongly
        "field": "title/abstract", "sort": "relevance",
        "datetype": "pdat", "mindate": "2015", "maxdate": "2026",
    })
    return json.loads(raw)["esearchresult"].get("idlist", [])


def _text(node) -> str:
    return "".join(node.itertext()).strip() if node is not None else ""


def fetch(pmids: list[str]) -> list[dict]:
    out = []
    for i in range(0, len(pmids), 100):                # efetch caps at ~200
        batch = pmids[i:i + 100]
        raw = _get("efetch.fcgi", {"db": "pubmed", "id": ",".join(batch),
                                   "retmode": "xml"})
        root = ET.fromstring(raw)
        for art in root.findall(".//PubmedArticle"):
            pmid = _text(art.find(".//PMID"))
            title = _text(art.find(".//ArticleTitle"))
            # Structured abstracts split into labelled sections (BACKGROUND,
            # METHODS, RESULTS, CONCLUSIONS). Keeping the labels is worth it:
            # a clinical answer should usually come from RESULTS or
            # CONCLUSIONS, not METHODS, and the label makes that filterable.
            parts = []
            for ab in art.findall(".//Abstract/AbstractText"):
                label = ab.get("Label")
                t = _text(ab)
                if t:
                    parts.append(f"{label}: {t}" if label else t)
            abstract = " ".join(parts)
            if len(abstract) < 200:                     # skip stubs
                continue
            journal = _text(art.find(".//Journal/Title"))
            year = _text(art.find(".//JournalIssue/PubDate/Year")) or \
                _text(art.find(".//JournalIssue/PubDate/MedlineDate"))[:4]
            mesh = [_text(m) for m in art.findall(".//MeshHeading/DescriptorName")]
            ptypes = [_text(p) for p in art.findall(".//PublicationType")]
            out.append({
                "pmid": pmid, "title": title, "abstract": abstract,
                "journal": journal, "year": year, "mesh": mesh,
                "publication_types": ptypes,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            })
    return out


def main() -> None:
    seen, docs = set(), []
    for q in PUBMED_QUERIES:
        ids = search(q, DOCS_PER_QUERY)
        new = [i for i in ids if i not in seen]
        seen.update(new)
        got = fetch(new)
        for d in got:
            d["seed_query"] = q
        docs.extend(got)
        print(f"  {q:48s} {len(ids):4d} hits -> {len(got):4d} usable "
              f"(corpus now {len(docs):,})")

    path = DATA / "corpus.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    chars = sum(len(d["abstract"]) for d in docs)
    n_rct = sum("Randomized Controlled Trial" in d["publication_types"] for d in docs)
    n_meta = sum("Meta-Analysis" in d["publication_types"] for d in docs)
    print(f"\n  {len(docs):,} abstracts, {chars / 1e6:.2f}M characters -> {path}")
    print(f"  evidence mix: {n_rct} RCTs, {n_meta} meta-analyses, "
          f"{len(docs) - n_rct - n_meta} other")
    years = [int(d["year"]) for d in docs if d["year"].isdigit()]
    if years:
        print(f"  publication years {min(years)}–{max(years)}, "
              f"median {sorted(years)[len(years) // 2]}")


if __name__ == "__main__":
    main()
