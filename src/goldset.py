"""Step 4 — build the evaluation set. This is the most valuable file in P3.

HONESTY NOTE, UP FRONT
----------------------
This is a **programmatically constructed silver set**, not a hand-labelled gold
set. Questions are derived from documents whose identity is therefore known to
be relevant; the out-of-scope probes are hand-written. That is stated in the
README and beside every reported number, because "100 hand-labelled questions"
is a claim an interviewer can check by asking how long it took you.

WHAT WENT WRONG IN THE FIRST VERSION, AND WHY IT MATTERS
---------------------------------------------------------
v1 built each question from the source document's TITLE. Every configuration
scored Recall@5 = 0.99 and Recall@1 = 0.94, including plain BM25 — because the
question contained a near-verbatim string from the document, so retrieval was
string matching. The evaluation could not distinguish any two systems, which
makes it worse than useless: it would have produced a confident, meaningless
number for a resume.

v2 (this file) fixes it by controlling **lexical overlap** explicitly. For every
candidate question the fraction of its content tokens that appear verbatim in
the source document is measured, and the question is only accepted into a
stratum if that fraction falls in the stratum's target band:

    lexical    overlap >= 0.60   the query shares rare literal tokens
                                 (drug names, trial IDs)  -> BM25 should win
    semantic   overlap <= 0.30   the same information need with every
                                 distinctive token paraphrased away
                                 -> dense retrieval should win
    numeric    contains a specific quantity (dose, %, threshold)
    general    unconstrained

Reporting mean overlap per stratum (printed below) makes the design checkable
rather than a claim. A single averaged Recall@5 hides the entire hybrid-retrieval
argument; this is what lets `src/evaluate.py` show it.

  unanswerable  30 hand-written clinical questions on topics the corpus does not
                cover (oncology, paediatrics, orthopaedics, psychiatry). There is
                no correct answer, so the only correct behaviour is to abstain.
                Without this stratum an abstention rate is meaningless — a system
                that never abstains looks perfect.

Run:  python src/goldset.py
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter

from chunking import load_corpus
from config import DATA, SEED

STOP = set("""a an the of in on for to with and or is are was were be been being by as at
from that this these those it its we our their they which who what how when where than
then also may might can could should would will shall not no more most less least
patients patient study studies trial trials results result reported showed show
associated compared comparison group groups effect effects outcome outcomes
significant significantly analysis data using used based""".split())

# Paraphrase map for the `semantic` stratum: replace each clinical term with a
# lay/expanded form sharing no word stem, so lexical overlap genuinely collapses.
SYNONYMS = {
    "type 2 diabetes mellitus": "adult-onset high blood sugar disease",
    "type 2 diabetes": "adult-onset high blood sugar disease",
    "diabetes mellitus": "high blood sugar disease",
    "diabetes": "high blood sugar disease",
    "t2dm": "adult-onset high blood sugar disease",
    "hba1c": "the three-month average blood sugar marker",
    "glycemic control": "keeping blood sugar in range",
    "glycaemic control": "keeping blood sugar in range",
    "myocardial infarction": "heart attack",
    "hypertension": "raised arterial pressure",
    "blood pressure": "arterial pressure",
    "atrial fibrillation": "an irregular fast heart rhythm",
    "anticoagulation": "blood thinning treatment",
    "anticoagulant": "blood thinner",
    "heart failure": "a weakly pumping heart",
    "ejection fraction": "the share of blood pushed out per beat",
    "nephropathy": "kidney damage",
    "renal": "kidney",
    "kidney disease": "damaged kidneys",
    "retinopathy": "damage to the back of the eye",
    "hypoglycemia": "dangerously low blood sugar",
    "hypoglycaemia": "dangerously low blood sugar",
    "statin": "cholesterol lowering tablet",
    "ldl cholesterol": "the harmful blood fat",
    "cholesterol": "blood fat",
    "cardiovascular": "relating to the heart and vessels",
    "mortality": "risk of dying",
    "efficacy": "how well it works",
    "adverse events": "unwanted side effects",
    "randomized controlled trial": "a study assigning treatment by chance",
    "meta-analysis": "a pooled summary of many studies",
    "insulin": "the blood-sugar-lowering hormone injection",
    "obesity": "excess body weight",
    "weight loss": "shedding body mass",
    "stroke": "a sudden brain blood-vessel blockage",
    "screening": "routine checking of people without symptoms",
    "inflammation": "swelling of tissue",
}

DRUG_PAT = re.compile(
    r"\b(empagliflozin|dapagliflozin|canagliflozin|ertugliflozin|semaglutide|"
    r"liraglutide|dulaglutide|tirzepatide|exenatide|metformin|sitagliptin|"
    r"linagliptin|saxagliptin|pioglitazone|glimepiride|glargine|degludec|"
    r"apixaban|rivaroxaban|edoxaban|dabigatran|warfarin|ticagrelor|clopidogrel|"
    r"prasugrel|atorvastatin|rosuvastatin|simvastatin|ezetimibe|evolocumab|"
    r"alirocumab|inclisiran|sacubitril|valsartan|spironolactone|finerenone|"
    r"bisoprolol|amlodipine|lisinopril|losartan|colchicine|aspirin)\b", re.I)
ACRONYM_PAT = re.compile(r"\b(SGLT2|GLP-1|DPP-4|HFrEF|HFpEF|MACE|eGFR|UACR|"
                         r"NT-proBNP|LDL-C|CKD|CVD|ASCVD|NYHA|CGM|BMI)\b")
NCT_PAT = re.compile(r"\bNCT\d{6,}\b")
NUM_PAT = re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|mg|mmHg|mmol/L|mg/dL|kg|units|"
                     r"weeks|months|years)\b")
TOKEN = re.compile(r"[a-z0-9][a-z0-9\-]*")


def content_tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower())
            if t not in STOP and len(t) > 2]


def lexical_overlap(question: str, doc_text: str) -> float:
    """Fraction of the question's content tokens that appear in the document.

    This is the knob that makes the strata mean something. It is deliberately
    the same tokenisation BM25 uses (`src/index.py`), so 'overlap' here is
    exactly 'what BM25 can match on'.
    """
    q = content_tokens(question)
    if not q:
        return 0.0
    d = set(TOKEN.findall(doc_text.lower()))
    return sum(t in d for t in q) / len(q)


def _conclusion(abstract: str) -> str | None:
    m = re.search(r"(CONCLUSION[S]?|INTERPRETATION)\s*:\s*(.+?)(?:[A-Z]{4,}\s*:|$)",
                  abstract, re.S)
    return m.group(2).strip() if m else None


def _results(abstract: str) -> str | None:
    m = re.search(r"(RESULTS?|FINDINGS)\s*:\s*(.+?)(?:[A-Z]{4,}\s*:|$)", abstract, re.S)
    return m.group(2).strip() if m else None


def paraphrase(text: str) -> str:
    out = text
    for k in sorted(SYNONYMS, key=len, reverse=True):
        out = re.compile(re.escape(k), re.I).sub(SYNONYMS[k], out)
    return out


def _key_phrase(text: str, n: int = 6) -> str:
    """The n rarest-looking content words, in their original order — a crude
    but effective way to get the distinctive part of a sentence without a
    keyword-extraction dependency."""
    toks = content_tokens(text)
    seen, out = set(), []
    for t in toks:
        if t not in seen and len(t) > 4:
            seen.add(t)
            out.append(t)
        if len(out) >= n:
            break
    return " ".join(out)


UNANSWERABLE = [
    "What is the recommended first-line chemotherapy for stage III colon cancer?",
    "How is neonatal jaundice managed in a term infant?",
    "What is the surgical approach for an anterior cruciate ligament tear in athletes?",
    "Which antipsychotic has the lowest risk of tardive dyskinesia in schizophrenia?",
    "What is the standard antibiotic regimen for community-acquired pneumonia in children?",
    "How should acute appendicitis be diagnosed in pregnancy?",
    "What is the evidence for cognitive behavioural therapy in post-traumatic stress disorder?",
    "Which biologic is preferred for moderate-to-severe plaque psoriasis?",
    "What is the management of a displaced femoral neck fracture in an 80-year-old?",
    "How is a multiple sclerosis relapse treated acutely?",
    "What are the diagnostic criteria for coeliac disease in adults?",
    "Which vaccine schedule is recommended for HPV in adolescents?",
    "What is the treatment for open-angle glaucoma refractory to topical therapy?",
    "How is severe alcohol withdrawal managed in an inpatient setting?",
    "What is the role of tonsillectomy in recurrent paediatric tonsillitis?",
    "Which antiepileptic is safest in pregnancy for focal seizures?",
    "How is Helicobacter pylori eradication confirmed after treatment?",
    "What is the best imaging modality for a suspected scaphoid fracture?",
    "How is anaphylaxis managed in a community setting?",
    "What is first-line therapy for rheumatoid arthritis after methotrexate failure?",
    "Which surgical technique has the lowest recurrence rate for inguinal hernia?",
    "What is the evidence for melatonin in paediatric insomnia?",
    "How should severe acute pancreatitis be fluid-resuscitated?",
    "What is the recommended screening interval for cervical cancer?",
    "How is endometriosis-associated pain managed medically?",
    "What is the treatment of choice for Graves' ophthalmopathy?",
    "Which anaesthetic technique reduces postoperative delirium in elderly hip surgery?",
    "What is the home management of a COPD exacerbation?",
    "How is iron-deficiency anaemia investigated in a premenopausal woman?",
    "What is the evidence base for probiotics in irritable bowel syndrome?",
]

QUOTAS = {"lexical": 30, "semantic": 30, "numeric": 20, "general": 20}
OVERLAP_BANDS = {"lexical": (0.60, 1.01), "semantic": (0.0, 0.30),
                 "numeric": (0.0, 1.01), "general": (0.0, 1.01)}


def build(seed: int = SEED) -> list[dict]:
    docs = load_corpus()
    rng = random.Random(seed)
    pool = [d for d in docs if _conclusion(d["abstract"]) or _results(d["abstract"])]
    rng.shuffle(pool)

    items: list[dict] = []
    counts = Counter()

    for doc in pool:
        if sum(counts.values()) >= sum(QUOTAS.values()):
            break
        full = doc["title"] + " " + doc["abstract"]
        concl = _conclusion(doc["abstract"]) or _results(doc["abstract"]) or ""
        if len(concl) < 80:
            continue
        drugs = DRUG_PAT.findall(doc["abstract"]) or DRUG_PAT.findall(doc["title"])
        ncts = NCT_PAT.findall(doc["abstract"])
        nums = NUM_PAT.findall(doc["abstract"])
        phrase = _key_phrase(concl)

        candidates: list[tuple[str, str]] = []

        # ---- lexical: keep the rare literal token, drop everything else -----
        if drugs or ncts:
            tok = ncts[0] if ncts else drugs[0].lower()
            candidates.append(("lexical",
                               f"What did the evidence on {tok} find regarding {phrase}?"))

        # ---- numeric: anchor on a specific quantity -------------------------
        if nums:
            candidates.append(("numeric",
                               f"Which finding involved a value of {nums[0]} in the "
                               f"context of {' '.join(phrase.split()[:4])}?"))

        # ---- semantic: paraphrase, then strip every surviving rare token ----
        para = paraphrase(concl[:260].lower())
        para = DRUG_PAT.sub("this medicine", para)
        para = ACRONYM_PAT.sub("this drug class", para)
        para = NUM_PAT.sub("a certain amount", para)
        sem = f"What does the evidence suggest about {_key_phrase(para, 9)}?"
        candidates.append(("semantic", sem))

        # ---- general --------------------------------------------------------
        candidates.append(("general", f"What is known about {phrase}?"))

        for stratum, q in candidates:
            if counts[stratum] >= QUOTAS[stratum]:
                continue
            ov = lexical_overlap(q, full)
            lo, hi = OVERLAP_BANDS[stratum]
            if not (lo <= ov < hi):
                continue
            counts[stratum] += 1
            items.append({
                "qid": f"q{len(items) + 1:03d}", "question": q, "stratum": stratum,
                "answerable": True, "gold_doc_id": doc["pmid"],
                "lexical_overlap": round(ov, 3),
                "gold_snippet": concl[:400], "gold_url": doc["url"],
            })
            break                      # at most one question per document

    for i, q in enumerate(UNANSWERABLE, start=len(items) + 1):
        items.append({"qid": f"q{i:03d}", "question": q, "stratum": "unanswerable",
                      "answerable": False, "gold_doc_id": None,
                      "lexical_overlap": None, "gold_snippet": None,
                      "gold_url": None})
    return items


def main() -> None:
    items = build()
    (DATA / "goldset.json").write_text(json.dumps(items, indent=2), encoding="utf-8")
    import statistics as st
    print(f"{len(items)} questions -> {DATA / 'goldset.json'}\n")
    print(f"{'stratum':14s} {'n':>4s} {'mean overlap':>13s} {'range':>14s}")
    for s in ["lexical", "numeric", "general", "semantic", "unanswerable"]:
        sub = [i for i in items if i["stratum"] == s]
        ov = [i["lexical_overlap"] for i in sub if i["lexical_overlap"] is not None]
        if ov:
            print(f"{s:14s} {len(sub):>4d} {st.mean(ov):>13.3f} "
                  f"{min(ov):>6.2f}-{max(ov):.2f}")
        else:
            print(f"{s:14s} {len(sub):>4d} {'n/a':>13s} {'':>14s}")
    print("\n  `lexical` questions share most of their content words with the source")
    print("  document; `semantic` questions share almost none. That contrast is")
    print("  what makes the retriever comparison in src/evaluate.py informative.\n")
    seen = set()
    for i in items:
        if i["stratum"] in seen:
            continue
        seen.add(i["stratum"])
        ov = i["lexical_overlap"]
        print(f"  [{i['stratum']}{f', overlap {ov:.2f}' if ov is not None else ''}]")
        print(f"    {i['question']}")


if __name__ == "__main__":
    main()
