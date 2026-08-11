"""P3 configuration."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
INDEX = ROOT / "index"
for _p in (DATA, REPORTS, INDEX):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 42

# ---- corpus -----------------------------------------------------------------
# A *bounded* topic. Scoping the corpus is a design decision, not a shortcut:
# retrieval quality is a function of corpus homogeneity, and a system that
# claims to answer any medical question is a system whose abstention rate you
# cannot reason about.
PUBMED_QUERIES = [
    "type 2 diabetes mellitus treatment",
    "metformin glycemic control",
    "SGLT2 inhibitor cardiovascular outcomes",
    "GLP-1 receptor agonist weight",
    "insulin therapy hypoglycemia",
    "diabetic nephropathy management",
    "diabetic retinopathy screening",
    "heart failure reduced ejection fraction therapy",
    "atrial fibrillation anticoagulation stroke",
    "hypertension blood pressure target",
    "statin therapy LDL cholesterol",
    "acute coronary syndrome antiplatelet",
]
DOCS_PER_QUERY = 220           # -> ~2,600 abstracts
EMAIL = os.environ.get("NCBI_EMAIL", "placement-project@example.com")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY")     # optional; raises rate limit

# ---- chunking ---------------------------------------------------------------
CHUNK_STRATEGIES = ["whole_abstract", "fixed_256", "fixed_512", "sentence_window", "parent_child"]
DEFAULT_STRATEGY = "sentence_window"

# ---- retrieval --------------------------------------------------------------
DENSE_MODEL = os.environ.get("P3_DENSE_MODEL", "BAAI/bge-small-en-v1.5")
RERANK_MODEL = os.environ.get("P3_RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
TOP_K_RETRIEVE = 50            # candidates each retriever returns
TOP_K_RERANK = 5               # what the generator actually sees
RRF_K = 60                     # the constant in Reciprocal Rank Fusion

# ---- abstention -------------------------------------------------------------
# Swept in src/abstain.py; this is the value the demo ships with.
ABSTAIN_THRESHOLD = float(os.environ.get("P3_ABSTAIN_THRESHOLD", "0.15"))
