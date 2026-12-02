"""
Central configuration for the citation-fidelity study.

Every tunable number lives here and nowhere else. The runner writes a copy of
this file's values into each run's output folder, so any number in the final
paper can be traced back to the exact settings that produced it.

If you change a value here, you are changing the experiment. Note it in your
lab log.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Windows consoles, and any output redirected to a file there, default to a
# legacy code page that cannot print many paper titles ("é", "–", Chinese).
# Every script imports this file, so fixing the streams here covers them all.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"          # library exports (CSV / BibTeX) go here
INTERIM_DIR = ROOT / "data" / "interim"  # cleaned corpus
INDEX_DIR = ROOT / "data" / "indexes"    # BM25 pickle + FAISS index
CACHE_DIR = ROOT / "data" / "cache"      # cached OpenAlex / Crossref responses
RESULTS_DIR = ROOT / "results"           # one folder per run
LABELLING_DIR = ROOT / "labelling"       # manual labelling sheets

CORPUS_JSONL = INTERIM_DIR / "corpus.jsonl"
CORPUS_DB = INTERIM_DIR / "corpus.sqlite"
TOPICS_FILE = ROOT / "data" / "topics.json"

for _d in (RAW_DIR, INTERIM_DIR, INDEX_DIR, CACHE_DIR, RESULTS_DIR, LABELLING_DIR):
    _d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

# One seed, used for Python, NumPy and the generator. Never change it
# mid-experiment: every arm must see identical randomness.
SEED = 20260501

# Stamped into the results file. Set this to the date you finished downloading
# the library exports, and do not touch it afterwards. If the corpus is rebuilt
# from a newer export, bump this and re-run ALL arms, not just one.
CORPUS_SNAPSHOT_DATE = "2026-11-02"


# ---------------------------------------------------------------------------
# Corpus construction
# ---------------------------------------------------------------------------

TARGET_CORPUS_SIZE = 3000   # final number of abstracts after cleaning
MIN_ABSTRACT_WORDS = 50     # drop anything shorter; too little text to retrieve on
MAX_ABSTRACT_WORDS = 600    # drop pathological records (full papers pasted into the field)
REQUIRE_DOI = False         # set True if you want a DOI on every corpus record

# scripts/fetch_arxiv_corpus.py: which arXiv categories stand for each subfield
# in data/topics.json, and how papers are chosen. See that script's docstring.
ARXIV_CATEGORIES = {
    "nlp": ["cs.CL"],
    "computer_vision": ["cs.CV"],
    "information_retrieval": ["cs.IR"],
    "software_engineering": ["cs.SE"],
    "systems": ["cs.DC", "cs.OS", "cs.AR"],
    "hci": ["cs.HC"],
}
ARXIV_YEARS = (2016, 2025)      # background papers sampled per quarter, inclusive
ARXIV_TARGETED_SHARE = 0.40     # share of each subfield from topic searches
ARXIV_OVERFETCH = 1.25          # cleaning always removes some records
ARXIV_DELAY_SECONDS = 5.0       # arXiv rate-limited a sustained run at 3 seconds
ARXIV_RETRY_WAIT_SECONDS = 120  # wait after a failed request before retrying
ARXIV_MAX_ATTEMPTS = 8


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

# The four experimental arms. "none" is the control: retrieval is skipped
# entirely and the model writes from parametric memory.
ARMS = ["none", "bm25", "dense", "dense_rerank"]

RETRIEVE_K = 10        # papers shown to the generator
RERANK_POOL = 50       # dense candidates fetched before the cross-encoder reranks
RECALL_AT_K_VALUES = [5, 10]  # src/retrieval_eval.py; the largest sets the pool depth
RECALL_TOPICS_PER_SUBFIELD = 2  # topics hand-labelled for recall (12 in total)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

# Any instruct model you can run locally. Keep it fixed across all arms.
GENERATOR_MODEL = "Qwen/Qwen2.5-3B-Instruct"

TEMPERATURE = 0.0      # greedy: the same input must give the same output
MAX_NEW_TOKENS = 1024  # 450 cut 4 of 6 test passages off before their reference list
CITATIONS_REQUESTED = 6   # how many references the prompt asks for, per topic


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"

# Fuzzy title match score (0-100) above which an OpenAlex/Crossref hit counts as
# "this reference exists". Tuned by hand on ~30 examples; record the value you
# settle on in the paper.
TITLE_MATCH_THRESHOLD = 87

# A cited title of at least this many words may also match a longer record by
# substring, so a paper cited without its subtitle still resolves. Shorter
# titles may not: "Deep Learning" occurs inside far too many records for a
# substring hit to identify a paper. Report this rule in the paper.
MIN_WORDS_FOR_PARTIAL = 5

# Entailment probability above which the cited abstract counts as supporting
# the claim. Below PARTIAL_THRESHOLD counts as "no".
SUPPORT_THRESHOLD = 0.60
PARTIAL_THRESHOLD = 0.35
MIN_PREMISE_SENTENCE_WORDS = 4  # shorter abstract fragments are not scored

# Be a polite API citizen. OpenAlex gives faster service to requests carrying a
# contact email ("polite pool"). Put your own address here.


def _read_env_file(path: Path) -> dict:
    """KEY=value lines from a .env file; blank lines and # comments skipped."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip("'\"")
    return out


# OpenAlex gives requests without a key only a small daily budget, shared by
# everyone on the same IP. A free key (https://help.openalex.org/api/authentication/)
# has its own. Put it in .env (copy .env.example); .env is git-ignored, so the
# key is never committed. An OPENALEX_API_KEY environment variable wins over it.
_ENV = _read_env_file(ROOT / ".env")
OPENALEX_API_KEY = (__import__("os").environ.get("OPENALEX_API_KEY")
                    or _ENV.get("OPENALEX_API_KEY", ""))
# Optional. OpenAlex and Crossref give requests that carry a contact address
# slightly better service. Also kept in .env so it is never committed.
CONTACT_EMAIL = (__import__("os").environ.get("CONTACT_EMAIL")
                 or _ENV.get("CONTACT_EMAIL", ""))
API_DELAY_SECONDS = 0.15
API_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Sampling and labelling
# ---------------------------------------------------------------------------

N_TOPICS = 30
HELDOUT_TOPICS = 5         # never looked at while developing or tuning
DOUBLE_LABEL_FRACTION = 0.20   # share labelled by both annotators, for kappa


def as_dict() -> dict:
    """Every setting as a plain dict, for writing into a run's config.json."""
    return {
        k: (str(v) if isinstance(v, Path) else v)
        for k, v in globals().items()
        if k.isupper() and not k.startswith("_") and k not in ("OPENALEX_API_KEY", "CONTACT_EMAIL")
    }
