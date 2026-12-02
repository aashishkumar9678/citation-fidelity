"""
Step 2 of the pipeline: build the two search indexes.

Input : data/interim/corpus.jsonl
Output: data/indexes/bm25.pkl        (lexical index)
        data/indexes/dense.npy       (embedding matrix)
        data/indexes/dense.faiss     (FAISS index, if faiss is installed)
        data/indexes/paper_ids.json  (row number -> paper_id)

Run:
    python src/build_indexes.py              # both indexes
    python src/build_indexes.py --bm25-only  # skip the slow part

THE FAIRNESS POINT, and the reason this is one script rather than two:
both indexes are built from the SAME index_text() output. If BM25 saw the
title plus abstract while the dense index saw only the abstract, any
difference between them would partly be a difference in input, not method,
and the comparison would be worthless.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.device import pick_device  # noqa: E402
from src.prepare_corpus import load_corpus  # noqa: E402


# ---------------------------------------------------------------------------
# The shared text both indexes see
# ---------------------------------------------------------------------------

def index_text(rec: dict) -> str:
    """
    The single definition of 'what we search over'.

    Title first, then abstract. The title is short and dense with topic words,
    so repeating it would be a crude way to upweight it; we do not, because
    then BM25 and the dense model would be affected differently and the arms
    would stop being comparable.
    """
    return f"{rec['title']}. {rec['abstract']}"


# ---------------------------------------------------------------------------
# BM25 (lexical)
# ---------------------------------------------------------------------------

TOKEN = re.compile(r"[a-z0-9]+")

# Standard English stopwords. Kept inline so the pipeline has no NLTK download
# step, which is a common source of "works on my machine" failures.
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can",
    "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "this", "to", "was", "we", "were", "which", "with", "these",
    "our", "their", "they", "also", "such", "than", "then", "there", "when",
}


def tokenize(text: str) -> list[str]:
    """
    Lowercase, split on non-alphanumerics, drop stopwords and 1-character tokens.

    No stemming: it helps recall slightly but adds a dependency and makes the
    tokenisation harder to describe in the paper. Note the choice in your
    methodology section either way.
    """
    return [t for t in TOKEN.findall(text.lower())
            if t not in STOPWORDS and len(t) > 1]


def build_bm25(corpus: list[dict]) -> None:
    from rank_bm25 import BM25Okapi

    print("Building BM25 index...")
    tokenized = [tokenize(index_text(rec)) for rec in corpus]
    avg_len = sum(len(d) for d in tokenized) / max(len(tokenized), 1)
    print(f"  {len(tokenized)} documents, mean {avg_len:.0f} tokens each")

    bm25 = BM25Okapi(tokenized)
    out = config.INDEX_DIR / "bm25.pkl"
    with open(out, "wb") as fh:
        pickle.dump(bm25, fh)
    print(f"  wrote {out}")


# ---------------------------------------------------------------------------
# Dense (semantic)
# ---------------------------------------------------------------------------

def build_dense(corpus: list[dict], batch_size: int = 64) -> None:
    """
    Embed every abstract and store the matrix.

    On a laptop CPU this is roughly 3-6 minutes for 5,000 abstracts with
    MiniLM. It is the slowest step in the whole project, and you only ever run
    it once per corpus snapshot.
    """
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("! sentence-transformers not installed; skipping the dense index.")
        print("  pip install sentence-transformers")
        return

    device = pick_device()
    print(f"Building dense index with {config.EMBEDDING_MODEL} on {device} ...")
    model = SentenceTransformer(config.EMBEDDING_MODEL, device=device)
    texts = [index_text(rec) for rec in corpus]

    # normalize_embeddings=True makes every vector unit length, so an inner
    # product IS cosine similarity. That lets us use the fastest FAISS index
    # type without a separate normalisation step at query time.
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    np.save(config.INDEX_DIR / "dense.npy", emb)
    print(f"  wrote {config.INDEX_DIR / 'dense.npy'}  shape={emb.shape}")

    # FAISS is an optional speed-up. At 3,000 documents a plain NumPy dot
    # product takes about a millisecond, so retrieval.py falls back to NumPy
    # when FAISS is missing and the results are identical.
    try:
        import faiss
        index = faiss.IndexFlatIP(emb.shape[1])   # exact search, no approximation
        index.add(emb)
        faiss.write_index(index, str(config.INDEX_DIR / "dense.faiss"))
        print(f"  wrote {config.INDEX_DIR / 'dense.faiss'}")
    except ImportError:
        print("  (faiss not installed - retrieval will use NumPy, same results)")


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bm25-only", action="store_true")
    ap.add_argument("--dense-only", action="store_true")
    args = ap.parse_args()

    corpus = load_corpus()
    print(f"Loaded {len(corpus)} papers from {config.CORPUS_JSONL}\n")

    # The row order of the embedding matrix must match this list exactly.
    # Every later step maps a row number back to a paper through this file.
    ids = [rec["paper_id"] for rec in corpus]
    with open(config.INDEX_DIR / "paper_ids.json", "w", encoding="utf-8") as fh:
        json.dump(ids, fh)
    print(f"Wrote {config.INDEX_DIR / 'paper_ids.json'}\n")

    if not args.dense_only:
        build_bm25(corpus)
    if not args.bm25_only:
        build_dense(corpus)

    print("\nDone.")


if __name__ == "__main__":
    main()
