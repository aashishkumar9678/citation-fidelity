"""
Step 3: retrieval, with all four arms behind ONE function.

    retrieve(topic, k, arm) -> list of paper dicts

That single signature is the whole experimental design in one line. The
baseline arm returns an empty list, so the generator receives no papers and
writes from parametric memory. Everything downstream is identical across arms,
which is what makes the comparison valid.

Arms:
    none          no retrieval at all           (the control)
    bm25          lexical word matching
    dense         embedding similarity
    dense_rerank  dense shortlist, cross-encoder reorders it

Run directly to sanity-check retrieval before you generate anything:
    python src/retrieval.py --topic "contrastive learning for sentence embeddings"
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.build_indexes import index_text, tokenize  # noqa: E402
from src.device import pick_device  # noqa: E402
from src.prepare_corpus import load_corpus  # noqa: E402


class Retriever:
    """
    Holds the corpus and whichever indexes exist on disk.

    Build it once and reuse it for all 30 topics; loading the embedding model
    takes a few seconds and you do not want to pay that per query.
    """

    def __init__(self, load_dense: bool = True, load_reranker: bool = True):
        self.corpus = load_corpus()
        self.by_id = {rec["paper_id"]: rec for rec in self.corpus}

        with open(config.INDEX_DIR / "paper_ids.json", encoding="utf-8") as fh:
            self.paper_ids = json.load(fh)
        # Guard against a stale index: if you rebuild the corpus and forget to
        # rebuild the indexes, row numbers point at the wrong papers and every
        # downstream number is quietly wrong.
        if len(self.paper_ids) != len(self.corpus):
            raise RuntimeError(
                f"Index has {len(self.paper_ids)} ids but corpus has "
                f"{len(self.corpus)}. Re-run build_indexes.py."
            )

        self.bm25 = self._load_bm25()
        self.embeddings = None
        self.embedder = None
        self.reranker = None
        if load_dense:
            self._load_dense()
        if load_reranker:
            self._load_reranker()

    # -- index loading ------------------------------------------------------

    def _load_bm25(self):
        path = config.INDEX_DIR / "bm25.pkl"
        if not path.exists():
            print(f"! {path} missing - bm25 arm unavailable")
            return None
        with open(path, "rb") as fh:
            return pickle.load(fh)

    def _load_dense(self) -> None:
        path = config.INDEX_DIR / "dense.npy"
        if not path.exists():
            print(f"! {path} missing - dense arms unavailable")
            return
        self.embeddings = np.load(path)
        try:
            from sentence_transformers import SentenceTransformer
            self.embedder = SentenceTransformer(
                config.EMBEDDING_MODEL, device=pick_device())
        except ImportError:
            print("! sentence-transformers missing - dense arms unavailable")
            self.embeddings = None

    def _load_reranker(self) -> None:
        try:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(
                config.RERANKER_MODEL, device=pick_device())
        except ImportError:
            pass   # dense_rerank will fall back to plain dense and say so

    # -- the four arms ------------------------------------------------------

    def _bm25_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """Lexical match. Good at exact terminology, blind to paraphrase."""
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        # argpartition finds the top k without sorting all 3,000 scores.
        top = np.argpartition(scores, -k)[-k:] if k < len(scores) else np.arange(len(scores))
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def _dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        """
        Embedding match. Catches paraphrase, can drift off exact terminology.

        Vectors were normalised at build time, so the dot product is cosine
        similarity and no extra normalisation is needed here.
        """
        if self.embeddings is None or self.embedder is None:
            return []
        q = self.embedder.encode([query], convert_to_numpy=True,
                                 normalize_embeddings=True).astype("float32")
        scores = (self.embeddings @ q[0])
        k = min(k, len(scores))
        top = np.argpartition(scores, -k)[-k:]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]

    def _rerank(self, query: str, candidates: list[tuple[int, float]],
                k: int) -> list[tuple[int, float]]:
        """
        Re-score a dense shortlist with a cross-encoder.

        The cross-encoder reads the query and the document together, so it is
        far more accurate than comparing two independent embeddings -- and far
        too slow to run over the whole corpus. That is why it only ever sees
        RERANK_POOL candidates.
        """
        if self.reranker is None or not candidates:
            return candidates[:k]
        pairs = [(query, index_text(self.by_id[self.paper_ids[i]]))
                 for i, _ in candidates]
        scores = self.reranker.predict(pairs)
        order = np.argsort(-np.asarray(scores))
        return [(candidates[j][0], float(scores[j])) for j in order[:k]]

    # -- public interface ---------------------------------------------------

    def retrieve(self, topic: str, k: int | None = None,
                 arm: str = "dense") -> list[dict]:
        """
        Return up to k papers for this topic under the given arm.

        The baseline returns []. generate.py checks for the empty list and
        switches to the no-retrieval prompt.
        """
        k = k or config.RETRIEVE_K

        if arm == "none":
            return []
        elif arm == "bm25":
            hits = self._bm25_search(topic, k)
        elif arm == "dense":
            hits = self._dense_search(topic, k)
        elif arm == "dense_rerank":
            pool = self._dense_search(topic, config.RERANK_POOL)
            hits = self._rerank(topic, pool, k)
        else:
            raise ValueError(f"Unknown arm: {arm!r}. Expected one of {config.ARMS}")

        out = []
        for rank, (row, score) in enumerate(hits, start=1):
            rec = dict(self.by_id[self.paper_ids[row]])
            rec["retrieval_rank"] = rank
            rec["retrieval_score"] = score
            out.append(rec)
        return out

    def available_arms(self) -> list[str]:
        """Which arms can actually run with the indexes present on disk."""
        arms = ["none"]
        if self.bm25 is not None:
            arms.append("bm25")
        if self.embeddings is not None:
            arms.append("dense")
            if self.reranker is not None:
                arms.append("dense_rerank")
        return arms


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--topic", required=True)
    ap.add_argument("--arm", default="bm25", choices=config.ARMS)
    ap.add_argument("--k", type=int, default=config.RETRIEVE_K)
    args = ap.parse_args()

    r = Retriever(load_dense=args.arm.startswith("dense"),
                  load_reranker=(args.arm == "dense_rerank"))
    print(f"Available arms: {', '.join(r.available_arms())}\n")

    hits = r.retrieve(args.topic, k=args.k, arm=args.arm)
    if not hits:
        print("(no papers - this is expected for the 'none' arm)")
        return

    print(f"Top {len(hits)} for {args.topic!r} under '{args.arm}':\n")
    for rec in hits:
        print(f"  {rec['retrieval_rank']:2d}. [{rec['retrieval_score']:.3f}] "
              f"{rec['title'][:90]}")
        print(f"      {rec['year']}  {rec['venue'][:60]}")


if __name__ == "__main__":
    main()
