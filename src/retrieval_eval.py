"""
Retrieval recall@k for the three retrieval arms, from human relevance labels.

    python src/retrieval_eval.py --make-sheet   # write labelling/relevance_sheet.csv
    (fill the "relevant" column with 1 or 0 in a spreadsheet)
    python src/retrieval_eval.py --score        # write results/retrieval_recall.csv

Nobody knows every relevant paper among 3,000, so this uses pooling, the
standard approach in retrieval evaluation: judge the union of what the arms
returned and treat relevant papers in that pool as the full relevant set. The
result is recall relative to the pool, and should be reported as that.

The sheet does not say which arm found a paper, so labels cannot favour an arm.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.retrieval import Retriever  # noqa: E402

ARMS = [a for a in config.ARMS if a != "none"]
SHEET = config.LABELLING_DIR / "relevance_sheet.csv"
OUTPUT = config.RESULTS_DIR / "retrieval_recall.csv"


def eval_topics() -> list[dict]:
    """The first few non-held-out topics per subfield, a fixed balanced sample."""
    topics = json.loads(config.TOPICS_FILE.read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    chosen = []
    for t in topics:
        if t.get("heldout"):
            continue
        seen[t["subfield"]] = seen.get(t["subfield"], 0) + 1
        if seen[t["subfield"]] <= config.RECALL_TOPICS_PER_SUBFIELD:
            chosen.append(t)
    return chosen


def rankings(retriever: Retriever, topic: str) -> dict[str, list[dict]]:
    depth = max(config.RECALL_AT_K_VALUES)
    return {arm: retriever.retrieve(topic, depth, arm) for arm in ARMS}


def make_sheet(retriever: Retriever) -> None:
    if SHEET.exists():
        sys.exit(f"{SHEET} already exists; move it first so labels are not lost.")

    rows = []
    for t in eval_topics():
        pool = {p["paper_id"]: p for ranked in rankings(retriever, t["topic"]).values()
                for p in ranked}
        for p in pool.values():
            rows.append({"topic_id": t["topic_id"], "topic": t["topic"],
                         "paper_id": p["paper_id"], "title": p["title"],
                         "abstract": p["abstract"], "relevant": ""})

    # Shuffling within a fixed seed hides any order that would reveal an arm.
    random.Random(config.SEED).shuffle(rows)
    rows.sort(key=lambda r: r["topic_id"])
    with open(SHEET, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} papers to label to {SHEET}")


def score(retriever: Retriever) -> None:
    if not SHEET.exists():
        sys.exit(f"{SHEET} not found. Run --make-sheet first.")
    with open(SHEET, newline="", encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))

    blank = [r for r in labels if r["relevant"].strip() not in {"0", "1"}]
    if blank:
        sys.exit(f"{len(blank)} of {len(labels)} rows have no 1/0 label yet.")

    relevant: dict[str, set[str]] = {}
    for r in labels:
        relevant.setdefault(r["topic_id"], set())
        if r["relevant"].strip() == "1":
            relevant[r["topic_id"]].add(r["paper_id"])

    totals = {(arm, k): [] for arm in ARMS for k in config.RECALL_AT_K_VALUES}
    for t in eval_topics():
        wanted = relevant.get(t["topic_id"], set())
        if not wanted:          # recall is undefined with nothing relevant
            continue
        for arm, ranked in rankings(retriever, t["topic"]).items():
            for k in config.RECALL_AT_K_VALUES:
                found = {p["paper_id"] for p in ranked[:k]} & wanted
                totals[arm, k].append(len(found) / len(wanted))

    with open(OUTPUT, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["arm", "k", "mean_recall", "n_topics"])
        for (arm, k), values in totals.items():
            mean = sum(values) / len(values) if values else 0.0
            writer.writerow([arm, k, round(mean, 3), len(values)])
            print(f"  {arm:14s} recall@{k:<3d} {mean:.3f}  ({len(values)} topics)")
    print(f"Wrote {OUTPUT}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--make-sheet", action="store_true")
    ap.add_argument("--score", action="store_true")
    args = ap.parse_args()
    if not args.make_sheet and not args.score:
        ap.error("pass --make-sheet or --score")

    retriever = Retriever(load_dense=True, load_reranker=True)
    missing = [a for a in ARMS if a not in retriever.available_arms()]
    if missing:
        sys.exit(f"Arms unavailable: {missing}. Run src/build_indexes.py and "
                 "install requirements-full.txt.")
    make_sheet(retriever) if args.make_sheet else score(retriever)


if __name__ == "__main__":
    main()
