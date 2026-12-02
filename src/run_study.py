"""
The runner. This is the file you actually execute to produce results.

    python src/run_study.py --arm all --backend mock  --verify offline   # dry run
    python src/run_study.py --arm all --backend hf    --verify live      # the real thing
    python src/run_study.py --arm bm25 --backend hf   --verify live      # one arm

For every (topic, arm) pair it: retrieves, generates, parses, verifies, and
appends one row per citation to a single CSV.

Three things make the comparison between arms valid, and all three are
enforced here rather than left to discipline:

  1. Every arm sees the same topics, in the same order.
  2. Every arm uses a seed derived from the topic, so topic 7 gets an
     identical seed in all four arms. Generation randomness therefore cannot
     explain a difference between arms.
  3. The full configuration is written next to the results, so any number in
     the paper can be traced back to the settings that produced it.

Output, under results/<run_id>/ :
    citations.csv    one row per (claim, citation)   <- the analysis input
    generations.csv  one row per (topic, arm)        <- raw passages, for audit
    config.json      every setting at run time
    run_log.txt      what happened, including failures
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from src.generate import generate_passage, get_backend  # noqa: E402
from src.parse_citations import parse_passage, parse_stats  # noqa: E402
from src.prepare_corpus import load_corpus  # noqa: E402
from src.retrieval import Retriever  # noqa: E402
from src.verify import SupportChecker, verify_citation  # noqa: E402


# Columns in citations.csv. Fixed order so analyze.py and the labelling sheet
# can rely on it.
CITATION_FIELDS = [
    "run_id", "topic_id", "topic", "subfield", "arm", "seed",
    "citation_uid", "claim", "ref_number", "ref_raw", "ref_title",
    "ref_authors", "ref_venue", "ref_year", "ref_missing",
    "exists", "exists_source", "title_match_score", "matched_title",
    "resolved_doi", "year_mismatch",
    "supports", "entailment_prob", "abstract_found",
    "verify_mode", "corpus_snapshot_date",
]

GENERATION_FIELDS = [
    "run_id", "topic_id", "topic", "arm", "seed", "n_retrieved",
    "retrieved_ids", "has_reference_block", "n_references_listed",
    "n_sentences", "n_citation_rows", "n_dangling_markers",
    "generation_seconds", "passage",
]


def topic_seed(base_seed: int, topic_id: str) -> int:
    """
    A per-topic seed that is identical across arms.

    Using base_seed alone would give every topic the same randomness; using a
    counter would give a topic a different seed in each arm. Hashing the topic
    id gives one stable seed per topic, shared by all four arms.
    """
    h = hashlib.sha1(f"{base_seed}:{topic_id}".encode()).hexdigest()
    return int(h[:8], 16)


def load_topics() -> list[dict]:
    if not config.TOPICS_FILE.exists():
        raise FileNotFoundError(
            f"{config.TOPICS_FILE} not found. It should hold a JSON list of "
            '{"topic_id", "topic", "subfield", "heldout"} objects.'
        )
    with open(config.TOPICS_FILE, encoding="utf-8") as fh:
        return json.load(fh)


def run(arms: list[str], backend_name: str, verify_mode: str,
        include_heldout: bool, limit: int | None, run_id: str | None,
        model: str | None = None, reverify: bool = False) -> Path:
    # Without a run id, results go straight into results/. A run id puts them
    # in results/<run-id>/, which is how two runs (such as two model sizes)
    # are kept side by side without overwriting each other.
    out_dir = config.RESULTS_DIR / run_id if run_id else config.RESULTS_DIR
    run_id = run_id or "study"
    out_dir.mkdir(parents=True, exist_ok=True)

    log_lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        log_lines.append(msg)

    log(f"Run {run_id}")
    log(f"  arms       : {', '.join(arms)}")
    log(f"  backend    : {backend_name}")
    log(f"  verify     : {verify_mode}")
    log(f"  output     : {out_dir}")

    if verify_mode == "live" and not config.OPENALEX_API_KEY:
        log("  ! no OPENALEX_API_KEY (see .env.example). OpenAlex may refuse "
            "requests and leave citations unchecked.")

    if verify_mode == "offline":
        log("  ! OFFLINE VERIFICATION - the exists/supports columns are "
            "synthetic. Do not report these numbers.")

    # --- load everything once -------------------------------------------
    topics = load_topics()
    # Re-verifying covers whatever the run generated, held-out topics included.
    if not include_heldout and not reverify:
        topics = [t for t in topics if not t.get("heldout")]
        log(f"  held-out topics excluded ({config.HELDOUT_TOPICS} reserved)")
    if limit:
        topics = topics[:limit]
    log(f"  topics     : {len(topics)}")

    random.seed(config.SEED)

    needs_retrieval = any(a != "none" for a in arms)
    retriever = None
    corpus_by_id = {}
    if needs_retrieval:
        retriever = Retriever(
            load_dense=any(a.startswith("dense") for a in arms),
            load_reranker=("dense_rerank" in arms),
        )
        corpus_by_id = {r["paper_id"]: r for r in retriever.corpus}
        available = retriever.available_arms()
        missing = [a for a in arms if a not in available]
        if missing:
            log(f"  ! arms unavailable (missing index or package): {missing}")
            arms = [a for a in arms if a in available]
    else:
        try:
            corpus_by_id = {r["paper_id"]: r for r in load_corpus()}
        except FileNotFoundError:
            pass   # the 'none' arm does not need a corpus

    # Recorded in config, so this run's config.json names the model that ran.
    # Re-verifying keeps the model the passages were actually generated with.
    if reverify and not model:
        old_cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
        model = old_cfg.get("settings", {}).get("GENERATOR_MODEL")
    if model:
        config.GENERATOR_MODEL = model
    if backend_name == "hf":
        log(f"  model      : {config.GENERATOR_MODEL}")
    # Re-verifying reuses the passages a run already generated, so a parser or
    # verifier fix can be applied without paying for generation again. The
    # passages are unchanged, so the comparison between arms is unaffected.
    saved = None
    if reverify:
        with open(out_dir / "generations.csv", newline="", encoding="utf-8") as fh:
            csv.field_size_limit(10 ** 7)
            saved = {(r["arm"], r["topic_id"]): r for r in csv.DictReader(fh)}
        log(f"  re-verifying {len(saved)} saved passages; nothing is regenerated")
        backend = None
    else:
        backend = get_backend(backend_name, config.GENERATOR_MODEL)
    support_checker = SupportChecker() if verify_mode == "live" else None

    # --- the main loop ---------------------------------------------------
    citation_rows, generation_rows = [], []
    t_start = time.time()

    for arm in arms:
        log(f"\n=== ARM: {arm} ===")
        for i, topic in enumerate(topics, start=1):
            tid, ttext = topic["topic_id"], topic["topic"]
            seed = topic_seed(config.SEED, tid)

            if saved is not None:
                old = saved.get((arm, tid))
                if old is None:
                    continue
                passage = old["passage"]
                retrieved_ids = old["retrieved_ids"]
                gen_seconds = float(old["generation_seconds"] or 0)
            else:
                papers = (retriever.retrieve(ttext, arm=arm)
                          if (retriever and arm != "none") else [])
                retrieved_ids = ";".join(p["paper_id"] for p in papers)
                t0 = time.time()
                try:
                    passage = generate_passage(ttext, papers, backend, seed)
                except Exception as e:                      # noqa: BLE001
                    # One bad generation must not kill a run that may already
                    # have taken an hour. Record it and move on.
                    log(f"  [{i}/{len(topics)}] {tid}: GENERATION FAILED - {e}")
                    continue
                gen_seconds = time.time() - t0
            n_retrieved = len([p for p in retrieved_ids.split(";") if p])

            stats = parse_stats(passage)
            generation_rows.append({
                "run_id": run_id, "topic_id": tid, "topic": ttext, "arm": arm,
                "seed": seed, "n_retrieved": n_retrieved,
                "retrieved_ids": retrieved_ids,
                "generation_seconds": round(gen_seconds, 2),
                "passage": passage,
                **stats,
            })

            parsed = parse_passage(passage)
            for row in parsed:
                row.update({
                    "run_id": run_id, "topic_id": tid, "topic": ttext,
                    "subfield": topic.get("subfield", ""), "arm": arm,
                    "seed": seed,
                    # A stable per-citation key, used to join the manual labels
                    # back onto these rows later.
                    "citation_uid": f"{run_id}|{arm}|{tid}|{row['ref_number']}"
                                    f"|{hashlib.sha1(row['claim'].encode()).hexdigest()[:8]}",
                })
                verified = verify_citation(
                    row, support_checker, corpus_by_id,
                    offline=(verify_mode == "offline"),
                )
                verified["verify_mode"] = verify_mode
                verified["corpus_snapshot_date"] = config.CORPUS_SNAPSHOT_DATE
                citation_rows.append(verified)

            flag = "" if stats["has_reference_block"] else "  [NO REF BLOCK]"
            log(f"  [{i}/{len(topics)}] {tid}: {n_retrieved} retrieved, "
                f"{len(parsed)} citations, {gen_seconds:.1f}s{flag}")

    elapsed = time.time() - t_start

    # --- write everything ------------------------------------------------
    cit_path = out_dir / "citations.csv"
    with open(cit_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CITATION_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(citation_rows)

    gen_path = out_dir / "generations.csv"
    with open(gen_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=GENERATION_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(generation_rows)

    with open(out_dir / "config.json", "w", encoding="utf-8") as fh:
        json.dump({
            "run_id": run_id,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(elapsed, 1),
            "arms": arms,
            "backend": backend_name,
            "verify_mode": verify_mode,
            "include_heldout": include_heldout,
            "n_topics": len(topics),
            "n_generations": len(generation_rows),
            "n_citations": len(citation_rows),
            "settings": config.as_dict(),
        }, fh, indent=2)

    (out_dir / "run_log.txt").write_text("\n".join(log_lines), encoding="utf-8")

    log(f"\nFinished in {elapsed / 60:.1f} min")
    log(f"  {len(generation_rows)} generations, {len(citation_rows)} citations")
    log(f"  {cit_path}")
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="all",
                    help="'all', or a comma-separated list from: "
                         + ", ".join(config.ARMS))
    ap.add_argument("--model",
                    help="generator model for this run, for the model-size "
                         "comparison; every arm in the run uses it")
    ap.add_argument("--backend", default="mock", choices=["mock", "hf"])
    ap.add_argument("--verify", default="offline", choices=["offline", "live"],
                    help="offline = synthetic labels for testing the plumbing")
    ap.add_argument("--include-heldout", action="store_true",
                    help="only for the FINAL run, after everything is fixed")
    ap.add_argument("--limit", type=int, help="first N topics only (debugging)")
    ap.add_argument("--run-id",
                    help="write to results/<run-id>/ instead of results/")
    ap.add_argument("--reverify", action="store_true",
                    help="re-parse and re-verify the saved passages in results/ "
                         "(or results/<run-id>/) instead of generating new ones")
    args = ap.parse_args()

    arms = config.ARMS if args.arm == "all" else args.arm.split(",")
    unknown = [a for a in arms if a not in config.ARMS]
    if unknown:
        ap.error(f"unknown arm(s): {unknown}")
    run(arms, args.backend, args.verify, args.include_heldout,
        args.limit, args.run_id, args.model, args.reverify)


if __name__ == "__main__":
    main()
