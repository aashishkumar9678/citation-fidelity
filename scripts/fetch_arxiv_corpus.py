"""
Download real paper metadata from the arXiv API into data/raw/.

    python scripts/fetch_arxiv_corpus.py --dry-run         # one request per subfield
    python scripts/fetch_arxiv_corpus.py                   # the full download

Writes one CSV per subfield (nlp.csv, computer_vision.csv, ...) in the same
column layout as a Scopus export, so prepare_corpus.py reads them unchanged and
library exports can replace them later without touching anything downstream.

HOW PAPERS ARE SELECTED, for the methodology section

Each subfield's quota has two parts:

  Topic-targeted  An arXiv relevance search for each study topic in that
                  subfield. Without these, a small corpus could hold almost
                  nothing on a given topic, and the retrieval arms would look
                  bad for a reason unrelated to retrieval.
  Background      The most recent submissions in each quarter of a fixed year
                  range. Taking only the newest papers overall would cover a
                  few weeks of a busy category, which is not a literature.

The topic searches use every topic, including the held-out ones, so the corpus
is not fully blind to them. It is built once and shared by all four arms, so it
cannot favour one arm through its contents being chosen per arm.

arXiv is a preprint server: many records are not peer reviewed. State that in
the paper. The summary printed at the end counts how many carry a publisher DOI,
a rough proxy for formal publication.

Existing CSVs are replaced only after the whole download succeeds, so a network
failure part-way through cannot leave data/raw/ half real and half synthetic.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

API_URL = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
OPENSEARCH = "{http://a9.com/-/spec/opensearch/1.1/}"

# The headers of a Scopus export, which prepare_corpus.py already recognises.
CSV_FIELDS = ["Authors", "Document Title", "Abstract", "Publication Year",
              "Source title", "DOI"]

STOPWORDS = {"a", "an", "and", "as", "at", "by", "for", "from", "in", "of",
             "on", "or", "the", "to", "using", "via", "with"}


def category_query(subfield: str) -> str:
    cats = config.ARXIV_CATEGORIES[subfield]
    return "(" + " OR ".join(f"cat:{c}" for c in cats) + ")"


def topic_query(subfield: str, topic: str) -> str:
    """Require each meaningful topic word; a whole-phrase search finds too few."""
    words = [w for w in re.findall(r"[a-z0-9]+", topic.lower())
             if w not in STOPWORDS]
    return category_query(subfield) + "".join(f" AND all:{w}" for w in words)


def quarter_windows() -> list[str]:
    """arXiv date ranges, one per quarter of the configured years."""
    first, last = config.ARXIV_YEARS
    ends = [("01", "03", "31"), ("04", "06", "30"),
            ("07", "09", "30"), ("10", "12", "31")]
    return [f"[{y}{start}010000 TO {y}{end}{day}2359]"
            for y in range(first, last + 1) for start, end, day in ends]


def parse_feed(xml_text: str) -> tuple[int, list[dict]]:
    """Return (total results arXiv reports, parsed entries)."""
    root = ET.fromstring(xml_text)
    total = int(root.findtext(f"{OPENSEARCH}totalResults") or 0)
    entries = []
    for entry in root.findall(f"{ATOM}entry"):
        # The feed wraps text at 80 columns; rejoin it into plain prose.
        def text(tag: str) -> str:
            return " ".join((entry.findtext(tag) or "").split())

        arxiv_id = text(f"{ATOM}id").rsplit("/abs/", 1)[-1]
        arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
        title, abstract = text(f"{ATOM}title"), text(f"{ATOM}summary")
        if not arxiv_id or not title or not abstract:
            continue
        if "withdrawn" in abstract[:120].lower():
            continue

        publisher_doi = text(f"{ARXIV}doi")
        if not publisher_doi:
            for link in entry.findall(f"{ATOM}link"):
                if link.get("title") == "doi":
                    publisher_doi = (link.get("href") or "").split("doi.org/")[-1]
        entries.append({
            "id": arxiv_id,
            "publisher_doi": bool(publisher_doi),
            "row": {
                "Authors": "; ".join(
                    " ".join((a.findtext(f"{ATOM}name") or "").split())
                    for a in entry.findall(f"{ATOM}author")),
                "Document Title": title,
                "Abstract": abstract,
                "Publication Year": text(f"{ATOM}published")[:4],
                "Source title": text(f"{ARXIV}journal_ref") or "arXiv preprint",
                # Every arXiv paper has a DOI of this form, which lets the
                # verifier reuse the corpus copy of its abstract.
                "DOI": publisher_doi or f"10.48550/arXiv.{arxiv_id}",
            },
        })
    return total, entries


def fetch(query: str, n: int, sort_by: str) -> list[dict]:
    """
    One API call, retried. arXiv sometimes answers 200 with an empty page.

    Successful answers are saved, so re-running after a failure continues where
    it stopped instead of repeating requests and being rate-limited again.
    """
    key = f"{query}|{n}|{sort_by}"
    saved = (config.CACHE_DIR / "arxiv"
             / f"{hashlib.sha1(key.encode('utf-8')).hexdigest()[:20]}.json")
    if saved.exists():
        return json.loads(saved.read_text(encoding="utf-8"))

    params = {"search_query": query, "start": 0, "max_results": n,
              "sortBy": sort_by, "sortOrder": "descending"}
    last_problem = ""
    for _ in range(config.ARXIV_MAX_ATTEMPTS):
        time.sleep(config.ARXIV_DELAY_SECONDS)
        try:
            r = requests.get(API_URL, params=params, timeout=60,
                             headers={"User-Agent": "citation-fidelity-study"})
            if r.status_code == 200:
                total, entries = parse_feed(r.text)
                if entries or total == 0:
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    saved.write_text(json.dumps(entries, ensure_ascii=False),
                                     encoding="utf-8")
                    return entries
                last_problem = "empty page"
            else:
                last_problem = f"HTTP {r.status_code}"
        except (requests.RequestException, ET.ParseError) as e:
            last_problem = type(e).__name__
        # A short pause does not clear a rate limit, so wait properly.
        print(f"\n    {last_problem}; waiting "
              f"{config.ARXIV_RETRY_WAIT_SECONDS}s", flush=True)
        time.sleep(config.ARXIV_RETRY_WAIT_SECONDS)
    raise RuntimeError(f"arXiv request failed ({last_problem}): {query}")


def collect_subfield(subfield: str, topics: list[str], quota: int,
                     seen: set[str]) -> list[dict]:
    """Topic searches first, then background. `seen` drops cross-listed repeats."""
    papers = []

    def add(entries: list[dict]) -> None:
        for e in entries:
            if e["id"] not in seen:
                seen.add(e["id"])
                papers.append(e)

    n_targeted = round(quota * config.ARXIV_TARGETED_SHARE)
    per_topic = math.ceil(n_targeted / max(len(topics), 1))
    for topic in topics:
        add(fetch(topic_query(subfield, topic), per_topic, "relevance"))
    n_found = len(papers)

    windows = quarter_windows()
    per_window = math.ceil((quota - n_found) / len(windows))
    for window in windows:
        query = f"{category_query(subfield)} AND submittedDate:{window}"
        add(fetch(query, per_window, "submittedDate"))
        print(f"    {subfield}: {len(papers)}/{quota}", end="\r", flush=True)

    print(f"    {subfield}: {n_found} topic-targeted, "
          f"{len(papers) - n_found} background" + " " * 12)
    return papers[:quota] if len(papers) > quota else papers


def write_csv(path: Path, papers: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(p["row"] for p in papers)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--papers", type=int, default=config.TARGET_CORPUS_SIZE,
                    help="final corpus size wanted")
    ap.add_argument("--dry-run", action="store_true",
                    help="one small request per subfield; changes nothing")
    args = ap.parse_args()

    topics: dict[str, list[str]] = {s: [] for s in config.ARXIV_CATEGORIES}
    for t in json.loads(config.TOPICS_FILE.read_text(encoding="utf-8")):
        topics[t["subfield"]].append(t["topic"])

    if args.dry_run:
        for subfield, cats in config.ARXIV_CATEGORIES.items():
            got = fetch(topic_query(subfield, topics[subfield][0]), 2, "relevance")
            print(f"  {subfield:24s} {'/'.join(cats):22s} {len(got)} records")
        print("Connectivity OK. Nothing was changed.")
        return

    # Over-fetch: de-duplication and the abstract filter always remove some.
    wanted = math.ceil(args.papers * config.ARXIV_OVERFETCH)
    quota = math.ceil(wanted / len(topics))
    print(f"Fetching about {wanted} records, {quota} per subfield.\n")

    staging = config.RAW_DIR / ".arxiv_staging"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)

    seen: set[str] = set()
    counts = {}
    try:
        for subfield in topics:
            papers = collect_subfield(subfield, topics[subfield], quota, seen)
            write_csv(staging / f"{subfield}.csv", papers)
            counts[subfield] = (
                len(papers), sum(p["publisher_doi"] for p in papers))
    except RuntimeError as e:
        shutil.rmtree(staging, ignore_errors=True)
        sys.exit(f"\n{e}\nDownload incomplete. data/raw/ was not changed.")

    # Only now is it safe to replace what was there.
    for old in config.RAW_DIR.glob("*.csv"):
        old.unlink()
    for new in staging.glob("*.csv"):
        new.replace(config.RAW_DIR / new.name)
    staging.rmdir()

    print("\nWritten to data/raw/:")
    for subfield, (n, with_doi) in counts.items():
        print(f"  {subfield + '.csv':28s} {n:5d} records, "
              f"{with_doi} with a publisher DOI")
    print(f"  {'total':28s} {sum(c[0] for c in counts.values()):5d} records, "
          f"{sum(c[1] for c in counts.values())} with a publisher DOI")


if __name__ == "__main__":
    main()
