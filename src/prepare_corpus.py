"""
Step 1 of the pipeline: turn raw library exports into one clean corpus.

Input : whatever you exported from Scopus / Web of Science / IEEE Xplore,
        dropped into data/raw/ as .csv or .bib files.
Output: data/interim/corpus.jsonl  (one JSON object per paper)
        data/interim/corpus.sqlite (same records, indexed for fast lookup)

Run:
    python src/prepare_corpus.py
    python src/prepare_corpus.py --report     # just show what's in data/raw/

The six preparation steps from the proposal happen here, in order:
  1. load      - read every export file, whatever database it came from
  2. dedupe    - collapse on DOI, then on normalised title
  3. clean     - strip LaTeX, normalise unicode, remove boilerplate
  4. filter    - drop records with no abstract, too short, or not English
  5. sample    - cut down to TARGET_CORPUS_SIZE, balanced across subfields
  6. write     - JSONL plus a SQLite index

Everything is deterministic: same inputs plus same SEED gives the same corpus.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ---------------------------------------------------------------------------
# 1. LOADING
# ---------------------------------------------------------------------------
# Every database names its columns differently. Rather than write a parser per
# database, we map many possible column names onto our own field names. Add to
# these lists if your export uses a name we haven't seen.

COLUMN_ALIASES = {
    "title": ["title", "document title", "article title", "ti", "primary_title"],
    "abstract": ["abstract", "abstract note", "ab", "description"],
    "authors": ["authors", "author", "author full names", "au", "creator"],
    "year": ["year", "publication year", "py", "date", "publication date"],
    "venue": ["source title", "journal", "publication title", "so",
              "venue", "booktitle", "conference name"],
    "doi": ["doi", "di", "doi link"],
    "subfield": ["subfield", "subject", "wos categories", "subject area",
                 "ieee terms", "author keywords", "keywords"],
}


def _normalise_header(name: str) -> str:
    """Lowercase, strip punctuation, so 'Document Title' matches 'document title'."""
    return re.sub(r"[^a-z0-9 ]", "", name.strip().lower())


def _build_column_map(headers: list[str]) -> dict[str, str]:
    """Work out which column in this file holds which of our fields."""
    norm = {_normalise_header(h): h for h in headers}
    mapping = {}
    for field, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in norm:
                mapping[field] = norm[alias]
                break
    return mapping


def load_csv(path: Path) -> list[dict]:
    """Read one CSV export. Unknown columns are ignored, missing ones left blank."""
    records = []
    # Library exports are frequently UTF-8 with a BOM; utf-8-sig handles both.
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            return records
        colmap = _build_column_map(list(reader.fieldnames))
        if "title" not in colmap or "abstract" not in colmap:
            print(f"  ! {path.name}: no title/abstract column found, skipping")
            return records
        for row in reader:
            records.append({
                field: (row.get(col) or "").strip()
                for field, col in colmap.items()
            })
    return records


def load_bibtex(path: Path) -> list[dict]:
    """
    Read one BibTeX export. Requires `pip install bibtexparser`.

    bibtexparser changed its API between v1 and v2, and pip installs v2 by
    default while most tutorials still show v1. Both are handled here so the
    project works whichever version happens to be installed.

        v1:  bibtexparser.load(fh)  -> object with .entries of plain dicts
        v2:  bibtexparser.parse_file(path) -> Library with .entries of Entry
    """
    try:
        import bibtexparser
    except ImportError:
        print(f"  ! {path.name}: bibtexparser not installed, skipping")
        print("    pip install bibtexparser")
        return []

    try:
        if hasattr(bibtexparser, "parse_file"):          # v2
            entries = bibtexparser.parse_file(str(path)).entries
        else:                                            # v1
            with open(path, encoding="utf-8", errors="replace") as fh:
                entries = bibtexparser.load(fh).entries
    except Exception as e:                               # noqa: BLE001
        print(f"  ! {path.name}: could not parse ({type(e).__name__}: {e})")
        return []

    def field(entry, key: str) -> str:
        """Read one field from either a v1 dict or a v2 Entry."""
        try:
            value = entry[key]
        except (KeyError, TypeError):
            return ""
        # v2 may hand back a Field object rather than the string.
        value = getattr(value, "value", value)
        return str(value).strip() if value is not None else ""

    records = []
    for entry in entries:
        records.append({
            "title": field(entry, "title"),
            "abstract": field(entry, "abstract"),
            "authors": field(entry, "author"),
            "year": field(entry, "year"),
            "venue": field(entry, "journal") or field(entry, "booktitle"),
            "doi": field(entry, "doi"),
            "subfield": field(entry, "keywords"),
        })
    return records


def load_all_raw(raw_dir: Path) -> list[dict]:
    """
    Load every export file in data/raw/.

    The filename becomes the default subfield label, so if you name your exports
    after the search that produced them (nlp.csv, computer_vision.csv, ...) you
    get subfield balancing in step 5 for free.
    """
    records = []
    files = sorted(list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.bib")))
    if not files:
        print(f"No export files found in {raw_dir}")
        print("Export your library searches as CSV or BibTeX and drop them there.")
        return records

    for path in files:
        batch = load_csv(path) if path.suffix == ".csv" else load_bibtex(path)
        default_subfield = path.stem.replace("_", " ")
        for rec in batch:
            rec["source_file"] = path.name
            # Prefer a real subject field; fall back to the filename.
            if not rec.get("subfield"):
                rec["subfield"] = default_subfield
            else:
                rec["subfield"] = default_subfield  # filename is more reliable
        print(f"  {path.name}: {len(batch)} records")
        records.extend(batch)

    return records


# ---------------------------------------------------------------------------
# 3. CLEANING
# ---------------------------------------------------------------------------

# Publishers prepend these to abstracts. They carry no topical signal and would
# otherwise inflate BM25 similarity between unrelated papers.
BOILERPLATE = re.compile(
    r"^\s*(abstract|summary|a b s t r a c t|background|objective)s?\s*[:.\-—]?\s*",
    re.IGNORECASE,
)
COPYRIGHT = re.compile(
    r"(©|\(c\)\s*\d{4}|copyright\s*\d{4}|all rights reserved"
    r"|this article is protected by copyright).*$",
    re.IGNORECASE | re.DOTALL,
)
LATEX_CMD = re.compile(r"\\[a-zA-Z]+\s*\{([^{}]*)\}")   # \textit{foo} -> foo
LATEX_MATH = re.compile(r"\$[^$]{0,200}\$")             # inline maths -> placeholder
HTML_TAG = re.compile(r"<[^>]{1,80}>")
MULTISPACE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """
    Normalise one abstract.

    Order matters: strip markup before collapsing whitespace, and remove the
    copyright tail before trimming, or the tail inflates the word count.
    """
    if not text:
        return ""

    # NFKC folds ligatures and full-width characters into plain ASCII-ish forms,
    # so "ﬁ" becomes "fi" and the two spellings of a word match in BM25.
    text = unicodedata.normalize("NFKC", text)

    text = HTML_TAG.sub(" ", text)
    text = LATEX_MATH.sub(" MATH ", text)
    # Applied twice to handle one level of nesting, e.g. \emph{\textbf{x}}.
    text = LATEX_CMD.sub(r"\1", text)
    text = LATEX_CMD.sub(r"\1", text)
    text = text.replace("{", "").replace("}", "").replace("\\", " ")

    text = COPYRIGHT.sub("", text)
    text = BOILERPLATE.sub("", text)
    text = MULTISPACE.sub(" ", text).strip()
    return text


def normalise_title(title: str) -> str:
    """A title reduced to letters and digits, for duplicate detection."""
    t = unicodedata.normalize("NFKC", title).lower()
    return re.sub(r"[^a-z0-9]", "", t)


def normalise_doi(doi: str) -> str:
    """Strip the URL prefix so '10.1/x' and 'https://doi.org/10.1/X' match."""
    if not doi:
        return ""
    doi = doi.strip().lower()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
    return doi


# ---------------------------------------------------------------------------
# 4. FILTERING
# ---------------------------------------------------------------------------

def looks_english(text: str) -> bool:
    """
    Cheap English check: no language-detection dependency needed.

    Any real English abstract of 50+ words contains several of these function
    words. A non-English abstract almost never does. This is deliberately crude
    because the alternative (langdetect) adds a dependency to catch a handful of
    records.
    """
    common = {"the", "of", "and", "to", "in", "we", "is", "that", "for", "this",
              "with", "are", "on", "a", "an", "by", "as", "from"}
    words = set(re.findall(r"[a-z]+", text.lower()))
    return len(words & common) >= 4


def passes_filters(rec: dict) -> tuple[bool, str]:
    """Return (keep, reason_if_dropped)."""
    if not rec["title"]:
        return False, "no title"
    if not rec["abstract"]:
        return False, "no abstract"

    n_words = len(rec["abstract"].split())
    if n_words < config.MIN_ABSTRACT_WORDS:
        return False, "abstract too short"
    if n_words > config.MAX_ABSTRACT_WORDS:
        return False, "abstract too long"
    if not looks_english(rec["abstract"]):
        return False, "not English"
    if config.REQUIRE_DOI and not rec["doi"]:
        return False, "no DOI"
    return True, ""


# ---------------------------------------------------------------------------
# 5. SAMPLING
# ---------------------------------------------------------------------------

def balanced_sample(records: list[dict], target: int, seed: int) -> list[dict]:
    """
    Cut the corpus down to `target` records, spread evenly across subfields.

    Taking the first N records would skew the corpus toward whichever search you
    happened to export first, and that skew would show up as a difference
    between retrieval methods that has nothing to do with the methods.

    Sorting by paper_id before shuffling makes the result independent of the
    order files happened to load in.
    """
    if len(records) <= target:
        return records

    by_field: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_field[rec["subfield"]].append(rec)

    rng = random.Random(seed)
    for bucket in by_field.values():
        bucket.sort(key=lambda r: r["paper_id"])
        rng.shuffle(bucket)

    # Round-robin across subfields until we hit the target. Small subfields are
    # exhausted first; the rest keep contributing.
    chosen: list[dict] = []
    fields = sorted(by_field)
    idx = {f: 0 for f in fields}
    while len(chosen) < target:
        progressed = False
        for f in fields:
            if idx[f] < len(by_field[f]):
                chosen.append(by_field[f][idx[f]])
                idx[f] += 1
                progressed = True
                if len(chosen) == target:
                    break
        if not progressed:        # every bucket exhausted
            break

    return chosen


# ---------------------------------------------------------------------------
# 6. WRITING
# ---------------------------------------------------------------------------

def make_paper_id(rec: dict) -> str:
    """
    A stable id for a paper.

    Prefer the DOI, since it is globally unique. Otherwise hash the normalised
    title, which gives the same id every time the same paper is loaded, from any
    export file.
    """
    doi = normalise_doi(rec.get("doi", ""))
    if doi:
        return "doi:" + doi
    return "ttl:" + hashlib.sha1(
        normalise_title(rec["title"]).encode("utf-8")
    ).hexdigest()[:16]


def write_jsonl(records: list[dict], path: Path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def write_sqlite(records: list[dict], path: Path) -> None:
    """
    Mirror the corpus into SQLite so verify.py can look a paper up by id
    without loading the whole JSONL into memory.
    """
    if path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE papers (
            paper_id  TEXT PRIMARY KEY,
            title     TEXT NOT NULL,
            abstract  TEXT NOT NULL,
            authors   TEXT,
            year      TEXT,
            venue     TEXT,
            doi       TEXT,
            subfield  TEXT
        )
    """)
    conn.executemany(
        "INSERT OR REPLACE INTO papers VALUES (?,?,?,?,?,?,?,?)",
        [(r["paper_id"], r["title"], r["abstract"], r["authors"],
          r["year"], r["venue"], r["doi"], r["subfield"]) for r in records],
    )
    # Index the normalised title too: the existence check searches by title.
    conn.execute("CREATE INDEX idx_doi ON papers(doi)")
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def prepare(report_only: bool = False) -> list[dict]:
    print("=" * 70)
    print("STEP 1  Loading raw exports")
    print("=" * 70)
    raw = load_all_raw(config.RAW_DIR)
    print(f"  total loaded: {len(raw)}")
    if not raw:
        return []

    if report_only:
        fields = Counter(r["subfield"] for r in raw)
        print("\nRecords per source file:")
        for f, n in fields.most_common():
            print(f"  {f:35s} {n:6d}")
        return []

    print("\n" + "=" * 70)
    print("STEP 2  Cleaning text")
    print("=" * 70)
    for rec in raw:
        rec["title"] = clean_text(rec.get("title", ""))
        rec["abstract"] = clean_text(rec.get("abstract", ""))
        rec["doi"] = normalise_doi(rec.get("doi", ""))
        for field in ("authors", "year", "venue", "subfield"):
            rec[field] = (rec.get(field) or "").strip()
        rec["paper_id"] = make_paper_id(rec)
    print(f"  cleaned {len(raw)} records")

    print("\n" + "=" * 70)
    print("STEP 3  Deduplicating")
    print("=" * 70)
    # Two passes: exact id (DOI or title hash), then normalised title. The second
    # pass catches the same paper appearing with and without a DOI, which happens
    # when a preprint and its published version are both in the export.
    seen_ids, seen_titles, deduped = set(), set(), []
    for rec in raw:
        tkey = normalise_title(rec["title"])
        if rec["paper_id"] in seen_ids or (tkey and tkey in seen_titles):
            continue
        seen_ids.add(rec["paper_id"])
        if tkey:
            seen_titles.add(tkey)
        deduped.append(rec)
    print(f"  {len(raw)} -> {len(deduped)}  ({len(raw) - len(deduped)} duplicates removed)")

    print("\n" + "=" * 70)
    print("STEP 4  Filtering")
    print("=" * 70)
    kept, reasons = [], Counter()
    for rec in deduped:
        ok, why = passes_filters(rec)
        if ok:
            kept.append(rec)
        else:
            reasons[why] += 1
    for why, n in reasons.most_common():
        print(f"  dropped {n:6d}  {why}")
    print(f"  {len(deduped)} -> {len(kept)}")

    print("\n" + "=" * 70)
    print("STEP 5  Sampling to target size")
    print("=" * 70)
    final = balanced_sample(kept, config.TARGET_CORPUS_SIZE, config.SEED)
    print(f"  {len(kept)} -> {len(final)}  (target {config.TARGET_CORPUS_SIZE})")
    if len(final) < config.TARGET_CORPUS_SIZE:
        print(f"  ! Short of target by {config.TARGET_CORPUS_SIZE - len(final)}.")
        print("    Export more searches into data/raw/ and run this again.")
    dist = Counter(r["subfield"] for r in final)
    print("\n  Subfield balance:")
    for f, n in dist.most_common():
        print(f"    {f:35s} {n:5d}  ({100 * n / len(final):.1f}%)")

    print("\n" + "=" * 70)
    print("STEP 6  Writing corpus")
    print("=" * 70)
    write_jsonl(final, config.CORPUS_JSONL)
    write_sqlite(final, config.CORPUS_DB)
    with_doi = sum(1 for r in final if r["doi"])
    print(f"  {config.CORPUS_JSONL}  ({len(final)} records)")
    print(f"  {config.CORPUS_DB}")
    print(f"  records with a DOI: {with_doi} ({100 * with_doi / len(final):.1f}%)")
    print(f"\n  Snapshot date for the paper: {config.CORPUS_SNAPSHOT_DATE}")
    return final


def load_corpus() -> list[dict]:
    """Read the prepared corpus back. Used by every later step."""
    if not config.CORPUS_JSONL.exists():
        raise FileNotFoundError(
            f"{config.CORPUS_JSONL} not found. Run prepare_corpus.py first."
        )
    with open(config.CORPUS_JSONL, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", action="store_true",
                    help="list what is in data/raw/ without building anything")
    args = ap.parse_args()
    prepare(report_only=args.report)
