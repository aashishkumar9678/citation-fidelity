"""
Step 5: pull (claim sentence, reference) pairs out of the generated passage.

This is the unit of analysis from slide 7: ONE claim sentence paired with ONE
reference. A sentence citing [2,5] produces two rows, because each citation is
judged separately.

    parse_passage(text) -> list of {claim, ref_number, ref_raw, title, authors, year, venue}

It is the least glamorous file in the project and the one most likely to lose
you data. A passage whose references fail to parse is a passage you cannot
score, so the parse rate is itself a number worth reporting.

Test it on its own:
    python src/parse_citations.py --demo
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Splitting the passage from the reference list
# ---------------------------------------------------------------------------

# Models vary the header: "REFERENCES:", "References", "**References**".
REFS_HEADER = re.compile(
    r"^\s*\**\s*(references|bibliography|works cited)\s*\**\s*:?\s*$",
    re.IGNORECASE | re.MULTILINE,
)


# One reference entry: "[3] Body ending in a year." A body that ends with a
# year (or mentions arXiv) is a reference; prose almost never does.
REF_ENTRY = re.compile(r"\[(\d{1,2})\]\s*([^\[\]]+?)(?=\s*\[\d{1,2}\]|\s*$)", re.S)
REF_BODY_END = re.compile(r"(19|20)\d{2}[a-z]?\)?[.,]?\s*$|arxiv", re.IGNORECASE)


def _looks_like_reference(body: str) -> bool:
    body = body.strip()
    return (bool(body) and body[0] not in ".,;:" and len(body) < 400
            and bool(REF_BODY_END.search(body)))


def _trailing_reference_run(text: str) -> int | None:
    """
    Where an unheaded reference list starts, if the passage ends with one.

    Small models often skip the "REFERENCES:" header and append the list
    straight after the prose, sometimes on the same line:
    "...consistency [5]. [1] Zhang, Y. Title. ACL, 2019. [2] ...". The list
    starts at a "[1]" from which every entry to the end of the text is a
    reference, numbered 1, 2, 3... in order. Requiring that whole run is what
    stops an in-text "[1]." from being taken for a list.
    """
    for start in [m.start() for m in re.finditer(r"\[1\]", text)]:
        if not text[:start].strip():
            continue
        entries = REF_ENTRY.findall(text[start:])
        joined = "".join(f"[{n}]{b}" for n, b in entries)
        if (len(entries) >= 1
                and [int(n) for n, _ in entries] == list(range(1, len(entries) + 1))
                and all(_looks_like_reference(b) for _, b in entries)
                and len(re.sub(r"\s", "", joined))
                    >= len(re.sub(r"\s", "", text[start:])) - 2):
            return start
    return None


def split_sections(text: str) -> tuple[str, str]:
    """
    Return (passage, reference_block). Reference block is '' if absent.

    Reference lines are collected from anywhere, not only after the header:
    models sometimes echo the list before "REFERENCES:", or stop partway
    through the list that follows it. Entries after the header come first;
    a number missing there is filled from a reference line elsewhere.
    """
    match = REFS_HEADER.search(text)
    if match:
        passage, block = text[:match.start()], text[match.end():]
    else:
        cut = _trailing_reference_run(text)
        if cut is None:
            passage, block = text, ""
        else:
            passage, block = text[:cut], text[cut:]
            # put one entry per line so REF_LINE sees each
            block = re.sub(r"\s+(?=\[\d{1,2}\]\s)", "\n", block)

    # Whole lines in the prose that are themselves reference entries.
    keep, extra = [], []
    for line in passage.splitlines():
        m = re.match(r"^\s*\[(\d{1,2})\]\s*(.+?)\s*$", line)
        if m and _looks_like_reference(m.group(2)) and not CITE_MARKER.search(m.group(2)):
            extra.append(line.strip())
        else:
            keep.append(line)
    if extra:
        have = {int(n) for n in re.findall(r"^\s*\[(\d{1,2})\]", block, re.M)}
        fill = [l for l in extra
                if int(re.match(r"\[(\d{1,2})\]", l).group(1)) not in have]
        block = "\n".join([block.strip()] + fill) if block.strip() else "\n".join(fill)
    return "\n".join(keep).strip(), block.strip()


# ---------------------------------------------------------------------------
# The reference list
# ---------------------------------------------------------------------------

# "[3] Smith, J. Title Here. Venue, 2021."
REF_LINE = re.compile(r"^\s*\[(\d{1,2})\]\s*(.+?)\s*$", re.MULTILINE)

YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")

# Abbreviations whose trailing period is NOT a field separator. Without this,
# "ACM Trans. Softw. Eng., 2022" splits into three segments and pushes the
# title out of position. Extend the list if your corpus uses other short forms.
ABBREVIATIONS = [
    "Trans", "Softw", "Eng", "Proc", "Conf", "Int", "Intl", "Comput", "Sci",
    "Syst", "Res", "Lett", "Rev", "Appl", "Technol", "Inf", "Mach", "Learn",
    "Intell", "Netw", "Med", "Biol", "Phys", "Chem", "Math", "Stat", "Assoc",
    "Annu", "Symp", "Workshop", "Vol", "No", "pp", "Ed", "Eds", "Univ", "Dept",
]
ABBREV_RE = re.compile(
    r"\b(" + "|".join(ABBREVIATIONS) + r")\.(?=\s)", re.IGNORECASE
)
_ABBREV_SENTINEL = "\x00"   # a character that cannot occur in a reference line

# Two common styles mark the title explicitly, which beats counting segments:
# GB/T 7714 ends it with a document code, "Title[J]. Venue, 2021", and IEEE puts
# it in quotes after the authors, 'A. Author, "Title," Venue, 2021'. The comma
# before the quote stops a quoted word inside a plain title from matching.
GBT_MARKER = re.compile(r"\[[A-Z](?:/[A-Z]+)?\]")
IEEE_TITLE = re.compile(r",\s*[“\"]\s*([^”\"]+?)\s*,?\s*[”\"]")
# A final segment that is only a date, as in "Venue. 2023 Apr 19."
DATE_ONLY = re.compile(r"^\(?(19|20)\d{2}(\s+[A-Z][a-z]{2})?(\s+\d{1,2})?\)?$")


def parse_reference_line(raw: str) -> dict:
    """
    Pull author / title / venue / year out of one reference string.

    The format we asked for is "Authors. Title. Venue, Year." so we work from
    the END, which is far more reliable than working forward. Author blocks
    contain an unpredictable number of periods -- initials, "et al." -- so
    counting segments from the left puts the title in the wrong place as soon
    as an author name is formatted differently. The venue is always last and
    the title always sits immediately before it.

    We split on ". " (period followed by space) rather than bare ".", which
    keeps "16x16" and version numbers intact.

    This is heuristic by nature. The raw string is always kept, so a human can
    check any parse and verify.py can fall back to searching the full string.
    """
    out = {"raw": raw, "authors": "", "title": "", "venue": "", "year": ""}

    ym = YEAR.search(raw)
    if ym:
        out["year"] = ym.group(1)

    gbt = GBT_MARKER.search(raw)
    if gbt:
        before = re.split(r"\.\s+", raw[:gbt.start()].strip())
        out["title"] = before[-1].strip()
        out["authors"] = ". ".join(before[:-1]).strip()
        out["venue"] = re.split(r",\s*(?:19|20)\d{2}", raw[gbt.end():])[0].strip(" .,")
        return out

    ieee = IEEE_TITLE.search(raw)
    if ieee and len(ieee.group(1).split()) >= 3:
        out["title"] = ieee.group(1).strip()
        out["authors"] = raw[:ieee.start()].strip()
        out["venue"] = re.split(r",", raw[ieee.end():].strip(" ,"))[0].strip(" .")
        return out

    # Hide abbreviation periods behind a sentinel, split, then restore them.
    text = ABBREV_RE.sub(lambda m: m.group(1) + _ABBREV_SENTINEL, raw.strip())
    text = text.rstrip(".")
    segments = [s.replace(_ABBREV_SENTINEL, ".").strip()
                for s in re.split(r"\.\s+", text) if s.strip()]
    if len(segments) > 1 and DATE_ONLY.match(segments[-1]):
        segments.pop()

    def strip_year(s: str) -> str:
        return re.sub(r",?\s*\(?\b(19|20)\d{2}\b\)?\.?\s*$", "", s).strip(" ,.")

    if len(segments) >= 3:
        # Authors. Title. Venue, Year.  -- the expected shape.
        out["venue"] = strip_year(segments[-1])
        out["title"] = segments[-2]
        out["authors"] = ". ".join(segments[:-2])
    elif len(segments) == 2:
        # Ambiguous: either "Authors. Title" or "Title. Venue, Year".
        # A trailing year means the last segment is a venue, so the first is
        # the title. Otherwise assume authors came first.
        if YEAR.search(segments[-1]):
            out["title"] = segments[0]
            out["venue"] = strip_year(segments[-1])
        else:
            out["authors"] = segments[0]
            out["title"] = segments[1]
    elif segments:
        # Unsplittable. Treat the whole line as the title so verification can
        # still attempt a lookup rather than discarding the citation.
        out["title"] = strip_year(segments[0])

    # Some models wrap the title: "(2019). [BERT: Pre-training ...]. NAACL."
    out["title"] = out["title"].strip(" []*_")

    # A "title" that is only a year or a couple of characters is a parse
    # failure, not a title. Blank it so verify.py falls back to the raw string.
    if len(re.sub(r"[^A-Za-z]", "", out["title"])) < 8:
        out["title"] = ""

    return out


def parse_reference_block(block: str) -> dict[int, dict]:
    """Map reference number -> parsed fields. The first entry for a number wins."""
    refs = {}
    for num, body in REF_LINE.findall(block):
        refs.setdefault(int(num), parse_reference_line(body.strip()))
    return refs


# ---------------------------------------------------------------------------
# The passage
# ---------------------------------------------------------------------------

# Matches [3] and [2,5] and [2, 5] and [1-3]
CITE_MARKER = re.compile(r"\[(\d{1,2}(?:\s*[,\-–]\s*\d{1,2})*)\]")


def expand_marker(marker: str) -> list[int]:
    """'2,5' -> [2,5] and '1-3' -> [1,2,3]."""
    nums = []
    for chunk in re.split(r"\s*,\s*", marker):
        rng = re.match(r"^(\d+)\s*[\-–]\s*(\d+)$", chunk.strip())
        if rng:
            lo, hi = int(rng.group(1)), int(rng.group(2))
            if 0 < hi - lo < 20:     # guard against a malformed "1-9999"
                nums.extend(range(lo, hi + 1))
        elif chunk.strip().isdigit():
            nums.append(int(chunk.strip()))
    return nums


def split_sentences(text: str) -> list[str]:
    """
    Split on sentence-final punctuation.

    The lookbehind avoids breaking on "et al." and single initials. A full NLP
    sentence splitter would be marginally better and adds a dependency for a
    handful of edge cases.
    """
    text = re.sub(r"\s+", " ", text).strip()
    # A sentence can open with a marker: "...tasks. [4] further advanced...".
    parts = re.split(r"(?<![A-Z])(?<!et al)[.!?]\s+(?=[A-Z\[])", text)
    return [p.strip() for p in parts if p.strip()]


# A run of markers read as one noun phrase: "[1], [2], and [3]".
MARKER_RUN = re.compile(
    CITE_MARKER.pattern + r"(?:\s*,?\s*(?:and\s+)?" + CITE_MARKER.pattern + r")*")
# Words after which a marker names a paper rather than closing a clause.
NOUN_SLOT = re.compile(r"\b(by|from|in|of|and|is|are|was|were|see)\s*$",
                       re.IGNORECASE)


LINKING_OPENER = re.compile(
    r"^(?:Furthermore|Additionally|Moreover|Lastly|Finally|Similarly|Likewise|"
    r"Also|Notably|Specifically|In addition|For instance|For example|"
    r"In particular|Building on this),\s+", re.IGNORECASE)


def claim_text(sentence: str) -> str:
    """
    The sentence with its citation markers removed, for the NLI model.

    A marker that closes a clause ("...self-attention [1].") is dropped. A
    marker that names the paper ("[4] introduces X", "the work by [3]") becomes
    "this work", because dropping it leaves a sentence with no subject, which
    the NLI model scores as unsupported whatever the paper says. Both prompt
    types produce both uses, so this treats every arm alike.
    """
    def replace(m: re.Match) -> str:
        before = sentence[:m.start()].rstrip()
        after = sentence[m.end():].lstrip()
        names_paper = (not before or before.endswith((".", ":", ";"))
                       or NOUN_SLOT.search(before)
                       or re.match(r"[a-z]", after)
                       or (before.endswith(",") and re.match(r"[a-z]", after)))
        if not names_paper:
            return ""
        plural = len(CITE_MARKER.findall(m.group(0))) > 1 or "," in m.group(0) \
            or "-" in m.group(0)
        phrase = "these works" if plural else "this work"
        at_start = not before or before.endswith((".", ":", ";"))
        return phrase.capitalize() if at_start else phrase

    claim = MARKER_RUN.sub(replace, sentence).strip()
    # A linking word says how the sentence relates to the one before it, not
    # anything about the paper, and the NLI model reads it as unsupported.
    claim = LINKING_OPENER.sub("", claim)
    claim = re.sub(r"\s+([.,;])", r"\1", claim)
    claim = re.sub(r",(\s*,)+", ",", claim)
    claim = re.sub(r"\s{2,}", " ", claim).strip(" .") + "."
    return claim[0].upper() + claim[1:]


def parse_passage(text: str) -> list[dict]:
    """
    Full parse: one row per (claim sentence, cited reference).

    A citation marker with no matching reference-list entry still produces a
    row, flagged with ref_missing. Dropping those would quietly hide a real
    failure mode -- the model citing [7] when it only listed six references.
    """
    passage, ref_block = split_sections(text)
    refs = parse_reference_block(ref_block)

    rows = []
    for sentence in split_sentences(passage):
        markers = CITE_MARKER.findall(sentence)
        if not markers:
            continue

        claim = claim_text(sentence)

        for marker in markers:
            for num in expand_marker(marker):
                ref = refs.get(num)
                rows.append({
                    "claim": claim,
                    "ref_number": num,
                    "ref_missing": ref is None,
                    "ref_raw": ref["raw"] if ref else "",
                    "ref_title": ref["title"] if ref else "",
                    "ref_authors": ref["authors"] if ref else "",
                    "ref_venue": ref["venue"] if ref else "",
                    "ref_year": ref["year"] if ref else "",
                })
    return rows


def parse_stats(text: str) -> dict:
    """Diagnostics worth logging per generation, to catch a silent parse failure."""
    passage, ref_block = split_sections(text)
    refs = parse_reference_block(ref_block)
    rows = parse_passage(text)
    return {
        "has_reference_block": bool(ref_block),
        "n_references_listed": len(refs),
        "n_sentences": len(split_sentences(passage)),
        "n_citation_rows": len(rows),
        "n_dangling_markers": sum(1 for r in rows if r["ref_missing"]),
    }


# ---------------------------------------------------------------------------

DEMO = """\
Early work established the transformer architecture for sequence modelling [1].
Later studies extended it to vision tasks [2,3].
A recent survey argues that scaling alone is insufficient [4].

REFERENCES:
[1] Vaswani, A. et al. Attention Is All You Need. NeurIPS, 2017.
[2] Dosovitskiy, A. An Image is Worth 16x16 Words. ICLR, 2021.
[3] Touvron, H. Training Data-Efficient Image Transformers. ICML, 2021.
[4] Kaplan, J. Scaling Laws for Neural Language Models. arXiv, 2020.
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--file", type=Path, help="a .txt file of generated output")
    args = ap.parse_args()

    text = DEMO if args.demo else args.file.read_text(encoding="utf-8")

    print("Parse statistics:")
    for k, v in parse_stats(text).items():
        print(f"  {k:24s} {v}")

    print("\nExtracted pairs:")
    for i, row in enumerate(parse_passage(text), start=1):
        flag = "  [DANGLING]" if row["ref_missing"] else ""
        print(f"\n{i}. claim : {row['claim']}")
        print(f"   ref   : [{row['ref_number']}] {row['ref_title']}{flag}")


if __name__ == "__main__":
    main()
