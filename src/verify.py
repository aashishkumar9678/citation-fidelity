"""
Step 6: the verifier -- the part the research question actually turns on.

Two independent checks per citation:

  A. EXISTENCE   Is this a real paper?
                 Look the title up in OpenAlex, then Crossref as a fallback,
                 and fuzzy-match the returned title against what the model
                 wrote.

  B. SUPPORT     Does that paper actually back the claim?
                 Run a natural-language-inference model over
                 (abstract = premise, claim = hypothesis) and read off the
                 entailment probability.

Why the existence check queries OpenAlex and Crossref rather than our own
corpus: our corpus is 3,000 papers, but the real literature is millions. If a
model cites a genuine paper that happens not to be in our 3,000, searching
only our index would call it a fabrication. That would be a measurement
artefact, not a finding -- and it would inflate exactly the number the study
is about.

Every API response is cached to disk. Re-running verification on the same
citations costs nothing and hits no server.

    python src/verify.py --title "Attention Is All You Need"
    python src/verify.py --selftest
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

def _cache_path(kind: str, key: str) -> Path:
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]
    d = config.CACHE_DIR / kind
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{h}.json"


def cached_get(kind: str, key: str, fetch_fn):
    """
    Return a cached response, or fetch and cache it.

    Caching is what makes the verification step restartable. A run over 700
    citations takes several minutes of API calls; without the cache, a crash
    at citation 650 would mean starting over.
    """
    path = _cache_path(kind, key)
    if path.exists():
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if not _is_failed_response(cached):
                return cached
            path.unlink()      # failure saved by an older version: retry it
        except json.JSONDecodeError:
            path.unlink()      # corrupt cache entry: drop it and refetch

    result = fetch_fn()
    # A failed request says nothing about the paper. Saving it would turn one
    # brief outage into a permanent "unreachable" on every later run.
    if not _is_failed_response(result):
        path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    time.sleep(config.API_DELAY_SECONDS)   # be polite between live calls
    return result


def _is_failed_response(result) -> bool:
    """The fetchers return {} or {"error": ...} when a request fails."""
    return not result or "error" in result


# ---------------------------------------------------------------------------
# A. EXISTENCE
# ---------------------------------------------------------------------------

def normalise_for_match(title: str) -> str:
    """Lowercase, letters and digits only, so punctuation never breaks a match."""
    return re.sub(r"[^a-z0-9 ]", " ", title.lower()).strip()


def title_similarity(cited: str, found: str) -> float:
    """
    0-100 similarity between the title a model cited and one a database returned.

    Two scores are combined, because they fail in opposite directions.

    token_sort_ratio compares the full strings with word order ignored. It is
    strict, and it is the right default -- but it punishes a LENGTH difference
    hard. "An Image is Worth 16x16 Words" against the real record,
    "An Image is Worth 16x16 Words: Transformers for Image Recognition at
    Scale", scores only 57. That paper is real; the model simply dropped the
    subtitle. Scoring it as fabricated would inflate the fabrication rate and
    deflate citation-support precision.

    partial_ratio finds the best-matching window, so a correct title missing
    its subtitle scores near 100. On its own it is far too permissive, so it is
    only trusted under two conditions:

      - The cited title has at least config.MIN_WORDS_FOR_PARTIAL words. A
        short generic title like "Deep Learning" would match almost anything.
      - The cited title is no longer than the record. Dropping a subtitle can
        only shorten a title. Without this rule an invented title built around
        a real one, "Attention Is All You Need for Lunar Soil Classification",
        would score 100 against "Attention Is All You Need".

    This is a methodological choice with a direction, and it belongs in the
    paper: it trades a small risk of accepting a wrong paper for a large
    reduction in wrongly-flagged real ones. A cited title that is the opening
    of a longer, different paper's title can still be accepted. Report both the
    threshold and this rule, and sanity-check a sample of accepted matches by
    hand.

    Prefers rapidfuzz. The difflib fallback applies the same two conditions, so
    the definition of a match does not depend on what is installed.
    """
    a, b = normalise_for_match(cited), normalise_for_match(found)
    if not a or not b:
        return 0.0

    use_partial = (len(a.split()) >= config.MIN_WORDS_FOR_PARTIAL
                   and len(a) <= len(b))

    try:
        from rapidfuzz import fuzz
        score = float(fuzz.token_sort_ratio(a, b))
        if use_partial:
            score = max(score, float(fuzz.partial_ratio(a, b)))
        return score
    except ImportError:
        from difflib import SequenceMatcher

        def ratio(x: str, y: str) -> float:
            return SequenceMatcher(None, x, y).ratio() * 100

        score = ratio(" ".join(sorted(a.split())), " ".join(sorted(b.split())))
        if use_partial:
            for start in range(len(b) - len(a) + 1):
                score = max(score, ratio(a, b[start:start + len(a)]))
        return score


def search_openalex(title: str) -> dict:
    """Search OpenAlex by title. Returns {} on any failure."""
    def _fetch():
        try:
            r = requests.get(
                "https://api.openalex.org/works",
                params={
                    "search": title[:300],
                    "per-page": 5,
                    **({"mailto": config.CONTACT_EMAIL}   # the polite pool
                       if config.CONTACT_EMAIL else {}),
                    **({"api_key": config.OPENALEX_API_KEY}
                       if config.OPENALEX_API_KEY else {}),
                },
                timeout=20,
            )
            if r.status_code != 200:
                return {"error": r.status_code, "results": []}
            return r.json()
        except requests.RequestException as e:
            return {"error": str(e), "results": []}

    return cached_get("openalex", title, _fetch)


def search_crossref(title: str) -> dict:
    """Fallback lookup. Crossref indexes some venues OpenAlex is thin on."""
    def _fetch():
        try:
            r = requests.get(
                "https://api.crossref.org/works",
                params={"query.bibliographic": title[:300], "rows": 5},
                headers={"User-Agent":
                         "citation-fidelity-study" + (f" (mailto:{config.CONTACT_EMAIL})"
                                                   if config.CONTACT_EMAIL else "")},
                timeout=20,
            )
            if r.status_code != 200:
                return {"error": r.status_code}
            return r.json()
        except requests.RequestException as e:
            return {"error": str(e)}

    return cached_get("crossref", title, _fetch)


def check_existence(title: str, year: str = "") -> dict:
    """
    Does this reference correspond to a real paper?

    Returns:
        exists        True / False / None   (None = no match, and at least one
                                             service could not be asked)
        source        which service matched
        match_score   0-100 title similarity
        matched_title what the service returned
        doi           the resolved DOI, if any
        year_mismatch the model's year disagrees with the record by >1 year

    A year mismatch does NOT make exists False. A real paper cited with the
    wrong year is a different error from an invented paper, and collapsing the
    two would blur the thing we are trying to measure. It is reported
    separately so you can decide during labelling.
    """
    out = {"exists": None, "source": "", "match_score": 0.0,
           "matched_title": "", "doi": "", "year_mismatch": False,
           "checked_title": title}

    if not title or len(title) < 8:
        out["exists"] = False
        out["source"] = "unparseable"
        return out

    lookup_failed = False

    # --- OpenAlex ---
    data = search_openalex(title)
    if "error" in data:
        lookup_failed = True
    else:
        for work in (data.get("results") or []):
            score = title_similarity(title, work.get("title") or "")
            if score > out["match_score"]:
                out.update(
                    match_score=score,
                    matched_title=work.get("title") or "",
                    doi=(work.get("doi") or "").replace("https://doi.org/", ""),
                    source="openalex",
                )
                out["_year"] = work.get("publication_year")

    # --- Crossref fallback, only if OpenAlex did not clear the bar ---
    if out["match_score"] < config.TITLE_MATCH_THRESHOLD:
        data = search_crossref(title)
        if "error" in data:
            lookup_failed = True
        else:
            for item in (data.get("message", {}).get("items") or []):
                cr_title = (item.get("title") or [""])[0]
                score = title_similarity(title, cr_title)
                if score > out["match_score"]:
                    parts = item.get("issued", {}).get("date-parts", [[None]])
                    out.update(
                        match_score=score,
                        matched_title=cr_title,
                        doi=item.get("DOI", ""),
                        source="crossref",
                    )
                    out["_year"] = parts[0][0] if parts and parts[0] else None

    found_year = out.pop("_year", None)
    matched = out["match_score"] >= config.TITLE_MATCH_THRESHOLD

    if not matched and lookup_failed:
        # "Not found" is only evidence of fabrication if every service answered.
        # The service that failed might hold this paper, so this includes one
        # service being rate-limited while the other finds nothing.
        out["exists"] = None
        out["source"] = "unreachable"
        return out

    out["exists"] = matched

    if out["exists"] and year and found_year:
        try:
            out["year_mismatch"] = abs(int(year) - int(found_year)) > 1
        except (TypeError, ValueError):
            pass

    return out


# ---------------------------------------------------------------------------
# B. SUPPORT
# ---------------------------------------------------------------------------

def check_existence_offline(title: str, year: str = "") -> dict:
    """
    A deterministic stand-in for check_existence(), for testing the pipeline
    without touching the network.

    It decides "exists" by hashing the title, so the same title always gets the
    same answer and a dry run is reproducible. THIS PRODUCES NO VALID DATA --
    it exists only so you can shake out the plumbing before spending API calls,
    and run_study.py stamps verify_mode=offline into the results so an offline
    run can never be mistaken for a real one.
    """
    h = int(hashlib.sha1(normalise_for_match(title).encode()).hexdigest(), 16)
    exists = (h % 10) < 7          # ~70% "real", a plausible-looking mix
    return {
        "exists": bool(title) and exists,
        "source": "offline-stub",
        "match_score": 95.0 if exists else 40.0,
        "matched_title": title if exists else "",
        "doi": f"10.0000/stub.{h % 100000}" if exists else "",
        "year_mismatch": False,
        "checked_title": title,
    }


class SupportChecker:
    """
    Wraps the NLI model.

    Premise  = the cited paper's abstract
    Hypothesis = the claim sentence the model attached the citation to

    High entailment means the abstract backs the claim. Load this once and
    reuse it; model loading is slow, scoring is fast.
    """

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or config.NLI_MODEL
        self.model = None
        self.label_order = None
        try:
            from sentence_transformers import CrossEncoder
            from src.device import pick_device
            self.model = CrossEncoder(self.model_name, device=pick_device())
            # Different NLI checkpoints order their labels differently. Read
            # the mapping off the config instead of assuming index 1 is
            # entailment -- getting this wrong silently inverts every score.
            cfg = getattr(self.model.model, "config", None)
            id2label = getattr(cfg, "id2label", None) if cfg else None
            if id2label:
                self.label_order = [id2label[i].lower() for i in sorted(id2label)]
        except ImportError:
            print("! sentence-transformers not installed - support check disabled")

    def entailment_probability(self, premise: str, hypothesis: str) -> float | None:
        """
        Highest probability that any one sentence of the premise entails the
        hypothesis, or None.

        NLI models are trained on single-sentence premises. Given a whole
        abstract they answer "neutral" even when one sentence states the claim:
        on six hand-written supported claims, whole-abstract scoring accepted
        one and this accepted all six, while neither accepted any of six
        unsupported claims or 40 unrelated pairs. A claim that needs two
        abstract sentences together can still be missed, which is a limitation
        to state in the paper.
        """
        if self.model is None or not premise or not hypothesis:
            return None

        import numpy as np
        # The second pattern splits "tasks.However", which some abstracts
        # contain when their source dropped the space after a full stop.
        sentences = [s for s in re.split(r"(?<=[.!?])\s+|(?<=[a-z0-9)][.!?])(?=[A-Z])",
                                         premise.strip())
                     if len(s.split()) >= config.MIN_PREMISE_SENTENCE_WORDS]
        scores = self.model.predict([(s, hypothesis) for s in sentences or [premise]])
        scores = np.asarray(scores, dtype=float)

        if scores.ndim == 1:        # a regression-style checkpoint
            return float(scores.max())

        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        probs = exp / exp.sum(axis=1, keepdims=True)

        idx = 2   # most NLI heads are [contradiction, neutral, entailment]
        if self.label_order:
            for i, lab in enumerate(self.label_order):
                if "entail" in lab:
                    idx = i
                    break
        return float(probs[:, idx].max())

    def check(self, claim: str, abstract: str) -> dict:
        """
        Map the claim onto the three labels used in manual labelling.

        yes      the abstract entails the whole sentence
        partial  it entails the sentence's main assertion, but not the clause
                 the model added after it ("..., demonstrating X")
        no       neither

        Generated sentences often state what a paper does and then embellish
        it. Only "yes" counts towards citation-support precision, so the
        primary metric stays strict; "partial" records the embellishment.
        """
        p = self.entailment_probability(abstract, claim)
        if p is None:
            return {"supports": None, "entailment_prob": None}
        if p >= config.SUPPORT_THRESHOLD:
            label = "yes"
        elif p >= config.PARTIAL_THRESHOLD:
            label = "partial"
        else:
            core = main_assertion(claim)
            p_core = self.entailment_probability(abstract, core) if core else None
            label = ("partial" if p_core is not None
                     and p_core >= config.SUPPORT_THRESHOLD else "no")
        return {"supports": label, "entailment_prob": round(p, 4)}


def main_assertion(claim: str) -> str:
    """
    The claim up to the first trailing clause, or "" if it has none.

    "This work introduces X, demonstrating Y." -> "This work introduces X."
    """
    m = re.search(r",\s+(?:\w+ing|which|while|thereby|whereas)\b", claim)
    if not m:
        return ""
    core = claim[:m.start()].strip()
    return core + "." if len(core.split()) >= 5 else ""


# ---------------------------------------------------------------------------
# Getting the abstract to check against
# ---------------------------------------------------------------------------

def fetch_abstract(doi: str, title: str) -> str:
    """
    Get the abstract of a verified paper.

    OpenAlex stores abstracts as an inverted index (word -> positions) for
    licensing reasons, so we rebuild the running text from it.
    """
    if not doi and not title:
        return ""

    def _fetch():
        try:
            if doi:
                url = f"https://api.openalex.org/works/https://doi.org/{doi}"
                params = {}
            else:
                url = "https://api.openalex.org/works"
                params = {"search": title[:300], "per-page": 1}
            if config.CONTACT_EMAIL:
                params["mailto"] = config.CONTACT_EMAIL
            if config.OPENALEX_API_KEY:
                params["api_key"] = config.OPENALEX_API_KEY
            r = requests.get(url, params=params, timeout=20)
            if r.status_code != 200:
                return {}
            data = r.json()
            return data if doi else (data.get("results") or [{}])[0]
        except requests.RequestException:
            return {}

    work = cached_get("abstract", doi or title, _fetch)
    inv = work.get("abstract_inverted_index")
    if not inv:
        return ""

    positions = [(pos, word) for word, poss in inv.items() for pos in poss]
    positions.sort()
    return " ".join(word for _, word in positions)


# ---------------------------------------------------------------------------
# The full two-stage check
# ---------------------------------------------------------------------------

_corpus_index: dict = {}


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (t or "").lower()).strip()


def match_corpus(title: str, corpus_by_id: dict | None) -> dict | None:
    """
    The corpus record this title names, if any.

    Every corpus record was downloaded from arXiv, so a match proves the paper
    exists, with no API call. This matters because Crossref does not index most
    arXiv preprints, so when OpenAlex is rate-limited a real retrieved paper
    would otherwise be left unchecked. The same rule and threshold apply to
    every arm: a no-retrieval citation that happens to name a corpus paper is
    found here too. Papers outside the corpus still go to OpenAlex/Crossref.
    """
    if not corpus_by_id or not title or len(title) < 8:
        return None
    key = id(corpus_by_id)
    if key not in _corpus_index:
        _corpus_index.clear()
        _corpus_index[key] = {_norm_title(r["title"]): r for r in corpus_by_id.values()}
    index = _corpus_index[key]
    exact = index.get(_norm_title(title))
    if exact:
        return exact
    best, best_score = None, 0.0
    for rec in corpus_by_id.values():
        score = title_similarity(title, rec["title"])
        if score > best_score:
            best, best_score = rec, score
    return best if best_score >= config.TITLE_MATCH_THRESHOLD else None


def corpus_existence(rec: dict, title: str, year: str = "") -> dict:
    """check_existence()'s result shape, for a citation matched in the corpus."""
    year_mismatch = False
    try:
        year_mismatch = bool(year) and abs(int(year) - int(rec["year"])) > 1
    except (TypeError, ValueError):
        pass
    return {"exists": True, "source": "corpus", "match_score": title_similarity(title, rec["title"]),
            "matched_title": rec["title"], "doi": rec.get("doi", ""),
            "year_mismatch": year_mismatch}


def verify_citation(row: dict, support_checker: SupportChecker | None,
                    corpus_by_id: dict | None = None,
                    offline: bool = False) -> dict:
    """
    Run both checks on one parsed citation row.

    Support is only checked when the paper exists: asking whether an invented
    paper supports a claim is meaningless, and scoring it anyway would pollute
    citation-support precision with noise.
    """
    title = row.get("ref_title") or row.get("ref_raw", "")
    result = dict(row)

    if row.get("ref_missing") in (True, "True"):
        # A marker with no reference entry names no paper, so there is nothing
        # to look up. Counting it as fabricated would measure whether the model
        # followed the output format, not whether it invented a source; it is
        # reported on its own as the dangling-marker rate instead.
        result.update({"exists": None, "exists_source": "no_reference",
                       "title_match_score": 0.0, "matched_title": "",
                       "resolved_doi": "", "year_mismatch": False,
                       "supports": None, "entailment_prob": None,
                       "abstract_found": False})
        return result

    corpus_rec = None if offline else match_corpus(title, corpus_by_id)
    if corpus_rec:
        existence = corpus_existence(corpus_rec, title, row.get("ref_year", ""))
    else:
        existence = (check_existence_offline(title, row.get("ref_year", "")) if offline
                     else check_existence(title, row.get("ref_year", "")))
    result.update({
        "exists": existence["exists"],
        "exists_source": existence["source"],
        "title_match_score": round(existence["match_score"], 1),
        "matched_title": existence["matched_title"],
        "resolved_doi": existence["doi"],
        "year_mismatch": existence["year_mismatch"],
    })

    if existence["exists"] is not True:
        result.update({"supports": None, "entailment_prob": None,
                       "abstract_found": False})
        return result

    if offline:
        # Synthetic support label, hashed off the claim so a dry run is
        # reproducible. Its only purpose is to exercise the analysis code path
        # end to end; run_study stamps verify_mode=offline so these can never
        # be mistaken for measurements.
        h = int(hashlib.sha1(row["claim"].encode()).hexdigest(), 16) % 100
        label = "yes" if h < 55 else ("partial" if h < 75 else "no")
        result.update({"supports": label, "entailment_prob": round(h / 100, 2),
                       "abstract_found": True})
        return result

    # Prefer our own corpus copy of the abstract (free, instant) and only call
    # the API when the paper is not one of our 3,000.
    abstract = corpus_rec["abstract"] if corpus_rec else ""
    if not abstract and corpus_by_id and existence["doi"]:
        rec = corpus_by_id.get("doi:" + existence["doi"].lower())
        if rec:
            abstract = rec["abstract"]
    if not abstract:
        abstract = fetch_abstract(existence["doi"], existence["matched_title"])

    result["abstract_found"] = bool(abstract)
    if not abstract or support_checker is None:
        result.update({"supports": None, "entailment_prob": None})
        return result

    result.update(support_checker.check(row["claim"], abstract))
    return result


# ---------------------------------------------------------------------------

def selftest() -> None:
    """The title matcher's known traps, then live lookups (needs network)."""
    print("Title matcher self-test\n" + "-" * 60)
    matcher_cases = [
        # A real paper cited without its subtitle must still match.
        ("An Image is Worth 16x16 Words",
         "An Image is Worth 16x16 Words: Transformers for Image Recognition "
         "at Scale", True),
        ("BERT: Pre-training of Deep Bidirectional Transformers",
         "BERT: Pre-training of Deep Bidirectional Transformers for Language "
         "Understanding", True),
        # A short generic title must not match by substring.
        ("Deep Learning", "Deep Learning for Medical Image Analysis", False),
        # An invented title built around a real one must not match.
        ("Attention Is All You Need for Lunar Soil Classification",
         "Attention Is All You Need", False),
    ]
    for cited, found, expected in matcher_cases:
        score = title_similarity(cited, found)
        accepted = score >= config.TITLE_MATCH_THRESHOLD
        verdict = "OK " if accepted == expected else "MISS"
        print(f"[{verdict}] score={score:5.1f} {cited[:56]}")

    print("\nExistence check self-test\n" + "-" * 60)
    cases = [
        ("Attention Is All You Need", True),
        ("Enabling Large Language Models to Generate Text with Citations", True),
        ("An Image is Worth 16x16 Words", True),
        ("Quantum Hyperbolic Transformers for Lunar Soil Classification", False),
    ]
    for title, expected in cases:
        r = check_existence(title)
        verdict = "OK " if r["exists"] == expected else "MISS"
        print(f"[{verdict}] exists={str(r['exists']):5s} "
              f"score={r['match_score']:5.1f} src={r['source']:10s} {title[:46]}")
        if r["matched_title"]:
            print(f"        matched: {r['matched_title'][:66]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--title")
    ap.add_argument("--claim")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return

    if not args.title:
        ap.error("pass --title or --selftest")

    r = check_existence(args.title)
    print(json.dumps(r, indent=2))

    if args.claim and r["exists"]:
        abstract = fetch_abstract(r["doi"], r["matched_title"])
        if abstract:
            print(json.dumps(SupportChecker().check(args.claim, abstract), indent=2))
        else:
            print("(no abstract available for the support check)")


if __name__ == "__main__":
    main()
