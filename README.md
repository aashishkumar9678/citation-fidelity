# Citation Fidelity in Retrieval-Augmented Literature Review

COMP 5112 — Research Methodology in Computer Science, Lakehead University
Aashish Kumar (1368005) · Nishaben Jani (1340882)

**Research question.** How much does retrieval grounding reduce hallucinated
and misattributed citations when an LLM writes a related-work section?

Four arms — no retrieval, BM25, dense, dense + reranker — over one fixed corpus
of 3,000 arXiv abstracts, with identical prompts, model, temperature and seed.
Retrieval is the only thing that changes. Every citation the model produces is
then checked twice: **does the paper exist** (the corpus, then OpenAlex, then
Crossref), and
**does it support the claim it was attached to** (an NLI model over the
abstract).

This is a measurement pipeline, not an application. It runs from the command
line and writes a CSV with one row per citation.

---

## Install

Python 3.9 or newer.

```
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-full.txt
python scripts/check_setup.py        # confirms packages, data and indexes
```

`requirements-core.txt` alone is enough for the corpus, BM25 retrieval, the
parser and the existence check. The full file adds PyTorch, transformers and
sentence-transformers for the dense arms, the language model and the support
check. Model weights download on first use into `~/.cache/huggingface`.

Add an OpenAlex API key, and optionally a `CONTACT_EMAIL`, to `.env`: OpenAlex
gives requests without one only a small daily budget shared by everyone on the
same IP (Colab exhausts it quickly), and citations it cannot look up are left
unchecked. Get a free key at https://help.openalex.org/api/authentication/, then:

```
cp .env.example .env        # then paste the key after OPENALEX_API_KEY=
```

`config.py` reads `.env` automatically; an `OPENALEX_API_KEY` environment
variable overrides it. `.env` is git-ignored and the key is never written into
`config.json`. `check_setup.py` reports whether a key is set.

---

## Run the study

### 1. Corpus and indexes (already built in `data/`)

```
python scripts/fetch_arxiv_corpus.py      # download ~3,700 arXiv records to data/raw/
python src/prepare_corpus.py              # clean, dedupe, sample 3,000 -> data/interim/
python src/build_indexes.py               # BM25 + dense -> data/indexes/
```

Only rerun these to rebuild the corpus. If you do, update
`CORPUS_SNAPSHOT_DATE` in `config.py` and rerun every arm.

### 2. Generation and verification

The 3B model needs a GPU with about 8 GB free; it ran out of memory on an
8 GB Mac. Run it on Colab with `notebooks/run_on_colab.ipynb` — the notebook's
first cell says how to upload the project. It runs:

```
python src/run_study.py --arm all --backend hf --verify live --include-heldout --run-id final_3b
python src/run_study.py --arm all --backend hf --verify live --include-heldout \
    --model Qwen/Qwen2.5-1.5B-Instruct --run-id final_1_5b
```

The second run is the model-size comparison. On an 8 GB Mac even the 1.5B
model can run out of memory on long retrieval prompts, so use Colab for both.
Add `--limit 2` to any run to test on two topics first.

A run without `--run-id` writes straight into `results/`: `citations.csv` (one
row per citation), `generations.csv` (every passage), `config.json` and
`run_log.txt`. With `--run-id NAME` it writes to `results/NAME/` instead, so
the two model-size runs sit side by side without overwriting each other.

### 3. Retrieval recall@k

```
python src/retrieval_eval.py --make-sheet   # labelling/relevance_sheet.csv, 203 papers
# fill the "relevant" column with 1 or 0
python src/retrieval_eval.py --score        # results/retrieval_recall.csv
```

Twelve topics, pooled from the top 10 of each retrieval arm. The sheet does not
say which arm found a paper. Recall is relative to that pool.

### 4. Manual labels and analysis

```
python src/make_labelling_sheet.py --run results/final_3b --sample 700
# both annotators fill in their sheet in labelling/, following PROTOCOL.txt
python src/make_labelling_sheet.py --run results/final_3b --merge
python src/analyze.py --run results/final_3b --labels labelling/labels_final_3b_merged.csv
```

`analyze.py` writes `main_results.csv` (Table 1), `per_subfield.csv` and
`figure_main.png` into the run folder, plus `agreement.txt` (Cohen's kappa) when
`--labels` is given. Without labels it reports the automatic verifier only.

```
python src/dashboard.py                          # results/dashboard.html
python src/dashboard.py --run results/final_3b   # results/final_3b/dashboard.html
python src/dashboard.py --run results/final_3b results/final_1_5b   # both models -> results/dashboard.html
```

The dashboard is one self-contained page: support and fabrication rates per
setup with 95% intervals, what happened to every citation, recall@k, any paper
checks, and a filterable table of every citation.

After a parser or verifier fix, re-check a run's saved passages without
generating them again:

```
python src/run_study.py --arm all --backend hf --verify live --run-id final_3b --reverify
```

### Test modes

`--backend mock` and `--verify offline` exercise the plumbing without models or
network. **They produce no valid data**: each row is stamped
`verify_mode: offline` and `analyze.py` prints a warning when it reads one.

---

## Files

```
config.py                     every setting, and nowhere else
.env.example                  template for .env, which holds the OpenAlex key

src/prepare_corpus.py         raw exports -> clean, deduplicated corpus
src/build_indexes.py          BM25 and dense indexes, both from identical text
src/retrieval.py              all four arms behind one retrieve(topic, k, arm)
src/generate.py               prompts and the local model
src/parse_citations.py        generated prose -> (claim, reference) pairs
src/verify.py                 existence via OpenAlex/Crossref, support via NLI
src/run_study.py              the runner; writes one row per citation
src/retrieval_eval.py         recall@k per arm from hand relevance labels
src/make_labelling_sheet.py   builds and merges the two annotator sheets
src/analyze.py                tables, Wilson intervals, Cohen's kappa, figure
src/dashboard.py              interactive results dashboard with charts
src/device.py                 picks CPU / Apple GPU / NVIDIA GPU

scripts/fetch_arxiv_corpus.py downloads the corpus from arXiv
scripts/check_setup.py        verifies the machine is ready
notebooks/run_on_colab.ipynb  the study on a free Colab GPU

data/topics.json              the 30 topics, 5 held out
data/raw/                     arXiv records, one CSV per subfield
data/interim/                 the 3,000-paper corpus
data/indexes/                 BM25 and dense indexes
data/cache/                   saved API responses, so reruns cost nothing
labelling/PROTOCOL.txt        rules for manual labelling
```

Every module runs on its own with `--help`.

---

## Design decisions

**Retrieval is the only variable.** Prompt text, model, temperature, decoding
and seed are frozen across arms. Each topic's seed is derived by hashing its
id, so topic 7 gets the same seed in all four arms.

**Reference lists are found wherever the model put them.** A `REFERENCES:`
block, an unheaded list appended after the prose (even on the same line), and
reference lines echoed before the heading are all read as references, never as
claims.

**Both prompts demand the same output shape.** Numbered markers plus a
`REFERENCES:` block, from format instructions shared word for word, so the
parser treats every arm identically.

**Both indexes read identical text.** `index_text()` in `build_indexes.py` is
the single definition of what gets searched.

**Existence is checked against the corpus first, then OpenAlex and Crossref.**
Every corpus record was downloaded from arXiv, so a title match there proves
the paper exists without an API call; Crossref does not index most arXiv
preprints, so without this step a rate-limited OpenAlex left real retrieved
papers unchecked. The same rule and threshold apply to every arm. Anything not
in the corpus goes to OpenAlex, then Crossref.

**A network failure is never a fabrication.** If a lookup fails and nothing
matched, the citation is recorded as unknown and left out of the denominator.

**Support is scored sentence by sentence, only for papers that exist.** The
NLI model compares the claim with each abstract sentence and keeps the highest
entailment. Scored against a whole abstract it accepted one of six supported
test claims; sentence by sentence it accepted all six and none of six
unsupported ones. `yes` means the whole sentence is entailed. `partial` means
its main assertion is, but not a clause the model added ("..., demonstrating
X"). Only `yes` counts towards citation-support precision.

**Claims keep their meaning.** A marker that names the paper ("[4] introduces
X") becomes "this work" instead of being deleted, and linking words such as
"Furthermore," are removed; both otherwise made the NLI model reject claims the
abstract states.

**A missing reference list is not a fabrication.** A marker with no matching
reference entry names no paper, so it is left out of the fabrication rate and
reported as the dangling-marker rate instead. Counting it would measure
formatting, not hallucination.

**Titles match on two scores.** `token_sort_ratio`, plus `partial_ratio` when
the cited title has at least 5 words and is no longer than the record, so a
paper cited without its subtitle still matches but an invented title built
around a real one does not.

---

## Known limitations

- **arXiv corpus.** Most records are preprints; 576 of 3,000 carry a publisher
  DOI. Topic searches used all 30 topics, including the held-out ones.
- **Abstracts only.** A claim supported only in the full text scores as
  unsupported, biasing results toward more failures.
- **Small models ignore the format.** The 1.5B model wrote no reference list
  in about half its retrieval passages, so those markers cannot be checked;
  they are reported as the dangling-marker rate. The 3B model, given the
  retrieved papers, often wrote no paragraph at all and only copied the paper
  list (56 of 90 retrieval passages), leaving few claims to score.
- **Sentence-level support can be fooled by generic claims.** In testing, 2 of
  70 claims scored `partial` against an unrelated abstract, and none `yes`.
- **One model family**, two sizes. Results are not claimed to generalise.
- **Heuristic reference parsing.** Regex-based; handles plain, IEEE-quoted and
  GB/T `[J]` styles.
- **No author check.** A real paper attached to the wrong author's name passes.
- **The NLI verifier is an instrument, not ground truth.** Its kappa against
  manual labels is reported in `agreement.txt`.
- **Recall is pool-relative.** Relevant papers no arm retrieved are not counted.
