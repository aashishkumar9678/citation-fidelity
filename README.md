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

## What is already in this repository

You do not need to download or build anything to look at the results:

- `data/`: the 3,000-paper corpus, the raw arXiv files and both search indexes
- `results/final_3b/` and `results/final_1_5b/`: the two finished runs
- `results/dashboard.html`: open it in any browser to see every chart and citation
- `data/cache/`: every OpenAlex and Crossref answer the two runs needed

**Do I need an OpenAlex key?** Not to view, analyse or re-verify the two
finished runs: re-verifying them reads every lookup from `data/cache/` and
gives identical results with no internet access to OpenAlex or Crossref
(tested with the network blocked). A key is only needed for a **new**
generation run, whose citations will include papers not yet in the cache.
Models still download once from Hugging Face (no account needed): about 1 GB
for verification, and the Qwen model (3 to 6 GB) only if you generate.

Everything below runs the same way on **Windows, macOS and Linux**. Where a
command differs, both versions are shown.

---

## Install

### 1. Requirements

| | Windows 10/11 | macOS (Apple Silicon or Intel) |
|---|---|---|
| Python 3.10 to 3.14 | [python.org](https://www.python.org/downloads/): tick **"Add python.exe to PATH"** in the installer | `brew install python@3.12`, or the python.org installer |
| Git | [git-scm.com](https://git-scm.com/download/win) | `xcode-select --install` |
| Disk | about 15 GB free (PyTorch and models) | same |
| RAM | 8 GB for everything except generation; 16 GB or a GPU to generate with the 3B model | same |

Generation (step 2 of the study) is the only heavy part. Without a strong
machine, run it on a free Colab GPU with `notebooks/run_on_colab.ipynb`;
everything else runs on a normal laptop.

### 2. Get the code

```
git clone https://github.com/aashishkumar9678/citation-fidelity.git
cd citation-fidelity
```

### 3. Create a virtual environment and install

**Windows** (Command Prompt or PowerShell):

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements-full.txt
```

If PowerShell says running scripts is disabled, run this once and try the
activate line again:

```
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

**macOS / Linux** (Terminal):

```
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements-full.txt
```

Activate the environment again in every new terminal before running anything;
the prompt then starts with `(.venv)`.

`requirements-core.txt` alone is enough for the corpus, BM25 retrieval, the
parser, the existence check, the analysis and the dashboard. The full file adds
PyTorch, transformers and sentence-transformers for the dense arms, the
language model and the support check. Model weights download on first use
(about 7 GB) into the Hugging Face cache: `~/.cache/huggingface` on macOS and
Linux, `C:\Users\<you>\.cache\huggingface` on Windows.

**Windows with an NVIDIA GPU:** `pip install torch` installs a CPU-only build
there. To use the GPU, replace it with the CUDA build:

```
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

On a Mac, PyTorch uses the Apple GPU (Metal) automatically. To force a device
for a run, set `CITFID_DEVICE` to `cpu`, `cuda` or `mps`:
`set CITFID_DEVICE=cpu` (Command Prompt), `$env:CITFID_DEVICE="cpu"`
(PowerShell) or `export CITFID_DEVICE=cpu` (macOS/Linux).

### 4. Add your OpenAlex API key

Only needed for new generation runs (see above). OpenAlex gives requests
without a key only a small daily budget shared by everyone on the same network,
and citations it cannot look up are left unchecked. Get a free key at https://help.openalex.org/api/authentication/,
then create `.env` from the template:

```
copy .env.example .env        (Windows)
cp .env.example .env          (macOS / Linux)
```

Open `.env` in any text editor and paste the key after `OPENALEX_API_KEY=`.
`CONTACT_EMAIL=` is optional. `config.py` reads `.env` automatically; an
environment variable of the same name overrides it. `.env` is git-ignored and
neither value is ever written into a run's `config.json`.

### 5. Check the setup

```
python scripts/check_setup.py           # packages, device, memory, data, key
python scripts/check_setup.py --full    # also tests the APIs and loads every model
```

It detects your operating system, and for anything marked `[warn]` or
`[FAIL]` it prints the fix for that system. Then test the pipeline without
models or network:

```
python src/run_study.py --arm all --backend mock --verify offline --limit 2 --run-id smoke
```

All commands from here on are identical on every system. Run them from the
project folder with the environment active.

---

## Quick start: explore the existing results (no GPU)

```
python src/analyze.py --run results/final_3b
python src/dashboard.py --run results/final_3b results/final_1_5b
```

Then open `results/dashboard.html` in a browser (double-click it in File
Explorer or Finder).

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

The 3B model needs a GPU with about 8 GB free, or about 16 GB of RAM; it ran
out of memory on an 8 GB Mac. To use Colab, open `notebooks/run_on_colab.ipynb`
there; its first cell says how to upload the project. Locally or on Colab the
commands are:

```
python src/run_study.py --arm all --backend hf --verify live --include-heldout --run-id final_3b
python src/run_study.py --arm all --backend hf --verify live --include-heldout --model Qwen/Qwen2.5-1.5B-Instruct --run-id final_1_5b
```

The second run is the model-size comparison. Add `--limit 2` to any run to test
on two topics first. On a T4 GPU the runs took 92 and 60 minutes.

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
src/verify.py                 existence via corpus/OpenAlex/Crossref, support via NLI
src/run_study.py              the runner; writes one row per citation
src/retrieval_eval.py         recall@k per arm from hand relevance labels
src/make_labelling_sheet.py   builds and merges the two annotator sheets
src/analyze.py                tables, Wilson intervals, Cohen's kappa, figure
src/dashboard.py              interactive results dashboard with charts
src/device.py                 picks CPU / Apple GPU / NVIDIA GPU

scripts/fetch_arxiv_corpus.py downloads the corpus from arXiv
scripts/check_setup.py        verifies the machine is ready (Windows, macOS, Linux)
notebooks/run_on_colab.ipynb  the study on a free Colab GPU

data/topics.json              the 30 topics, 5 held out
data/raw/                     arXiv records, one CSV per subfield
data/interim/                 the 3,000-paper corpus
data/indexes/                 BM25 and dense indexes
data/cache/                   saved API responses; re-verifying the runs needs no API
results/                      final runs and dashboard.html
labelling/PROTOCOL.txt        rules for manual labelling
```

Every module runs on its own with `--help`.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found (Windows) | Reinstall Python with "Add python.exe to PATH" ticked, or use `py` instead of `python`. |
| `python` not found (macOS) | Use `python3` to create the environment; inside it, `python` works. |
| PowerShell will not run `activate` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then activate again. |
| `ModuleNotFoundError` | The environment is not active. Activate it (see Install, step 3). |
| Environment stopped working after a Python upgrade | Delete `.venv` and repeat Install, step 3. |
| NVIDIA GPU not used (Windows) | Install the CUDA build of PyTorch (see Install, step 3). |
| `OutOfMemoryError` while generating | Use Colab, or the smaller model: `--model Qwen/Qwen2.5-1.5B-Instruct`. |
| Many citations `unchecked`, OpenAlex HTTP 429 | Add `OPENALEX_API_KEY` to `.env`. |
| Hugging Face symlink warning on Windows | Harmless; turning on Developer Mode in Windows settings removes it. |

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
