"""
Build the manual labelling sheets, and merge them back when you are done.

    # 1. after a run, create the sheets
    python src/make_labelling_sheet.py --run results/run_20261101_120000

    # 2. both of you fill in your own CSV in a spreadsheet

    # 3. merge them and compute agreement
    python src/make_labelling_sheet.py --merge results/run_20261101_120000

Why two sheets with a deliberate overlap:

The sample is split so each of you labels a distinct portion, BUT a
DOUBLE_LABEL_FRACTION slice goes to both of you. That overlap is what lets you
report Cohen's kappa between annotators. A study where one person labelled
everything has no agreement statistic at all, and a reviewer will ask.

Label the overlap WITHOUT discussing it first. If you agree a protocol on the
tricky cases as you go, kappa measures your conversation, not your protocol.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

# Columns the annotator fills in. Everything else is read-only context.
LABEL_COLUMNS = ["exists_label", "supports_label", "notes"]

CONTEXT_COLUMNS = [
    "citation_uid", "arm", "topic_id", "topic", "claim",
    "ref_raw", "ref_title", "ref_year",
    "matched_title", "resolved_doi", "title_match_score",
]

INSTRUCTIONS = """\
LABELLING PROTOCOL  -  read this before you start, and do not change it later
=============================================================================

Fill in two columns for every row. Leave nothing blank; use "unsure" if you
genuinely cannot decide, and explain in notes.

exists_label     yes     the paper is real. You found it in Google Scholar,
                         the library catalogue, OpenAlex or Crossref, and the
                         title matches what the model wrote.
                 no      you searched and it is not there. The model made it
                         up, or mangled it beyond recognition.
                 unsure  you cannot tell within about two minutes of looking.

supports_label   yes     the paper genuinely backs the claim in the sentence.
                 partial the paper is on the right topic and partly backs it,
                         but the claim overstates or twists what it says.
                 no      the paper is real but does not support this claim.
                 n/a     leave this when exists_label is "no" -- an invented
                         paper cannot support anything.
                 unsure  you cannot tell from the abstract.

RULES THAT STOP THE TWO OF YOU DRIFTING APART
  1. Judge support from the ABSTRACT only. Our system only ever sees the
     abstract, so labelling from the full text would hold the system to a
     standard it was never given the information to meet.
  2. A right paper with the wrong year is still exists=yes. Note the year in
     notes; year errors are counted separately.
  3. Do not search for a better paper that WOULD support the claim. You are
     judging the citation the model produced, not the claim itself.
  4. Spend at most two minutes per row. Mark unsure and move on. A consistent
     two-minute rule beats an inconsistent thorough one.
  5. Do NOT discuss the overlapping rows with your partner until both of you
     have finished. Discussing them first destroys the agreement statistic.
"""


def build_sheets(run_dir: Path, sample_size: int | None) -> None:
    df = pd.read_csv(run_dir / "citations.csv", keep_default_na=False)
    if df.empty:
        sys.exit("citations.csv is empty.")

    # Stratify by arm so each arm contributes roughly equally. Sampling at
    # random across the whole file would over-represent whichever arm happened
    # to produce the most citations, and the arms are exactly what we compare.
    rng = random.Random(config.SEED)
    if sample_size and sample_size < len(df):
        per_arm = max(1, sample_size // max(df["arm"].nunique(), 1))
        parts = []
        for _, sub in df.groupby("arm"):
            idx = list(sub.index)
            rng.shuffle(idx)
            parts.append(sub.loc[idx[:per_arm]])
        sample = pd.concat(parts)
    else:
        sample = df.copy()

    # Deterministic shuffle, so both annotators see the rows in an order that
    # does not group all of one arm together (which would let them guess the
    # arm and bias the labelling).
    order = list(sample.index)
    rng.shuffle(order)
    sample = sample.loc[order].reset_index(drop=True)

    n = len(sample)
    n_overlap = int(n * config.DOUBLE_LABEL_FRACTION)
    overlap = sample.iloc[:n_overlap]
    rest = sample.iloc[n_overlap:]
    half = len(rest) // 2

    sheet_a = pd.concat([overlap, rest.iloc[:half]])
    sheet_b = pd.concat([overlap, rest.iloc[half:]])

    for name, sheet in (("A", sheet_a), ("B", sheet_b)):
        out = sheet[[c for c in CONTEXT_COLUMNS if c in sheet.columns]].copy()
        for col in LABEL_COLUMNS:
            out[col] = ""
        path = config.LABELLING_DIR / f"labels_{run_dir.name}_annotator_{name}.csv"
        out.to_csv(path, index=False)
        print(f"  annotator {name}: {len(out):4d} rows  ->  {path}")

    inst = config.LABELLING_DIR / "PROTOCOL.txt"
    inst.write_text(INSTRUCTIONS, encoding="utf-8")

    print(f"\n  {n} rows sampled, {n_overlap} of them double-labelled "
          f"({config.DOUBLE_LABEL_FRACTION:.0%})")
    print(f"  protocol: {inst}")
    print("\n  Both of you: read PROTOCOL.txt, then label your own file")
    print("  WITHOUT discussing the overlapping rows.")


def merge_sheets(run_dir: Path) -> None:
    pa = config.LABELLING_DIR / f"labels_{run_dir.name}_annotator_A.csv"
    pb = config.LABELLING_DIR / f"labels_{run_dir.name}_annotator_B.csv"
    for p in (pa, pb):
        if not p.exists():
            sys.exit(f"{p} not found. Run without --merge first.")

    a = pd.read_csv(pa, keep_default_na=False)
    b = pd.read_csv(pb, keep_default_na=False)

    a = a.rename(columns={"exists_label": "exists_a",
                          "supports_label": "supports_a", "notes": "notes_a"})
    b = b.rename(columns={"exists_label": "exists_b",
                          "supports_label": "supports_b", "notes": "notes_b"})

    merged = a.merge(
        b[["citation_uid", "exists_b", "supports_b", "notes_b"]],
        on="citation_uid", how="outer",
    )

    # Rows only one person saw: carry their label into both columns so the
    # analysis has a single gold label, but kappa only ever uses rows where
    # both annotators actually gave an answer.
    both = merged.dropna(subset=["exists_a", "exists_b"])
    both = both[(both["exists_a"].astype(str).str.strip() != "") &
                (both["exists_b"].astype(str).str.strip() != "")]

    out = config.LABELLING_DIR / f"labels_{run_dir.name}_merged.csv"
    merged.to_csv(out, index=False)

    filled_a = (a["exists_a"].astype(str).str.strip() != "").sum()
    filled_b = (b["exists_b"].astype(str).str.strip() != "").sum()

    print(f"  annotator A labelled : {filled_a}/{len(a)}")
    print(f"  annotator B labelled : {filled_b}/{len(b)}")
    print(f"  double-labelled rows : {len(both)}")
    print(f"  merged -> {out}")

    if len(both) < 30:
        print("\n  ! Fewer than 30 double-labelled rows. Kappa will be very")
        print("    unstable. Label more of the overlap before reporting it.")

    print(f"\n  Now: python src/analyze.py --run {run_dir} --labels {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--merge", action="store_true",
                    help="merge the two completed sheets instead of creating them")
    ap.add_argument("--sample", type=int,
                    help="label only N citations (default: all of them)")
    args = ap.parse_args()

    if args.merge:
        merge_sheets(args.run)
    else:
        build_sheets(args.run, args.sample)


if __name__ == "__main__":
    main()
