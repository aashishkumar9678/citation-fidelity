"""
Step 7: turn citations.csv into the numbers and figures for the paper.

    python src/analyze.py --run results/run_20261101_120000
    python src/analyze.py --run <dir> --labels labelling/labels_merged.csv

Produces:
    main_results.csv       citation-support precision etc., per arm   <- Table 1
    per_subfield.csv       the same, broken out by subfield
    agreement.txt          inter-annotator and verifier-vs-human kappa
                           (only when --labels is given)
    figure_main.png        the headline comparison figure

src/dashboard.py turns these into the interactive results page.

Two statistical commitments are enforced here rather than left to the writer:

  1. Every proportion is reported with a 95% confidence interval. On ~700
     citations split four ways those intervals are wide, and showing them
     stops anyone (including us) reading a 3-point gap as a finding.

  2. Verifier numbers are only trustworthy to the extent they agree with our
     manual labels, so kappa is computed and printed alongside them.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

ARM_LABELS = {
    "none": "No retrieval",
    "bm25": "BM25",
    "dense": "Dense",
    "dense_rerank": "Dense + reranker",
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """
    95% confidence interval for a proportion, Wilson method.

    Wilson rather than the textbook normal approximation because our counts
    per arm are in the low hundreds and some proportions sit near 0 or 1,
    where the normal approximation produces intervals that run past the ends
    of the scale.
    """
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def cohens_kappa(a: list, b: list) -> float | None:
    """
    Agreement between two label sequences, corrected for chance.

    Rough reading: below 0.4 poor, 0.4-0.6 moderate, 0.6-0.8 substantial,
    above 0.8 strong. Report the number, not just the adjective.
    """
    pairs = [(x, y) for x, y in zip(a, b)
             if x is not None and y is not None
             and str(x) != "" and str(y) != ""]
    if not pairs:
        return None

    n = len(pairs)
    labels = sorted({str(x) for x, _ in pairs} | {str(y) for _, y in pairs})
    observed = sum(1 for x, y in pairs if str(x) == str(y)) / n

    expected = 0.0
    for lab in labels:
        pa = sum(1 for x, _ in pairs if str(x) == lab) / n
        pb = sum(1 for _, y in pairs if str(y) == lab) / n
        expected += pa * pb

    if expected >= 1.0:          # every label identical: kappa undefined
        return None
    return (observed - expected) / (1 - expected)


def two_proportion_z(s1: int, n1: int, s2: int, n2: int) -> tuple[float, float] | None:
    """
    Compare two proportions. Returns (z, approximate two-sided p).

    Used only for the headline comparison of each retrieval arm against the
    no-retrieval baseline. We are not running a test for every pair -- with
    four arms that is six tests and the multiple-comparison problem starts to
    bite on a sample this size.
    """
    if n1 == 0 or n2 == 0:
        return None
    p1, p2 = s1 / n1, s2 / n2
    pool = (s1 + s2) / (n1 + n2)
    se = math.sqrt(pool * (1 - pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return None
    z = (p1 - p2) / se
    # Normal tail via erfc; avoids a scipy dependency.
    p = math.erfc(abs(z) / math.sqrt(2))
    return z, p


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def to_bool(series: pd.Series) -> pd.Series:
    """CSV round-trips booleans as strings; normalise them back."""
    return series.astype(str).str.lower().isin(["true", "1", "yes"])


def arm_metrics(df: pd.DataFrame) -> dict:
    """
    The numbers for one arm.

    citation_support_precision is the primary outcome: of all citations
    produced, what share are BOTH real AND supporting. A citation whose
    existence could not be checked (network failure) is excluded from the
    denominator rather than counted as a failure.
    """
    n_total = len(df)
    checked = df[df["exists"].astype(str).str.lower().isin(["true", "false"])]
    n_checked = len(checked)

    exists = to_bool(checked["exists"])
    n_exists = int(exists.sum())
    n_fabricated = n_checked - n_exists

    supports_yes = (checked["supports"].astype(str).str.lower() == "yes")
    n_supported = int((exists & supports_yes).sum())

    # Of the real papers, how many were scored for support at all? A real
    # paper with no retrievable abstract cannot be scored, and lumping those
    # in with unsupported would overstate the failure rate.
    real = checked[exists]
    scorable = real[real["supports"].astype(str).str.lower().isin(
        ["yes", "partial", "no"])]

    m = {
        "n_citations": n_total,
        "n_checked": n_checked,
        "n_exists": n_exists,
        "n_fabricated": n_fabricated,
        "n_supported": n_supported,
        "n_scorable_for_support": len(scorable),
        "fabrication_rate": n_fabricated / n_checked if n_checked else 0.0,
        "existence_rate": n_exists / n_checked if n_checked else 0.0,
        "citation_support_precision": n_supported / n_checked if n_checked else 0.0,
        "dangling_marker_rate": (
            to_bool(df["ref_missing"]).mean() if n_total else 0.0),
        "year_mismatch_rate": (
            to_bool(real["year_mismatch"]).mean() if len(real) else 0.0),
    }
    lo, hi = wilson_interval(n_supported, n_checked)
    m["csp_ci_low"], m["csp_ci_high"] = lo, hi
    flo, fhi = wilson_interval(n_fabricated, n_checked)
    m["fabrication_ci_low"], m["fabrication_ci_high"] = flo, fhi
    return m


def main_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for arm in config.ARMS:
        sub = df[df["arm"] == arm]
        if sub.empty:
            continue
        rows.append({"arm": arm, "arm_label": ARM_LABELS.get(arm, arm),
                     **arm_metrics(sub)})
    return pd.DataFrame(rows)


def subfield_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (arm, field), sub in df.groupby(["arm", "subfield"], dropna=False):
        rows.append({"arm": arm, "subfield": field or "(unknown)",
                     **arm_metrics(sub)})
    return pd.DataFrame(rows).sort_values(["subfield", "arm"])


# ---------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------

def agreement_report(df: pd.DataFrame, labels: pd.DataFrame | None) -> str:
    """
    Two kappas, answering two different questions.

      annotator vs annotator -> is our labelling protocol well defined?
      verifier  vs human     -> can the automatic checker be trusted?

    The second is the one that decides whether the study scales. A low value
    there is not a disaster, but it means every reported number has to be
    hedged, and it belongs in the limitations section.
    """
    out = ["INTER-ANNOTATOR AND VERIFIER AGREEMENT", "=" * 60]
    if labels is None or labels.empty:
        out.append("No manual labels supplied.")
        out.append("Run make_labelling_sheet.py, label the sample, then pass")
        out.append("the merged file with --labels.")
        return "\n".join(out)

    # 1. Between the two annotators, on the double-labelled subset.
    both = labels.dropna(subset=["exists_a", "exists_b"], how="any")
    both = both[(both["exists_a"].astype(str) != "") &
                (both["exists_b"].astype(str) != "")]
    if len(both):
        k_e = cohens_kappa(both["exists_a"].tolist(), both["exists_b"].tolist())
        k_s = cohens_kappa(both["supports_a"].tolist(), both["supports_b"].tolist())
        out.append(f"\nAnnotator A vs B  (n = {len(both)} double-labelled)")
        out.append(f"  exists   kappa = {k_e:.3f}" if k_e is not None
                   else "  exists   kappa = n/a")
        out.append(f"  supports kappa = {k_s:.3f}" if k_s is not None
                   else "  supports kappa = n/a")
    else:
        out.append("\nNo double-labelled rows found.")

    # 2. Verifier against the human gold label.
    merged = df.merge(labels, on="citation_uid", how="inner", suffixes=("", "_h"))
    if merged.empty:
        out.append("\nNo overlap between results and labels (check citation_uid).")
        return "\n".join(out)

    gold_e = merged["exists_a"].fillna(merged.get("exists_b"))
    auto_e = to_bool(merged["exists"]).map({True: "yes", False: "no"})
    k_exists = cohens_kappa(
        [str(x).strip().lower() for x in gold_e],
        auto_e.tolist(),
    )

    gold_s = merged["supports_a"].fillna(merged.get("supports_b"))
    auto_s = merged["supports"].astype(str).str.lower()
    k_supp = cohens_kappa(
        [str(x).strip().lower() for x in gold_s],
        auto_s.tolist(),
    )

    out.append(f"\nVerifier vs human  (n = {len(merged)} labelled rows)")
    out.append(f"  exists   kappa = {k_exists:.3f}" if k_exists is not None
               else "  exists   kappa = n/a")
    out.append(f"  supports kappa = {k_supp:.3f}" if k_supp is not None
               else "  supports kappa = n/a")
    out.append("\n  Guide: <0.40 poor | 0.40-0.60 moderate | "
               "0.60-0.80 substantial | >0.80 strong")
    if k_supp is not None and k_supp < 0.4:
        out.append("  ! Support agreement is poor. Treat the automatic support")
        out.append("    numbers as indicative only, and say so in the paper.")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

def make_figure(table: pd.DataFrame, out_path: Path) -> None:
    """
    The headline figure: citation-support precision per arm, with error bars.

    Error bars are the Wilson interval, not the standard error, and they are
    the point of the figure as much as the bars are.
    """
    import matplotlib
    matplotlib.use("Agg")            # no display in a terminal session
    import matplotlib.pyplot as plt

    if table.empty:
        return

    labels = table["arm_label"].tolist()
    vals = table["citation_support_precision"].tolist()
    lo = [v - l for v, l in zip(vals, table["csp_ci_low"])]
    hi = [h - v for v, h in zip(vals, table["csp_ci_high"])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    ax1.bar(labels, vals, yerr=[lo, hi], capsize=5,
            color="#8B5E52", edgecolor="#44372B", linewidth=0.8)
    ax1.set_ylabel("Citation-support precision")
    ax1.set_title("Real AND supporting, by arm")
    ax1.set_ylim(0, 1)
    ax1.grid(axis="y", alpha=0.3)
    ax1.tick_params(axis="x", rotation=20)

    fvals = table["fabrication_rate"].tolist()
    flo = [v - l for v, l in zip(fvals, table["fabrication_ci_low"])]
    fhi = [h - v for v, h in zip(fvals, table["fabrication_ci_high"])]
    ax2.bar(labels, fvals, yerr=[flo, fhi], capsize=5,
            color="#A26769", edgecolor="#44372B", linewidth=0.8)
    ax2.set_ylabel("Fabrication rate")
    ax2.set_title("References that do not exist")
    ax2.set_ylim(0, 1)
    ax2.grid(axis="y", alpha=0.3)
    ax2.tick_params(axis="x", rotation=20)

    fig.suptitle("Citation fidelity by retrieval configuration "
                 "(bars show 95% Wilson intervals)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, type=Path,
                    help="a results/<run_id> directory")
    ap.add_argument("--labels", type=Path,
                    help="merged manual labels CSV, for the kappa section")
    args = ap.parse_args()

    cit_path = args.run / "citations.csv"
    if not cit_path.exists():
        sys.exit(f"{cit_path} not found.")

    df = pd.read_csv(cit_path, keep_default_na=False)
    labels = (pd.read_csv(args.labels, keep_default_na=False)
              if args.labels and args.labels.exists() else None)

    lines: list[str] = []

    def emit(s: str = "") -> None:
        print(s)
        lines.append(s)

    emit("=" * 70)
    emit(f"ANALYSIS  {args.run.name}")
    emit("=" * 70)
    emit(f"citations   : {len(df)}")
    emit(f"topics      : {df['topic_id'].nunique()}")
    emit(f"arms        : {', '.join(sorted(df['arm'].unique()))}")

    modes = set(df["verify_mode"].unique()) if "verify_mode" in df else set()
    if "offline" in modes:
        emit("")
        emit("!! This run used OFFLINE verification. The exists/supports")
        emit("!! columns are synthetic. Do not put these numbers in the paper.")

    # --- main table ---
    table = main_table(df)
    emit("\n" + "=" * 70)
    emit("TABLE 1  Main results")
    emit("=" * 70)
    emit(f"{'Arm':<18}{'n':>6}{'Fabricated':>12}{'Exists':>9}"
         f"{'CSP':>8}   {'95% CI':<18}")
    emit("-" * 74)
    for _, r in table.iterrows():
        emit(f"{r['arm_label']:<18}{int(r['n_checked']):>6}"
             f"{r['fabrication_rate']:>12.1%}"
             f"{r['existence_rate']:>9.1%}"
             f"{r['citation_support_precision']:>8.1%}"
             f"   [{r['csp_ci_low']:.1%}, {r['csp_ci_high']:.1%}]")
    emit("\nFabricated = reference does not resolve to a real paper.")
    emit("Exists     = reference is real (whether or not it supports the claim).")
    emit("CSP        = citation-support precision: share of citations that are")
    emit("             BOTH real and genuinely supporting. The primary outcome.")

    # --- against the baseline ---
    base = table[table["arm"] == "none"]
    if not base.empty:
        b = base.iloc[0]
        emit("\n" + "=" * 70)
        emit("Each retrieval arm vs the no-retrieval baseline")
        emit("=" * 70)
        for _, r in table.iterrows():
            if r["arm"] == "none":
                continue
            res = two_proportion_z(int(r["n_supported"]), int(r["n_checked"]),
                                   int(b["n_supported"]), int(b["n_checked"]))
            delta = r["citation_support_precision"] - b["citation_support_precision"]
            if res is None:
                emit(f"  {r['arm_label']:<18} delta {delta:+.1%}   (test n/a)")
            else:
                z, p = res
                mark = "significant" if p < 0.05 else "not significant"
                emit(f"  {r['arm_label']:<18} delta {delta:+.1%}   "
                     f"z={z:+.2f}  p={p:.3f}  ({mark})")
        emit("\n  Note: with a few hundred citations per arm only a large")
        emit("  difference reaches significance. A non-significant result here")
        emit("  means 'not detectable at this sample size', not 'no effect'.")

    # --- agreement ---
    emit("\n" + "=" * 70)
    emit(agreement_report(df, labels))

    # --- write outputs ---
    table.to_csv(args.run / "main_results.csv", index=False)
    subfield_table(df).to_csv(args.run / "per_subfield.csv", index=False)
    written = ["main_results.csv", "per_subfield.csv", "figure_main.png"]
    # Without labels there is no agreement to report, so no file is written.
    if labels is not None:
        (args.run / "agreement.txt").write_text(
            agreement_report(df, labels), encoding="utf-8")
        written.append("agreement.txt")
    make_figure(table, args.run / "figure_main.png")

    emit("\n" + "=" * 70)
    emit("Written:")
    for name in written:
        emit(f"  {args.run / name}")
    emit("Next: python src/dashboard.py" + (
        "" if args.run.resolve() == config.RESULTS_DIR.resolve()
        else f" --run {args.run}"))


if __name__ == "__main__":
    main()
