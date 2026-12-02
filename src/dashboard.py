"""
Build one self-contained HTML dashboard from one or more study runs.

    python src/dashboard.py                      # results/ -> results/dashboard.html
    python src/dashboard.py --run results/final_3b results/final_1_5b
                                                 # both models -> results/dashboard.html

Shows, per retrieval setup: citation-support precision and fabrication rate with
95% intervals, what happened to every citation, and the citations themselves.
Given two runs, such as two model sizes, every chart shows them side by side.
Recall from results/retrieval_recall.csv is added when present. Charts are
drawn in the page with no external files, so it opens offline and can be sent
as a single file.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402

ARM_LABELS = {"none": "No retrieval", "bm25": "BM25", "dense": "Dense",
              "dense_rerank": "Dense + rerank"}


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    csv.field_size_limit(10 ** 7)
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def outcome(row: dict) -> str:
    """One label per citation, matching the stacked chart's categories."""
    if row.get("exists_source") == "no_reference" or row.get("ref_missing") == "True":
        return "No reference entry"
    if row.get("exists") == "False":
        return "Not found"
    if row.get("exists") != "True":
        return "Unchecked"
    return {"yes": "Supported", "partial": "Partly supported",
            "no": "Unsupported"}.get(row.get("supports", ""), "Unchecked")


def collect_run(run: Path) -> dict:
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    main = read_csv(run / "main_results.csv")
    if not main:
        sys.exit(f"{run / 'main_results.csv'} not found. Run src/analyze.py first.")
    citations = read_csv(run / "citations.csv")
    generations = read_csv(run / "generations.csv")

    arms = [m["arm"] for m in main]
    order = [a for a in config.ARMS if a in arms]
    model = cfg.get("settings", {}).get("GENERATOR_MODEL", "")
    data = {
        "run": run.name,
        "model": model,
        "short": model.split("/")[-1].replace("-Instruct", ""),
        "verify_mode": cfg.get("verify_mode", ""),
        "backend": cfg.get("backend", ""),
        "n_topics": cfg.get("n_topics", 0),
        "n_generations": len(generations),
        "arms": [{"key": a, "label": ARM_LABELS.get(a, a),
                  "slot": config.ARMS.index(a) + 1} for a in order],
        "main": {m["arm"]: {k: (float(v) if k not in ("arm", "arm_label") else v)
                            for k, v in m.items()} for m in main},
        "citations": [{
            "arm": c["arm"], "topic": c["topic_id"], "ref": c["ref_number"],
            "title": c["ref_title"] or c["ref_raw"], "matched": c["matched_title"],
            "score": c["title_match_score"], "outcome": outcome(c),
            "entail": c["entailment_prob"], "claim": c["claim"],
        } for c in citations],
    }
    return data


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Citation Fidelity Results</title>
<style>
:root{color-scheme:light;
 --surface-0:#f4f3ef;--surface-1:#fcfcfb;--border:#e2e0d9;--grid:#ebe9e3;
 --text-primary:#0b0b0b;--text-secondary:#52514e;--text-muted:#77756f;
 --series-1:#2a78d6;--series-2:#eb6834;--series-3:#1baf7a;--series-4:#eda100;
 --o-1:#0d366b;--o-2:#3987e5;--o-3:#86b6ef;--o-4:#e34948;--o-5:#c3c2b7;--o-6:#e2e0d9;
 --warn-bg:#fff4dc;--warn-border:#eda100}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;
 --surface-0:#121211;--surface-1:#1a1a19;--border:#2f2f2c;--grid:#262624;
 --text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#94928a;
 --series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;
 --o-1:#cde2fb;--o-2:#5598e7;--o-3:#184f95;--o-4:#e66767;--o-5:#6b6a64;--o-6:#383835;
 --warn-bg:#3a2e10;--warn-border:#c98500}}
:root[data-theme="dark"]{color-scheme:dark;
 --surface-0:#121211;--surface-1:#1a1a19;--border:#2f2f2c;--grid:#262624;
 --text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#94928a;
 --series-1:#3987e5;--series-2:#d95926;--series-3:#199e70;--series-4:#c98500;
 --o-1:#cde2fb;--o-2:#5598e7;--o-3:#184f95;--o-4:#e66767;--o-5:#6b6a64;--o-6:#383835;
 --warn-bg:#3a2e10;--warn-border:#c98500}
*{box-sizing:border-box}
body{margin:0;background:var(--surface-0);color:var(--text-primary);
 font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:24px;margin:0 0 4px}h2{font-size:17px;margin:0 0 4px}
.sub{color:var(--text-secondary);margin:0 0 20px}
.meta{color:var(--text-muted);font-size:12.5px}
.card{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;
 padding:18px 20px;margin:0 0 18px}
.card p.note{color:var(--text-secondary);margin:4px 0 12px;font-size:13px}
.banner{background:var(--warn-bg);border:1px solid var(--warn-border);border-radius:10px;
 padding:12px 16px;margin:0 0 18px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin:0 0 18px}
.tile{background:var(--surface-1);border:1px solid var(--border);border-radius:10px;padding:14px 16px}
.tile .n{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .l{color:var(--text-secondary);font-size:12.5px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:18px}
@media (max-width:760px){.grid2{grid-template-columns:1fr}}
.grid2 .card{margin:0}
svg text{fill:var(--text-secondary);font-size:12px}
svg .val{fill:var(--text-primary);font-weight:600;font-variant-numeric:tabular-nums}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;margin:8px 0 0;font-size:12.5px;color:var(--text-secondary)}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{width:12px;height:12px;border-radius:3px;display:inline-block}
.tablewrap{overflow-x:auto;max-height:460px;overflow-y:auto;border:1px solid var(--border);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--grid);vertical-align:top}
th{position:sticky;top:0;background:var(--surface-1);color:var(--text-secondary);font-weight:600}
td.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.pill{display:inline-flex;align-items:center;gap:6px;white-space:nowrap}
.pill i{width:9px;height:9px;border-radius:50%;display:inline-block}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin:0 0 10px}
select,input{font:inherit;color:var(--text-primary);background:var(--surface-0);
 border:1px solid var(--border);border-radius:6px;padding:5px 8px}
#tip{position:fixed;pointer-events:none;background:var(--surface-1);color:var(--text-primary);
 border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:12.5px;
 box-shadow:0 4px 16px rgba(0,0,0,.15);max-width:280px}
.muted{color:var(--text-muted)}
</style></head><body><main>
<h1>Citation Fidelity Results</h1>
<p class="sub">How much does retrieval reduce fabricated and unsupported citations?</p>
<div id="banner"></div>
<div class="tiles" id="tiles"></div>
<div class="grid2">
 <div class="card"><h2>Citation-support precision</h2>
  <p class="note">Share of checked citations that are real <em>and</em> fully supported by the cited abstract. Higher is better. Lines show 95% intervals.</p>
  <div id="csp"></div><div class="legend modelLegend"></div></div>
 <div class="card"><h2>Fabrication rate</h2>
  <p class="note">Share of checked citations with no matching record in the corpus, OpenAlex or Crossref. Lower is better. Lines show 95% intervals.</p>
  <div id="fab"></div><div class="legend modelLegend"></div></div>
</div>
<div class="card" style="margin-top:18px"><h2>What happened to every citation</h2>
 <p class="note">Each bar is 100% of the citations one setup (and model) produced. "No reference entry" means the model cited a number it never listed, which is reported separately and not counted as fabricated.</p>
 <div id="stack"></div><div class="legend" id="stackLegend"></div></div>
<div class="card" id="recallCard" hidden><h2>Retrieval recall@k</h2>
 <p class="note">Share of hand-labelled relevant papers each setup returned in its top k, relative to the labelled pool.</p>
 <div id="recall"></div></div>
<div class="card"><h2>All study citations</h2>
 <div class="controls"><select id="fModel"></select><select id="fArm"></select><select id="fOut"></select>
  <input id="fText" type="search" placeholder="Search claims or titles"></div>
 <div class="tablewrap"><table id="citeTable"></table></div></div>
<p class="meta" id="footer"></p>
</main><div id="tip" hidden></div>
<script>
const D = __DATA__;
const OUT = ["Supported","Partly supported","Unsupported","Not found","No reference entry","Unchecked"];
const OUTVAR = ["--o-1","--o-2","--o-3","--o-4","--o-5","--o-6"];
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
// Dark ink on light fills, light ink on dark ones, whatever the theme.
function inkOn(hex){ const n = parseInt(hex.slice(1), 16);
  const l = (0.299*(n>>16) + 0.587*(n>>8&255) + 0.114*(n&255)) / 255;
  return l > 0.6 ? "#0b0b0b" : "#ffffff"; }
const pct = x => (100 * x).toFixed(1) + "%";
const tip = document.getElementById("tip");
function showTip(e, h){ tip.innerHTML = h; tip.hidden = false;
  const x = Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 8);
  tip.style.left = x + "px"; tip.style.top = (e.clientY + 14) + "px"; }
function hideTip(){ tip.hidden = true; }
function bindTips(root){ root.querySelectorAll("[data-tip]").forEach(el => {
  el.addEventListener("mousemove", e => showTip(e, el.dataset.tip));
  el.addEventListener("mouseleave", hideTip); }); }

// One row per (setup, run). With a single run the rows are the setups,
// coloured by setup; with several, each setup has one row per model,
// coloured by model, so the comparison reads down each group.
const RUNS = D.runs, MULTI = RUNS.length > 1;
const ARMS = [];
RUNS.forEach(r => r.arms.forEach(a => { if (!ARMS.find(x => x.key === a.key)) ARMS.push(a); }));
ARMS.sort((a,b) => a.slot - b.slot);
const ROWS = [];
ARMS.forEach(a => RUNS.forEach((r,ri) => { if (!r.main[a.key]) return;
  ROWS.push({arm: a, run: r, m: r.main[a.key], gap: MULTI && ri === 0 && ROWS.length > 0,
    label: MULTI ? `${a.label} · ${r.short}` : a.label,
    color: MULTI ? `--series-${ri+1}` : `--series-${a.slot}`,
    rows: r.citations.filter(c => c.arm === a.key)}); }));

// banner + tiles
const ban = document.getElementById("banner");
if (RUNS.some(r => r.verify_mode !== "live" || r.backend !== "hf"))
  ban.innerHTML = '<div class="banner"><strong>Simulated run.</strong> This run did not use a real model with live verification. Do not report these numbers.</div>';
const sum = f => RUNS.reduce((s,r) => s + f(r), 0);
const totalChecked = sum(r => r.arms.reduce((s,a) => s + r.main[a.key].n_checked, 0));
document.getElementById("tiles").innerHTML = [
  [Math.max(...RUNS.map(r => r.n_topics)), "topics"], [sum(r => r.n_generations), "passages generated"],
  [sum(r => r.citations.length), "citations produced"], [totalChecked, "citations checked"],
  [RUNS.map(r => r.short).join(" · "), MULTI ? "models" : "model"]].map(([n,l]) =>
  `<div class="tile"><div class="n">${esc(n)}</div><div class="l">${l}</div></div>`).join("");
if (MULTI) document.querySelectorAll(".modelLegend").forEach(el => el.innerHTML =
  RUNS.map((r,ri) => `<span><i style="background:var(--series-${ri+1})"></i>${esc(r.short)}</span>`).join(""));

// horizontal bars with interval whiskers, one axis 0-100%
function barChart(el, key, lo, hi){
  const W = 480, rowH = 40, gapH = 12, padL = MULTI ? 190 : 120, padR = 56, top = 8;
  const H = top + rowH * ROWS.length + gapH * ROWS.filter(r => r.gap).length + 26;
  const x = v => padL + v * (W - padL - padR);
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
  [0,.25,.5,.75,1].forEach(t => { s += `<line x1="${x(t)}" x2="${x(t)}" y1="${top}" y2="${H-22}" stroke="${css('--grid')}"/>`+
    `<text x="${x(t)}" y="${H-6}" text-anchor="middle">${t*100}%</text>`; });
  let y = top + 8;
  ROWS.forEach(row => { if (row.gap) y += gapH; const m = row.m, v = m[key], n = m.n_checked;
    const tipH = `<strong>${esc(row.label)}</strong><br>${pct(v)} (95% CI ${pct(m[lo])}–${pct(m[hi])})<br>${n} checked citations`;
    s += `<text x="${padL-10}" y="${y+15}" text-anchor="end">${esc(row.label)}</text>`;
    s += `<g data-tip="${esc(tipH)}"><rect x="${padL}" y="${y-4}" width="${W-padL-padR}" height="30" fill="transparent"/>`;
    if (n > 0) {
      s += `<rect x="${padL}" y="${y}" width="${Math.max(x(v)-padL, 2)}" height="22" rx="4" fill="${css(row.color)}"/>`;
      s += `<line x1="${x(m[lo])}" x2="${x(m[hi])}" y1="${y+11}" y2="${y+11}" stroke="${css('--text-primary')}" stroke-width="2"/>`;
      [m[lo], m[hi]].forEach(t => s += `<line x1="${x(t)}" x2="${x(t)}" y1="${y+5}" y2="${y+17}" stroke="${css('--text-primary')}" stroke-width="2"/>`);
      s += `<text class="val" x="${x(Math.max(v, m[hi]))+6}" y="${y+15}">${pct(v)}</text>`;
    } else s += `<text x="${padL+4}" y="${y+15}" class="muted">no checked citations</text>`;
    s += `</g>`; y += rowH; });
  el.innerHTML = s + "</svg>"; bindTips(el); }
barChart(document.getElementById("csp"), "citation_support_precision", "csp_ci_low", "csp_ci_high");
barChart(document.getElementById("fab"), "fabrication_rate", "fabrication_ci_low", "fabrication_ci_high");

// 100% stacked outcome bars
function stack(el, groups){
  const W = 960, rowH = 42, padL = MULTI ? 210 : 150, padR = 20, H = rowH * groups.length + 4;
  let s = `<svg viewBox="0 0 ${W} ${H}" width="100%" role="img">`;
  groups.forEach((g,i) => { const total = g.rows.length, y = i*rowH + 6;
    s += `<text x="${padL-10}" y="${y+19}" text-anchor="end">${esc(g.label)}</text>`;
    let x0 = padL; const w = W - padL - padR;
    OUT.forEach((o,k) => { const c = g.rows.filter(r => r.outcome === o).length; if (!c) return;
      const ww = w * c / total;
      s += `<rect data-tip="${esc(`<strong>${esc(g.label)}</strong><br>${o}: ${c} of ${total} (${pct(c/total)})`)}" x="${x0+1}" y="${y}" width="${Math.max(ww-2,1)}" height="28" rx="4" fill="${css(OUTVAR[k])}"/>`;
      if (ww > 34) s += `<text x="${x0+ww/2}" y="${y+18}" text-anchor="middle" style="fill:${inkOn(css(OUTVAR[k]))};font-weight:600">${c}</text>`;
      x0 += ww; });
    if (!total) s += `<text x="${padL}" y="${y+18}" class="muted">no citations</text>`; });
  el.innerHTML = s + "</svg>"; bindTips(el); }
stack(document.getElementById("stack"), ROWS);
document.getElementById("stackLegend").innerHTML = OUT.map((o,k) =>
  `<span><i style="background:var(${OUTVAR[k]})"></i>${o}</span>`).join("");

// recall
if (D.recall.length){ document.getElementById("recallCard").hidden = false;
  document.getElementById("recall").innerHTML = '<div class="tablewrap"><table><tr><th>Setup</th><th>k</th><th class="num">Mean recall</th><th class="num">Topics</th></tr>' +
    D.recall.map(r => `<tr><td>${esc((ARMS.find(a=>a.key===r.arm)||{label:r.arm}).label)}</td><td>${r.k}</td><td class="num">${pct(+r.mean_recall)}</td><td class="num">${r.n_topics}</td></tr>`).join("") + "</table></div>"; }

// outcome label with its colour dot
const pill = o => `<span class="pill"><i style="background:var(${OUTVAR[OUT.indexOf(o)]})"></i>${esc(o)}</span>`;

// citation table with filters
const ALL = RUNS.flatMap(r => r.citations.map(c => ({...c, model: r.short})));
const armLabel = k => (ARMS.find(a => a.key === k) || {label: k}).label;
const fArm = document.getElementById("fArm"), fOut = document.getElementById("fOut"),
      fModel = document.getElementById("fModel"), fText = document.getElementById("fText");
fArm.innerHTML = '<option value="">All setups</option>' + ARMS.map(a => `<option value="${a.key}">${esc(a.label)}</option>`).join("");
fOut.innerHTML = '<option value="">All outcomes</option>' + OUT.map(o => `<option>${o}</option>`).join("");
fModel.hidden = !MULTI;
fModel.innerHTML = '<option value="">All models</option>' + RUNS.map(r => `<option>${esc(r.short)}</option>`).join("");
function renderTable(){ const q = fText.value.toLowerCase();
  const rows = ALL.filter(c => (!fArm.value || c.arm === fArm.value) && (!fOut.value || c.outcome === fOut.value) &&
    (!fModel.value || c.model === fModel.value) && (!q || (c.claim + " " + c.title).toLowerCase().includes(q)));
  const mh = MULTI ? "<th>Model</th>" : "";
  document.getElementById("citeTable").innerHTML = `<tr>${mh}<th>Setup</th><th>Topic</th><th>#</th><th>Cited title</th><th>Outcome</th><th class="num">Match</th><th class="num">Entailment</th><th>Claim</th></tr>` +
    rows.map(c => `<tr>${MULTI ? `<td>${esc(c.model)}</td>` : ""}<td>${esc(armLabel(c.arm))}</td><td>${esc(c.topic)}</td><td>${esc(c.ref)}</td><td>${esc(c.title) || '<span class="muted">none listed</span>'}</td><td>${pill(c.outcome)}</td><td class="num">${c.score && +c.score ? (+c.score).toFixed(0) : "–"}</td><td class="num">${c.entail ? (+c.entail).toFixed(2) : "–"}</td><td>${esc(c.claim)}</td></tr>`).join("") +
    (rows.length ? "" : `<tr><td colspan="${MULTI ? 9 : 8}" class="muted">No citations match.</td></tr>`); }
[fArm, fOut, fModel].forEach(el => el.addEventListener("change", renderTable)); fText.addEventListener("input", renderTable); renderTable();
document.getElementById("footer").textContent = RUNS.map(r => `Run ${r.run} · ${r.model} · verification ${r.verify_mode}`).join("  |  ") + " · generated by src/dashboard.py";
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => location.reload());
</script></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, nargs="+", default=[config.RESULTS_DIR],
                    help="one or more run folders (default: results/)")
    ap.add_argument("--out", type=Path,
                    help="where to write the page (default: the run folder, or "
                         "results/dashboard.html for several runs)")
    args = ap.parse_args()
    data = {"runs": [collect_run(r) for r in args.run],
            "recall": read_csv(config.RESULTS_DIR / "retrieval_recall.csv")}
    # "</" inside the JSON would end the script block early.
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out = args.out or (args.run[0] / "dashboard.html" if len(args.run) == 1
                       else config.RESULTS_DIR / "dashboard.html")
    out.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
